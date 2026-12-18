"""Con.Nexus Contact Center AI Agent — LangGraph implementation.

Multi-step agent for contact center operations:
- Analyze call transcripts for sentiment and coaching (LLM-powered)
- Score leads from call data
- Generate post-call summaries (LLM-powered)
- Evaluate call quality
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Dict

from langgraph.graph import END, StateGraph
from langgraph.runtime import Runtime
from typing_extensions import TypedDict

from agent.models import get_llm


@cache
def _llm() -> Any:
    """Lazily construct the LLM so importing this module does not require an API key.

    The OpenAI SDK validates the API key at client construction, so eager
    instantiation at import time breaks any environment (including CI) that
    cannot or does not need to talk to the model — for example, the unit test
    that only verifies the compiled graph is a Pregel instance.
    """
    return get_llm()


_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", re.DOTALL)


def _parse_json_object(content: Any) -> Dict[str, Any] | None:
    """Parse an LLM reply as a JSON object, tolerating ```json fences.

    Returns None when the reply is not a JSON object, so callers can fall
    back to a safe default instead of crashing on a list/string/number.
    """
    text = str(content).strip()
    match = _FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


class Context(TypedDict, total=False):
    """Runtime context for the contact center agent."""

    tenant_id: str
    call_id: str
    agent_id: str
    action: str


@dataclass
class State:
    """State flowing through the contact center agent graph."""

    action: str = "sentiment"
    transcript: str = ""
    call_id: str = ""
    tenant_id: str = ""
    agent_id: str = ""
    duration_seconds: int = 0
    disposition: str = ""
    caller_number: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    sentiment: Dict[str, Any] | None = None
    coaching_tip: str | None = None
    summary: Dict[str, Any] | None = None
    qa_score: Dict[str, Any] | None = None
    lead_score: Dict[str, Any] | None = None
    routing: Dict[str, Any] | None = None
    error: str | None = None


async def analyze_sentiment(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Analyze transcript sentiment using LLM."""
    if not state.transcript:
        return {"sentiment": {"sentiment": "neutral", "score": 0.5, "emotions": []}}

    response = await _llm().ainvoke(
        "Analyze the sentiment of this call transcript. "
        "Return ONLY valid JSON: "
        '{"sentiment": "positive"|"neutral"|"negative", '
        '"score": 0.0-1.0, '
        '"emotions": ["emotion1"], '
        '"trend": "improving"|"stable"|"declining", '
        '"alert": true/false}\n\n'
        f"Transcript: {state.transcript[:4000]}"
    )

    result = _parse_json_object(response.content)
    if result is None:
        result = {
            "sentiment": "neutral",
            "score": 0.5,
            "emotions": [],
            "trend": "stable",
            "alert": False,
        }

    result["call_id"] = state.call_id
    result["tenant_id"] = state.tenant_id
    return {"sentiment": result}


async def generate_coaching(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Generate real-time coaching tip using LLM."""
    sentiment = state.sentiment or {}
    score = sentiment.get("score", 0.5)
    emotions = sentiment.get("emotions", [])

    response = await _llm().ainvoke(
        "You are a real-time call coach for a contact center agent. "
        f"Current sentiment: {sentiment.get('sentiment', 'neutral')} (score: {score}). "
        f"Emotions detected: {', '.join(emotions) if emotions else 'none'}. "
        "Provide a brief, actionable coaching tip (1-2 sentences). "
        "Focus on de-escalation, empathy, compliance, or upsell as appropriate.\n\n"
        f"Recent transcript: {state.transcript[:2000]}"
    )

    return {"coaching_tip": response.content}


async def generate_summary(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Generate post-call summary using LLM."""
    response = await _llm().ainvoke(
        "Generate a post-call summary. Return ONLY valid JSON: "
        '{"synopsis": "2-3 sentences", '
        '"topics": ["topic1", "topic2"], '
        '"action_items": [{"item": "...", "assignee": "agent|customer"}], '
        '"sentiment_overall": "positive|neutral|negative", '
        '"follow_up_needed": true/false, '
        '"follow_up_reason": "reason or null"}\n\n'
        f"Call ID: {state.call_id}\n"
        f"Duration: {state.duration_seconds}s\n"
        f"Disposition: {state.disposition}\n"
        f"Transcript: {state.transcript[:4000]}"
    )

    result = _parse_json_object(response.content)
    if result is None:
        result = {"synopsis": response.content, "topics": [], "action_items": []}

    return {"summary": result}


async def score_quality(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Score call quality (rule-based for speed)."""
    t = (state.transcript or "").lower()
    has_greeting = any(w in t for w in ["hello", "hi", "good morning", "welcome"])
    has_empathy = any(w in t for w in ["understand", "sorry", "appreciate"])
    has_resolution = any(w in t for w in ["resolved", "fixed", "taken care"])

    greeting = 8 if has_greeting else 4
    empathy = 8 if has_empathy else 5
    resolution = 9 if has_resolution else 5
    overall = int((greeting + empathy + resolution) / 3 * 10)

    return {
        "qa_score": {
            "overall_score": overall,
            "greeting": greeting,
            "empathy": empathy,
            "resolution": resolution,
            "call_id": state.call_id,
        }
    }


async def score_lead(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Score and qualify lead (rule-based for speed)."""
    raw_score = (state.sentiment or {}).get("score", 0.5)
    try:
        sentiment_score = float(raw_score)
    except (TypeError, ValueError):
        sentiment_score = 0.5
    if sentiment_score != sentiment_score:  # NaN
        sentiment_score = 0.5
    if 1.0 < sentiment_score <= 100.0:  # LLM answered on a 0-100 scale
        sentiment_score /= 100.0
    sentiment_score = min(max(sentiment_score, 0.0), 1.0)
    duration_factor = min(max(state.duration_seconds, 0) / 300, 1.0)
    engagement = sentiment_score * 0.4 + duration_factor * 0.6
    score = int(engagement * 100)

    return {
        "lead_score": {
            "score": score,
            "qualification": "hot" if score > 70 else "warm" if score > 40 else "cold",
            "recommended_action": "schedule_callback" if score > 70 else "nurture",
            "call_id": state.call_id,
        }
    }


async def suggest_routing(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Suggest call routing (rule-based for speed)."""
    t = (state.transcript or "").lower()
    return {
        "routing": {
            "suggested_queue": "retention" if "cancel" in t else "general",
            "priority": 8 if "urgent" in t else 5,
            "reason": "Caller mentioned cancellation" if "cancel" in t else "Standard routing",
            "call_id": state.call_id,
        }
    }


_ACTION_ALIASES = {
    "sentiment": "sentiment",
    "coaching": "coaching",
    "summary": "summary",
    "qa": "qa",
    "lead_score": "lead_score",
    "route": "route",
    "routing": "route",
}


def normalize_action(action: str | None) -> str | None:
    """Map a caller-supplied action to a canonical action, or None if unknown.

    Accepts case/whitespace variants and the backend's agent ids
    (``sentiment-agent``, ``qa-agent``, ``routing-agent``, ...).
    """
    key = (action or "").strip().lower().replace("-", "_")
    if key.endswith("_agent"):
        key = key[: -len("_agent")]
    return _ACTION_ALIASES.get(key)


async def reject_action(state: State, runtime: Runtime[Context]) -> Dict[str, Any]:
    """Flag an unsupported action instead of silently running sentiment."""
    return {"error": f"unsupported action: {state.action!r}"}


def route_by_action(state: State) -> str:
    """Route to the correct node based on requested action."""
    action_map = {
        "sentiment": "analyze_sentiment",
        "coaching": "analyze_sentiment",
        "summary": "analyze_sentiment",
        "qa": "score_quality",
        "lead_score": "analyze_sentiment",
        "route": "suggest_routing",
    }
    action = normalize_action(state.action)
    if action is None:
        return "reject_action"
    return action_map[action]


def route_after_sentiment(state: State) -> str:
    """Route after sentiment analysis based on original action."""
    action = normalize_action(state.action)
    if action == "coaching":
        return "generate_coaching"
    elif action == "summary":
        return "generate_summary"
    elif action == "lead_score":
        return "score_lead"
    return END


builder = StateGraph(State, context_schema=Context)

builder.add_node("analyze_sentiment", analyze_sentiment)
builder.add_node("generate_coaching", generate_coaching)
builder.add_node("generate_summary", generate_summary)
builder.add_node("score_quality", score_quality)
builder.add_node("score_lead", score_lead)
builder.add_node("suggest_routing", suggest_routing)
builder.add_node("reject_action", reject_action)

builder.add_conditional_edges("__start__", route_by_action)
builder.add_conditional_edges("analyze_sentiment", route_after_sentiment)

builder.add_edge("generate_coaching", END)
builder.add_edge("generate_summary", END)
builder.add_edge("score_quality", END)
builder.add_edge("score_lead", END)
builder.add_edge("suggest_routing", END)
builder.add_edge("reject_action", END)

graph = builder.compile(name="Contact Center Agent")
