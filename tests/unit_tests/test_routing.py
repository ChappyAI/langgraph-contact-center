import importlib
from unittest.mock import AsyncMock, MagicMock

import pytest
from langgraph.graph import END

from agent.graph import State, route_after_sentiment, route_by_action

g = importlib.import_module("agent.graph")

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    "action,node",
    [
        ("qa", "score_quality"),
        ("QA", "score_quality"),
        ("qa-agent", "score_quality"),
        ("route", "suggest_routing"),
        ("routing-agent", "suggest_routing"),
        ("Sentiment-Agent", "analyze_sentiment"),
        ("bogus", "reject_action"),
        ("", "reject_action"),
    ],
)
def test_route_by_action(action: str, node: str) -> None:
    assert route_by_action(State(action=action)) == node


@pytest.mark.parametrize(
    "action,node",
    [
        ("coaching-agent", "generate_coaching"),
        ("Summary", "generate_summary"),
        ("lead_score", "score_lead"),
        ("sentiment", END),
    ],
)
def test_route_after_sentiment(action: str, node: str) -> None:
    assert route_after_sentiment(State(action=action)) == node


async def test_unknown_action_sets_error_without_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = MagicMock()
    llm.ainvoke = AsyncMock(side_effect=AssertionError("LLM must not be called"))
    monkeypatch.setattr(g, "_llm", lambda: llm)
    out = await g.graph.ainvoke(State(action="not-a-real-action", transcript="hi"))
    assert out["error"] == "unsupported action: 'not-a-real-action'"
    assert out.get("sentiment") is None


async def test_qa_agent_id_runs_quality_scoring() -> None:
    out = await g.graph.ainvoke(State(action="qa-agent", transcript="sorry, resolved"))
    assert out["qa_score"]["empathy"] == 8
    assert out.get("error") is None
