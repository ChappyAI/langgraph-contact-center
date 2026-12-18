import importlib
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent.graph import State

g = importlib.import_module("agent.graph")

pytestmark = pytest.mark.anyio


def _fake_llm(monkeypatch: pytest.MonkeyPatch, content: Any) -> None:
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=MagicMock(content=content))
    monkeypatch.setattr(g, "_llm", lambda: llm)


async def test_sentiment_parses_fenced_json(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_llm(
        monkeypatch,
        '```json\n{"sentiment": "negative", "score": 0.1, "emotions": ["anger"], "alert": true}\n```',
    )
    out = await g.analyze_sentiment(State(transcript="I am furious", call_id="c1"), MagicMock())
    assert out["sentiment"]["sentiment"] == "negative"
    assert out["sentiment"]["alert"] is True
    assert out["sentiment"]["call_id"] == "c1"


@pytest.mark.parametrize("content", ["[1, 2]", '"positive"', "42", "not json"])
async def test_sentiment_non_object_falls_back(monkeypatch: pytest.MonkeyPatch, content: str) -> None:
    _fake_llm(monkeypatch, content)
    out = await g.analyze_sentiment(State(transcript="hello", call_id="c1"), MagicMock())
    assert out["sentiment"]["sentiment"] == "neutral"
    assert out["sentiment"]["call_id"] == "c1"


async def test_summary_parses_fenced_json(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_llm(monkeypatch, '```\n{"synopsis": "Caller asked about Part B.", "topics": ["medicare"]}\n```')
    out = await g.generate_summary(State(transcript="..."), MagicMock())
    assert out["summary"]["synopsis"] == "Caller asked about Part B."
    assert out["summary"]["topics"] == ["medicare"]
