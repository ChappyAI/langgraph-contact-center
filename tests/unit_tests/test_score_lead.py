from typing import Any
from unittest.mock import MagicMock

import pytest

from agent.graph import State, score_lead

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    "raw,expected",
    [
        (0.5, 80),  # 0.5*0.4 + 1.0*0.6
        ("0.5", 80),  # LLM returned a numeric string
        (None, 80),  # LLM returned null
        ("high", 80),  # garbage
        (85, 94),  # LLM used a 0-100 scale -> 0.85*0.4 + 0.6
        (30, 72),  # 0-100 scale low score stays low
        (250, 100),  # out of any scale -> clamp to 1.0
        (float("nan"), 80),  # NaN -> neutral default
        (-1, 60),
    ],
)
async def test_score_lead_handles_llm_score_values(raw: Any, expected: int) -> None:
    state = State(action="lead_score", duration_seconds=600, sentiment={"score": raw})
    out = (await score_lead(state, MagicMock()))["lead_score"]
    assert out["score"] == expected
    assert 0 <= out["score"] <= 100


async def test_score_lead_negative_duration_is_not_negative() -> None:
    state = State(duration_seconds=-900, sentiment={"score": 0.0})
    out = (await score_lead(state, MagicMock()))["lead_score"]
    assert out["score"] == 0
    assert out["qualification"] == "cold"
