"""Regression tests for the call_id tracing context.

The production container runs ``uvicorn main:app --app-dir api``, which puts
``api/`` (not the repo root) on ``sys.path``. Imports must not rely on the
``api`` package being importable.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from agent import tracing
from agent.models import get_llm

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_current_call_id_defaults_to_none() -> None:
    assert tracing.current_call_id.get() is None
    assert tracing.get_tracing_metadata() == {}


def test_get_tracing_metadata_includes_call_id() -> None:
    token = tracing.current_call_id.set("call-123")
    try:
        assert tracing.get_tracing_metadata() == {"call_id": "call-123"}
    finally:
        tracing.current_call_id.reset(token)


def test_api_tracing_reexports_same_contextvar() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from api import tracing as api_tracing
    finally:
        sys.path.remove(str(REPO_ROOT))
    assert api_tracing.current_call_id is tracing.current_call_id


def test_get_llm_forwards_call_id_header_via_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://litellm.invalid/v1")
    token = tracing.current_call_id.set("call-abc")
    try:
        llm = get_llm(provider="openai")
    finally:
        tracing.current_call_id.reset(token)
    assert llm.default_headers == {"x-call-id": "call-abc"}


def test_main_imports_under_container_app_dir_layout() -> None:
    """Mirror the Dockerfile CMD and run a rule-based action end to end."""
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import main; "
        "from agent.tracing import current_call_id; "
        "import tracing; assert tracing.current_call_id is current_call_id; "
        "import asyncio; "
        "r = asyncio.run(main._run_graph('qa', {'call_id': 'c1', 'transcript': "
        "'Agent: Thank you for calling, how can I help?', 'duration_seconds': 120}, {})); "
        "assert r.get('qa_score'), r"
    ) % str(REPO_ROOT / "api")
    env = {**os.environ, "LANG_API_KEY": "test-key", "OPENAI_API_KEY": "sk-test"}
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd="/",
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
