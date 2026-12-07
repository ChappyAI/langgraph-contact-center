"""Per-request tracing context shared by the API layer and graph nodes.

Lives in the installed ``agent`` package so it imports identically whether the
API is started from the repo root or with ``uvicorn --app-dir api`` (Docker,
Fly.io), where the ``api`` package itself is not importable.
"""

from __future__ import annotations

from contextvars import ContextVar

current_call_id: ContextVar[str | None] = ContextVar("current_call_id", default=None)


def get_tracing_metadata() -> dict[str, str]:
    """Build metadata for LangGraph invocations.

    Returns:
        A dict to pass as ``metadata`` so the call_id is attached to traces.
    """
    call_id = current_call_id.get()
    return {"call_id": call_id} if call_id else {}
