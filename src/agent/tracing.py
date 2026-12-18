"""Per-request tracing context shared by the graph and the HTTP wrapper.

Lives in the installed ``agent`` package (not ``api/``) so it is importable
when the service runs as ``uvicorn main:app --app-dir api``, where the
``api`` directory itself is on ``sys.path`` but ``api`` is not a package.
"""

from __future__ import annotations

from contextvars import ContextVar

current_call_id: ContextVar[str | None] = ContextVar("current_call_id", default=None)
