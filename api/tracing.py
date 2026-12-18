"""Tracing helpers for the HTTP API; the call-id ContextVar lives in ``agent.tracing``."""

from agent.tracing import current_call_id


def get_tracing_metadata():
    """Build metadata for LangGraph invocations.

    Return a dictionary to be used as `metadata` in LangGraph invocations.
    This injects the contact center call_id natively into LangSmith.
    """
    call_id = current_call_id.get()
    return {"call_id": call_id} if call_id else {}
