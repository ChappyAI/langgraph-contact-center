"""Back-compat re-export; the tracing context lives in ``agent.tracing``."""

from agent.tracing import current_call_id, get_tracing_metadata

__all__ = ["current_call_id", "get_tracing_metadata"]
