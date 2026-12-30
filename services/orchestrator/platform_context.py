"""Request-local platform context; never supplied as an unauthenticated user ID."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

LEGACY_OWNER = "legacy"
owner: ContextVar[str] = ContextVar("platform_owner", default=LEGACY_OWNER)
local_only: ContextVar[bool] = ContextVar("platform_local_only", default=False)
attachment_ids: ContextVar[tuple[str, ...]] = ContextVar("platform_attachments", default=())

evidence: ContextVar[tuple[dict[str, Any], ...]] = ContextVar("platform_evidence", default=())
memories: ContextVar[tuple[dict[str, str], ...]] = ContextVar("platform_memories", default=())
capture_override: ContextVar[Any] = ContextVar("platform_capture_override", default=None)
provider_attempt: ContextVar[Callable[[str, bool, int, int | None], None] | None] = ContextVar(
    "platform_provider_attempt", default=None
)

used_context: ContextVar[bool] = ContextVar("platform_context_used", default=False)
reported_tokens: ContextVar[int | None] = ContextVar("platform_reported_tokens", default=None)
