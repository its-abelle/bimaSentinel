"""Cooperative model-call limits, shared by all workers on one claim."""

import json
from contextvars import ContextVar
from dataclasses import dataclass, field
from os import getenv
from pathlib import Path
from threading import Event, Lock

MAX_MODEL_ATTEMPTS = 60
MAX_TOOL_ROUNDS = 8
MODEL_TIMEOUT_SECONDS = 20


class InvestigationLimitReached(RuntimeError):
    pass


class InvestigationCancelled(RuntimeError):
    pass


# Notebooks and developer tools may read any local file outside an investigation only with this set to 1.
UNREGISTERED_ATTACHMENTS_ENV = "BIMA_ALLOW_UNREGISTERED_ATTACHMENTS"


@dataclass
class InvestigationBudget:
    # Registered claim attachments (images and PDFs) that tools may read.
    allowed_image_paths: frozenset[Path] = frozenset()
    # Upload type registered for each attachment (e.g. "police_abstract"), keyed by resolved path.
    attachment_types: dict[Path, str] = field(default_factory=dict)
    max_attempts: int = field(default_factory=lambda: int(getenv("BIMA_MAX_MODEL_ATTEMPTS", str(MAX_MODEL_ATTEMPTS))))
    cancelled: Event = field(default_factory=Event)
    attempts: int = 0
    _lock: Lock = field(default_factory=Lock)

    def reserve_attempt(self) -> None:
        with self._lock:
            if self.cancelled.is_set():
                raise InvestigationCancelled("Investigation stopped.")
            if self.attempts >= self.max_attempts:
                raise InvestigationLimitReached("The investigation reached its model request limit.")
            self.attempts += 1


active_budget: ContextVar[InvestigationBudget | None] = ContextVar("active_budget", default=None)


def reserve_model_attempt() -> None:
    budget = active_budget.get()
    if budget is not None:
        budget.reserve_attempt()


def attachment_error(path: str | Path) -> str | None:
    """Return why an attachment cannot be read for the active claim, if it cannot.

    Without an investigation context (an active budget) nothing is readable unless
    BIMA_ALLOW_UNREGISTERED_ATTACHMENTS=1 is set, for notebooks and developer tools.
    """
    budget = active_budget.get()
    resolved = Path(path).resolve()
    if budget is None:
        if getenv(UNREGISTERED_ATTACHMENTS_ENV, "").strip() != "1":
            return "No investigation is authorizing attachment reads."
    elif resolved not in budget.allowed_image_paths:
        return "Attachment is outside the claim's registered attachments."
    if not resolved.is_file():
        return f"Attachment not found at {path}"
    return None


def registered_attachment_type(path: str | Path) -> str | None:
    """The upload type the claim registered for this attachment, if an investigation registered one."""
    budget = active_budget.get()
    return budget.attachment_types.get(Path(path).resolve()) if budget is not None else None


def should_run_tools(messages: list) -> bool:
    pending = getattr(messages[-1], "tool_calls", []) if messages else []
    if not pending:
        return False

    previous_rounds = [message.tool_calls for message in messages[:-1] if getattr(message, "tool_calls", [])]

    def signature(call):
        return call["name"], json.dumps(call["args"], sort_keys=True)

    seen = {signature(call) for batch in previous_rounds for call in batch}
    if all(signature(call) in seen for call in pending):
        return False
    if len(previous_rounds) >= MAX_TOOL_ROUNDS:
        raise InvestigationLimitReached("An investigator reached its tool round limit.")
    return True
