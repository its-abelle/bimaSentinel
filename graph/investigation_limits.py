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


@dataclass
class InvestigationBudget:
    allowed_image_paths: frozenset[Path] = frozenset()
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
