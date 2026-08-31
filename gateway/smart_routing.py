"""Small, durable policy layer for V3 child-task routing.

This module decides routes; it never calls a provider.  The outcome engine
remains responsible for approval, execution, and recovery.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import re
import time
from typing import Mapping

from gateway.task_router import RiskLevel, classify_task_risk, requires_approval


class ProviderAvailability(StrEnum):
    AVAILABLE = "AVAILABLE"
    LIMITED = "LIMITED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True)
class RouteDecision:
    provider: str
    model: str
    risk_level: str
    route: str
    reason: str
    fallback_policy: str
    approval_required: bool
    decided_at: float


CODEX = ("openai-codex", "gpt-5.6-luna")
CLAUDE = ("anthropic", "claude-sonnet-5")


def classify_outcome_risk(task: Mapping[str, object]) -> RiskLevel:
    text = f"{task.get('title', '')} {task.get('objective', '')}"
    risk = classify_task_risk(text)
    # The shared classifier intentionally defaults short routine text to LOW;
    # outcome planning treats explicit implementation/refactor work as the
    # next bounded policy tier without changing the inbound Telegram router.
    if risk is RiskLevel.LOW and re.search(r"\bimplementation\b|\brefactor(?:ing)?\b", text, re.I):
        return RiskLevel.MEDIUM
    return risk


def choose_route(
    task: Mapping[str, object],
    *,
    availability: Mapping[str, str] | None = None,
    previous: Mapping[str, object] | None = None,
) -> RouteDecision:
    """Choose a stable route for one execution attempt.

    LIMITED Codex is still preferred for routine work.  Claude availability is
    never used as a reason to downgrade a specialist task to Codex.
    """
    availability = availability or {}
    risk = classify_outcome_risk(task)
    prior_provider = str((previous or {}).get("provider") or "")
    prior_model = str((previous or {}).get("model") or "")
    prior_risk = str((previous or {}).get("risk_level") or "")
    if prior_provider and prior_model and prior_risk == risk.value:
        if availability.get(prior_provider, ProviderAvailability.AVAILABLE.value) != ProviderAvailability.UNAVAILABLE.value:
            return RouteDecision(prior_provider, prior_model, risk.name, str((previous or {}).get("route") or ("claude-specialist" if prior_provider == CLAUDE[0] else "codex")), str((previous or {}).get("route_reason") or "Persisted route"), str((previous or {}).get("fallback_policy") or "no automatic fallback"), requires_approval(risk), float((previous or {}).get("route_decided_at") or time.time()))

    text = f"{task.get('title', '')} {task.get('objective', '')}".lower()
    if str(task.get("route") or "").lower() in {"image", "image-provider"} or re.search(r"\bimage\b|\bgenerate image\b|\bedit image\b", text):
        provider, model = str(task.get("provider") or "image"), str(task.get("model") or "")
        if availability.get(provider, ProviderAvailability.AVAILABLE.value) == ProviderAvailability.UNAVAILABLE.value:
            return RouteDecision(provider, model, "LOW", "blocked", "Image provider unavailable", "no Codex or Claude fallback", False, time.time())
        return RouteDecision(provider, model, "LOW", "image-provider", "Image operation", "no text-model fallback", False, time.time())

    if risk in (RiskLevel.HIGH, RiskLevel.CRITICAL):
        if availability.get(CLAUDE[0], ProviderAvailability.AVAILABLE.value) == ProviderAvailability.UNAVAILABLE.value:
            return RouteDecision(CLAUDE[0], CLAUDE[1], risk.name, "blocked", "Specialist provider unavailable", "blocked; explicit approval required for alternative", True, time.time())
        return RouteDecision(CLAUDE[0], CLAUDE[1], risk.name, "claude-specialist", "Specialist policy for high-risk work", "no silent Codex fallback", True, time.time())

    # Codex remains the default, including LIMITED state; quota pressure does
    # not justify consuming the reserved specialist quota for routine work.
    if availability.get(CODEX[0], ProviderAvailability.AVAILABLE.value) == ProviderAvailability.UNAVAILABLE.value:
        return RouteDecision(CODEX[0], CODEX[1], risk.name, "blocked", "Codex provider unavailable", "blocked; no silent Claude fallback", False, time.time())
    return RouteDecision(CODEX[0], CODEX[1], risk.name, "codex", f"Codex — {risk.name} implementation task", "Codex only unless explicitly approved", False, time.time())
