"""IMAGE task classification and routing for Telegram Design & Image work.

Separate lane from ``gateway.task_router`` (the LOW/MEDIUM/HIGH/CRITICAL
coding-risk router). An IMAGE task is never classified as a coding-risk
level and never routed to Codex or Claude — it always dispatches to the
active ``agent.image_gen_registry`` provider via ``dispatch_image_task``.
Reuses the EXISTING image generation subsystem (``agent.image_gen_provider``,
``agent.image_gen_registry``, ``tools.image_generation_tool``) rather than
building a parallel provider stack — see AGENTS.md "Extend, don't duplicate".

Classification is a simple, auditable, conservative heuristic: recognize an
explicit image-intent phrase (generate/buat design/poster/mockup/etc.) OR an
inbound Telegram photo attachment with instructive text. Anything else is
NOT an image task and falls through to the existing coding-risk router
untouched — this module never intercepts a turn it isn't confident about.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("gateway.image_task_router")

_AUDIT_TEXT_PREVIEW_CHARS = 200

# --- Intent classification --------------------------------------------------
#
# Keyword/regex heuristics only, read-only against untrusted user text —
# never evaluated, executed, or interpolated into a shell/SQL/format string.
# Bilingual (Malay + English) to match the examples in the task brief.

# Bounded filler allowance (up to 4 short adjective/descriptor words) between
# the verb+article and the target noun, so real phrasing like "Generate a
# simple square image" or "Create a nice looking poster" still matches. The
# word count is capped (not unbounded ``.*``) to avoid drifting into
# unrelated coding text that merely mentions "image" elsewhere in a long
# message — see live regression task 5b0511bd9a464958bcfa1332ed578b45, where
# the un-bounded-adjective gap caused a false negative and let an IMAGE
# request fall through to the coding-risk router.
_FILLER = r"(?:[a-zA-Z][\w-]*\s+){0,4}"

_IMAGE_GENERATE_PATTERNS = [
    r"\bbuat\s+(poster|design|reka\s?bentuk|mockup|banner|tshirt|t-shirt|sijil|gambar)\b",
    r"\bgenerate\s+(?:a\s+|an\s+)?" + _FILLER + r"(image|poster|mockup|design|banner|graphic|picture)\b",
    r"\bcreate\s+(?:a\s+|an\s+)?" + _FILLER + r"(image|poster|mockup|design|banner|graphic|picture)\b",
    r"\bdesign\s+(a\s+|an\s+)?(tshirt|t-shirt|poster|banner|flyer|logo)\b",
    r"\bmockup\b",
    r"\bsocial\s+media\s+poster\b",
]

_IMAGE_EDIT_PATTERNS = [
    r"\bbuang\s+background\b",
    r"\bhilangkan\s+(objek|latar)\b",
    r"\bremove\s+(the\s+)?(background|object)\b",
    r"\bedit\s+(gambar|image|photo)\b",
    r"\bversi\s+(square|instagram|4k)\b",
    r"\bupscale\b",
    r"\bresize\b",
    r"\bconvert\s+.*\bposter\b",
]

_IMAGE_INTENT_RE = re.compile(
    "|".join(_IMAGE_GENERATE_PATTERNS + _IMAGE_EDIT_PATTERNS), re.IGNORECASE
)

# Attachment-scoped edit-intent verbs. When the inbound Telegram turn
# already carries an image attachment, the noun ("image"/"photo"/"gambar")
# immediately after the verb is redundant — the attachment itself supplies
# it. Requiring that noun caused a second false-negative on live task
# 1efbf72412bd4c28a2119200932b30f6: caption "Edit this attached image."
# does not match ``edit\s+(gambar|image|photo)`` because "this attached"
# intervenes between the verb and the noun. This pattern is intentionally
# scoped to has_attachment=True call sites only (see
# ``_has_attachment_edit_intent``) — without an attachment, a bare "edit"
# verb is far too broad and would misclassify ordinary coding requests
# ("edit this function") as IMAGE_EDIT.
_ATTACHMENT_EDIT_INTENT_RE = re.compile(
    r"\b(edit|change|modify|update|replace|adjust|retouch|redesign|"
    r"tukar|ubah|sunting)\b",
    re.IGNORECASE,
)


def _has_attachment_edit_intent(text: Optional[str]) -> bool:
    """True when *text* expresses edit intent for an ALREADY-ATTACHED image.

    Only meaningful when the caller has independently confirmed an image
    attachment is present on this turn — see ``is_image_task``.
    """
    return bool(_ATTACHMENT_EDIT_INTENT_RE.search((text or "").strip()))

# Aspect-ratio hints -> the unified image_gen_provider aspect_ratio enum.
_ASPECT_HINTS = [
    (re.compile(r"\bsquare\b|\binstagram\b", re.IGNORECASE), "square"),
    (re.compile(r"\bportrait\b|\bposter\b|\bsijil\b|\bcertificate\b", re.IGNORECASE), "portrait"),
    (re.compile(r"\blandscape\b|\bbanner\b|\b4k\b", re.IGNORECASE), "landscape"),
]

_TERAS_BRAND_RE = re.compile(r"\bteras\b", re.IGNORECASE)

_TERAS_BRAND_CONTEXT = (
    "Apply TERAS Universal brand guidelines: corporate navy and gold color "
    "palette, clean professional layout, consistent TERAS branding. "
)


def is_image_task(text: Optional[str], *, has_attachment: bool, topic_name: Optional[str]) -> bool:
    """Return True when this inbound Telegram turn should route to the
    IMAGE lane instead of the coding-risk router.

    Rules (first match wins, most specific first):
      1. Inside the "Design & Image" topic (by name, case-insensitive) with
         any non-empty text: prefer the image workflow automatically, per
         the task brief's TOPIC BEHAVIOR requirement.
      2. An image attachment plus attachment-scoped edit intent (e.g. "Edit
         this attached image.") — see ``_has_attachment_edit_intent``. Live
         task 1efbf72412bd4c28a2119200932b30f6 showed the noun-requiring
         ``_IMAGE_EDIT_PATTERNS`` regexes miss this common phrasing when an
         attachment is already present; the attachment itself confirms
         image intent, so only the verb needs to match.
      3. Outside that topic, without an attachment: only when the text
         explicitly matches an image-intent phrase. A bare attachment with
         no instructive text is NOT auto-classified as an image task
         outside the Design topic — avoids surprising a user who pastes a
         screenshot into an unrelated topic for the coding agent to read.
    """
    stripped = (text or "").strip()
    topic_lc = (topic_name or "").strip().lower()
    in_design_topic = topic_lc == "design & image" or topic_lc.startswith("design & image")
    if in_design_topic and (stripped or has_attachment):
        return True
    if has_attachment and _has_attachment_edit_intent(stripped):
        return True
    if not stripped:
        return False
    return bool(_IMAGE_INTENT_RE.search(stripped))


def infer_aspect_ratio(text: Optional[str]) -> str:
    lowered = (text or "").lower()
    for pattern, ratio in _ASPECT_HINTS:
        if pattern.search(lowered):
            return ratio
    return "landscape"


def infer_operation(text: Optional[str], *, has_attachment: bool) -> str:
    """Return ``"edit"`` when the text or presence of a source attachment
    implies image-to-image editing, else ``"generate"`` (text-to-image).
    """
    lowered = (text or "").lower()
    if has_attachment:
        return "edit"
    for pattern in _IMAGE_EDIT_PATTERNS:
        if re.search(pattern, lowered, re.IGNORECASE):
            return "edit"
    return "generate"


def wants_teras_branding(text: Optional[str]) -> bool:
    """Only apply TERAS brand context when the request explicitly names
    TERAS — never hardcoded into generic/non-TERAS image requests (task
    brief requirement).
    """
    return bool(_TERAS_BRAND_RE.search(text or ""))


def build_brand_context(text: Optional[str]) -> Optional[str]:
    return _TERAS_BRAND_CONTEXT if wants_teras_branding(text) else None


def improve_prompt(text: str, *, operation: str, brand_context: Optional[str]) -> str:
    """Turn a short user request into a usable generation/edit prompt
    without forcing the user to specify technical parameters.

    Deliberately simple and deterministic (no LLM round-trip here — this
    router runs before any agent turn) — it composes the user's own words
    with the optional brand context and a short quality suffix. This is NOT
    a replacement for the model rewriting a prompt; it is the minimum
    structuring needed so the image provider receives a complete request
    even when the user typed something terse like "buat poster kursus WAH
    TERAS".
    """
    base = (text or "").strip()
    parts = [base] if base else []
    if brand_context:
        parts.append(brand_context.strip())
    if operation == "generate":
        parts.append("High quality, professional composition.")
    return " ".join(p for p in parts if p)


# --- Durable + in-memory image task registry --------------------------------


@dataclass
class ImageTaskRoute:
    task_id: str
    session_key: str
    chat_id: str
    thread_id: str
    user_id: str
    request_text: str
    improved_prompt: str
    operation: str
    aspect_ratio: str
    output_format: Optional[str]
    source_image_path: Optional[str]
    brand_context: Optional[str]
    status: str = "queued"
    result_image_path: Optional[str] = None
    error_message: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    dedupe_key: Optional[str] = None
    execution_claim_token: Optional[str] = None
    task_type: str = "IMAGE"
    provider: Optional[str] = None


def _copy(route: ImageTaskRoute) -> ImageTaskRoute:
    return dataclasses.replace(route)


def _preview(text: str, limit: int = _AUDIT_TEXT_PREVIEW_CHARS) -> str:
    text = (text or "").replace("\n", " ")
    return text[:limit] + ("…" if len(text) > limit else "")


def _persist(route: ImageTaskRoute) -> None:
    try:
        from gateway.image_task_persistence import upsert_image_task

        upsert_image_task(
            task_id=route.task_id,
            platform="telegram",
            chat_id=route.chat_id,
            message_thread_id=route.thread_id,
            session_key=route.session_key,
            user_id=route.user_id,
            dedupe_key=route.dedupe_key,
            request_text=route.request_text,
            improved_prompt=route.improved_prompt,
            operation=route.operation,
            aspect_ratio=route.aspect_ratio,
            output_format=route.output_format,
            source_image_path=route.source_image_path,
            brand_context=route.brand_context,
            status=route.status,
            result_image_path=route.result_image_path,
            error_message=route.error_message,
            created_at=route.created_at,
            task_type=route.task_type,
            provider=route.provider,
        )
    except Exception:
        logger.error("image_task_router: persist failed for %s", route.task_id, exc_info=True)


def _audit(event: str, route: ImageTaskRoute) -> None:
    logger.info(
        "image_task[%s] task=%s session=%s op=%s status=%s text=%r",
        event, route.task_id, route.session_key, route.operation,
        route.status, _preview(route.request_text),
    )


def _route_from_row(row: Dict[str, Any]) -> Optional[ImageTaskRoute]:
    try:
        return ImageTaskRoute(
            task_id=row["task_id"],
            session_key=row["session_key"],
            chat_id=row["chat_id"],
            thread_id=row.get("message_thread_id") or "",
            user_id=row.get("user_id") or "",
            request_text=row["request_text"],
            improved_prompt=row.get("improved_prompt") or row["request_text"],
            operation=row["operation"],
            aspect_ratio=row["aspect_ratio"],
            output_format=row.get("output_format"),
            source_image_path=row.get("source_image_path"),
            brand_context=row.get("brand_context"),
            status=row["status"],
            result_image_path=row.get("result_image_path"),
            error_message=row.get("error_message"),
            created_at=row.get("created_at") or time.time(),
            dedupe_key=row.get("dedupe_key"),
            execution_claim_token=row.get("execution_claim_token"),
            task_type=row.get("task_type") or "IMAGE",
            provider=row.get("provider"),
        )
    except (KeyError, TypeError):
        logger.warning("image_task_router: malformed durable row skipped: %r", row.get("task_id"))
        return None


class ImageTaskRegistry:
    """Thread-safe in-memory hot cache over the durable image task store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: Dict[str, ImageTaskRoute] = {}
        self._dedupe: Dict[str, str] = {}

    def create_or_get(
        self, *, dedupe_key: Optional[str], session_key: str, chat_id: str,
        thread_id: str, user_id: str, request_text: str, improved_prompt: str,
        operation: str, aspect_ratio: str, output_format: Optional[str],
        source_image_path: Optional[str], brand_context: Optional[str],
    ) -> ImageTaskRoute:
        with self._lock:
            if dedupe_key:
                existing_id = self._dedupe.get(dedupe_key)
                if existing_id is not None:
                    existing = self._tasks.get(existing_id)
                    if existing is not None:
                        return _copy(existing)
            task_id = uuid.uuid4().hex[:12]
            route = ImageTaskRoute(
                task_id=task_id, session_key=session_key, chat_id=chat_id,
                thread_id=thread_id, user_id=user_id, request_text=request_text,
                improved_prompt=improved_prompt, operation=operation,
                aspect_ratio=aspect_ratio, output_format=output_format,
                source_image_path=source_image_path, brand_context=brand_context,
                dedupe_key=dedupe_key,
            )
            self._tasks[task_id] = route
            if dedupe_key:
                self._dedupe[dedupe_key] = task_id
            snapshot = _copy(route)
        _audit("created", snapshot)
        _persist(snapshot)
        return snapshot

    def get(self, task_id: str) -> Optional[ImageTaskRoute]:
        with self._lock:
            route = self._tasks.get(task_id)
            return _copy(route) if route is not None else None

    def resolve_for_callback(self, task_id: str) -> Optional[ImageTaskRoute]:
        """In-memory first, durable fallback (read-only, no side effects)."""
        route = self.get(task_id)
        if route is not None:
            return route
        try:
            from gateway.image_task_persistence import get_image_task_row

            row = get_image_task_row(task_id)
        except Exception:
            return None
        if row is None:
            return None
        return _route_from_row(row)

    @staticmethod
    def validate_callback_identity(
        route: ImageTaskRoute, *, platform: str, chat_id: str, thread_id: Optional[str],
    ) -> bool:
        """Same fail-closed ownership check as
        ``task_router.TaskApprovalRegistry.validate_callback_identity`` —
        platform/chat_id/thread_id/session_key must all match. Prevents one
        Telegram topic/chat from cancelling, retrying, or otherwise
        referencing another topic/chat's image task or its attachment.
        """
        if platform != "telegram":
            return False
        if str(route.chat_id) != str(chat_id):
            return False
        norm_route_thread = route.thread_id or ""
        norm_callback_thread = thread_id or ""
        if norm_route_thread != norm_callback_thread:
            return False
        try:
            from gateway.session import build_telegram_topic_session_key

            expected_session_key = build_telegram_topic_session_key(chat_id, thread_id)
        except Exception:
            return False
        return route.session_key == expected_session_key

    def claim_execution(self, task_id: str) -> Optional[ImageTaskRoute]:
        with self._lock:
            route = self._tasks.get(task_id)
            in_memory = route is not None
            if in_memory and route.status != "queued":
                return None
        try:
            from gateway.image_task_persistence import claim_execution as durable_claim

            token = durable_claim(task_id)
        except Exception:
            logger.error("image_task_router: durable claim failed for %s", task_id, exc_info=True)
            return None
        if token is None:
            return None
        with self._lock:
            route = self._tasks.get(task_id)
            if route is None:
                try:
                    from gateway.image_task_persistence import get_image_task_row

                    row = get_image_task_row(task_id)
                except Exception:
                    row = None
                if row is None:
                    return None
                route = _route_from_row(row)
                if route is None:
                    return None
                self._tasks[task_id] = route
                if route.dedupe_key:
                    self._dedupe[route.dedupe_key] = task_id
            route.status = "generating"
            route.execution_claim_token = token
            snapshot = _copy(route)
        _audit("claimed", snapshot)
        return snapshot

    def mark_ready(
        self, task_id: str, *, result_image_path: str, provider: Optional[str] = None,
    ) -> Optional[ImageTaskRoute]:
        # Fail-closed: never persist a coding-agent identifier as the
        # image provider, even if a caller passes one by mistake. This is
        # the in-memory-registry counterpart to the persistence-layer
        # ValueError guard in image_task_persistence.upsert_image_task —
        # here it degrades to "record no provider" rather than raising,
        # since mark_ready runs on the result-delivery path and must not
        # block delivering the (already-generated) image to the user.
        if provider is not None and provider.strip().lower() in (
            "openai-codex", "anthropic", "claude",
        ):
            logger.error(
                "image_task_router: refusing to record coding-agent "
                "provider %r on IMAGE task %s — recording no provider "
                "instead", provider, task_id,
            )
            provider = None
        try:
            from gateway.image_task_persistence import mark_ready as durable_mark_ready

            ok = durable_mark_ready(
                task_id, result_image_path=result_image_path, provider=provider,
            )
        except Exception:
            ok = False
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None:
                route.status = "ready"
                route.result_image_path = result_image_path
                route.error_message = None
                route.execution_claim_token = None
                if provider is not None:
                    route.provider = provider
                snapshot = _copy(route)
            else:
                snapshot = None
        if snapshot is not None:
            _audit("ready", snapshot)
        return snapshot if (snapshot is not None or ok) else None

    def mark_failed(self, task_id: str, *, error_message: str) -> Optional[ImageTaskRoute]:
        try:
            from gateway.image_task_persistence import mark_failed as durable_mark_failed

            durable_mark_failed(task_id, error_message=error_message)
        except Exception:
            pass
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None:
                route.status = "failed"
                route.error_message = error_message
                route.execution_claim_token = None
                snapshot = _copy(route)
            else:
                snapshot = None
        if snapshot is not None:
            _audit("failed", snapshot)
        return snapshot

    def cancel(self, task_id: str) -> Optional[ImageTaskRoute]:
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None and route.status != "queued":
                return None
        try:
            from gateway.image_task_persistence import cancel_image_task as durable_cancel

            ok = durable_cancel(task_id)
        except Exception:
            ok = False
        if not ok:
            return None
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None:
                route.status = "cancelled"
                route.execution_claim_token = None
                snapshot = _copy(route)
            else:
                snapshot = None
        if snapshot is not None:
            _audit("cancelled", snapshot)
        return snapshot

    def retry(self, task_id: str) -> Optional[ImageTaskRoute]:
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None and route.status not in ("failed", "recovery_required"):
                return None
        try:
            from gateway.image_task_persistence import retry_image_task as durable_retry

            ok = durable_retry(task_id)
        except Exception:
            ok = False
        if not ok:
            return None
        with self._lock:
            route = self._tasks.get(task_id)
            if route is not None:
                route.status = "queued"
                route.error_message = None
                route.execution_claim_token = None
                snapshot = _copy(route)
            else:
                snapshot = None
        if snapshot is not None:
            _audit("retried", snapshot)
        return snapshot

    def list_for_session(self, session_key: str, limit: int = 10) -> List[ImageTaskRoute]:
        try:
            from gateway.image_task_persistence import list_image_tasks_for_session

            rows = list_image_tasks_for_session(session_key, limit=limit)
        except Exception:
            rows = []
        routes: List[ImageTaskRoute] = []
        for row in rows:
            route = _route_from_row(row)
            if route is not None:
                routes.append(route)
        return routes

    def load_from_persistence(self) -> int:
        """Startup recovery: flag stale generating rows, then reload
        incomplete (queued/recovery_required) rows into the hot cache.
        Never auto-executes a recovered task.
        """
        try:
            from gateway.image_task_persistence import (
                load_incomplete_image_tasks,
                recover_stale_generating_tasks,
            )

            recover_stale_generating_tasks()
            rows = load_incomplete_image_tasks()
        except Exception:
            logger.error("image_task_router: load_from_persistence failed", exc_info=True)
            return 0
        loaded = 0
        with self._lock:
            for row in rows:
                route = _route_from_row(row)
                if route is None:
                    continue
                self._tasks[route.task_id] = route
                if route.dedupe_key:
                    self._dedupe[route.dedupe_key] = route.task_id
                loaded += 1
        return loaded


_registry_lock = threading.Lock()
_registry: Optional[ImageTaskRegistry] = None


def get_image_task_registry() -> ImageTaskRegistry:
    global _registry
    with _registry_lock:
        if _registry is None:
            _registry = ImageTaskRegistry()
        return _registry


def dispatch_image_task(route: ImageTaskRoute) -> Dict[str, Any]:
    """Invoke the active image_gen provider directly (NOT through a
    coding-agent tool loop) so an IMAGE task can never be silently routed to
    Codex or Claude. Returns the provider's response dict.

    Provider unavailable / call failure both come back as a dict with
    ``success: False`` and an ``error`` string — this function itself never
    raises to the caller, matching the ``image_gen_provider`` contract.
    """
    try:
        from agent.image_gen_registry import get_active_provider
    except Exception as exc:
        return {"success": False, "error": f"image provider registry unavailable: {exc}"}

    provider = get_active_provider()
    if provider is None:
        return {
            "success": False,
            "error": (
                "No image generation provider is configured. Set one up via "
                "`hermes tools` -> Image Generation."
            ),
        }

    kwargs: Dict[str, Any] = {}
    if route.output_format:
        kwargs["output_format"] = route.output_format
    if route.operation == "edit" and route.source_image_path:
        kwargs["image_url"] = route.source_image_path

    try:
        return provider.generate(
            route.improved_prompt,
            route.aspect_ratio,
            **kwargs,
        )
    except Exception as exc:
        logger.error("image_task_router: provider.generate raised for %s", route.task_id, exc_info=True)
        return {"success": False, "error": str(exc), "error_type": type(exc).__name__}
