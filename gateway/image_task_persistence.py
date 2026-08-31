"""Durable persistence for the Telegram IMAGE task lane.

Sibling of ``gateway.task_persistence`` (the coding-risk task router's
durable store) but scoped to a separate table, ``telegram_image_tasks``, so
IMAGE tasks are structurally isolated from the LOW/MEDIUM/HIGH/CRITICAL
routing lane V1/V1.1/V1.2/V1.2.1 built. Same shared ``state.db`` file, same
WAL/DELETE fallback and connection lifecycle conventions as
``gateway.delivery_ledger`` / ``gateway.task_persistence`` /
``tools.async_delegation`` — no new external service.

Design notes:

  - One row per image task_id, upserted on every state transition
    (created -> generating -> ready|failed|cancelled).
  - ``execution_claim_token`` implements the same atomic single-execution
    gate as the coding-risk lane: ``claim_execution`` only succeeds when it
    can UPDATE ... WHERE status='queued' AND execution_claim_token IS NULL
    in one statement. A duplicate dispatch (retry, redelivered Telegram
    update) sees zero rows affected and gets ``None``, never a second call
    to the image provider.
  - On restart, any row still ``generating`` with no matching live owner is
    flagged ``status='recovery_required'``. It is never auto-resumed —
    resuming an IMAGE task always re-runs the actual provider call (there is
    no partial-generation state to resume from), so recovery only surfaces
    the interrupted task for an explicit user-initiated Retry.
  - Attachment scoping: ``source_image_path`` is stored per-row and is only
    ever read back through this task_id/session_key-scoped API. Nothing in
    this module exposes a cross-task or cross-session image lookup.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger("gateway.image_task_persistence")

_DB_LOCK = threading.Lock()

TERMINAL_STATUSES = frozenset({"ready", "failed", "cancelled"})
RECOVERY_REQUIRED = "recovery_required"
MAX_DELIVERY_ATTEMPTS = 1


def _db_path():
    return get_hermes_home() / "state.db"


def _connect() -> sqlite3.Connection:
    path = _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    try:
        _initialize_schema(conn)
    except Exception:
        conn.close()
        raise
    return conn


def _initialize_schema(conn: sqlite3.Connection) -> None:
    from hermes_state import apply_wal_with_fallback

    apply_wal_with_fallback(conn, db_label="state.db (image_task_persistence)")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS telegram_image_tasks (
            task_id TEXT PRIMARY KEY,
            platform TEXT NOT NULL,
            chat_id TEXT NOT NULL,
            message_thread_id TEXT,
            session_key TEXT NOT NULL,
            user_id TEXT,
            dedupe_key TEXT,
            request_text TEXT NOT NULL,
            improved_prompt TEXT,
            operation TEXT NOT NULL,
            aspect_ratio TEXT NOT NULL,
            output_format TEXT,
            source_image_path TEXT,
            brand_context TEXT,
            status TEXT NOT NULL,
            result_image_path TEXT,
            error_message TEXT,
            execution_claim_token TEXT,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            ready_at REAL,
            failed_at REAL,
            owner_pid INTEGER,
            owner_started_at INTEGER,
            task_type TEXT NOT NULL DEFAULT 'IMAGE',
            provider TEXT,
            delivery_status TEXT,
            delivery_attempts INTEGER NOT NULL DEFAULT 0,
            telegram_message_id TEXT,
            delivered_at REAL,
            delivery_error TEXT
        )"""
    )
    # Additive migration for rows created before task_type/provider/delivery
    # tracking existed (pre-fix V2 rows) — ALTER TABLE ADD COLUMN is a no-op
    # error we swallow when the column is already present, matching the
    # existing gateway.delivery_ledger migration convention.
    for _ddl in (
        "ALTER TABLE telegram_image_tasks ADD COLUMN task_type TEXT NOT NULL DEFAULT 'IMAGE'",
        "ALTER TABLE telegram_image_tasks ADD COLUMN provider TEXT",
        "ALTER TABLE telegram_image_tasks ADD COLUMN delivery_status TEXT",
        "ALTER TABLE telegram_image_tasks ADD COLUMN telegram_message_id TEXT",
        "ALTER TABLE telegram_image_tasks ADD COLUMN delivered_at REAL",
        "ALTER TABLE telegram_image_tasks ADD COLUMN delivery_error TEXT",
        "ALTER TABLE telegram_image_tasks ADD COLUMN delivery_attempts INTEGER NOT NULL DEFAULT 0",
    ):
        try:
            conn.execute(_ddl)
        except sqlite3.OperationalError:
            pass
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tit_dedupe ON telegram_image_tasks(dedupe_key)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tit_session ON telegram_image_tasks(session_key)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tit_status ON telegram_image_tasks(status)"
    )


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    conn = _connect()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _owner_stamp() -> tuple[int, Optional[int]]:
    pid = os.getpid()
    try:
        from gateway.status import get_process_start_time

        return pid, get_process_start_time(pid)
    except Exception:
        return pid, None


def _owner_alive(pid: Any, started_at: Any) -> bool:
    if not pid:
        return False
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    try:
        from gateway.status import get_process_start_time

        current = get_process_start_time(pid)
    except Exception:
        return False
    if current is None or started_at is None:
        return False
    try:
        return int(current) == int(started_at)
    except (TypeError, ValueError):
        return False


# Task-type/provider isolation: the IMAGE lane must never persist a coding
# agent's provider identifier. Defense-in-depth against a bug elsewhere
# accidentally writing a coding provider into an IMAGE row (this is exactly
# the class of bug the live regression reported: task_id proved the
# CODING-risk table wrote a row for image-classified text — this guard
# additionally hard-blocks the IMAGE table itself from ever recording one).
_FORBIDDEN_IMAGE_PROVIDERS = frozenset({"openai-codex", "anthropic", "claude"})


def upsert_image_task(
    *,
    task_id: str,
    platform: str,
    chat_id: str,
    message_thread_id: str,
    session_key: str,
    user_id: str,
    dedupe_key: Optional[str],
    request_text: str,
    improved_prompt: Optional[str],
    operation: str,
    aspect_ratio: str,
    output_format: Optional[str],
    source_image_path: Optional[str],
    brand_context: Optional[str],
    status: str,
    result_image_path: Optional[str] = None,
    error_message: Optional[str] = None,
    created_at: Optional[float] = None,
    ready_at: Optional[float] = None,
    failed_at: Optional[float] = None,
    task_type: str = "IMAGE",
    provider: Optional[str] = None,
) -> None:
    """Best-effort durable upsert. Never raises to the caller for storage/
    connectivity failures — mirrors the ``gateway.task_persistence`` /
    ``gateway.delivery_ledger`` contract: persistence is additive safety,
    not a dependency the in-memory image task flow can be blocked by.

    ``task_type`` is always ``"IMAGE"`` for this table — the coding-risk
    lane persists to a completely separate table
    (``gateway.task_persistence``). ``provider`` records the actual image
    provider used (e.g. ``"fal"``) or stays ``None`` while pending/unknown.

    Exception: a coding-agent ``provider`` value IS a raised ``ValueError``,
    deliberately not swallowed — this is a programming-error guard, not a
    storage failure, and must be loud. Callers that already wrap this in a
    broad ``try/except`` (e.g. ``image_task_router._persist``) still fail
    safe: the bad row is simply never written.
    """
    if provider is not None and provider.strip().lower() in _FORBIDDEN_IMAGE_PROVIDERS:
        raise ValueError(
            f"refusing to persist coding-agent provider {provider!r} on an "
            f"IMAGE task ({task_id}) — IMAGE tasks must never record "
            f"openai-codex/anthropic/claude as their provider"
        )
    now = time.time()
    created_at = created_at if created_at is not None else now
    try:
        with _DB_LOCK, _transaction() as conn:
            conn.execute(
                """INSERT INTO telegram_image_tasks (
                    task_id, platform, chat_id, message_thread_id, session_key,
                    user_id, dedupe_key, request_text, improved_prompt,
                    operation, aspect_ratio, output_format, source_image_path,
                    brand_context, status, result_image_path, error_message,
                    created_at, updated_at, ready_at, failed_at, task_type, provider
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    status=excluded.status,
                    improved_prompt=COALESCE(excluded.improved_prompt, telegram_image_tasks.improved_prompt),
                    result_image_path=COALESCE(excluded.result_image_path, telegram_image_tasks.result_image_path),
                    error_message=COALESCE(excluded.error_message, telegram_image_tasks.error_message),
                    updated_at=excluded.updated_at,
                    ready_at=COALESCE(excluded.ready_at, telegram_image_tasks.ready_at),
                    failed_at=COALESCE(excluded.failed_at, telegram_image_tasks.failed_at),
                    provider=COALESCE(excluded.provider, telegram_image_tasks.provider)
                """,
                (
                    task_id, platform, chat_id, message_thread_id, session_key,
                    user_id, dedupe_key, request_text, improved_prompt,
                    operation, aspect_ratio, output_format, source_image_path,
                    brand_context, status, result_image_path, error_message,
                    created_at, now, ready_at, failed_at, task_type, provider,
                ),
            )
    except Exception:
        logger.error(
            "image_task_persistence: upsert failed for task %s (status=%s)",
            task_id, status, exc_info=True,
        )


def get_image_task_row(task_id: str) -> Optional[Dict[str, Any]]:
    """Read-only lookup by task_id. Returns None if unknown or on error."""
    try:
        with _DB_LOCK, _transaction() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM telegram_image_tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
            return dict(row) if row is not None else None
    except Exception:
        logger.debug("image_task_persistence: get_image_task_row failed for %s", task_id, exc_info=True)
        return None


def list_image_tasks_for_session(session_key: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Read-only lookup: newest-first image tasks for one session_key only.

    Exact ``session_key`` equality — the same isolation contract as
    ``task_persistence.list_tasks_for_session`` (no substring/prefix
    matching, so a CRM topic's session_key can never match a Design topic's
    prefix or vice versa).
    """
    try:
        with _DB_LOCK, _transaction() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM telegram_image_tasks WHERE session_key = ? "
                "ORDER BY created_at DESC LIMIT ?",
                (session_key, max(1, min(int(limit), 50))),
            ).fetchall()
            return [dict(r) for r in rows]
    except Exception:
        logger.debug(
            "image_task_persistence: list_image_tasks_for_session failed for %s",
            session_key, exc_info=True,
        )
        return []


def claim_execution(task_id: str) -> Optional[str]:
    """Atomic single-execution claim: queued -> generating.

    Mirrors ``task_persistence.claim_execution``. Succeeds only when the
    row is currently ``status='queued'`` AND has no existing claim token —
    a second concurrent caller (retry double-tap, redelivered webhook)
    updates zero rows and gets ``None``.
    """
    token = uuid.uuid4().hex
    pid, started_at = _owner_stamp()
    now = time.time()
    try:
        with _DB_LOCK, _transaction() as conn:
            cur = conn.execute(
                """UPDATE telegram_image_tasks
                   SET status='generating', execution_claim_token=?,
                       owner_pid=?, owner_started_at=?, updated_at=?
                   WHERE task_id=? AND status='queued'
                     AND execution_claim_token IS NULL""",
                (token, pid, started_at, now, task_id),
            )
            if cur.rowcount == 1:
                return token
            return None
    except Exception:
        logger.error(
            "image_task_persistence: claim_execution failed for %s",
            task_id, exc_info=True,
        )
        return None


def mark_ready(
    task_id: str, *, result_image_path: str, provider: Optional[str] = None,
) -> bool:
    if provider is not None and provider.strip().lower() in _FORBIDDEN_IMAGE_PROVIDERS:
        raise ValueError(
            f"refusing to persist coding-agent provider {provider!r} on an "
            f"IMAGE task ({task_id}) — IMAGE tasks must never record "
            f"openai-codex/anthropic/claude as their provider"
        )
    now = time.time()
    try:
        with _DB_LOCK, _transaction() as conn:
            cur = conn.execute(
                """UPDATE telegram_image_tasks
                   SET status='ready', result_image_path=?, error_message=NULL,
                       execution_claim_token=NULL, updated_at=?, ready_at=?,
                       provider=COALESCE(?, provider)
                   WHERE task_id=? AND status='generating'""",
                (result_image_path, now, now, provider, task_id),
            )
            return cur.rowcount == 1
    except Exception:
        logger.error("image_task_persistence: mark_ready failed for %s", task_id, exc_info=True)
        return False


def mark_failed(task_id: str, *, error_message: str) -> bool:
    now = time.time()
    try:
        with _DB_LOCK, _transaction() as conn:
            cur = conn.execute(
                """UPDATE telegram_image_tasks
                   SET status='failed', error_message=?,
                       execution_claim_token=NULL, updated_at=?, failed_at=?
                   WHERE task_id=? AND status IN ('generating', 'queued')""",
                (error_message, now, now, task_id),
            )
            return cur.rowcount == 1
    except Exception:
        logger.error("image_task_persistence: mark_failed failed for %s", task_id, exc_info=True)
        return False


def mark_delivered(
    task_id: str, *, telegram_message_id: str, chat_id: str, message_thread_id: str,
) -> bool:
    """Persist a durable delivery acknowledgement AFTER the Telegram send
    call has returned success (real API response) — never called
    speculatively before the send. Idempotent: a second call for the same
    task_id (e.g. a retried callback) simply re-writes the same delivered
    state rather than raising, so callers do not need to special-case
    "already delivered" themselves.

    ``chat_id``/``message_thread_id`` are accepted and compared defensively:
    if a caller ever attempts to record a delivery acknowledgement for a
    chat/thread that does not match the row on file, we refuse and log
    loudly rather than silently trusting mismatched identity (defense in
    depth alongside ``ImageTaskRegistry.validate_callback_identity``).
    """
    now = time.time()
    try:
        with _DB_LOCK, _transaction() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT chat_id, message_thread_id FROM telegram_image_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if row is None:
                logger.error(
                    "image_task_persistence: mark_delivered called for unknown task %s",
                    task_id,
                )
                return False
            existing_chat = str(row["chat_id"] or "")
            existing_thread = str(row["message_thread_id"] or "")
            if existing_chat != str(chat_id or "") or existing_thread != str(message_thread_id or ""):
                logger.error(
                    "image_task_persistence: refusing delivery ack for %s — "
                    "chat/thread mismatch (row=%s/%s, callback=%s/%s)",
                    task_id, existing_chat, existing_thread, chat_id, message_thread_id,
                )
                return False
            cur = conn.execute(
                """UPDATE telegram_image_tasks
                   SET delivery_status='delivered', telegram_message_id=?,
                       delivered_at=?, delivery_error=NULL, updated_at=?
                   WHERE task_id=?""",
                (str(telegram_message_id), now, now, task_id),
            )
            return cur.rowcount == 1
    except Exception:
        logger.error("image_task_persistence: mark_delivered failed for %s", task_id, exc_info=True)
        return False


def claim_delivery(task_id: str) -> bool:
    """Atomically reserve the one automatic Telegram delivery attempt.

    A provider result is an external artifact and Telegram sends are not
    safely retryable after an ambiguous transport failure.  Therefore the
    automatic retry budget is deliberately bounded to one attempt: a second
    worker or restart can never send the same image again accidentally.
    Explicit future retry UX can reset this lease deliberately.
    """
    now = time.time()
    try:
        with _DB_LOCK, _transaction() as conn:
            cur = conn.execute(
                """UPDATE telegram_image_tasks
                   SET delivery_status='sending',
                       delivery_attempts=COALESCE(delivery_attempts, 0) + 1,
                       updated_at=?
                   WHERE task_id=? AND status='ready'
                     AND COALESCE(delivery_status, '') NOT IN ('sending', 'delivered')
                     AND COALESCE(delivery_attempts, 0) < ?""",
                (now, task_id, MAX_DELIVERY_ATTEMPTS),
            )
            return cur.rowcount == 1
    except Exception:
        logger.error("image_task_persistence: claim_delivery failed for %s", task_id, exc_info=True)
        return False


def mark_delivery_failed(task_id: str, *, error_message: str) -> bool:
    """Persist a durable delivery failure. Distinct from ``mark_failed``
    (provider generation failure) — this specifically marks that the image
    WAS generated successfully but the Telegram send itself failed."""
    now = time.time()
    try:
        with _DB_LOCK, _transaction() as conn:
            cur = conn.execute(
                """UPDATE telegram_image_tasks
                   SET delivery_status='failed', delivery_error=?, updated_at=?
                   WHERE task_id=?""",
                (str(error_message)[:500], now, task_id),
            )
            return cur.rowcount == 1
    except Exception:
        logger.error("image_task_persistence: mark_delivery_failed failed for %s", task_id, exc_info=True)
        return False


def get_delivery_status(task_id: str) -> Optional[str]:
    """Read-only: current delivery_status for a task, or None if unknown."""
    row = get_image_task_row(task_id)
    if row is None:
        return None
    return row.get("delivery_status")


def cancel_image_task(task_id: str) -> bool:
    """Atomic cancel: only eligible while ``queued`` — never a task that is
    actively ``generating`` (no safe mid-generation cancellation exists for
    the underlying provider calls), matching the coding-risk lane's
    EXECUTING-is-not-cancellable rule.
    """
    now = time.time()
    try:
        with _DB_LOCK, _transaction() as conn:
            cur = conn.execute(
                """UPDATE telegram_image_tasks
                   SET status='cancelled', execution_claim_token=NULL, updated_at=?
                   WHERE task_id=? AND status='queued'""",
                (now, task_id),
            )
            return cur.rowcount == 1
    except Exception:
        logger.error("image_task_persistence: cancel_image_task failed for %s", task_id, exc_info=True)
        return False


def retry_image_task(task_id: str) -> bool:
    """Atomic explicit retry: failed | recovery_required -> queued.

    Never auto-invoked; only ever called from an explicit user Retry
    action, matching V1.2's coding-risk-lane retry semantics.
    """
    now = time.time()
    try:
        with _DB_LOCK, _transaction() as conn:
            cur = conn.execute(
                """UPDATE telegram_image_tasks
                   SET status='queued', execution_claim_token=NULL,
                       error_message=NULL, updated_at=?
                   WHERE task_id=? AND status IN ('failed', 'recovery_required')""",
                (now, task_id),
            )
            return cur.rowcount == 1
    except Exception:
        logger.error("image_task_persistence: retry_image_task failed for %s", task_id, exc_info=True)
        return False


def find_by_dedupe_key(dedupe_key: str) -> Optional[Dict[str, Any]]:
    if not dedupe_key:
        return None
    try:
        with _DB_LOCK, _transaction() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM telegram_image_tasks WHERE dedupe_key = ?", (dedupe_key,)
            ).fetchone()
            return dict(row) if row is not None else None
    except Exception:
        logger.debug("image_task_persistence: find_by_dedupe_key failed for %s", dedupe_key, exc_info=True)
        return None


def recover_stale_generating_tasks() -> int:
    """Startup recovery: flag any row stuck 'generating' with no live owner
    as ``recovery_required``. Never auto-resumes — see module docstring.
    Returns the number of rows flagged (best-effort; 0 on error).
    """
    flagged = 0
    try:
        with _DB_LOCK, _transaction() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT task_id, owner_pid, owner_started_at FROM telegram_image_tasks "
                "WHERE status='generating'"
            ).fetchall()
            now = time.time()
            for row in rows:
                if _owner_alive(row["owner_pid"], row["owner_started_at"]):
                    continue
                conn.execute(
                    """UPDATE telegram_image_tasks
                       SET status=?, execution_claim_token=NULL, updated_at=?
                       WHERE task_id=? AND status='generating'""",
                    (RECOVERY_REQUIRED, now, row["task_id"]),
                )
                flagged += 1
    except Exception:
        logger.error("image_task_persistence: recover_stale_generating_tasks failed", exc_info=True)
        return 0
    return flagged


def load_incomplete_image_tasks() -> List[Dict[str, Any]]:
    """Startup reload: rows still 'queued' or 'recovery_required' (i.e. not
    ready/failed/cancelled) so the durable registry can resume tracking
    them. Call AFTER ``recover_stale_generating_tasks()`` so any row that
    was mid-generation at crash time is already flagged.
    """
    try:
        with _DB_LOCK, _transaction() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM telegram_image_tasks WHERE status IN ('queued', ?)",
                (RECOVERY_REQUIRED,),
            ).fetchall()
            return [dict(r) for r in rows]
    except Exception:
        logger.error("image_task_persistence: load_incomplete_image_tasks failed", exc_info=True)
        return []
