"""Durable persistence for the Telegram task risk router (gateway/task_router.py).

Backs :class:`gateway.task_router.TaskApprovalRegistry` with a row per task
in the shared ``state.db`` (same file, WAL/DELETE fallback, and connection
lifecycle conventions as ``gateway.delivery_ledger`` and
``tools.async_delegation``). The registry keeps its existing in-memory dict
as a hot cache; every state transition additionally durably persists here
so a gateway restart never silently loses:

  - a PENDING approval (still PENDING after restart — approver must act
    again through the same task_id; the Telegram approval card is not
    re-sent automatically, matching the "no auto-execute" requirement)
  - a terminal REJECTED / EXECUTED decision (both remain terminal forever)
  - an in-flight EXECUTING task interrupted by the crash/restart — this is
    the one case that must NEVER be silently resumed as if nothing
    happened. On restart, any row still in EXECUTING with no matching live
    owner is flagged ``execution_status='recovery_required'`` and the
    approval_status is left untouched (APPROVED) so a human can inspect and
    manually re-approve/re-run it. It is never auto-re-executed.

Design notes:

  - One row per task_id, upserted on every registry transition
    (created/prompt_claimed/approved/rejected/executing/executed). This
    mirrors the existing ``task_audit`` log line-per-event contract but
    keeps only current state (not history) so restart recovery is a single
    indexed lookup, not a log replay.
  - ``execution_claim_token`` implements the atomic single-execution gate
    durably: ``consume_for_execution`` only succeeds when it can
    UPDATE...WHERE approval_status='approved' AND execution_claim_token IS
    NULL in one statement, exactly mirroring the in-memory registry's
    ``status != APPROVED -> None`` compare-and-set. A second concurrent
    caller (duplicate Approve callback, or a race between two gateway
    processes during a rolling restart) sees zero rows affected and gets
    ``None``, never a second claim.
  - BLOCKED_BY_PROVIDER_LIMIT is a first-class ``execution_status`` value.
    It is scoped to exactly one task_id/session_key: HIGH/CRITICAL tasks in
    other Telegram topics, and LOW/MEDIUM tasks (routed to a different
    provider entirely), are never gated by another task's persisted row —
    there is no global lock, only a per-task_id row.
  - No new external service: SQLite only, same file as the rest of the
    gateway's durable-but-lightweight state (delivery ledger, cron ledger,
    async delegation). Redis/Postgres are not required at this scale (one
    row per Telegram task; the whole registry is single-digit-KB even at
    thousands of rows) and would add an operational dependency for no
    correctness gain in a single-process gateway.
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

logger = logging.getLogger("gateway.task_persistence")

_DB_LOCK = threading.Lock()

# Terminal execution_status values a restarted process must never touch again.
TERMINAL_EXECUTION_STATUSES = frozenset({"executed", "failed", "rejected"})

# execution_status a stale EXECUTING row is rewritten to on startup recovery.
# Deliberately distinct from every value the live registry ever sets itself,
# so a human/ops query can find "restart interrupted this" unambiguously.
RECOVERY_REQUIRED = "recovery_required"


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

    apply_wal_with_fallback(conn, db_label="state.db (task_persistence)")
    conn.execute(
        """CREATE TABLE IF NOT EXISTS telegram_task_routes (
            task_id TEXT PRIMARY KEY,
            platform TEXT NOT NULL,
            chat_id TEXT NOT NULL,
            message_thread_id TEXT,
            session_key TEXT NOT NULL,
            user_id TEXT,
            dedupe_key TEXT,
            request_text TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            selected_provider TEXT NOT NULL,
            selected_model TEXT NOT NULL,
            approval_status TEXT NOT NULL,
            execution_status TEXT NOT NULL,
            prompt_sent INTEGER NOT NULL DEFAULT 0,
            execution_claim_token TEXT,
            decided_by TEXT,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            approved_at REAL,
            rejected_at REAL,
            executed_at REAL,
            owner_pid INTEGER,
            owner_started_at INTEGER,
            execution_started_at REAL,
            execution_deadline REAL,
            last_progress_at REAL,
            last_iteration_at REAL,
            iteration_count INTEGER NOT NULL DEFAULT 0,
            provider_retry_count INTEGER NOT NULL DEFAULT 0,
            tool_retry_count INTEGER NOT NULL DEFAULT 0,
            cancellation_requested INTEGER NOT NULL DEFAULT 0,
            no_progress_count INTEGER NOT NULL DEFAULT 0,
            runtime_profile TEXT,
            last_runtime_state TEXT,
            clarification_id TEXT,
            clarification_question TEXT,
            pending_user_input_reason TEXT,
            continuation_stage TEXT,
            continuation_context TEXT
        )"""
    )
    # Forward-only additive migration for databases created before V2.1.
    existing = {row[1] for row in conn.execute("PRAGMA table_info(telegram_task_routes)")}
    additions = {
        "execution_started_at": "REAL",
        "execution_deadline": "REAL",
        "last_progress_at": "REAL",
        "last_iteration_at": "REAL",
        "iteration_count": "INTEGER NOT NULL DEFAULT 0",
        "provider_retry_count": "INTEGER NOT NULL DEFAULT 0",
        "tool_retry_count": "INTEGER NOT NULL DEFAULT 0",
        "cancellation_requested": "INTEGER NOT NULL DEFAULT 0",
        "no_progress_count": "INTEGER NOT NULL DEFAULT 0",
        "runtime_profile": "TEXT",
        "last_runtime_state": "TEXT",
        "clarification_id": "TEXT",
        "clarification_question": "TEXT",
        "pending_user_input_reason": "TEXT",
        "continuation_stage": "TEXT",
        "continuation_context": "TEXT",
    }
    for name, definition in additions.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE telegram_task_routes ADD COLUMN {name} {definition}")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ttr_dedupe ON telegram_task_routes(dedupe_key)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ttr_session ON telegram_task_routes(session_key)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ttr_status ON telegram_task_routes(approval_status, execution_status)"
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


def upsert_task_row(
    *,
    task_id: str,
    platform: str,
    chat_id: str,
    message_thread_id: str,
    session_key: str,
    user_id: str,
    dedupe_key: Optional[str],
    request_text: str,
    risk_level: str,
    selected_provider: str,
    selected_model: str,
    approval_status: str,
    execution_status: str,
    prompt_sent: bool = False,
    decided_by: Optional[str] = None,
    created_at: Optional[float] = None,
    approved_at: Optional[float] = None,
    rejected_at: Optional[float] = None,
    executed_at: Optional[float] = None,
    runtime_state: Optional[Dict[str, Any]] = None,
) -> None:
    """Best-effort durable upsert of a task's current state.

    Never raises to the caller — persistence failures must not block the
    in-memory registry (same contract as ``delivery_ledger``): callers wrap
    registry transitions with this and swallow exceptions via ``try/except``
    at the call site in ``task_router.py``.
    """
    now = time.time()
    created_at = created_at if created_at is not None else now
    with _DB_LOCK, _transaction() as conn:
        conn.execute(
            """INSERT INTO telegram_task_routes (
                task_id, platform, chat_id, message_thread_id, session_key,
                user_id, dedupe_key, request_text, risk_level,
                selected_provider, selected_model, approval_status,
                execution_status, prompt_sent, decided_by, created_at,
                updated_at, approved_at, rejected_at, executed_at,
                execution_started_at, execution_deadline, last_progress_at,
                last_iteration_at, iteration_count, provider_retry_count,
                tool_retry_count, cancellation_requested, no_progress_count,
                runtime_profile, last_runtime_state, clarification_id,
                clarification_question, pending_user_input_reason,
                continuation_stage, continuation_context
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                      ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                approval_status=excluded.approval_status,
                execution_status=excluded.execution_status,
                prompt_sent=excluded.prompt_sent,
                decided_by=COALESCE(excluded.decided_by, telegram_task_routes.decided_by),
                updated_at=excluded.updated_at,
                approved_at=COALESCE(excluded.approved_at, telegram_task_routes.approved_at),
                rejected_at=COALESCE(excluded.rejected_at, telegram_task_routes.rejected_at),
                executed_at=COALESCE(excluded.executed_at, telegram_task_routes.executed_at),
                execution_started_at=COALESCE(excluded.execution_started_at, telegram_task_routes.execution_started_at),
                execution_deadline=COALESCE(excluded.execution_deadline, telegram_task_routes.execution_deadline),
                last_progress_at=COALESCE(excluded.last_progress_at, telegram_task_routes.last_progress_at),
                last_iteration_at=COALESCE(excluded.last_iteration_at, telegram_task_routes.last_iteration_at),
                iteration_count=excluded.iteration_count,
                provider_retry_count=excluded.provider_retry_count,
                tool_retry_count=excluded.tool_retry_count,
                cancellation_requested=excluded.cancellation_requested,
                no_progress_count=excluded.no_progress_count,
                runtime_profile=COALESCE(excluded.runtime_profile, telegram_task_routes.runtime_profile),
                last_runtime_state=COALESCE(excluded.last_runtime_state, telegram_task_routes.last_runtime_state),
                clarification_id=COALESCE(excluded.clarification_id, telegram_task_routes.clarification_id),
                clarification_question=COALESCE(excluded.clarification_question, telegram_task_routes.clarification_question),
                pending_user_input_reason=COALESCE(excluded.pending_user_input_reason, telegram_task_routes.pending_user_input_reason),
                continuation_stage=COALESCE(excluded.continuation_stage, telegram_task_routes.continuation_stage),
                continuation_context=COALESCE(excluded.continuation_context, telegram_task_routes.continuation_context)
            """,
            (
                task_id, platform, chat_id, message_thread_id, session_key,
                user_id, dedupe_key, request_text, risk_level,
                selected_provider, selected_model, approval_status,
                execution_status, int(prompt_sent), decided_by, created_at,
                now, approved_at, rejected_at, executed_at,
                (runtime_state or {}).get("execution_started_at"),
                (runtime_state or {}).get("execution_deadline"),
                (runtime_state or {}).get("last_progress_at"),
                (runtime_state or {}).get("last_iteration_at"),
                int((runtime_state or {}).get("iteration_count", 0)),
                int((runtime_state or {}).get("provider_retry_count", 0)),
                int((runtime_state or {}).get("tool_retry_count", 0)),
                int(bool((runtime_state or {}).get("cancellation_requested", False))),
                int((runtime_state or {}).get("no_progress_count", 0)),
                (runtime_state or {}).get("runtime_profile"),
                (runtime_state or {}).get("last_runtime_state"),
                (runtime_state or {}).get("clarification_id"),
                (runtime_state or {}).get("clarification_question"),
                (runtime_state or {}).get("pending_user_input_reason"),
                (runtime_state or {}).get("continuation_stage"),
                (runtime_state or {}).get("continuation_context"),
            ),
        )


def update_runtime_state(task_id: str, state: Dict[str, Any]) -> bool:
    """Bounded, task-scoped heartbeat update; absent legacy rows are ignored."""
    allowed = {
        "execution_started_at", "execution_deadline", "last_progress_at",
        "last_iteration_at", "iteration_count", "provider_retry_count",
        "tool_retry_count", "cancellation_requested", "no_progress_count",
        "runtime_profile", "last_runtime_state", "clarification_id",
        "clarification_question", "pending_user_input_reason",
        "continuation_stage", "continuation_context",
    }
    values = {k: state[k] for k in state if k in allowed}
    if not values:
        return False
    if values.get("last_runtime_state") == "WAITING_FOR_USER":
        values["execution_status"] = "waiting_for_user"
    elif values.get("last_runtime_state") == "CANCELLED":
        values["execution_status"] = "cancelled"
    assignments = ", ".join(f"{k}=?" for k in values)
    with _DB_LOCK, _transaction() as conn:
        cur = conn.execute(
            f"UPDATE telegram_task_routes SET {assignments}, updated_at=? WHERE task_id=?",
            (*values.values(), time.time(), task_id),
        )
        return cur.rowcount > 0


def get_waiting_task_for_session(session_key: str) -> Optional[Dict[str, Any]]:
    with _DB_LOCK, _transaction() as conn:
        cur = conn.execute(
            "SELECT * FROM telegram_task_routes WHERE session_key=? "
            "AND execution_status='waiting_for_user' "
            "ORDER BY updated_at DESC LIMIT 1", (session_key,)
        )
        row = cur.fetchone()
        if row is None:
            return None
        return dict(zip((d[0] for d in cur.description), row))


def attach_user_response(task_id: str, response: str) -> bool:
    """Atomically consume one answer and make the task resumable."""
    now = time.time()
    with _DB_LOCK, _transaction() as conn:
        cur = conn.execute(
            "UPDATE telegram_task_routes SET execution_status='resumable', "
            "execution_deadline=CASE WHEN execution_deadline IS NULL THEN NULL "
            "ELSE execution_deadline + MAX(0, ? - updated_at) END, "
            "pending_user_input_reason=NULL, clarification_id=NULL, "
            "clarification_question=NULL, continuation_stage='clarification_answered', "
            "continuation_context=?, updated_at=? "
            "WHERE task_id=? AND execution_status='waiting_for_user'",
            (now, str(response), now, task_id),
        )
        return cur.rowcount > 0


def approve_task(task_id: str, *, decided_by: str) -> bool:
    """Durable atomic PENDING -> APPROVED compare-and-set.

    Succeeds (returns True) only when the row is currently
    ``approval_status='pending'`` — the exact durable mirror of the
    in-memory registry's PENDING-only ``approve`` gate. Used by the durable
    callback-resolution fallback (V1.2.1) so Approve keeps working when a
    task was never loaded into this process's in-memory registry (e.g.
    created just before a restart), without weakening the single-decision
    guarantee: a second Approve, or an Approve after Reject/Cancel, matches
    zero rows and returns False.
    """
    now = time.time()
    with _DB_LOCK, _transaction() as conn:
        cursor = conn.execute(
            """UPDATE telegram_task_routes
               SET approval_status='approved', decided_by=?,
                   approved_at=?, updated_at=?
               WHERE task_id=? AND approval_status='pending'""",
            (decided_by, now, now, task_id),
        )
        return cursor.rowcount > 0


def reject_task(task_id: str, *, decided_by: str) -> bool:
    """Durable atomic PENDING -> REJECTED compare-and-set.

    Mirrors ``approve_task`` exactly but for the Reject/Revise path — only
    a currently-PENDING row can be rejected; a second Reject, or a Reject
    after Approve/Cancel, matches zero rows and returns False.
    """
    now = time.time()
    with _DB_LOCK, _transaction() as conn:
        cursor = conn.execute(
            """UPDATE telegram_task_routes
               SET approval_status='rejected', execution_status='rejected',
                   decided_by=?, rejected_at=?, updated_at=?
               WHERE task_id=? AND approval_status='pending'""",
            (decided_by, now, now, task_id),
        )
        return cursor.rowcount > 0


def claim_execution(task_id: str) -> Optional[str]:
    """Durable atomic single-execution claim.

    Succeeds (returns a fresh claim token) only when the row is currently
    ``approval_status='approved'`` AND has no existing claim token — the
    exact durable mirror of the in-memory registry's APPROVED-only
    ``consume_for_execution`` gate. A duplicate Approve callback, or two
    gateway processes racing the same task after a restart, both attempt
    this UPDATE; only one affects a row, so only one ever receives a token.
    """
    token = uuid.uuid4().hex
    pid, started = _owner_stamp()
    now = time.time()
    with _DB_LOCK, _transaction() as conn:
        cursor = conn.execute(
            """UPDATE telegram_task_routes
               SET execution_status='executing', execution_claim_token=?,
                   owner_pid=?, owner_started_at=?, updated_at=?
               WHERE task_id=? AND approval_status='approved'
                 AND execution_claim_token IS NULL""",
            (token, pid, started, now, task_id),
        )
        if cursor.rowcount == 0:
            return None
    return token


def mark_executed(task_id: str, *, success: bool) -> None:
    now = time.time()
    with _DB_LOCK, _transaction() as conn:
        conn.execute(
            """UPDATE telegram_task_routes
               SET execution_status=?, executed_at=?, updated_at=?
               WHERE task_id=?""",
            ("executed" if success else "failed", now, now, task_id),
        )


def mark_blocked_by_provider_limit(task_id: str) -> None:
    """Persist a provider/session-quota block for exactly this task.

    Scoped to one row: it never touches other tasks, other sessions, or
    other topics, so a Claude quota block on one HIGH/CRITICAL task cannot
    stall Codex LOW/MEDIUM routing or any other Telegram topic. The
    execution claim token is cleared so the task is durably resumable —
    a later manual retry can re-claim it via ``claim_execution`` once the
    provider quota clears, without any fallback model being substituted.
    """
    now = time.time()
    with _DB_LOCK, _transaction() as conn:
        conn.execute(
            """UPDATE telegram_task_routes
               SET execution_status='blocked_by_provider_limit',
                   execution_claim_token=NULL, updated_at=?
               WHERE task_id=?""",
            (now, task_id),
        )


# execution_status values from which a task may be resumed. Both mean
# "approved, not currently executing, and safe to re-claim" — the durable
# CAS below is the single source of truth for eligibility, not any
# in-memory check alone.
_RESUMABLE_EXECUTION_STATUSES = ("blocked_by_provider_limit", RECOVERY_REQUIRED)

# execution_status values from which a task may be cancelled while still
# APPROVED (i.e. not currently executing).
_CANCELLABLE_APPROVED_EXECUTION_STATUSES = (
    "not_started",
    "blocked_by_provider_limit",
    RECOVERY_REQUIRED,
)

CANCELLED = "cancelled"


def cancel_task(task_id: str) -> bool:
    """Atomically cancel a task if — and only if — it is currently:

      - PENDING approval, or
      - APPROVED but not executing (not_started / blocked_by_provider_limit
        / recovery_required)

    A single UPDATE with the eligibility check in its WHERE clause is the
    compare-and-set: a task that is EXECUTING, already EXECUTED, REJECTED,
    or already CANCELLED matches zero rows and this returns False — the
    caller must treat False as "not eligible", never retry as if it always
    succeeds. This mirrors the ``claim_execution`` CAS pattern exactly, so
    two concurrent Cancel taps (or a Cancel racing a Retry) can affect the
    row at most once between them.
    """
    now = time.time()
    placeholders = ",".join("?" for _ in _CANCELLABLE_APPROVED_EXECUTION_STATUSES)
    with _DB_LOCK, _transaction() as conn:
        cursor = conn.execute(
            f"""UPDATE telegram_task_routes
                SET approval_status='cancelled', execution_status='cancelled',
                    execution_claim_token=NULL, updated_at=?
                WHERE task_id=?
                  AND (
                    approval_status='pending'
                    OR (approval_status='approved' AND execution_status IN ({placeholders}))
                  )""",
            (now, task_id, *_CANCELLABLE_APPROVED_EXECUTION_STATUSES),
        )
        return cursor.rowcount > 0


def cancel_running_task(task_id: str) -> bool:
    """Atomically cancel an actively executing task.

    This is separate from :func:`cancel_task`: an executing task needs its
    cancellation flag persisted before the provider/tool interrupt releases
    the in-memory session slot.
    """
    now = time.time()
    with _DB_LOCK, _transaction() as conn:
        cursor = conn.execute(
            """UPDATE telegram_task_routes
               SET approval_status='cancelled', execution_status='cancelled',
                   cancellation_requested=1, execution_claim_token=NULL,
                   updated_at=?
               WHERE task_id=? AND execution_status='executing'""",
            (now, task_id),
        )
        return cursor.rowcount > 0


def resume_task(task_id: str) -> Optional[str]:
    """Atomically resume a BLOCKED_BY_PROVIDER_LIMIT or RECOVERY_REQUIRED task.

    Returns a fresh execution claim token on success, or ``None`` if the row
    is not currently eligible (approval_status != 'approved', or
    execution_status not in the resumable set) — including the case where a
    concurrent Retry tap already won the race. Deliberately a distinct CAS
    from ``claim_execution``: a RECOVERY_REQUIRED row still carries the
    *previous* (now-stale) execution_claim_token from the crashed run, so
    ``claim_execution``'s ``execution_claim_token IS NULL`` guard would never
    match it. This function's WHERE clause checks execution_status instead
    and always issues a brand-new token, overwriting the stale one — the old
    token can never be reused to claim a second execution.

    Never changes ``selected_provider``/``selected_model`` — no fallback is
    ever substituted on resume, for any risk level.
    """
    token = uuid.uuid4().hex
    pid, started = _owner_stamp()
    now = time.time()
    placeholders = ",".join("?" for _ in _RESUMABLE_EXECUTION_STATUSES)
    with _DB_LOCK, _transaction() as conn:
        cursor = conn.execute(
            f"""UPDATE telegram_task_routes
                SET execution_status='executing', execution_claim_token=?,
                    owner_pid=?, owner_started_at=?, updated_at=?
                WHERE task_id=? AND approval_status='approved'
                  AND execution_status IN ({placeholders})""",
            (token, pid, started, now, task_id, *_RESUMABLE_EXECUTION_STATUSES),
        )
        if cursor.rowcount == 0:
            return None
    return token


def list_tasks_for_session(session_key: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Return up to ``limit`` most recent tasks for exactly this session_key.

    ``session_key`` already encodes platform + chat + topic/thread (see
    ``gateway.session.build_telegram_topic_session_key``), so this query is
    the isolation boundary: a CRM-topic session_key can never return a
    Design-topic or a different chat's rows, because the WHERE clause is an
    exact string match on the full session_key, not a prefix or chat-only
    match.
    """
    with _DB_LOCK, _transaction() as conn:
        cur = conn.execute(
            "SELECT * FROM telegram_task_routes WHERE session_key=? "
            "ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (session_key, int(limit)),
        )
        columns = [d[0] for d in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]


def list_tasks_for_telegram_topic(
    chat_id: str, message_thread_id: Optional[str], limit: int = 20
) -> List[Dict[str, Any]]:
    """List durable tasks by Telegram's physical chat/topic identity."""
    with _DB_LOCK, _transaction() as conn:
        cur = conn.execute(
            "SELECT * FROM telegram_task_routes "
            "WHERE platform='telegram' AND chat_id=? "
            "AND COALESCE(message_thread_id, '')=? "
            "ORDER BY updated_at DESC, rowid DESC LIMIT ?",
            (str(chat_id or ""), str(message_thread_id or ""), int(limit)),
        )
        columns = [d[0] for d in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]


def get_task_row(task_id: str) -> Optional[Dict[str, Any]]:
    with _DB_LOCK, _transaction() as conn:
        row = conn.execute(
            "SELECT * FROM telegram_task_routes WHERE task_id=?", (task_id,)
        ).fetchone()
        if row is None:
            return None
        columns = [d[0] for d in conn.execute(
            "SELECT * FROM telegram_task_routes WHERE task_id=?", (task_id,)
        ).description]
        return dict(zip(columns, row))


def get_task_row_by_dedupe(dedupe_key: str) -> Optional[Dict[str, Any]]:
    if not dedupe_key:
        return None
    with _DB_LOCK, _transaction() as conn:
        cur = conn.execute(
            "SELECT * FROM telegram_task_routes WHERE dedupe_key=? "
            "ORDER BY created_at DESC LIMIT 1",
            (dedupe_key,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        columns = [d[0] for d in cur.description]
        return dict(zip(columns, row))


def load_incomplete_tasks() -> List[Dict[str, Any]]:
    """Return every task row not in a terminal ``approval_status``.

    Used by gateway startup recovery: PENDING rows stay PENDING (never
    auto-approved/auto-sent again), REJECTED/EXECUTED rows are excluded
    here because they are already terminal and need no recovery action.
    """
    with _DB_LOCK, _transaction() as conn:
        cur = conn.execute(
            "SELECT * FROM telegram_task_routes "
            "WHERE approval_status IN ('pending', 'approved')"
        )
        columns = [d[0] for d in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]


def recover_stale_executing_tasks() -> List[Dict[str, Any]]:
    """Startup recovery pass: flag EXECUTING rows with no live owner.

    A row left in ``execution_status='executing'`` whose ``owner_pid`` /
    ``owner_started_at`` no longer identifies a live process means the
    previous gateway process died mid-execution. Per the no-blind-rerun
    requirement, such a row is NEVER re-claimed or re-executed
    automatically here — it is only relabeled ``recovery_required`` so a
    human/ops path can decide what to do. ``approval_status`` (APPROVED) is
    left untouched: the task is not un-approved, it simply cannot resume by
    itself.

    Returns the list of rows that were flagged, for startup logging.
    """
    now = time.time()
    flagged: List[Dict[str, Any]] = []
    with _DB_LOCK, _transaction() as conn:
        cur = conn.execute(
            "SELECT task_id, owner_pid, owner_started_at FROM telegram_task_routes "
            "WHERE execution_status='executing'"
        )
        rows = cur.fetchall()
        for task_id, owner_pid, owner_started_at in rows:
            if _owner_alive(owner_pid, owner_started_at):
                continue  # a live process (rare: fast in-process restart) still owns it
            conn.execute(
                """UPDATE telegram_task_routes
                   SET execution_status=?, updated_at=?
                   WHERE task_id=?""",
                (RECOVERY_REQUIRED, now, task_id),
            )
            flagged.append({
                "task_id": task_id,
                "owner_pid": owner_pid,
                "owner_started_at": owner_started_at,
            })
    if flagged:
        logger.warning(
            "task_persistence: %d task(s) were EXECUTING when the previous "
            "gateway process stopped; flagged %s (not auto-resumed): %s",
            len(flagged), RECOVERY_REQUIRED,
            [f["task_id"] for f in flagged],
        )
    return flagged
