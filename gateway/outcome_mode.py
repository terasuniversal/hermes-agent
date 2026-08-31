"""Durable, sequential outcome execution for messaging gateways.

This module deliberately keeps the V3 orchestration layer small: SQLite is the
durable state machine, and the gateway supplies the executor and notifier.
There is no coroutine serialization and no parallel task scheduling.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger("gateway.outcome_mode")
_LOCK = threading.RLock()
ACTIVE = ("PLANNING", "READY", "RUNNING", "WAITING_FOR_USER", "WAITING_FOR_APPROVAL", "PAUSED")
TERMINAL = ("COMPLETED", "FAILED", "CANCELLED")


def _db_path() -> Path:
    return get_hermes_home() / "state.db"


def _connect() -> sqlite3.Connection:
    _db_path().parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(_db_path(), timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("CREATE TABLE IF NOT EXISTS telegram_outcomes ("
                 "outcome_id TEXT PRIMARY KEY, platform TEXT NOT NULL, chat_id TEXT NOT NULL, "
                 "thread_id TEXT NOT NULL DEFAULT '', session_key TEXT NOT NULL, user_id TEXT, "
                 "project_name TEXT, project_root TEXT, repository TEXT, original_request TEXT NOT NULL, "
                 "normalized_goal TEXT NOT NULL, status TEXT NOT NULL, current_task_id TEXT, "
                 "completion_summary TEXT, error_message TEXT, clarification_question TEXT, "
                 "approval_reason TEXT, provider TEXT, model TEXT, delivery_status TEXT NOT NULL DEFAULT 'pending', "
                 "delivery_attempts INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, updated_at REAL NOT NULL, "
                 "completed_at REAL, expected_artifacts TEXT NOT NULL DEFAULT '[]', verified_artifacts TEXT NOT NULL DEFAULT '[]', "
                 "project_id TEXT, project_context TEXT)")
    columns = {row[1] for row in conn.execute("PRAGMA table_info(telegram_outcomes)")}
    for name, definition in (("expected_artifacts", "TEXT NOT NULL DEFAULT '[]'"), ("verified_artifacts", "TEXT NOT NULL DEFAULT '[]'"), ("project_id", "TEXT"), ("project_context", "TEXT")):
        if name not in columns:
            conn.execute(f"ALTER TABLE telegram_outcomes ADD COLUMN {name} {definition}")
    conn.execute("CREATE TABLE IF NOT EXISTS telegram_outcome_tasks ("
                 "task_id TEXT PRIMARY KEY, outcome_id TEXT NOT NULL, ordinal INTEGER NOT NULL, title TEXT NOT NULL, "
                 "objective TEXT NOT NULL, status TEXT NOT NULL, dependencies TEXT NOT NULL DEFAULT '[]', "
                 "risk_level TEXT NOT NULL DEFAULT 'low', route TEXT NOT NULL DEFAULT 'openai-codex', "
                 "provider TEXT, model TEXT, attempt_count INTEGER NOT NULL DEFAULT 0, result_summary TEXT, "
                 "error_message TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL, started_at REAL, completed_at REAL)")
    task_columns = {row[1] for row in conn.execute("PRAGMA table_info(telegram_outcome_tasks)")}
    for name, definition in (("route_reason", "TEXT"), ("fallback_policy", "TEXT"), ("approval_required", "INTEGER NOT NULL DEFAULT 0"), ("route_decided_at", "REAL")):
        if name not in task_columns:
            conn.execute(f"ALTER TABLE telegram_outcome_tasks ADD COLUMN {name} {definition}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_outcomes_session ON telegram_outcomes(session_key, status)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_outcome_tasks ON telegram_outcome_tasks(outcome_id, ordinal)")
    return conn


def _row(row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
    return dict(row) if row else None


def _now() -> float:
    return time.time()


def normalize_project_root(value: Optional[str]) -> Optional[str]:
    if not value or not str(value).strip():
        return None
    return str(Path(value.strip().strip('`"')).expanduser().resolve(strict=False))


def is_outcome_request(text: str) -> bool:
    value = (text or "").strip().lower()
    if value.startswith("/outcome"):
        return True
    return bool(re.search(r"\b(build|create|prepare|implement|set up|deliver|ship|develop)\b", value)) and len(value.split()) >= 6


def extract_project(text: str) -> Optional[str]:
    value = text or ""
    # Explicit Windows roots take precedence over all name-based extraction.
    # Quoted forms permit spaces and punctuation; unquoted forms terminate at
    # natural sentence/list delimiters while preserving spaces in folder names.
    quoted = re.search(
        r"(?:in\s+project|project\s+path|project|under|workspace|path)\s*:?\s*['\"]([A-Za-z]:\\[^'\"]+)['\"]",
        value, re.I,
    )
    if quoted:
        return normalize_project_root(quoted.group(1).strip())
    explicit = re.search(
        r"(?:in\s+project|project\s+path|project|under|workspace|path)\s*:?\s*(?P<root>[A-Za-z]:\\[^,\]\)\r\n]+)",
        value, re.I,
    )
    if explicit:
        return normalize_project_root(explicit.group("root").strip().rstrip("."))
    match = re.search(r"\b(?:for|in|untuk|project)\s+([A-Za-z0-9][A-Za-z0-9 _.-]{1,60})", text or "", re.I)
    if not match:
        return None
    value = re.split(r"\s+(?:with|and|so that|to)\s+", match.group(1), maxsplit=1, flags=re.I)[0].strip(" .")
    return value or None


def resolve_unique_project(name: str, known_projects: list[dict[str, str]]) -> Optional[dict[str, str]]:
    """Resolve a name only when exactly one durable/configured match exists."""
    needle = (name or "").strip().casefold()
    matches = [item for item in known_projects if needle in {
        str(item.get("name", "")).casefold(),
        Path(str(item.get("root", ""))).name.casefold(),
    }]
    return matches[0] if len(matches) == 1 else None


def expected_artifacts(request: str) -> list[str]:
    value = (request or "").lower()
    expected = []
    if "readme" in value:
        expected.append("README.md")
    if "hello.txt" in value:
        expected.append("hello.txt")
    if "completion report" in value or "completion-report" in value:
        expected.append("completion-report.md")
    for filename in re.findall(r"\b[A-Za-z0-9][A-Za-z0-9_.-]*\.(?:txt|md)\b", request or "", re.I):
        if filename.lower() not in {item.lower() for item in expected} and filename.lower() not in {"readme.md", "completion-report.md"}:
            expected.append(filename)
    return expected


def is_simple_outcome_request(request: str) -> bool:
    """Identify bounded artifact work that needs no model/tool loop."""
    value = (request or "").lower()
    if not re.search(r"\b(create|make|prepare|write|delete|remove)\b", value):
        return False
    if not expected_artifacts(request):
        return False
    return not re.search(r"\b(repo|git|deploy|merge|production|database|refactor|test suite)\b", value)


def execute_simple_files(task: dict[str, Any], outcome: dict[str, Any]) -> str:
    """Perform the bounded demo-artifact operation inside the persisted root."""
    root = outcome.get("project_root")
    if not root:
        raise ValueError("simple artifact task has no project root")
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    if task["ordinal"] == 1 and re.search(r"\b(delete|remove)\b", outcome.get("original_request", ""), re.I):
        match = re.search(r"\b(?:delete|remove)\s+([A-Za-z0-9_.-]+)", outcome["original_request"], re.I)
        if not match:
            raise ValueError("delete request has no bounded relative filename")
        target = assert_write_is_within_root(str(root_path / match.group(1)), root)
        target.unlink(missing_ok=True)
        return f"deleted {match.group(1)}"
    if task["ordinal"] == 1:
        files = {
            "README.md": "# Hermes Sandbox\n\nA small Hermes outcome project.\n",
            "hello.txt": "Hello from Hermes.\n",
            "completion-report.md": "# Completion report\n\nCreated by the Hermes outcome fast path.\n",
        }
        for relative, content in files.items():
            if relative in json.loads(outcome.get("expected_artifacts") or "[]"):
                target = assert_write_is_within_root(str(root_path / relative), root)
                target.write_text(content, encoding="utf-8")
        known = set(files)
        for relative in json.loads(outcome.get("expected_artifacts") or "[]"):
            if relative not in known:
                target = assert_write_is_within_root(str(root_path / relative), root)
                target.write_text("Created by the Hermes outcome fast path.\n", encoding="utf-8")
        return "created requested artifacts"
    if task["ordinal"] == 2:
        return ", ".join(verify_artifacts(outcome)) or "root verified"
    return "scope verified"


def ensure_project_root(root: Optional[str], request: str) -> Optional[str]:
    root = normalize_project_root(root)
    if not root:
        return None
    path = Path(root)
    if not path.exists():
        if re.search(r"\b(create|build|prepare|set up|implement)\b", request or "", re.I):
            path.mkdir(parents=True, exist_ok=True)
        else:
            raise FileNotFoundError(f"Project root does not exist: {root}")
    if not path.is_dir():
        raise NotADirectoryError(root)
    return str(path)


def assert_write_is_within_root(path: str, root: str) -> Path:
    candidate = Path(path).expanduser().resolve(strict=False)
    boundary = Path(root).expanduser().resolve(strict=False)
    try:
        candidate.relative_to(boundary)
    except ValueError as exc:
        raise PermissionError(f"write outside bound project root: {candidate}") from exc
    return candidate


def verify_artifacts(outcome: dict[str, Any]) -> list[str]:
    root = outcome.get("project_root")
    required = json.loads(outcome.get("expected_artifacts") or "[]")
    if not required:
        return []
    if not root or not Path(root).is_dir():
        raise FileNotFoundError(f"bound project root is missing: {root or '(none)'}")
    found = []
    deleting = re.search(r"\b(?:delete|remove)\s+([A-Za-z0-9_.-]+)", outcome.get("original_request", ""), re.I)
    if deleting:
        target = assert_write_is_within_root(str(Path(root) / deleting.group(1)), root)
        if target.exists():
            raise FileExistsError(f"destructive artifact still exists: {deleting.group(1)}")
        return [f"deleted {target}"]
    for relative in required:
        candidates = [relative, "README" if relative == "README.md" else relative]
        for item in candidates:
            target = assert_write_is_within_root(str(Path(root) / item), root)
            if target.is_file():
                found.append(str(target))
                break
        else:
            raise FileNotFoundError(f"required artifact missing: {relative}")
    return found


def build_plan(goal: str) -> list[dict[str, Any]]:
    """Return a bounded plan; task objectives are operational summaries, not CoT."""
    destructive = bool(re.search(r"\b(delete|remove|destroy|drop|overwrite)\b", goal or "", re.I))
    return [
        {"title": "Inspect project and define scope", "objective": f"Inspect the bound project and define the smallest safe scope for: {goal}", "risk_level": "high" if destructive else "low"},
        {"title": "Implement the requested outcome", "objective": f"Implement the approved scope for: {goal}", "dependencies": [0], "risk_level": "medium"},
        {"title": "Validate and summarize results", "objective": "Run focused validation and summarize important artifacts and remaining limitations", "dependencies": [1], "risk_level": "low"},
    ]


class OutcomeStore:
    def create(self, *, session_key: str, chat_id: str, thread_id: str, user_id: str, request: str,
               project_name: Optional[str], project_root: Optional[str] = None, repository: Optional[str] = None,
               provider: str = "openai-codex", model: str = "", project_id: Optional[str] = None,
               project_context: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        project_root = normalize_project_root(project_root)
        oid, now = f"out_{uuid.uuid4().hex}", _now()
        status = "READY" if project_root else "WAITING_FOR_USER"
        question = "Which project should I use? Send the project name or full path." if not project_root else None
        with _LOCK, _connect() as conn:
            conn.execute("INSERT INTO telegram_outcomes (outcome_id,platform,chat_id,thread_id,session_key,user_id,project_name,project_root,repository,original_request,normalized_goal,status,current_task_id,completion_summary,error_message,clarification_question,approval_reason,provider,model,delivery_status,delivery_attempts,created_at,updated_at,completed_at,expected_artifacts,verified_artifacts,project_id,project_context) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (oid, "telegram", str(chat_id), str(thread_id or ""), session_key, str(user_id or ""), project_name, project_root, repository, request, request, status, None, None, None, question, None, provider, model, "pending", 0, now, now, None, json.dumps(expected_artifacts(request)), "[]", project_id, json.dumps(project_context, ensure_ascii=False) if project_context else None))
            if project_root:
                for i, item in enumerate(build_plan(request)):
                    conn.execute("INSERT INTO telegram_outcome_tasks (task_id,outcome_id,ordinal,title,objective,status,dependencies,risk_level,route,provider,model,attempt_count,result_summary,error_message,created_at,updated_at,started_at,completed_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                 (f"{oid}_t{i+1}", oid, i, item["title"], item["objective"], "READY" if i == 0 else "BLOCKED", json.dumps(item.get("dependencies", [])), item.get("risk_level", "low"), "openai-codex", provider, model, 0, None, None, now, now, None, None))
        return self.get(oid)  # type: ignore[return-value]

    def get(self, outcome_id: str) -> Optional[dict[str, Any]]:
        with _LOCK, _connect() as conn:
            return _row(conn.execute("SELECT * FROM telegram_outcomes WHERE outcome_id=?", (outcome_id,)).fetchone())

    def get_active(self, session_key: str) -> Optional[dict[str, Any]]:
        with _LOCK, _connect() as conn:
            return _row(conn.execute("SELECT * FROM telegram_outcomes WHERE session_key=? AND status IN ({}) ORDER BY updated_at DESC LIMIT 1".format(",".join("?" * len(ACTIVE))), (session_key, *ACTIVE)).fetchone())

    def tasks(self, outcome_id: str) -> list[dict[str, Any]]:
        with _LOCK, _connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM telegram_outcome_tasks WHERE outcome_id=? ORDER BY ordinal", (outcome_id,))]

    def set_status(self, outcome_id: str, status: str, **fields: Any) -> None:
        allowed = {"current_task_id", "completion_summary", "error_message", "clarification_question", "approval_reason", "project_name", "project_root", "delivery_status"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        fields["status"] = status
        fields["updated_at"] = _now()
        if status == "COMPLETED":
            fields["completed_at"] = _now()
        with _LOCK, _connect() as conn:
            assignments = ", ".join(f"{k}=?" for k in fields)
            conn.execute(f"UPDATE telegram_outcomes SET {assignments} WHERE outcome_id=?", (*fields.values(), outcome_id))

    def attach_answer(self, outcome_id: str, answer: str) -> dict[str, Any]:
        outcome = self.get(outcome_id)
        if not outcome or outcome["status"] != "WAITING_FOR_USER":
            raise ValueError("outcome is not waiting for user")
        project = answer.strip()
        project_root = None
        if re.match(r"^[A-Za-z]:[\\/]", project) or project.startswith("/"):
            project_root = ensure_project_root(project, outcome["original_request"])
            project = Path(project_root).name
        else:
            # A bare name is accepted only by the gateway's unique-project
            # resolver; the store itself never guesses from ambient cwd.
            return self.get(outcome_id)  # remain WAITING_FOR_USER
        with _LOCK, _connect() as conn:
            conn.execute("UPDATE telegram_outcomes SET project_name=?, project_root=?, clarification_question=NULL, status='READY', updated_at=? WHERE outcome_id=? AND status='WAITING_FOR_USER'", (project, project_root, _now(), outcome_id))
            for i, item in enumerate(build_plan(outcome["original_request"])):
                conn.execute("INSERT OR IGNORE INTO telegram_outcome_tasks (task_id,outcome_id,ordinal,title,objective,status,dependencies,risk_level,route,provider,model,attempt_count,result_summary,error_message,created_at,updated_at,started_at,completed_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (f"{outcome_id}_t{i+1}", outcome_id, i, item["title"], item["objective"], "READY" if i == 0 else "BLOCKED", json.dumps(item.get("dependencies", [])), item.get("risk_level", "low"), "openai-codex", outcome.get("provider"), outcome.get("model"), 0, None, None, _now(), _now(), None, None))
        return self.get(outcome_id)  # type: ignore[return-value]

    def claim_next(self, outcome_id: str) -> Optional[dict[str, Any]]:
        with _LOCK, _connect() as conn:
            tasks = [dict(r) for r in conn.execute("SELECT * FROM telegram_outcome_tasks WHERE outcome_id=? ORDER BY ordinal", (outcome_id,))]
            for task in tasks:
                if task["status"] != "READY":
                    continue
                deps = json.loads(task["dependencies"] or "[]")
                if any(tasks[d]["status"] != "COMPLETED" for d in deps):
                    continue
                now = _now()
                changed = conn.execute("UPDATE telegram_outcome_tasks SET status='RUNNING', attempt_count=attempt_count+1, started_at=?, updated_at=? WHERE task_id=? AND status='READY'", (now, now, task["task_id"])).rowcount
                if changed:
                    conn.execute("UPDATE telegram_outcomes SET status='RUNNING', current_task_id=?, updated_at=? WHERE outcome_id=? AND status IN ('READY','RUNNING')", (task["task_id"], now, outcome_id))
                    task["status"], task["attempt_count"] = "RUNNING", task["attempt_count"] + 1
                    return task
        return None

    def complete_task(self, task_id: str, summary: str) -> None:
        with _LOCK, _connect() as conn:
            conn.execute("UPDATE telegram_outcome_tasks SET status='COMPLETED', result_summary=?, completed_at=?, updated_at=? WHERE task_id=? AND status='RUNNING'", (summary, _now(), _now(), task_id))
            row = conn.execute("SELECT outcome_id FROM telegram_outcome_tasks WHERE task_id=?", (task_id,)).fetchone()
            if row:
                conn.execute("UPDATE telegram_outcome_tasks SET status='READY', updated_at=? WHERE outcome_id=? AND status='BLOCKED' AND NOT EXISTS (SELECT 1 FROM telegram_outcome_tasks d WHERE d.outcome_id=telegram_outcome_tasks.outcome_id AND d.ordinal < telegram_outcome_tasks.ordinal AND d.status != 'COMPLETED')", (_now(), row[0]))

    def set_route(self, task_id: str, decision: Any) -> None:
        with _LOCK, _connect() as conn:
            conn.execute("UPDATE telegram_outcome_tasks SET risk_level=?, route=?, provider=?, model=?, route_reason=?, fallback_policy=?, approval_required=?, route_decided_at=?, updated_at=? WHERE task_id=? AND status='RUNNING'", (decision.risk_level.lower(), decision.route, decision.provider, decision.model, decision.reason, decision.fallback_policy, int(decision.approval_required), decision.decided_at, _now(), task_id))

    def retry_task(self, task_id: str, error: str) -> bool:
        """Return a failed child to READY at most once (two attempts total)."""
        with _LOCK, _connect() as conn:
            return conn.execute("UPDATE telegram_outcome_tasks SET status='READY', error_message=?, updated_at=? WHERE task_id=? AND status='RUNNING' AND attempt_count < 2", (error, _now(), task_id)).rowcount == 1

    def finish_if_done(self, outcome_id: str, summary: str = "") -> bool:
        with _LOCK, _connect() as conn:
            if conn.execute("SELECT COUNT(*) FROM telegram_outcome_tasks WHERE outcome_id=? AND status != 'COMPLETED'", (outcome_id,)).fetchone()[0] == 0:
                outcome = _row(conn.execute("SELECT * FROM telegram_outcomes WHERE outcome_id=?", (outcome_id,)).fetchone())
                try:
                    verified = verify_artifacts(outcome or {})
                except (FileNotFoundError, PermissionError) as exc:
                    conn.execute("UPDATE telegram_outcomes SET status='FAILED', error_message=?, updated_at=? WHERE outcome_id=?", (str(exc), _now(), outcome_id))
                    return False
                actual = "\n".join(f"- {item}" for item in verified)
                final_summary = summary + (f"\nVerified artifacts:\n{actual}" if actual else "")
                return conn.execute("UPDATE telegram_outcomes SET status='COMPLETED', completion_summary=?, verified_artifacts=?, completed_at=?, updated_at=? WHERE outcome_id=? AND status IN ('READY','RUNNING')", (final_summary, json.dumps(verified), _now(), _now(), outcome_id)).rowcount == 1
        return False

    def fail(self, outcome_id: str, error: str) -> None:
        self.set_status(outcome_id, "FAILED", error_message=error)

    def cancel(self, outcome_id: str) -> bool:
        # The state predicate is the immutability boundary: terminal outcomes
        # can never be rewritten by a late or duplicated cancel command.
        with _LOCK, _connect() as conn:
            return conn.execute("UPDATE telegram_outcomes SET status='CANCELLED', updated_at=? WHERE outcome_id=? AND status IN ({})".format(",".join("?" * len(ACTIVE))), (_now(), outcome_id, *ACTIVE)).rowcount == 1

    def approve(self, outcome_id: str) -> bool:
        with _LOCK, _connect() as conn:
            row = conn.execute("SELECT current_task_id FROM telegram_outcomes WHERE outcome_id=? AND status='WAITING_FOR_APPROVAL'", (outcome_id,)).fetchone()
            if not row:
                return False
            conn.execute("UPDATE telegram_outcome_tasks SET risk_level='low', status='READY', updated_at=? WHERE task_id=?", (_now(), row[0]))
            return conn.execute("UPDATE telegram_outcomes SET status='READY', approval_reason=NULL, updated_at=? WHERE outcome_id=? AND status='WAITING_FOR_APPROVAL'", (_now(), outcome_id)).rowcount == 1

    def resume(self, outcome_id: str) -> bool:
        with _LOCK, _connect() as conn:
            return conn.execute("UPDATE telegram_outcomes SET status='READY', error_message=NULL, updated_at=? WHERE outcome_id=? AND status='PAUSED'", (_now(), outcome_id)).rowcount == 1

    def claim_delivery(self, outcome_id: str) -> bool:
        with _LOCK, _connect() as conn:
            return conn.execute("UPDATE telegram_outcomes SET delivery_status='claimed', delivery_attempts=delivery_attempts+1, updated_at=? WHERE outcome_id=? AND status='COMPLETED' AND delivery_status='pending'", (_now(), outcome_id)).rowcount == 1

    def recover(self) -> None:
        with _LOCK, _connect() as conn:
            conn.execute("UPDATE telegram_outcomes SET status='PAUSED', error_message='Gateway restarted; resume explicitly', updated_at=? WHERE status='RUNNING'", (_now(),))


class OutcomeEngine:
    def __init__(self, store: Optional[OutcomeStore] = None, executor: Optional[Callable[[dict[str, Any], dict[str, Any]], Any]] = None, router: Optional[Callable[[dict[str, Any]], Any]] = None):
        self.store = store or OutcomeStore()
        self.executor = executor
        self.router = router

    def run(self, outcome_id: str) -> dict[str, Any]:
        outcome = self.store.get(outcome_id)
        if not outcome:
            raise ValueError("unknown outcome")
        while True:
            outcome = self.store.get(outcome_id)
            if outcome["status"] in ("CANCELLED", "FAILED", "WAITING_FOR_USER", "WAITING_FOR_APPROVAL", "PAUSED"):
                return outcome
            task = self.store.claim_next(outcome_id)
            if not task:
                self.store.finish_if_done(outcome_id, "All planned tasks completed.")
                return self.store.get(outcome_id)  # type: ignore[return-value]
            if self.router:
                decision = self.router(task, previous=task)
                self.store.set_route(task["task_id"], decision)
                task.update({"risk_level": decision.risk_level.lower(), "route": decision.route, "provider": decision.provider, "model": decision.model})
                if decision.route == "blocked":
                    self.store.set_status(outcome_id, "PAUSED", error_message=decision.reason)
                    return self.store.get(outcome_id)  # type: ignore[return-value]
            if task["risk_level"] in ("high", "critical"):
                self.store.set_status(outcome_id, "WAITING_FOR_APPROVAL", approval_reason=task["objective"])
                return self.store.get(outcome_id)  # type: ignore[return-value]
            try:
                result = self.executor(task, outcome) if self.executor else "completed"
                self.store.complete_task(task["task_id"], str(result)[:1000])
            except Exception as exc:
                if not self.store.retry_task(task["task_id"], str(exc)[:1000]):
                    self.store.fail(outcome_id, str(exc)[:1000])
                    return self.store.get(outcome_id)  # type: ignore[return-value]
