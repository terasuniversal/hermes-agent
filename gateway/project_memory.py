"""Compact, project-scoped durable memory for gateway workflows.

This is deliberately separate from conversation history: projects are named
records, and the context builder returns bounded facts only.  No ambient cwd
or model reasoning is persisted here.
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
import re
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home

MAX_TEXT = 4000
MAX_ITEMS = 12


def _now() -> float:
    return time.time()


def _db() -> sqlite3.Connection:
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(home / "state.db", timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=10000")
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS hermes_projects (
      project_id TEXT PRIMARY KEY, project_name TEXT NOT NULL, aliases TEXT NOT NULL DEFAULT '[]',
      project_type TEXT NOT NULL DEFAULT 'generic', workspace_root TEXT NOT NULL,
      repository_root TEXT, remote_repository TEXT, default_branch TEXT, current_status TEXT NOT NULL DEFAULT 'PLANNING',
      active INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL, updated_at REAL NOT NULL,
      last_verified_at REAL, source_commit TEXT, stale INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS hermes_project_memory (
      project_id TEXT PRIMARY KEY, objective TEXT, current_phase TEXT, current_task TEXT,
      architecture_summary TEXT, key_modules TEXT NOT NULL DEFAULT '[]', decisions TEXT NOT NULL DEFAULT '[]',
      constraints TEXT NOT NULL DEFAULT '[]', risk_rules TEXT NOT NULL DEFAULT '[]', current_branch TEXT,
      current_pr TEXT, known_blockers TEXT NOT NULL DEFAULT '[]', next_actions TEXT NOT NULL DEFAULT '[]',
      working_summary TEXT, updated_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS hermes_project_decisions (
      decision_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, title TEXT NOT NULL, summary TEXT NOT NULL,
      decision_date REAL NOT NULL, scope TEXT, status TEXT NOT NULL DEFAULT 'accepted', created_at REAL NOT NULL
    );
    CREATE TABLE IF NOT EXISTS hermes_project_milestones (
      milestone_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, title TEXT NOT NULL, summary TEXT NOT NULL,
      status TEXT NOT NULL DEFAULT 'completed', completed_at REAL, created_at REAL NOT NULL, source_outcome_id TEXT
    );
    CREATE TABLE IF NOT EXISTS hermes_project_bindings (
      session_key TEXT PRIMARY KEY, project_id TEXT NOT NULL, updated_at REAL NOT NULL
    );
    """)
    milestone_columns = {row[1] for row in conn.execute("PRAGMA table_info(hermes_project_milestones)")}
    if "source_outcome_id" not in milestone_columns:
        conn.execute("ALTER TABLE hermes_project_milestones ADD COLUMN source_outcome_id TEXT")
    return conn


def _root(value: str) -> str:
    if not value or not str(value).strip():
        raise ValueError("workspace path is required")
    return str(Path(value.strip().strip('`"')).expanduser().resolve(strict=False))


def _json(value: Any) -> str:
    return json.dumps(list(value or [])[:MAX_ITEMS], ensure_ascii=False)


def _safe_text(value: Any, limit: int = MAX_TEXT) -> str:
    text = str(value or "")
    if re.search(r"(?:api[_-]?key|access[_-]?token|password|secret|authorization)\s*[:=]", text, re.I):
        return "[sensitive content omitted]"
    return text[:limit]


def _dict(row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
    return dict(row) if row else None


class ProjectMemoryStore:
    def create(self, name: str, workspace_root: str, *, aliases=None, project_type="generic",
               repository_root=None, remote_repository=None, default_branch=None, objective="") -> dict[str, Any]:
        root = _root(workspace_root)
        now = _now()
        project_id = f"project_{uuid.uuid4().hex}"
        with _db() as conn:
            conn.execute("INSERT INTO hermes_projects VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (project_id, name.strip(), _json(aliases), project_type, root,
                          repository_root, remote_repository, default_branch, "PLANNING", 1,
                          now, now, None, None, 0))
            conn.execute("INSERT INTO hermes_project_memory VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (project_id, _safe_text(objective), "Planning", None, None, "[]", "[]", "[]", "[]",
                          None, None, "[]", "[]", _safe_text(objective), now))
        return self.get(project_id)  # type: ignore[return-value]

    def get(self, project_id: str) -> Optional[dict[str, Any]]:
        with _db() as conn:
            row = conn.execute("SELECT * FROM hermes_projects WHERE project_id=?", (project_id,)).fetchone()
            item = _dict(row)
            if item:
                memory = conn.execute("SELECT * FROM hermes_project_memory WHERE project_id=?", (project_id,)).fetchone()
                item["memory"] = _dict(memory) or {}
            return item

    def list(self, active_only=True) -> list[dict[str, Any]]:
        with _db() as conn:
            clause = " WHERE active=1" if active_only else ""
            return [dict(r) for r in conn.execute("SELECT * FROM hermes_projects" + clause + " ORDER BY project_name COLLATE NOCASE")]

    def resolve(self, name: str) -> list[dict[str, Any]]:
        needle = (name or "").strip().casefold()
        matches = []
        for item in self.list():
            aliases = {str(x).casefold() for x in json.loads(item["aliases"] or "[]")}
            if needle in {item["project_name"].casefold(), Path(item["workspace_root"]).name.casefold()} | aliases:
                matches.append(item)
        return matches

    def find_by_root(self, workspace_root: str) -> Optional[dict[str, Any]]:
        root = _root(workspace_root)
        with _db() as conn:
            return _dict(conn.execute("SELECT * FROM hermes_projects WHERE workspace_root=? AND active=1 LIMIT 1", (root,)).fetchone())

    def switch(self, session_key: str, name: str) -> dict[str, Any]:
        matches = self.resolve(name)
        if len(matches) != 1:
            raise LookupError("project is ambiguous or unknown")
        with _db() as conn:
            conn.execute("INSERT INTO hermes_project_bindings VALUES (?,?,?) ON CONFLICT(session_key) DO UPDATE SET project_id=excluded.project_id, updated_at=excluded.updated_at", (session_key, matches[0]["project_id"], _now()))
        return self.get(matches[0]["project_id"])  # type: ignore[return-value]

    def selected(self, session_key: str) -> Optional[dict[str, Any]]:
        with _db() as conn:
            row = conn.execute("SELECT project_id FROM hermes_project_bindings WHERE session_key=?", (session_key,)).fetchone()
        return self.get(row[0]) if row else None

    def update_state(self, project_id: str, **fields: Any) -> None:
        project_fields = {"current_status", "last_verified_at", "source_commit", "stale"}
        memory_fields = {"objective", "current_phase", "current_task", "architecture_summary", "current_branch", "current_pr", "working_summary", "next_actions"}
        now = _now()
        with _db() as conn:
            p = {k: v for k, v in fields.items() if k in project_fields}
            if p:
                p["updated_at"] = now
                conn.execute("UPDATE hermes_projects SET " + ",".join(f"{k}=?" for k in p) + " WHERE project_id=?", (*p.values(), project_id))
            m = {k: (None if v is None else (_json(v) if k == "next_actions" else _safe_text(v))) for k, v in fields.items() if k in memory_fields}
            if m:
                m["updated_at"] = now
                conn.execute("UPDATE hermes_project_memory SET " + ",".join(f"{k}=?" for k in m) + " WHERE project_id=?", (*m.values(), project_id))

    def add_decision(self, project_id: str, title: str, summary: str, scope="") -> str:
        title, summary, scope = _safe_text(title, 200), _safe_text(summary), _safe_text(scope, 200)
        decision_id = f"decision_{uuid.uuid4().hex}"
        with _db() as conn:
            conn.execute("INSERT INTO hermes_project_decisions VALUES (?,?,?,?,?,?,?,?)", (decision_id, project_id, title[:200], summary[:MAX_TEXT], _now(), scope[:200], "accepted", _now()))
        return decision_id

    def add_milestone(self, project_id: str, title: str, summary: str, source_outcome_id: Optional[str] = None) -> str:
        title, summary = _safe_text(title, 200), _safe_text(summary)
        milestone_id = f"milestone_{uuid.uuid4().hex}"
        with _db() as conn:
            existing = conn.execute("SELECT milestone_id FROM hermes_project_milestones WHERE project_id=? AND (title=? OR (? IS NOT NULL AND source_outcome_id=?)) LIMIT 1", (project_id, title, source_outcome_id, source_outcome_id)).fetchone()
            if existing:
                return existing[0]
            conn.execute("INSERT INTO hermes_project_milestones VALUES (?,?,?,?,?,?,?,?)", (milestone_id, project_id, title[:200], summary[:MAX_TEXT], "completed", _now(), _now(), source_outcome_id))
        return milestone_id

    def record_outcome_completion(self, project_id: str, outcome_id: str, artifacts: list[str]) -> None:
        names = [Path(item).name for item in artifacts]
        current = "Created " + ", ".join(names)
        verified = "\n".join(f"- {name}" for name in names)
        self.update_state(project_id, current_status="Completed latest outcome", current_phase="Completed", current_task=current, next_actions=["Ready for next task."], working_summary=current)
        self.add_milestone(project_id, "Outcome completed", f"Outcome completed with verified artifacts:\n{verified}", source_outcome_id=outcome_id)

    def reconcile_completed_outcome(self, project_id: str, outcome_id: str, artifacts: list[str]) -> bool:
        """Backfill only a proven, completed outcome bound to this project."""
        if not project_id or not outcome_id or not artifacts:
            return False
        self.record_outcome_completion(project_id, outcome_id, artifacts)
        return True

    def refresh_staleness(self, project_id: str) -> bool:
        """Compare a repository-backed memory record with its recorded HEAD."""
        project = self.get(project_id)
        if not project:
            raise KeyError(project_id)
        root = Path(project["repository_root"] or project["workspace_root"])
        stale = not root.is_dir()
        if not stale and project.get("source_commit"):
            try:
                head = subprocess.run(("git", "rev-parse", "HEAD"), cwd=root, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
                stale = head != project["source_commit"]
            except (OSError, subprocess.SubprocessError):
                stale = True
        self.update_state(project_id, stale=int(stale), last_verified_at=_now())
        return stale

    def context(self, project_id: str, query="", *, max_chars=6000) -> dict[str, Any]:
        project = self.get(project_id)
        if not project:
            raise KeyError(project_id)
        with _db() as conn:
            decisions = [dict(r) for r in conn.execute("SELECT title,summary,scope FROM hermes_project_decisions WHERE project_id=? ORDER BY decision_date DESC LIMIT ?", (project_id, MAX_ITEMS))]
            milestones = [dict(r) for r in conn.execute("SELECT title,summary,status FROM hermes_project_milestones WHERE project_id=? ORDER BY completed_at DESC LIMIT ?", (project_id, MAX_ITEMS))]
        memory = project.get("memory", {})
        profile = {k: project.get(k) for k in ("project_id", "project_name", "project_type", "workspace_root", "repository_root", "remote_repository", "default_branch")}
        current = {k: memory.get(k) for k in ("current_phase", "current_task", "working_summary")}
        decisions_available, milestones_available = len(decisions), len(milestones)
        result = {"project": profile, "current_state": {**{k: project.get(k) for k in ("current_status", "current_branch", "current_pr", "stale")}, **current}, "memory": {"objective": memory.get("objective")}, "decisions": decisions, "milestones": milestones, "metrics": {"context_chars": 0, "full_repo_scan_avoided": True, "targeted_files_inspected": 0}}
        # Drop low-priority history first, while preserving profile/current state.
        while len(json.dumps(result, ensure_ascii=False)) > max_chars and result["milestones"]:
            result["milestones"].pop()
        while len(json.dumps(result, ensure_ascii=False)) > max_chars and result["decisions"]:
            result["decisions"].pop()
        if len(json.dumps(result, ensure_ascii=False)) > max_chars:
            result["memory"]["objective"] = str(result["memory"]["objective"] or "")[:200]
            result["current_state"]["working_summary"] = str(result["current_state"].get("working_summary") or "")[:200]
        encoded = json.dumps(result, ensure_ascii=False)
        result["metrics"]["context_chars"] = len(encoded)
        result["metrics"]["decisions_selected"] = len(result["decisions"])
        result["metrics"]["decisions_available"] = decisions_available
        result["metrics"]["milestones_selected"] = len(result["milestones"])
        result["metrics"]["milestones_available"] = milestones_available
        return result

    def sync_devops(self, project_id: str, devops: dict[str, Any]) -> None:
        """Copy only compact V4 workflow state; never raw command output."""
        pr = devops.get("pr_url") or (f"#{devops['pr_number']}" if devops.get("pr_number") else None)
        self.update_state(project_id, current_status=devops.get("status"), current_branch=devops.get("working_branch"), current_pr=pr, current_phase="GitHub workflow", working_summary=f"{devops.get('status', 'unknown')}" )

    def search(self, project_id: str, query: str) -> list[dict[str, Any]]:
        needle = f"%{query}%"
        with _db() as conn:
            rows = conn.execute("SELECT 'decision' kind,title,summary FROM hermes_project_decisions WHERE project_id=? AND (title LIKE ? OR summary LIKE ?) UNION ALL SELECT 'milestone',title,summary FROM hermes_project_milestones WHERE project_id=? AND (title LIKE ? OR summary LIKE ?) LIMIT ?", (project_id, needle, needle, project_id, needle, needle, MAX_ITEMS)).fetchall()
        return [dict(r) for r in rows]


def selected_project(session_key: str) -> Optional[dict[str, Any]]:
    return ProjectMemoryStore().selected(session_key)
