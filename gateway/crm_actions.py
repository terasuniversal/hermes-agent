"""V6.1 explicit, approval-gated CRM action control plane.

This module owns planning and durable safety gates.  It never treats the
read-only ``/crm`` commands as write authorization; implementation is entered
only through an explicit action resume and is handed to V4 DevOps primitives.
"""
from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home
from gateway.task_router import RiskLevel, classify_task_risk, select_agent_for_risk, requires_approval

ACTION_STATES = {
    "REQUESTED", "ANALYZING", "READY", "WAITING_FOR_APPROVAL", "IMPLEMENTING",
    "VALIDATING", "DEVOPS_PREP", "COMMITTING", "PUSHING", "PR_OPEN", "WAITING_FOR_CHECKS", "COMPLETED",
    "BLOCKED", "FAILED", "CANCELLED",
}


def _now() -> float:
    return time.time()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(get_hermes_home() / "state.db", timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS hermes_crm_actions (
      action_id TEXT PRIMARY KEY, session_key TEXT NOT NULL, chat_id TEXT NOT NULL,
      crm_project_id TEXT NOT NULL, project_id TEXT NOT NULL, root TEXT NOT NULL,
      source_sha TEXT, module TEXT, request TEXT NOT NULL, risk TEXT NOT NULL,
      provider TEXT NOT NULL, model TEXT NOT NULL, approval_required INTEGER NOT NULL,
      approved INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL, expected_files TEXT NOT NULL DEFAULT '[]',
      owned_paths TEXT NOT NULL DEFAULT '[]', initial_dirty_snapshot TEXT NOT NULL DEFAULT '[]',
      outcome_id TEXT, devops_id TEXT, final_result TEXT, error_message TEXT,
      created_at REAL NOT NULL, updated_at REAL NOT NULL
    )""")
    columns = {row[1] for row in conn.execute("PRAGMA table_info(hermes_crm_actions)")}
    for name, definition in (("branch", "TEXT"), ("commit_sha", "TEXT"), ("pr_number", "INTEGER"), ("pr_url", "TEXT")):
        if name not in columns:
            conn.execute(f"ALTER TABLE hermes_crm_actions ADD COLUMN {name} {definition}")
    return conn


def infer_module(request: str) -> str:
    text = request.casefold()
    for name in ("sales", "marketing", "training schedule", "staff user management", "certificates"):
        if name in text:
            return name.title()
    if any(word in text for word in ("staff", "rbac", "permission", "authentication", "auth")):
        return "Staff User Management"
    return "General"


def sales_policy_conflict(request: str) -> bool:
    text = request.casefold()
    inbound = any(x in text for x in ("whatsapp", "tiktok", "facebook")) and "inbound" in text
    return inbound and ("marketing" in text or "bypass sales" in text or "skip sales" in text)


def classify_crm_action(request: str, module: Optional[str] = None) -> dict[str, Any]:
    text = str(request or "").strip()
    if not text:
        raise ValueError("CRM action request is required")
    risk = classify_task_risk(text)
    lowered = text.casefold()
    if any(re.search(p, lowered) for p in (r"\b(migration|migrate|schema|database)\b", r"\bproduction\b", r"\btruncate\b")):
        risk = RiskLevel.CRITICAL
    if any(word in lowered for word in ("crud", "validation", "component behavior", "workflow logic", "lead flow")) and risk == RiskLevel.LOW:
        risk = RiskLevel.MEDIUM
    if any(re.search(p, lowered) for p in (r"\bstaff\b", r"\brbac\b", r"\bauth", r"\bpermission")):
        risk = max(risk, RiskLevel.HIGH, key=lambda item: (RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL).index(item))
    route = select_agent_for_risk(risk)
    return {
        "module": module or infer_module(text), "risk": risk.value,
        "provider": route.provider, "model": route.model,
        "approval_required": requires_approval(risk),
        "db_apply": "No",
        "mode": "EDIT_ONLY_NO_APPLY" if risk == RiskLevel.CRITICAL else None,
        "sales_policy_conflict": sales_policy_conflict(text),
    }


def _git_head(root: str) -> str:
    proc = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], text=True, capture_output=True, check=False)
    return (proc.stdout or "").strip() if proc.returncode == 0 else ""


class CRMActionStore:
    def get(self, action_id: str) -> Optional[dict[str, Any]]:
        with _connect() as conn:
            row = conn.execute("SELECT * FROM hermes_crm_actions WHERE action_id=?", (action_id,)).fetchone()
            return dict(row) if row else None

    def active(self, session_key: str) -> Optional[dict[str, Any]]:
        with _connect() as conn:
            row = conn.execute("SELECT * FROM hermes_crm_actions WHERE session_key=? AND status NOT IN ('COMPLETED','FAILED','CANCELLED') ORDER BY updated_at DESC LIMIT 1", (session_key,)).fetchone()
            return dict(row) if row else None

    def create(self, *, session_key: str, chat_id: str, project: dict[str, Any], request: str,
               source_sha: str, dirty_files: list[str], expected_files: list[str] | None = None) -> dict[str, Any]:
        info = classify_crm_action(request)
        if info["sales_policy_conflict"]:
            raise ValueError("CRM action conflicts with Sales policy: inbound social enquiries go directly to Sales Leads")
        root = str(Path(project.get("repository_root") or project.get("workspace_root")).resolve(strict=False))
        existing = self.active(session_key)
        if existing and existing["root"] == root and existing["project_id"] == project["project_id"] and existing["request"].casefold() == request.casefold():
            return existing
        action_id = f"crmact_{uuid.uuid4().hex}"
        status = "WAITING_FOR_APPROVAL" if info["approval_required"] else "READY"
        record = (action_id, session_key, str(chat_id), project["project_id"], project["project_id"], root,
                  source_sha or _git_head(root), info["module"], request, info["risk"], info["provider"], info["model"],
                  int(info["approval_required"]), 0, status, json.dumps(expected_files or []), "[]",
                  json.dumps(dirty_files), None, None, None, None, _now(), _now())
        with _connect() as conn:
            conn.execute("INSERT INTO hermes_crm_actions (action_id,session_key,chat_id,crm_project_id,project_id,root,source_sha,module,request,risk,provider,model,approval_required,approved,status,expected_files,owned_paths,initial_dirty_snapshot,outcome_id,devops_id,final_result,error_message,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", record)
        return self.get(action_id)  # type: ignore[return-value]

    def update(self, action_id: str, status: str, **fields: Any) -> dict[str, Any]:
        if status not in ACTION_STATES:
            raise ValueError("invalid CRM action state")
        allowed = {"approved", "status", "owned_paths", "outcome_id", "devops_id", "final_result", "error_message", "source_sha", "initial_dirty_snapshot", "expected_files", "branch", "commit_sha", "pr_number", "pr_url"}
        values = {k: (json.dumps(v) if k in {"owned_paths", "initial_dirty_snapshot", "expected_files"} and not isinstance(v, str) else v) for k, v in fields.items() if k in allowed}
        values["status"], values["updated_at"] = status, _now()
        with _connect() as conn:
            conn.execute("UPDATE hermes_crm_actions SET " + ",".join(f"{k}=?" for k in values) + " WHERE action_id=?", (*values.values(), action_id))
        return self.get(action_id)  # type: ignore[return-value]

    def revalidate(self, action_id: str) -> dict[str, Any]:
        """Re-check source and baseline immediately before any implementation adapter."""
        row = self.get(action_id)
        if not row:
            raise LookupError("unknown CRM action")
        current = _git_head(row["root"])
        if row.get("source_sha") and current and current != row["source_sha"]:
            return self.update(action_id, "BLOCKED", error_message="CRM source changed after analysis; action is STALE")
        baseline = {str(x).replace("\\", "/").casefold() for x in json.loads(row.get("initial_dirty_snapshot") or "[]")}
        owned = {str(x).replace("\\", "/").casefold() for x in json.loads(row.get("owned_paths") or "[]")}
        try:
            proc = subprocess.run(["git", "-C", row["root"], "status", "--porcelain", "--untracked-files=all"], text=True, capture_output=True, check=False)
            current_dirty = {line[3:].strip().replace("\\", "/").casefold() for line in (proc.stdout or "").splitlines() if len(line) >= 3}
        except OSError:
            current_dirty = set()
        if current_dirty - baseline - owned:
            return self.update(action_id, "BLOCKED", error_message="Unrelated dirty worktree changes require review")
        return row

    def set_owned_paths(self, action_id: str, paths: list[str]) -> dict[str, Any]:
        row = self.get(action_id)
        if not row:
            raise LookupError("unknown CRM action")
        root = Path(row["root"]).resolve()
        normalized = []
        for value in paths:
            candidate = (root / str(value)).resolve(strict=False)
            try:
                relative = candidate.relative_to(root).as_posix()
            except ValueError as exc:
                raise PermissionError("owned path escapes bound repository") from exc
            normalized.append(relative)
        return self.update(action_id, row["status"], owned_paths=normalized)
    def execute(self, action_id: str, *, publish: bool = False) -> dict[str, Any]:
        """Drive the bounded V3 Outcome/V4 DevOps disposable path once."""
        row = self.revalidate(action_id)
        if row["status"] in {"BLOCKED", "CANCELLED", "FAILED", "COMPLETED"}:
            return row
        if row["approval_required"] and not row["approved"]:
            return self.update(action_id, "WAITING_FOR_APPROVAL")
        from gateway.devops import DevOpsEngine, DevOpsStore, preflight, safe_branch_name
        from gateway.outcome_mode import OutcomeStore
        try:
            root = row["root"]
            allowed = str(Path.home() / "AppData" / "Local" / "hermes" / "v6-1-crm-action-sandbox").casefold()
            if str(Path(root)).casefold() != allowed:
                return self.update(action_id, "BLOCKED", error_message="Pre-live execution is restricted to the disposable CRM action sandbox")
            pf = preflight(root)
            outcome_store = OutcomeStore()
            if not row.get("outcome_id"):
                outcome = outcome_store.create(session_key=row["session_key"], chat_id=row["chat_id"], thread_id="", user_id="hermes-crm-action", request=row["request"], project_name=row["crm_project_id"], project_root=root, repository=pf.remote, provider=row["provider"], model=row["model"], project_id=row["project_id"], project_context={"crm_action_id": row["action_id"], "module": row["module"]})
                row = self.update(action_id, row["status"], outcome_id=outcome["outcome_id"])
            devops_store = DevOpsStore()
            if not row.get("devops_id"):
                devops = devops_store.create(session_key=row["session_key"], chat_id=row["chat_id"], project_name=row["crm_project_id"], repository_root=root, remote="origin", base_branch=pf.branch, working_branch=safe_branch_name(row["request"]), request=row["request"])
                row = self.update(action_id, "DEVOPS_PREP", devops_id=devops["outcome_id"])
            engine = DevOpsEngine(devops_store)
            engine.bind_and_preflight(row["devops_id"])
            engine.create_or_resume_branch(row["devops_id"])
            self.update(action_id, "IMPLEMENTING")
            owned = engine.implement(row["devops_id"])
            self.set_owned_paths(action_id, list(owned))
            self.update(action_id, "VALIDATING")
            engine.validate_artifact_change(row["devops_id"])
            devops = devops_store.get(row["devops_id"])
            sha = engine.commit_owned(row["devops_id"], owned, "feat: apply controlled CRM action")
            row = self.update(action_id, "PUSHING", branch=devops["working_branch"], commit_sha=sha)
            from gateway.project_memory import ProjectMemoryStore
            memory = ProjectMemoryStore()
            memory.update_state(row["project_id"], current_status="Controlled CRM action committed", current_phase="CRM action", current_task=row["request"], next_actions=["Review controlled change; merge approval required; deploy remains separate"], working_summary="Validated controlled CRM action committed")
            memory.add_milestone(row["project_id"], "Controlled CRM action validated", "Disposable controlled action validated and committed", source_outcome_id=row.get("outcome_id"))
            if not publish:
                return self.update(action_id, "WAITING_FOR_APPROVAL", final_result="Disposable implementation validated and committed; publishing disabled in pre-live mode")
            engine.push(row["devops_id"])
            pr = engine.open_pr(row["devops_id"], title=f"CRM action: {row['module']}", body=f"Controlled CRM action {row['action_id']}")
            row = self.update(action_id, "PR_OPEN", pr_number=pr.get("number"), pr_url=pr.get("url"))
            checks = engine.inspect_checks(row["devops_id"])
            return self.update(action_id, "WAITING_FOR_APPROVAL" if checks.get("status") == "NO_CHECKS_REQUIRED" else "WAITING_FOR_CHECKS")
        except (OSError, RuntimeError, ValueError, LookupError) as exc:
            return self.update(action_id, "BLOCKED", error_message=str(exc))
    def approve(self, action_id: str) -> dict[str, Any]:
        row = self.get(action_id)
        if not row:
            raise LookupError("unknown CRM action")
        if not row["approval_required"]:
            return row
        return self.update(action_id, "READY", approved=1)

    def cancel(self, action_id: str) -> dict[str, Any]:
        row = self.get(action_id)
        if not row:
            raise LookupError("unknown CRM action")
        return self.update(action_id, "CANCELLED")


def action_report(row: Optional[dict[str, Any]]) -> str:
    if not row:
        return "No active CRM action. Use /crm action <request>."
    project_name = row.get("project_name")
    if not project_name:
        try:
            from gateway.project_memory import ProjectMemoryStore
            project = ProjectMemoryStore().get(row.get("project_id") or row.get("crm_project_id"))
            project_name = project.get("project_name") if project else None
        except (OSError, sqlite3.Error):
            project_name = None
    lines = [
        "CRM Action",
        f"ID: {row['action_id']}",
        f"Project: {project_name or row['crm_project_id']}",
        f"Module: {row['module']}",
        f"Risk: {row['risk'].upper()}",
        f"Route: {row['provider']} / {row['model']}",
        f"Status: {row['status']}",
        f"Outcome: {row.get('outcome_id') or 'pending'}",
        f"DevOps: {row.get('devops_id') or 'pending'}",
        f"Branch: {row.get('branch') or 'pending'}",
        f"Commit: {row.get('commit_sha') or 'pending'}",
        f"PR: {row.get('pr_url') or 'pending'}",
        *([f"Reason: {row['error_message']}"] if row.get("status") == "BLOCKED" and row.get("error_message") else []),
        "DB apply: No",
        *(["Mode: EDIT_ONLY_NO_APPLY"] if row["risk"] == "critical" else []),
        "Deploy: No",
    ]
    return "\n".join(lines)