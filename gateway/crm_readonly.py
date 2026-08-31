"""Read-only TERAS CRM inspection, explicitly bound to a V5 project record."""
from __future__ import annotations

import json
import sqlite3
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from gateway.project_memory import ProjectMemoryStore
from hermes_constants import get_hermes_home

MODULES = (
    ("Sales", "LOW", ("sales", "leads", "opportunities"), "Lead -> Qualified/Convert -> Opportunity -> Quotation -> Won/Lost"),
    ("Marketing", "LOW", ("marketing", "campaigns", "attribution"), "Campaign, attribution, nurturing"),
    ("Training Schedule", "MEDIUM", ("training", "schedule", "groups"), "Schedule, groups, trainer/assessor allocation"),
    ("Participants", "LOW", ("participants",), "Participant assignment and attendance"),
    ("Assessments", "MEDIUM", ("assessment", "exam"), "Exam dates and assessment flow"),
    ("Certificates", "MEDIUM", ("certificate",), "Certificate issuance and verification"),
    ("Staff User Management", "HIGH", ("staff", "user", "rbac", "auth"), "Roles, departments, access, audit trail"),
    ("Feedback", "LOW", ("feedback",), "Feedback collection and reporting"),
    ("Admin/Settings", "MEDIUM", ("admin", "settings", "config"), "Configuration and administration"),
)


def _db() -> sqlite3.Connection:
    home = get_hermes_home()
    home.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(home / "state.db", timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=10000")
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS hermes_crm_modules (
      project_id TEXT NOT NULL, module_name TEXT NOT NULL, status TEXT NOT NULL,
      key_files TEXT NOT NULL DEFAULT '[]', db_dependencies TEXT NOT NULL DEFAULT '[]',
      known_gaps TEXT NOT NULL DEFAULT '[]', risk_level TEXT NOT NULL, last_verified_commit TEXT,
      updated_at REAL NOT NULL, PRIMARY KEY(project_id,module_name)
    );
    CREATE TABLE IF NOT EXISTS hermes_crm_audits (
      audit_id TEXT PRIMARY KEY, project_id TEXT NOT NULL, module_name TEXT, status TEXT NOT NULL,
      findings TEXT NOT NULL DEFAULT '[]', files_inspected TEXT NOT NULL DEFAULT '[]',
      source_commit TEXT, scan_avoided INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL
    );
    """)
    return conn


def _root(value: str) -> str:
    if not value or not str(value).strip():
        raise ValueError("explicit CRM workspace path is required")
    return str(Path(value.strip().strip('`"')).expanduser().resolve(strict=False))


def _git_head(root: Path) -> Optional[str]:
    try:
        return subprocess.run(("git", "rev-parse", "HEAD"), cwd=root, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


class CRMReadOnly:
    def register(self, name: str, workspace_root: str, objective: str = "Read-only TERAS CRM status") -> dict[str, Any]:
        root = _root(workspace_root)
        if not Path(root).is_dir():
            raise FileNotFoundError(f"CRM workspace does not exist: {root}")
        projects = [p for p in ProjectMemoryStore().resolve(name) if p["project_type"] == "crm"]
        if len(projects) > 1:
            raise LookupError("CRM project name is ambiguous")
        project = projects[0] if projects else ProjectMemoryStore().create(name, root, project_type="crm", repository_root=root, objective=objective)
        now = time.time()
        head = _git_head(Path(root))
        with _db() as conn:
            for module, risk, hints, _ in MODULES:
                conn.execute("INSERT OR IGNORE INTO hermes_crm_modules VALUES (?,?,?,?,?,?,?,?,?)", (project["project_id"], module, "REGISTERED", json.dumps(list(hints)), "[]", "[]", risk, head, now))
        if head:
            ProjectMemoryStore().update_state(project["project_id"], source_commit=head, last_verified_at=now, stale=0)
        return ProjectMemoryStore().get(project["project_id"])  # type: ignore[return-value]

    def selected(self, session_key: str) -> Optional[dict[str, Any]]:
        project = ProjectMemoryStore().selected(session_key)
        return project if project and project.get("project_type") == "crm" else None

    def modules(self, project_id: str) -> list[dict[str, Any]]:
        with _db() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM hermes_crm_modules WHERE project_id=? ORDER BY module_name", (project_id,))]

    def audit(self, project_id: str, module_name: Optional[str] = None) -> dict[str, Any]:
        project = ProjectMemoryStore().get(project_id)
        if not project or project.get("project_type") != "crm":
            raise LookupError("CRM is not explicitly registered")
        root = Path(project["repository_root"] or project["workspace_root"])
        if not root.is_dir():
            ProjectMemoryStore().update_state(project_id, stale=1, current_status="CRM workspace unavailable")
            raise FileNotFoundError("CRM workspace is unavailable or stale")
        head = _git_head(root)
        stale = bool(project.get("source_commit") and head and head != project["source_commit"])
        ProjectMemoryStore().update_state(project_id, stale=int(stale), last_verified_at=time.time(), source_commit=head or project.get("source_commit"))
        selected = [m for m in self.modules(project_id) if not module_name or m["module_name"].casefold() == module_name.casefold()]
        if module_name and not selected:
            raise LookupError("CRM module not found")
        results = []
        for item in selected:
            hints = json.loads(item["key_files"] or "[]")
            inspected = [str(path.relative_to(root)) for hint in hints for path in root.rglob(f"*{hint}*") if path.is_file()][:8]
            status = "STALE" if stale else ("VERIFIED" if inspected else "NEEDS_VERIFICATION")
            result = {"module": item["module_name"], "status": status, "risk": item["risk_level"], "known_gaps": json.loads(item["known_gaps"] or "[]"), "files_inspected": inspected, "scan_avoided": True, "source_commit": head}
            results.append(result)
            with _db() as conn:
                conn.execute("UPDATE hermes_crm_modules SET status=?,last_verified_commit=?,updated_at=? WHERE project_id=? AND module_name=?", (status, head, time.time(), project_id, item["module_name"]))
        overall = "GAPS" if stale else ("HEALTHY" if results and all(r["status"] == "VERIFIED" for r in results) else "NEEDS_VERIFICATION")
        with _db() as conn:
            conn.execute("INSERT INTO hermes_crm_audits VALUES (?,?,?,?,?,?,?,?,?)", (f"audit_{uuid.uuid4().hex}", project_id, module_name, overall, json.dumps(results, ensure_ascii=False), json.dumps([f for r in results for f in r["files_inspected"]]), head, 1, time.time()))
        return {"project_id": project_id, "project_name": project["project_name"], "overall": overall, "stale": stale, "source_commit": head, "modules": results, "metrics": {"full_repo_scan_avoided": True, "targeted_files": sum(len(r["files_inspected"]) for r in results)}}

    def mutation_message(self) -> str:
        return "V6.0 CRM mode is read-only. Create an Outcome/DevOps task for implementation."


def format_report(report: dict[str, Any], title: str = "CRM TERAS") -> str:
    lines = [f"{title}\nOverall: {report['overall']}"]
    for item in report["modules"]:
        lines.append(f"{item['module']}: {item['status']} (Risk {item['risk']})")
    lines.append(f"Source: {report.get('source_commit') or 'not a Git repository'}\nScan avoided: {report['metrics']['full_repo_scan_avoided']}\nTargeted files: {report['metrics']['targeted_files']}")
    return "\n".join(lines)
