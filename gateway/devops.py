"""Durable, approval-gated Git/GitHub workflow primitives for V4.

The engine is deliberately provider-neutral: V3.1 decides who may implement;
this module performs only bounded, explicit Git/GitHub transitions.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
import shutil
import sqlite3
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Optional

from hermes_constants import get_hermes_home

ACTIVE = ("PLANNING", "IMPLEMENTING", "VALIDATING", "COMMITTING", "PUSHING", "PR_OPEN")
TERMINAL = ("COMPLETED", "FAILED", "CANCELLED")
WAITING = ("WAITING_FOR_APPROVAL", "WAITING_FOR_CHECKS", "BLOCKED")

# A matching request must resume at the furthest valid workflow checkpoint.
# ``updated_at`` is only a tie-breaker: an older advanced row is safer to
# resume than a newer stale PLANNING row.
_RESUME_STATE_RANK = {
    "PLANNING": 10,
    "IMPLEMENTING": 20,
    "VALIDATING": 30,
    "COMMITTING": 40,
    "PUSHING": 50,
    "PR_OPEN": 60,
    "WAITING_FOR_CHECKS": 70,
    "WAITING_FOR_APPROVAL": 80,
    "BLOCKED": 90,
}


def _connect() -> sqlite3.Connection:
    path = get_hermes_home() / "state.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS telegram_devops_outcomes (
        outcome_id TEXT PRIMARY KEY, session_key TEXT NOT NULL, chat_id TEXT NOT NULL,
        project_name TEXT, repository_root TEXT NOT NULL, remote TEXT NOT NULL,
        base_branch TEXT NOT NULL, working_branch TEXT NOT NULL, request TEXT NOT NULL,
        status TEXT NOT NULL, dirty_snapshot TEXT NOT NULL DEFAULT '[]',
        validation_commands TEXT NOT NULL DEFAULT '[]', validation_results TEXT NOT NULL DEFAULT '[]',
        commit_sha TEXT, pr_number INTEGER, pr_url TEXT, checks_status TEXT,
        mergeability TEXT, approval_required INTEGER NOT NULL DEFAULT 1,
        error_message TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL)""")
    existing = {row[1] for row in conn.execute("PRAGMA table_info(telegram_devops_outcomes)")}
    for name, definition in (("implementation_started_at", "REAL"), ("implementation_finished_at", "REAL"), ("owned_paths", "TEXT NOT NULL DEFAULT '[]'"), ("commit_message", "TEXT"), ("commit_at", "REAL"), ("initial_dirty_snapshot", "TEXT"), ("baseline_recovery_reason", "TEXT")):
        if name not in existing:
            conn.execute(f"ALTER TABLE telegram_devops_outcomes ADD COLUMN {name} {definition}")
    return conn


def _now() -> float:
    return time.time()


def _git(root: Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run([_resolve_executable("git"), "-C", str(root), *args], text=True,
                          capture_output=True, check=False)
    output = (proc.stdout or "").strip()
    if check and proc.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {(proc.stderr or output).strip()[:500]}")
    return output


def _resolve_executable(name: str) -> str:
    """Resolve tools for detached Windows tasks without ambient PATH reliance."""
    found = shutil.which(name)
    if found:
        return found
    program_files = [os.environ.get("ProgramW6432"), os.environ.get("ProgramFiles")]
    candidates = {
        "git": [Path(base) / "Git" / "cmd" / "git.exe" for base in program_files if base],
        "gh": [Path(base) / "GitHub CLI" / "gh.exe" for base in program_files if base],
    }.get(name, [])
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"{name}.exe is unavailable to the Hermes background runtime")


def _gh(root: Path, *args: str, check: bool = True) -> str:
    proc = subprocess.run([_resolve_executable("gh"), *args], cwd=str(root), text=True,
                          capture_output=True, check=False)
    output = (proc.stdout or "").strip()
    if check and proc.returncode:
        raise RuntimeError(f"gh {' '.join(args)} failed: {(proc.stderr or output).strip()[:500]}")
    return output


def _dirty_paths(lines: Iterable[str]) -> tuple[str, ...]:
    paths = []
    for line in lines:
        value = str(line)
        if len(value) >= 3:
            value = value[3:]
        # Porcelain rename entries have ``old -> new``; protect both names.
        paths.extend(part.strip() for part in value.split(" -> ") if part.strip())
    return tuple(paths)


def _canonical_repo_path(root: Path, value: str) -> str:
    """Return a repository-relative path used for ownership comparisons."""
    text = str(value or "").strip().strip('"').replace("\\", "/")
    if not text:
        raise ValueError("empty repository path")
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        relative = candidate.resolve(strict=False).relative_to(root.resolve())
    except ValueError as exc:
        raise PermissionError("path escapes bound repository") from exc
    normalized = relative.as_posix()
    return normalized.casefold() if os.name == "nt" else normalized


def _canonical_path_set(root: Path, values: Iterable[str]) -> set[str]:
    return {_canonical_repo_path(root, value) for value in values}


def _request_identity(value: str) -> str:
    """Return the stable identity used when resuming an identical request."""
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def _select_resumable(rows: Iterable[sqlite3.Row | dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Select one canonical non-terminal outcome deterministically.

    State rank is primary so a stale duplicate cannot regress a workflow to
    PLANNING.  Recency and outcome id make equal-state selection stable.
    """
    candidates = [dict(row) for row in rows if dict(row).get("status") not in TERMINAL]
    if not candidates:
        return None
    selected = max(
        candidates,
        key=lambda row: (
            _RESUME_STATE_RANK.get(str(row.get("status")), -1),
            float(row.get("updated_at") or 0),
            str(row.get("outcome_id") or ""),
        ),
    )
    return selected


def _relative_safe_path(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve(strict=False)
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise PermissionError("path escapes bound repository") from exc
    return candidate


def normalize_repository_root(value: str) -> Path:
    if not value or not str(value).strip():
        raise ValueError("repository root is required")
    root = Path(value).expanduser().resolve(strict=False)
    if not root.is_dir() or not (root / ".git").exists():
        raise ValueError(f"not a Git worktree: {root}")
    return root


def parse_devops_request(value: str) -> dict[str, str]:
    """Parse explicit binding fields from ``/outcome devops``.

    Repository, base, and remote are never inferred. Quoted values preserve
    Windows paths containing spaces; the remaining text is the request.
    """
    matches = list(re.finditer(r"(?:^|\s)(repo|base|branch|remote)=(\"[^\"]+\"|'[^']+'|[^\s]+)", value or "", re.I))
    fields = {m.group(1).lower(): m.group(2).strip("\"'") for m in matches}
    if not fields.get("repo") or not fields.get("base") or not fields.get("remote"):
        raise ValueError("DevOps requires repo=, base=, and remote= bindings")
    fields["request"] = re.sub(r"\s+", " ", re.sub(r"(?:^|\s)(repo|base|branch|remote)=(\"[^\"]+\"|'[^']+'|[^\s]+)", " ", value or "", flags=re.I)).strip()
    if not fields["request"]:
        raise ValueError("DevOps request is required")
    fields["branch"] = fields.get("branch") or safe_branch_name(fields["request"])
    return fields


def safe_branch_name(text: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9._/-]+", "-", (text or "").strip().lower())
    value = value.strip("-/.\\")
    value = re.sub(r"-{2,}", "-", value)
    if not value:
        value = "devops-change"
    value = value[:60]
    return f"feat/hermes-{value}" if not value.startswith(("feat/", "fix/", "chore/")) else value


@dataclass(frozen=True)
class Preflight:
    root: str
    branch: str
    remote: str
    dirty_files: tuple[str, ...]


def preflight(root: str, *, remote: str = "origin") -> Preflight:
    path = normalize_repository_root(root)
    branch = _git(path, "branch", "--show-current")
    dirty = _dirty_paths(_git(path, "status", "--porcelain", "--untracked-files=all", check=True).splitlines())
    remotes = _git(path, "remote", "get-url", remote)
    return Preflight(str(path), branch, remotes, dirty)


class DevOpsStore:
    def create(self, *, session_key: str, chat_id: str, project_name: str, repository_root: str,
               remote: str, base_branch: str, working_branch: str, request: str) -> dict[str, Any]:
        root = normalize_repository_root(repository_root)
        with _connect() as conn:
            rows = conn.execute(
                "SELECT * FROM telegram_devops_outcomes "
                "WHERE session_key=? AND repository_root=? "
                "AND status NOT IN ('COMPLETED','FAILED','CANCELLED')",
                (session_key, str(root)),
            ).fetchall()
            matching = [
                row for row in rows
                if str(row["base_branch"]) == str(base_branch)
                and str(row["remote"]) == str(remote)
                and _request_identity(row["request"]) == _request_identity(request)
            ]
            existing = _select_resumable(matching)
            if existing:
                return existing
        record = (f"dev_{uuid.uuid4().hex}", session_key, str(chat_id), project_name,
                  str(root), remote, base_branch, working_branch, request, "PLANNING", "[]", "[]", "[]",
                  None, None, None, "pending", "unknown", 1, None, _now(), _now())
        with _connect() as conn:
            conn.execute("INSERT INTO telegram_devops_outcomes (outcome_id,session_key,chat_id,project_name,repository_root,remote,base_branch,working_branch,request,status,dirty_snapshot,validation_commands,validation_results,commit_sha,pr_number,pr_url,checks_status,mergeability,approval_required,error_message,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", record)
        return self.get(record[0])  # type: ignore[return-value]

    def get(self, outcome_id: str) -> Optional[dict[str, Any]]:
        with _connect() as conn:
            row = conn.execute("SELECT * FROM telegram_devops_outcomes WHERE outcome_id=?", (outcome_id,)).fetchone()
            return dict(row) if row else None

    def update(self, outcome_id: str, status: str, **fields: Any) -> None:
        allowed = {"dirty_snapshot", "initial_dirty_snapshot", "baseline_recovery_reason", "validation_commands", "validation_results", "commit_sha", "commit_message", "commit_at", "pr_number", "pr_url", "checks_status", "mergeability", "error_message", "working_branch", "implementation_started_at", "implementation_finished_at", "owned_paths"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        fields["status"], fields["updated_at"] = status, _now()
        with _connect() as conn:
            assignments = ",".join(f"{k}=?" for k in fields)
            conn.execute(f"UPDATE telegram_devops_outcomes SET {assignments} WHERE outcome_id=?", (*fields.values(), outcome_id))

    def active_for_session(self, session_key: str) -> Optional[dict[str, Any]]:
        with _connect() as conn:
            rows = conn.execute(
                "SELECT * FROM telegram_devops_outcomes WHERE session_key=? "
                "AND status NOT IN ('COMPLETED','FAILED','CANCELLED')",
                (session_key,),
            ).fetchall()
            return _select_resumable(rows)

    def cancel(self, outcome_id: str) -> bool:
        with _connect() as conn:
            return conn.execute("UPDATE telegram_devops_outcomes SET status='CANCELLED', updated_at=? WHERE outcome_id=? AND status NOT IN ('COMPLETED','FAILED','CANCELLED')", (_now(), outcome_id)).rowcount == 1


class DevOpsEngine:
    def __init__(self, store: Optional[DevOpsStore] = None):
        self.store = store or DevOpsStore()

    def bind_and_preflight(self, outcome_id: str) -> Preflight:
        row = self.store.get(outcome_id)
        if not row:
            raise ValueError("unknown DevOps outcome")
        result = preflight(row["repository_root"], remote=row["remote"])
        root = Path(row["repository_root"]).resolve()
        baseline = _canonical_path_set(root, json.loads(row.get("dirty_snapshot") or "[]"))
        owned = _canonical_path_set(root, json.loads(row.get("owned_paths") or "[]"))
        dirty = _canonical_path_set(root, result.dirty_files)
        # Once implementation has begun, its explicitly persisted paths are
        # expected dirty work, not unrelated user changes.  Keep the original
        # baseline immutable so a restart cannot convert owned output into a
        # new baseline and hide a later unrelated edit.
        resumable = {"IMPLEMENTING", "VALIDATING", "COMMITTING"}
        recovery_block = (
            row.get("status") == "BLOCKED"
            and row.get("error_message") == "Unrelated dirty worktree changes require review"
            and bool(owned)
        )
        if row.get("status") in resumable or recovery_block:
            unrelated = dirty - baseline - owned
            if unrelated:
                self.store.update(outcome_id, "BLOCKED", error_message="Unrelated dirty worktree changes require review")
                raise RuntimeError("repository has unrelated dirty changes")
            if recovery_block:
                self.store.update(
                    outcome_id,
                    "VALIDATING",
                    error_message="Recovered ownership-review block; validation resumed",
                )
            return result
        # Refresh the snapshot without regressing a resumable workflow.  A
        # restarted/retried command may select an IMPLEMENTING or later row;
        # preflight is observational and must not send it back to PLANNING.
        update_fields = {"dirty_snapshot": json.dumps(list(result.dirty_files))}
        if row.get("initial_dirty_snapshot") is None:
            update_fields["initial_dirty_snapshot"] = json.dumps(list(result.dirty_files))
        self.store.update(outcome_id, row.get("status", "PLANNING"), **update_fields)
        if result.dirty_files:
            self.store.update(outcome_id, "BLOCKED", error_message="Unrelated dirty worktree changes require review")
            raise RuntimeError("repository has unrelated dirty changes")
        return result

    def create_or_resume_branch(self, outcome_id: str) -> str:
        row = self.store.get(outcome_id)
        if not row:
            raise ValueError("unknown DevOps outcome")
        root = Path(row["repository_root"])
        branch = row["working_branch"]
        current = _git(root, "branch", "--show-current")
        if current == branch:
            # This is the safe resume case: the exact outcome-owned branch is
            # already checked out and preflight has just verified the tree.
            # Only the initial planning checkpoint may advance here; all
            # later states remain unchanged for their own stage guards.
            if row["status"] == "PLANNING":
                self.store.update(outcome_id, "IMPLEMENTING")
            return branch
        existing = _git(root, "branch", "--list", branch)
        if existing:
            self.store.update(outcome_id, "BLOCKED", error_message="Working branch already exists and is not checked out")
            raise RuntimeError("refusing to reuse an existing branch unexpectedly")
        if _git(root, "status", "--porcelain", "--untracked-files=all"):
            raise RuntimeError("dirty worktree; branch creation refused")
        _git(root, "switch", "-c", branch, row["base_branch"])
        self.store.update(outcome_id, "IMPLEMENTING")
        return branch

    def implement(self, outcome_id: str, *, timeout_seconds: float = 30.0) -> tuple[str, ...]:
        """Run the bounded V4 simple-file fast path and verify its ownership."""
        row = self.store.get(outcome_id)
        if not row:
            raise ValueError("unknown DevOps outcome")
        if row["status"] != "IMPLEMENTING":
            raise RuntimeError(f"implementation not allowed from {row['status']}")
        root = Path(row["repository_root"]).resolve()
        started = _now()
        self.store.update(outcome_id, "IMPLEMENTING", implementation_started_at=started)
        match = re.search(r"create\s+a\s+harmless\s+file\s+named\s+([^\s]+)\s+containing\s+[\"']([^\"']*)[\"']", row["request"], re.I)
        if not match:
            self.store.update(outcome_id, "BLOCKED", error_message="Implementation produced no scoped changes", implementation_finished_at=_now())
            raise RuntimeError("Implementation produced no scoped changes")
        target = _relative_safe_path(root, match.group(1))
        relative = target.relative_to(root).as_posix()
        baseline = _canonical_path_set(root, json.loads(row["dirty_snapshot"] or "[]"))
        relative_key = _canonical_repo_path(root, relative)
        if relative_key in baseline or target.exists():
            self.store.update(outcome_id, "BLOCKED", error_message="Implementation target already contains unrelated or pre-existing content", implementation_finished_at=_now())
            raise RuntimeError("implementation target is not outcome-owned")
        if _now() - started > timeout_seconds:
            self.store.update(outcome_id, "BLOCKED", error_message="Implementation timed out", implementation_finished_at=_now())
            raise TimeoutError("Implementation timed out")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(match.group(2), encoding="utf-8")
        changed = _canonical_path_set(root, _dirty_paths(_git(root, "status", "--porcelain", "--untracked-files=all").splitlines())) - baseline
        # A user/global ignore rule must not hide the explicitly requested
        # outcome file. It is still safe because this is the single validated
        # path, never a repository-wide add.
        if target.exists() and relative_key not in baseline:
            changed.add(relative_key)
        if changed != {relative_key} or target.read_text(encoding="utf-8") != match.group(2):
            self.store.update(outcome_id, "BLOCKED", error_message="Implementation produced no scoped changes", owned_paths=json.dumps(sorted(changed)), implementation_finished_at=_now())
            raise RuntimeError("Implementation produced no scoped changes")
        self.store.update(outcome_id, "VALIDATING", owned_paths=json.dumps([relative_key]), implementation_finished_at=_now())
        return (relative,)

    def record_validation(self, outcome_id: str, commands: Iterable[str], results: Iterable[dict[str, Any]]) -> None:
        values = list(results)
        self.store.update(outcome_id, "VALIDATING", validation_commands=json.dumps(list(commands)), validation_results=json.dumps(values))
        if not values or any(not bool(item.get("passed")) for item in values):
            self.store.update(outcome_id, "BLOCKED", error_message="Required validation failed")
            raise RuntimeError("required validation failed")
        self.store.update(outcome_id, "COMMITTING", error_message=None)

    def validate_artifact_change(self, outcome_id: str, *, timeout_seconds: float = 10.0) -> tuple[str, ...]:
        """Validate the bounded simple-file change without running project tests."""
        row = self.store.get(outcome_id)
        if not row:
            raise ValueError("unknown DevOps outcome")
        if row["status"] != "VALIDATING":
            raise RuntimeError(f"validation not allowed from {row['status']}")
        started = _now()
        root = Path(row["repository_root"]).resolve()
        owned = tuple(json.loads(row.get("owned_paths") or "[]"))
        owned_keys = _canonical_path_set(root, owned)
        baseline = _canonical_path_set(root, json.loads(row.get("dirty_snapshot") or "[]"))
        match = re.search(r"create\s+a\s+harmless\s+file\s+named\s+([^\s]+)\s+containing\s+[\"']([^\"']*)[\"']", row["request"], re.I)
        expected = match.group(2) if match else None
        results = []
        for relative in owned:
            candidate = _relative_safe_path(root, relative)
            passed = candidate.is_file() and (expected is None or candidate.read_text(encoding="utf-8") == expected)
            results.append({"name": f"artifact:{relative}", "passed": passed})
        current = _canonical_path_set(root, _dirty_paths(_git(root, "status", "--porcelain", "--untracked-files=all").splitlines())) - baseline
        # Explicitly include an ignored owned file, while rejecting every
        # visible change outside the durable ownership envelope.
        current.update(_canonical_repo_path(root, relative) for relative in owned if _relative_safe_path(root, relative).exists())
        results.append({"name": "scoped-worktree", "passed": current == owned_keys})
        if _now() - started > timeout_seconds:
            results.append({"name": "validation-timeout", "passed": False})
        self.record_validation(
            outcome_id,
            ["artifact existence/content", "scoped git status"],
            results,
        )
        return owned

    def commit_owned(self, outcome_id: str, paths: Iterable[str], message: str) -> str:
        row = self.store.get(outcome_id)
        if not row:
            raise ValueError("unknown DevOps outcome")
        if row.get("status") != "COMMITTING":
            raise RuntimeError(f"commit not allowed from {row.get('status')}")
        root = Path(row["repository_root"])
        dirty_before = _canonical_path_set(root, json.loads(row["dirty_snapshot"] or "[]"))
        owned = tuple(json.loads(row.get("owned_paths") or "[]"))
        owned_keys = _canonical_path_set(root, owned)
        selected_keys = {_canonical_repo_path(root, relative) for relative in paths}
        if selected_keys != owned_keys:
            raise RuntimeError("commit paths do not match persisted outcome ownership")
        if self._repair_legacy_baseline(row, root, owned_keys):
            row = self.store.get(outcome_id) or row
            dirty_before = _canonical_path_set(root, json.loads(row["dirty_snapshot"] or "[]"))
        if row.get("commit_sha"):
            sha = str(row["commit_sha"])
            self.store.update(outcome_id, "PUSHING", commit_sha=sha, commit_at=row.get("commit_at") or _now())
            return sha
        # Recover a crash after git commit but before durable persistence by
        # recognizing an exact HEAD containing only the owned artifact.
        head_paths = set(_git(root, "show", "--format=", "--name-only", "HEAD").splitlines())
        head_keys = _canonical_path_set(root, head_paths) if head_paths else set()
        if head_keys == owned_keys and all((_relative_safe_path(root, p).is_file() for p in owned)):
            sha = _git(root, "rev-parse", "HEAD")
            self.store.update(outcome_id, "PUSHING", commit_sha=sha, commit_message=message[:120], commit_at=_now())
            return sha
        current = _canonical_path_set(root, _dirty_paths(_git(root, "status", "--porcelain", "--untracked-files=all").splitlines()))
        if (current - dirty_before - owned_keys) or not owned_keys:
            raise RuntimeError("unrelated dirty worktree changes require review")
        selected = []
        for relative in paths:
            candidate = (root / relative).resolve(strict=False)
            try:
                relative_path = candidate.relative_to(root).as_posix()
            except ValueError as exc:
                raise PermissionError("commit path is outside bound repository") from exc
            relative_key = _canonical_repo_path(root, relative_path)
            if relative_key in dirty_before:
                raise RuntimeError("refusing to include pre-existing unrelated change")
            if candidate.exists():
                selected.append(relative_path)
        if not selected:
            raise RuntimeError("no outcome-owned files to commit")
        # -f applies only to the explicit outcome-owned paths; it does not
        # weaken repository-wide ignore rules or permit broad staging.
        _git(root, "add", "-f", "--", *selected)
        _git(root, "commit", "-m", message[:120])
        sha = _git(root, "rev-parse", "HEAD")
        self.store.update(outcome_id, "PUSHING", commit_sha=sha, commit_message=message[:120], commit_at=_now())
        return sha

    def _repair_legacy_baseline(self, row: dict[str, Any], root: Path, owned_keys: set[str]) -> bool:
        """Repair only the known pre-provenance contamination shape."""
        if row.get("initial_dirty_snapshot") is not None or not owned_keys:
            return False
        if _canonical_path_set(root, json.loads(row.get("dirty_snapshot") or "[]")) != owned_keys:
            return False
        if not row.get("implementation_started_at") or not row.get("implementation_finished_at"):
            return False
        validation = json.loads(row.get("validation_results") or "[]")
        if not validation or any(not item.get("passed") for item in validation):
            return False
        if _git(root, "branch", "--show-current") != row.get("working_branch"):
            return False
        current = _canonical_path_set(root, _dirty_paths(_git(root, "status", "--porcelain", "--untracked-files=all").splitlines()))
        if current != owned_keys:
            return False
        self.store.update(
            row["outcome_id"],
            "COMMITTING",
            dirty_snapshot="[]",
            initial_dirty_snapshot="[]",
            baseline_recovery_reason="Proven legacy owned-path contamination repaired from implementation and validation provenance",
        )
        return True

    def push(self, outcome_id: str) -> str:
        row = self.store.get(outcome_id)
        if not row or not row.get("commit_sha"):
            raise ValueError("nothing committed for DevOps outcome")
        root = Path(row["repository_root"])
        try:
            _git(root, "push", "-u", row["remote"], row["working_branch"])
        except RuntimeError as exc:
            self.store.update(outcome_id, "BLOCKED", error_message=str(exc))
            raise
        self.store.update(outcome_id, "PUSHING")
        return row["working_branch"]

    def open_pr(self, outcome_id: str, *, title: str, body: str) -> dict[str, Any]:
        row = self.store.get(outcome_id)
        if not row:
            raise ValueError("unknown DevOps outcome")
        root = Path(row["repository_root"])
        existing = _gh(root, "pr", "list", "--head", row["working_branch"], "--json", "number,url,state", check=False)
        parsed = json.loads(existing or "[]")
        if parsed:
            pr = parsed[0]
        else:
            try:
                raw = _gh(root, "pr", "create", "--base", row["base_branch"], "--head", row["working_branch"], "--title", title[:120], "--body", body[:4000])
            except RuntimeError as exc:
                self.store.update(outcome_id, "BLOCKED", error_message=str(exc))
                raise
            pr = {"number": int(re.search(r"/(\d+)$", raw).group(1)), "url": raw, "state": "OPEN"}
        self.store.update(outcome_id, "PR_OPEN", pr_number=pr["number"], pr_url=pr.get("url"))
        return pr

    def inspect_checks(self, outcome_id: str) -> dict[str, Any]:
        row = self.store.get(outcome_id)
        if not row or not row.get("pr_number"):
            raise ValueError("PR is not open")
        root = Path(row["repository_root"])
        raw = _gh(root, "pr", "checks", str(row["pr_number"]), "--json", "state,bucket,name", check=False)
        required_raw = _gh(root, "pr", "checks", str(row["pr_number"]), "--required", "--json", "state,bucket,name", check=False)
        checks = json.loads(raw or "[]")
        required = json.loads(required_raw or "[]")
        required_states = {str(item.get("state", "")).upper() for item in required}
        all_states = {str(item.get("state", "")).upper() for item in checks}
        if not required and not checks:
            status = "NO_CHECKS_REQUIRED"
            next_state = "WAITING_FOR_APPROVAL"
        elif not required:
            if all_states & {"FAILURE", "ERROR", "CANCELLED"}:
                status = "OPTIONAL_FAIL"
            elif all_states and all_states <= {"SUCCESS", "SKIPPED"}:
                status = "OPTIONAL_PASS"
            else:
                status = "OPTIONAL_PENDING"
            next_state = "WAITING_FOR_APPROVAL"
        elif required_states & {"FAILURE", "ERROR", "CANCELLED"}:
            status = "FAIL"
            next_state = "BLOCKED"
        elif required_states and required_states <= {"SUCCESS", "SKIPPED"}:
            status = "PASS"
            next_state = "WAITING_FOR_APPROVAL"
        else:
            status = "PENDING"
            next_state = "WAITING_FOR_CHECKS"
        self.store.update(outcome_id, next_state, checks_status=status, error_message=None if status == "PASS" else f"Checks: {status}")
        return {"status": status, "checks": checks, "required": required, "all_states": sorted(all_states)}

    def request_merge_approval(self, outcome_id: str) -> dict[str, Any]:
        row = self.store.get(outcome_id)
        if not row or not row.get("pr_number"):
            raise ValueError("PR is not open")
        self.store.update(outcome_id, "WAITING_FOR_APPROVAL", mergeability=row.get("mergeability") or "unknown")
        return self.store.get(outcome_id)  # type: ignore[return-value]

    def merge_after_approval(self, outcome_id: str) -> None:
        row = self.store.get(outcome_id)
        if not row or row.get("status") != "WAITING_FOR_APPROVAL" or not row.get("pr_number"):
            raise PermissionError("merge requires explicit approval; automatic merge is disabled")
        if row.get("checks_status") != "PASS":
            raise PermissionError("merge requires passing checks")
        if str(row.get("mergeability") or "").upper() in {"CONFLICTING", "CONFLICT", "BLOCKED"}:
            raise PermissionError("merge is blocked by PR conflict or policy")
        _gh(Path(row["repository_root"]), "pr", "merge", str(row["pr_number"]), "--merge")
        self.store.update(outcome_id, "COMPLETED")

    def deploy_after_approval(self, outcome_id: str) -> None:
        raise PermissionError("deploy is a separate approval-gated operation")
