import subprocess
from pathlib import Path
import json

import pytest

from gateway.crm_actions import CRMActionStore, action_report, classify_crm_action
from gateway.project_memory import ProjectMemoryStore
from gateway.crm_readonly import CRMReadOnly


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    monkeypatch.setattr("gateway.crm_actions.get_hermes_home", lambda: home)
    monkeypatch.setattr("gateway.project_memory.get_hermes_home", lambda: home)
    monkeypatch.setattr("gateway.crm_readonly.get_hermes_home", lambda: home)
    return tmp_path


def test_routes_and_safety_classification():
    low = classify_crm_action("Add a small status badge to the Participants table")
    medium = classify_crm_action("Fix Sales lead validation and component behavior")
    high = classify_crm_action("Update Staff RBAC permissions")
    critical = classify_crm_action("Prepare a production database migration")
    assert (low["provider"], low["model"], low["approval_required"]) == ("openai-codex", "gpt-5.6-luna", False)
    assert low["module"] == "General" and low["db_apply"] == "No"
    assert medium["risk"] == "medium"
    assert (high["provider"], high["model"], high["approval_required"]) == ("anthropic", "claude-sonnet-5", True)
    assert critical["risk"] == "critical" and critical["db_apply"] == "No"
    assert critical["mode"] == "EDIT_ONLY_NO_APPLY"


def test_sales_policy_conflict_is_rejected(isolated_home):
    root = isolated_home / "crm"
    root.mkdir()
    project = ProjectMemoryStore().create("TERAS CRM", str(root), project_type="crm")
    with pytest.raises(ValueError, match="Sales policy"):
        CRMActionStore().create(session_key="s", chat_id="c", project=project,
                                request="Route inbound WhatsApp enquiries to Marketing and bypass Sales",
                                source_sha="abc", dirty_files=[])


def test_binding_persistence_restart_and_duplicate_request(isolated_home):
    root = isolated_home / "crm"
    root.mkdir()
    project = ProjectMemoryStore().create("Disposable CRM", str(root), project_type="crm")
    store = CRMActionStore()
    first = store.create(session_key="s", chat_id="c", project=project,
                         request="Add a harmless label", source_sha="abc", dirty_files=["user.txt"])
    reopened = CRMActionStore()
    same = reopened.create(session_key="s", chat_id="c", project=project,
                           request="Add a harmless label", source_sha="abc", dirty_files=["user.txt"])
    assert same["action_id"] == first["action_id"]
    assert same["root"] == str(root.resolve())
    assert same["project_id"] == project["project_id"]
    assert json.loads(same["initial_dirty_snapshot"]) == ["user.txt"]


def test_high_approval_cancel_owned_paths_and_readonly_report(isolated_home):
    root = isolated_home / "crm"
    root.mkdir()
    project = ProjectMemoryStore().create("TERAS CRM", str(root), project_type="crm")
    store = CRMActionStore()
    row = store.create(session_key="s", chat_id="c", project=project,
                       request="Update Staff RBAC permissions", source_sha="abc", dirty_files=[])
    assert row["status"] == "WAITING_FOR_APPROVAL"
    approved = store.approve(row["action_id"])
    assert approved["status"] == "READY" and approved["approved"] == 1
    updated = store.set_owned_paths(row["action_id"], ["components/staff.tsx"])
    assert json.loads(updated["owned_paths"]) == ["components/staff.tsx"]
    assert "Overall:" not in action_report(updated)
    assert store.cancel(row["action_id"])["status"] == "CANCELLED"


def test_critical_action_never_authorizes_database_apply():
    info = classify_crm_action("migrate database schema")
    assert info["risk"] == "critical"
    assert info["db_apply"] == "No"


def test_v60_mutation_message_remains_read_only():
    assert CRMReadOnly().mutation_message() == "V6.0 CRM mode is read-only. Create an Outcome/DevOps task for implementation."

def test_stale_source_and_dirty_scope_block_before_implementation(isolated_home, monkeypatch):
    root = isolated_home / "crm"
    root.mkdir()
    project = ProjectMemoryStore().create("TERAS CRM", str(root), project_type="crm")
    store = CRMActionStore()
    row = store.create(session_key="s", chat_id="c", project=project,
                       request="Add a harmless label", source_sha="old-sha", dirty_files=[])
    monkeypatch.setattr("gateway.crm_actions._git_head", lambda _: "new-sha")
    stale = store.revalidate(row["action_id"])
    assert stale["status"] == "BLOCKED"
    assert "STALE" in stale["error_message"]


def test_owned_path_cannot_escape_bound_root(isolated_home):
    root = isolated_home / "crm"
    root.mkdir()
    project = ProjectMemoryStore().create("TERAS CRM", str(root), project_type="crm")
    store = CRMActionStore()
    row = store.create(session_key="s", chat_id="c", project=project,
                       request="Add a harmless label", source_sha="", dirty_files=[])
    with pytest.raises(PermissionError):
        store.set_owned_paths(row["action_id"], ["../outside.txt"])

def test_disposable_adapter_links_outcome_devops_and_commits_scoped_artifact(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes-state"
    sandbox = tmp_path / "AppData" / "Local" / "hermes" / "v6-1-crm-action-sandbox"
    sandbox.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(sandbox)], check=True)
    subprocess.run(["git", "-C", str(sandbox), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(sandbox), "config", "user.name", "Hermes Test"], check=True)
    (sandbox / "README.md").write_text("disposable", encoding="utf-8")
    subprocess.run(["git", "-C", str(sandbox), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(sandbox), "commit", "-qm", "init"], check=True)
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    subprocess.run(["git", "-C", str(sandbox), "remote", "add", "origin", str(remote)], check=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    for module in ("gateway.crm_actions", "gateway.project_memory", "gateway.crm_readonly", "gateway.devops", "gateway.outcome_mode"):
        monkeypatch.setattr(f"{module}.get_hermes_home", lambda: hermes_home)
    project = CRMReadOnly().register("Disposable CRM Action", str(sandbox))
    row = CRMActionStore().create(
        session_key="disposable", chat_id="c", project=project,
        request='Create a harmless file named v6-1-test.txt containing "Hermes V6.1 controlled action test"',
        source_sha=project["source_commit"], dirty_files=[])
    result = CRMActionStore().execute(row["action_id"], publish=False)
    assert result["status"] == "WAITING_FOR_APPROVAL", result.get("error_message")
    assert result["outcome_id"].startswith("out_")
    assert result["devops_id"].startswith("dev_")
    assert result["branch"].startswith("feat/hermes-")
    assert len(result["commit_sha"]) == 40
    assert (sandbox / "v6-1-test.txt").read_text(encoding="utf-8") == "Hermes V6.1 controlled action test"
    assert json.loads(result["owned_paths"]) == ["v6-1-test.txt"]
    assert "publishing disabled" in result["final_result"]
    memory = ProjectMemoryStore().get(project["project_id"])["memory"]
    assert memory["current_phase"] == "CRM action"
    assert "merge approval required" in json.loads(memory["next_actions"])[0]

def test_known_module_labels_and_status_formatter_fields():
    sales = classify_crm_action("Fix Sales lead validation")
    staff = classify_crm_action("Update Staff RBAC permissions")
    assert sales["module"] == "Sales"
    assert staff["module"] == "Staff User Management" and staff["db_apply"] == "No"
    rendered = action_report({"action_id": "a", "crm_project_id": "Disposable CRM Action", "module": "General", "risk": "low", "provider": "openai-codex", "model": "gpt-5.6-luna", "status": "WAITING_FOR_APPROVAL"})
    assert "Module: General" in rendered and "DB apply: No" in rendered
    critical = action_report({"action_id": "a", "crm_project_id": "TERAS CRM", "module": "General", "risk": "critical", "provider": "anthropic", "model": "claude-sonnet-5", "status": "WAITING_FOR_APPROVAL"})
    assert "DB apply: No" in critical and "Mode: EDIT_ONLY_NO_APPLY" in critical

def test_blocked_report_shows_reason_and_project_name():
    rendered = action_report({"action_id": "a", "project_id": "project-id", "project_name": "Disposable CRM Action", "crm_project_id": "project-id", "module": "General", "risk": "low", "provider": "openai-codex", "model": "gpt-5.6-luna", "status": "BLOCKED", "error_message": "Pre-live execution is restricted to the disposable CRM action sandbox"})
    assert "Project: Disposable CRM Action" in rendered
    assert "Status: BLOCKED" in rendered
    assert "Reason: Pre-live execution is restricted to the disposable CRM action sandbox" in rendered