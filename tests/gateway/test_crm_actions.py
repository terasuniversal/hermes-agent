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
    assert medium["risk"] == "medium"
    assert (high["provider"], high["model"], high["approval_required"]) == ("anthropic", "claude-sonnet-5", True)
    assert critical["risk"] == "critical" and critical["db_apply"] == "No"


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