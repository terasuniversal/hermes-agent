import json

import pytest

from gateway.project_memory import ProjectMemoryStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.project_memory.get_hermes_home", lambda: tmp_path)
    return ProjectMemoryStore()


def test_project_creation_registry_and_alias_resolution(store, tmp_path):
    project = store.create("Project Alpha", str(tmp_path / "alpha"), aliases=["alpha"], objective="Build Alpha")
    assert project["workspace_root"] == str((tmp_path / "alpha").resolve())
    assert store.resolve("alpha")[0]["project_id"] == project["project_id"]
    assert store.list()[0]["project_name"] == "Project Alpha"


def test_switch_and_restart_persistence(store, tmp_path):
    project = store.create("Alpha", str(tmp_path / "alpha"))
    store.switch("telegram:1", "Alpha")
    reopened = ProjectMemoryStore()
    assert reopened.selected("telegram:1")["project_id"] == project["project_id"]


def test_ambiguous_names_never_guess(store, tmp_path):
    store.create("Alpha", str(tmp_path / "one"))
    store.create("Alpha", str(tmp_path / "two"))
    assert len(store.resolve("Alpha")) == 2
    with pytest.raises(LookupError):
        store.switch("telegram:1", "Alpha")


def test_memory_isolation_and_project_local_search(store, tmp_path):
    alpha = store.create("Alpha", str(tmp_path / "alpha"), objective="Alpha objective")
    beta = store.create("Beta", str(tmp_path / "beta"), objective="Beta objective")
    store.add_decision(alpha["project_id"], "Alpha UI", "Use compact cards")
    store.add_milestone(alpha["project_id"], "Alpha start", "Initialized")
    assert store.search(alpha["project_id"], "Alpha")
    assert store.search(beta["project_id"], "Alpha") == []
    assert "Alpha" in store.context(alpha["project_id"])["memory"]["objective"]
    assert "Alpha" not in json.dumps(store.context(beta["project_id"]))


def test_context_is_bounded_and_avoids_full_repo_scan(store, tmp_path):
    project = store.create("Alpha", str(tmp_path / "alpha"), objective="x" * 10000)
    for i in range(20):
        store.add_decision(project["project_id"], f"Decision {i}", "y" * 1000)
    context = store.context(project["project_id"], max_chars=1200)
    assert context["metrics"]["context_chars"] <= 1200
    assert context["metrics"]["full_repo_scan_avoided"] is True


def test_no_ambient_cwd_fallback(store):
    with pytest.raises(ValueError):
        store.create("No root", "")
