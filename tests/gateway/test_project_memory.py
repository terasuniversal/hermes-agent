import json
import subprocess
from types import SimpleNamespace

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


def test_selected_project_binds_generic_outcome_and_persists_context(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.project_memory.get_hermes_home", lambda: tmp_path / "home")
    monkeypatch.setattr("gateway.outcome_mode.get_hermes_home", lambda: tmp_path / "home")
    alpha_root = tmp_path / "alpha"
    alpha_root.mkdir()
    project = ProjectMemoryStore().create("Project Alpha", str(alpha_root), objective="Alpha only")
    ProjectMemoryStore().switch("telegram:alpha", "Project Alpha")
    from gateway.run import GatewayRunner
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._outcome_store = None
    runner._schedule_outcome_run = lambda *_: None
    result = __import__("asyncio").run(runner._handle_outcome_request(
        SimpleNamespace(text="/outcome Create README.md and alpha.txt for the selected project."),
        "Create README.md and alpha.txt for the selected project.",
        SimpleNamespace(chat_id="1", user_id="u", thread_id=""), "telegram:alpha"))
    assert "Which project" not in result
    outcome = runner._outcome_store.get_active("telegram:alpha")
    assert outcome["project_id"] == project["project_id"]
    assert outcome["project_root"] == str(alpha_root.resolve())
    assert json.loads(outcome["project_context"])["project"]["project_name"] == "Project Alpha"


def test_unselected_generic_outcome_still_clarifies(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.project_memory.get_hermes_home", lambda: tmp_path / "home")
    monkeypatch.setattr("gateway.outcome_mode.get_hermes_home", lambda: tmp_path / "home")
    from gateway.run import GatewayRunner
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._outcome_store = None
    result = __import__("asyncio").run(runner._handle_outcome_request(
        SimpleNamespace(text="/outcome Create README.md and hello.txt for the selected project."),
        "Create README.md and hello.txt for the selected project.",
        SimpleNamespace(chat_id="1", user_id="u", thread_id=""), "telegram:none"))
    assert result == "Which project should I use? Send the project name or full path."


def test_repository_sha_mismatch_marks_memory_stale(store, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(("git", "init", "-b", "main"), cwd=repo, check=True, capture_output=True)
    (repo / "README.md").write_text("x", encoding="utf-8")
    subprocess.run(("git", "add", "README.md"), cwd=repo, check=True, capture_output=True)
    subprocess.run(("git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "init"), cwd=repo, check=True, capture_output=True)
    sha = subprocess.run(("git", "rev-parse", "HEAD"), cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    project = store.create("Repo", str(repo), repository_root=str(repo))
    # source_commit is an explicit verification field, not inferred from cwd.
    store.update_state(project["project_id"], source_commit=sha)
    (repo / "README.md").write_text("changed", encoding="utf-8")
    subprocess.run(("git", "add", "README.md"), cwd=repo, check=True, capture_output=True)
    subprocess.run(("git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "change"), cwd=repo, check=True, capture_output=True)
    assert store.refresh_staleness(project["project_id"]) is True


def test_milestone_is_idempotent_and_devops_sync_is_compact(store, tmp_path):
    project = store.create("Repo", str(tmp_path / "repo"))
    first = store.add_milestone(project["project_id"], "PR opened", "Disposable PR created")
    assert store.add_milestone(project["project_id"], "PR opened", "same checkpoint") == first
    store.sync_devops(project["project_id"], {"status": "PR_OPEN", "working_branch": "feat/demo", "pr_number": 7, "pr_url": "https://example.invalid/7", "validation_results": "secret"})
    current = store.get(project["project_id"])
    assert current["memory"]["current_branch"] == "feat/demo"
    assert current["memory"]["current_pr"] == "https://example.invalid/7"
    assert "secret" not in json.dumps(current)


def test_completed_outcome_populates_compact_current_next_and_dedupes(store, tmp_path):
    project = store.create("Alpha", str(tmp_path / "alpha"))
    store.record_outcome_completion(project["project_id"], "out_1", [str(tmp_path / "alpha" / "README.md"), str(tmp_path / "alpha" / "alpha.txt")])
    store.record_outcome_completion(project["project_id"], "out_1", [str(tmp_path / "alpha" / "README.md"), str(tmp_path / "alpha" / "alpha.txt")])
    current = store.get(project["project_id"])
    assert current["current_status"] == "Completed latest outcome"
    assert current["memory"]["current_task"] == "Created README.md, alpha.txt"
    assert json.loads(current["memory"]["next_actions"]) == ["Ready for next task."]
    assert len(__import__("sqlite3").connect(tmp_path / "state.db").execute("select * from hermes_project_milestones").fetchall()) == 1
