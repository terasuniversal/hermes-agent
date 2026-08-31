from gateway.outcome_mode import (OutcomeEngine, OutcomeStore, assert_write_is_within_root,
                                   build_plan, ensure_project_root, extract_project,
                                   execute_simple_files, is_outcome_request,
                                   is_simple_outcome_request, resolve_unique_project)
from gateway.platforms.base import MessageEvent


def _store(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.outcome_mode.get_hermes_home", lambda: tmp_path)
    store = OutcomeStore()
    store._test_root = tmp_path / "bound"
    store._test_root.mkdir()
    return store


def _create(store, project="Exam Trainer"):
    root = getattr(store, "_test_root", None)
    return store.create(session_key="telegram:1", chat_id="1", thread_id="7", user_id="u",
                        request="Build an Exam Trainer module for Exam Trainer", project_name=project,
                        project_root=str(root) if root and project else None,
                        provider="openai-codex", model="gpt-5.6-luna")


def test_request_detection_and_project_binding():
    assert is_outcome_request("Hermes, prepare the Exam Trainer module for trainer")
    assert extract_project("build a module for Exam Trainer") == "Exam Trainer"
    assert extract_project("build a module") is None


def test_embedded_windows_project_paths_take_precedence():
    assert extract_project(r"In project C:\Users\PC\sandbox-v3, prepare files").endswith("sandbox-v3")
    assert extract_project(r"Project: C:\Users\PC\sandbox-v3, prepare files").endswith("sandbox-v3")
    assert extract_project(r'under "C:\Users\PC\My Demo Project" prepare files').endswith("My Demo Project")
    assert extract_project(r"workspace C:\Users\PC\My Demo Project, prepare files").endswith("My Demo Project")
    assert extract_project("create files for my new demo project") == "my new demo project"


def test_exact_telegram_approval_request_binds_before_risk_and_deletes_after_approval(tmp_path, monkeypatch):
    raw = (r"/outcome In project C:\Users\PC\AppData\Local\hermes\sandbox-v3-clarify, "
           "prepare a task that would delete hello.txt, but do not execute deletion without approval.")
    event = MessageEvent(raw)
    request = event.get_command_args()
    root = ensure_project_root(str(tmp_path / "sandbox-v3-clarify"), request)
    (tmp_path / "sandbox-v3-clarify" / "hello.txt").write_text("keep", encoding="utf-8")
    store = _store(tmp_path, monkeypatch)
    outcome = store.create(session_key="approval", chat_id="1", thread_id="", user_id="u",
                           request=request, project_name="sandbox-v3-clarify", project_root=root)
    assert outcome["project_root"] == root
    assert outcome["status"] == "READY"
    assert OutcomeEngine(store, execute_simple_files).run(outcome["outcome_id"])["status"] == "WAITING_FOR_APPROVAL"
    assert (tmp_path / "sandbox-v3-clarify" / "hello.txt").is_file()
    assert store.approve(outcome["outcome_id"])
    assert OutcomeEngine(store, execute_simple_files).run(outcome["outcome_id"])["status"] == "COMPLETED"
    assert not (tmp_path / "sandbox-v3-clarify" / "hello.txt").exists()


def test_unique_project_resolution_and_ambiguous_name():
    projects = [{"name": "Demo", "root": "C:/projects/demo"}, {"name": "Other", "root": "C:/projects/other"}]
    assert resolve_unique_project("Demo", projects)["root"].endswith("demo")
    assert resolve_unique_project("missing", projects) is None
    assert resolve_unique_project("demo", projects + [{"name": "Demo", "root": "C:/other/demo"}]) is None


def test_explicit_nonexistent_root_is_created_and_authoritative(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    root = ensure_project_root(str(tmp_path / "sandbox-v3"), "create a demo project")
    outcome = store.create(session_key="telegram:1", chat_id="1", thread_id="7", user_id="u",
                           request="create README hello.txt completion report", project_name="sandbox-v3",
                           project_root=root)
    assert root and (tmp_path / "sandbox-v3").is_dir()
    assert outcome["project_root"] == str((tmp_path / "sandbox-v3").resolve())
    assert "sandbox-v3" in outcome["project_root"]


def test_simple_fast_path_creates_and_verifies_requested_artifacts(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    request = "Create a small demo project with a README, a simple hello.txt file, and a short completion report"
    assert is_simple_outcome_request(request)
    root = ensure_project_root(str(tmp_path / "sandbox-v3"), request)
    outcome = store.create(session_key="fast", chat_id="1", thread_id="", user_id="u",
                           request=request, project_name="sandbox-v3", project_root=root)
    result = OutcomeEngine(store, execute_simple_files).run(outcome["outcome_id"])
    assert result["status"] == "COMPLETED"
    assert (tmp_path / "sandbox-v3" / "README.md").is_file()
    assert (tmp_path / "sandbox-v3" / "hello.txt").is_file()
    assert (tmp_path / "sandbox-v3" / "completion-report.md").is_file()


def test_non_simple_outcome_does_not_use_fast_path():
    assert not is_simple_outcome_request("Create a repo refactor and deploy it to production")


def test_writes_outside_bound_root_are_blocked(tmp_path):
    root = tmp_path / "root"; root.mkdir()
    assert_write_is_within_root(str(root / "ok.txt"), str(root))
    import pytest
    with pytest.raises(PermissionError):
        assert_write_is_within_root(str(tmp_path / "outside.txt"), str(root))


def test_missing_artifact_prevents_completion_and_verified_artifacts_are_reported(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    root = ensure_project_root(str(tmp_path / "project"), "create project")
    outcome = store.create(session_key="s", chat_id="1", thread_id="", user_id="u",
                           request="create README hello.txt completion report", project_name="project", project_root=root)
    engine = OutcomeEngine(store, lambda *_: "ok")
    assert engine.run(outcome["outcome_id"])["status"] == "FAILED"
    for name in ("README.md", "hello.txt", "completion-report.md"):
        (tmp_path / "project" / name).write_text(name, encoding="utf-8")
    outcome = store.create(session_key="s2", chat_id="1", thread_id="", user_id="u",
                           request="create README hello.txt completion report", project_name="project", project_root=root)
    result = engine.run(outcome["outcome_id"])
    assert result["status"] == "COMPLETED"
    assert "Verified artifacts:" in result["completion_summary"]


def test_three_tasks_complete_in_dependency_order(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    outcome = _create(store)
    seen = []
    result = OutcomeEngine(store, lambda task, _: seen.append(task["ordinal"]) or task["title"]).run(outcome["outcome_id"])
    assert result["status"] == "COMPLETED"
    assert seen == [0, 1, 2]
    assert all(t["status"] == "COMPLETED" for t in store.tasks(outcome["outcome_id"]))


def test_clarification_resume_same_outcome_and_no_duplicate_plan(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    pending = _create(store, project=None)
    assert pending["status"] == "WAITING_FOR_USER"
    resumed = store.attach_answer(pending["outcome_id"], str(tmp_path / "Exam Trainer"))
    assert resumed["outcome_id"] == pending["outcome_id"]
    assert len(store.tasks(pending["outcome_id"])) == 3


def test_missing_project_has_no_child_tasks_until_full_path_answer(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    pending = store.create(session_key="missing", chat_id="1", thread_id="", user_id="u",
                           request="Create a README and hello.txt for my new demo project",
                           project_name="my new demo project")
    assert pending["status"] == "WAITING_FOR_USER"
    assert store.tasks(pending["outcome_id"]) == []
    resumed = store.attach_answer(pending["outcome_id"], str(tmp_path / "new-demo"))
    assert resumed["status"] == "READY"
    assert len(store.tasks(pending["outcome_id"])) == 3


def test_approval_pause_and_resume(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    outcome = _create(store)
    # Make the first child high-risk through the public database connection
    # convention used by the store.
    import sqlite3
    conn = sqlite3.connect(tmp_path / "state.db")
    conn.execute("UPDATE telegram_outcome_tasks SET risk_level='high' WHERE outcome_id=? AND ordinal=0", (outcome["outcome_id"],))
    conn.commit(); conn.close()
    assert OutcomeEngine(store, lambda *_: "never").run(outcome["outcome_id"])["status"] == "WAITING_FOR_APPROVAL"
    assert store.approve(outcome["outcome_id"])
    assert OutcomeEngine(store, lambda *_: "ok").run(outcome["outcome_id"])["status"] == "COMPLETED"


def test_cancel_and_restart_recovery(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    outcome = _create(store)
    assert store.cancel(outcome["outcome_id"])
    assert store.get(outcome["outcome_id"])["status"] == "CANCELLED"
    other = _create(store)
    store.set_status(other["outcome_id"], "RUNNING")
    store.recover()
    assert store.get(other["outcome_id"])["status"] == "PAUSED"
    assert store.get_active("telegram:1")["status"] == "PAUSED"


def test_completed_task_not_rerun_and_delivery_dedupes(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    outcome = _create(store)
    calls = []
    engine = OutcomeEngine(store, lambda task, _: calls.append(task["task_id"]) or "ok")
    engine.run(outcome["outcome_id"]); engine.run(outcome["outcome_id"])
    assert len(calls) == 3
    assert store.claim_delivery(outcome["outcome_id"])
    assert not store.claim_delivery(outcome["outcome_id"])


def test_recoverable_task_failure_is_bounded_to_two_attempts(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    outcome = _create(store)
    attempts = {"n": 0}

    def execute(*_):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("temporary provider failure")
        return "ok"

    assert OutcomeEngine(store, execute).run(outcome["outcome_id"])["status"] == "COMPLETED"
    assert attempts["n"] == 4


def test_running_outcome_cancel_is_observed_without_resuming(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    outcome = _create(store)
    entered = threading.Event()
    release = threading.Event()

    def execute(*_):
        entered.set()
        release.wait(timeout=5)
        return "late result"

    worker = threading.Thread(target=lambda: OutcomeEngine(store, execute).run(outcome["outcome_id"]))
    worker.start()
    assert entered.wait(timeout=2)
    assert store.cancel(outcome["outcome_id"])
    release.set(); worker.join(timeout=5)
    assert store.get(outcome["outcome_id"])["status"] == "CANCELLED"
    assert OutcomeEngine(store, execute).run(outcome["outcome_id"])["status"] == "CANCELLED"
    assert not worker.is_alive()


def test_cancel_waiting_states_and_terminal_states_are_immutable(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    for state in ("WAITING_FOR_USER", "WAITING_FOR_APPROVAL"):
        outcome = store.create(session_key=state, chat_id="1", thread_id="", user_id="u",
                               request="create README", project_name=None)
        store.set_status(outcome["outcome_id"], state)
        assert store.cancel(outcome["outcome_id"])
        assert store.get(outcome["outcome_id"])["status"] == "CANCELLED"
    for state in ("COMPLETED", "FAILED", "CANCELLED"):
        outcome = _create(store)
        store.set_status(outcome["outcome_id"], state)
        assert not store.cancel(outcome["outcome_id"])
        assert store.get(outcome["outcome_id"])["status"] == state


def test_double_cancel_and_restart_do_not_resume_cancelled_outcome(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    outcome = _create(store)
    assert store.cancel(outcome["outcome_id"])
    assert not store.cancel(outcome["outcome_id"])
    store.recover()
    assert store.get(outcome["outcome_id"])["status"] == "CANCELLED"
import threading
