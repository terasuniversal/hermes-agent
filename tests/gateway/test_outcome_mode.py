from gateway.outcome_mode import OutcomeEngine, OutcomeStore, build_plan, extract_project, is_outcome_request


def _store(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.outcome_mode.get_hermes_home", lambda: tmp_path)
    return OutcomeStore()


def _create(store, project="Exam Trainer"):
    return store.create(session_key="telegram:1", chat_id="1", thread_id="7", user_id="u",
                        request="Build an Exam Trainer module for Exam Trainer", project_name=project,
                        provider="openai-codex", model="gpt-5.6-luna")


def test_request_detection_and_project_binding():
    assert is_outcome_request("Hermes, prepare the Exam Trainer module for trainer")
    assert extract_project("build a module for Exam Trainer") == "Exam Trainer"
    assert extract_project("build a module") is None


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
    resumed = store.attach_answer(pending["outcome_id"], "Exam Trainer")
    assert resumed["outcome_id"] == pending["outcome_id"]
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
