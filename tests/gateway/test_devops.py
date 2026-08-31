import json
import pytest

from gateway import devops


def test_safe_branch_name_is_bounded_and_descriptive():
    value = devops.safe_branch_name("Add login / RBAC: review")
    assert value.startswith("feat/")
    assert len(value) <= 66
    assert " " not in value


def test_parse_devops_requires_explicit_bindings_and_preserves_request():
    parsed = devops.parse_devops_request('repo="C:\\work\\demo project" base=main remote=origin add docs')
    assert parsed["repo"] == "C:\\work\\demo project"
    assert parsed["base"] == "main"
    assert parsed["remote"] == "origin"
    assert parsed["request"] == "add docs"
    assert parsed["branch"].startswith("feat/hermes-")


def test_parse_devops_refuses_ambient_binding():
    with pytest.raises(ValueError):
        devops.parse_devops_request("add docs")


def test_gh_uses_resolved_executable_and_exact_repository_cwd(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(devops, "_resolve_executable", lambda name: f"C:/approved/{name}.exe")
    monkeypatch.setattr(
        devops.subprocess,
        "run",
        lambda *args, **kwargs: calls.append((args, kwargs)) or type("Result", (), {"stdout": "[]", "stderr": "", "returncode": 0})(),
    )
    assert devops._gh(tmp_path, "pr", "list", check=False) == "[]"
    argv, kwargs = calls[0]
    assert argv[0][0] == "C:/approved/gh.exe"
    assert kwargs["cwd"] == str(tmp_path)


def test_resolved_executable_falls_back_to_program_files_when_path_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(devops.shutil, "which", lambda _: None)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    candidate = tmp_path / "GitHub CLI"
    candidate.mkdir()
    (candidate / "gh.exe").write_text("stub", encoding="utf-8")
    assert devops._resolve_executable("gh").endswith("GitHub CLI\\gh.exe")


def test_create_reuses_same_active_outcome(monkeypatch):
    store = devops.DevOpsStore()
    existing = {"outcome_id": "dev_existing", "status": "IMPLEMENTING", "repository_root": "C:/repo", "base_branch": "main", "remote": "origin", "request": "same", "updated_at": 2}
    monkeypatch.setattr(devops, "normalize_repository_root", lambda value: __import__("pathlib").Path("C:/repo"))
    conn = type("Conn", (), {"__enter__": lambda self: self, "__exit__": lambda *args: None, "execute": lambda self, *args: type("Result", (), {"fetchall": lambda self: [existing]})()})()
    monkeypatch.setattr(devops, "_connect", lambda: conn)
    assert store.create(session_key="s", chat_id="1", project_name="p", repository_root="C:/repo", remote="origin", base_branch="main", working_branch="feat/x", request="same") == existing


def test_resumable_selection_prefers_advanced_state_over_newer_planning():
    rows = [
        {"outcome_id": "older-advanced", "status": "IMPLEMENTING", "updated_at": 10},
        {"outcome_id": "newer-planning", "status": "PLANNING", "updated_at": 20},
    ]
    assert devops._select_resumable(rows)["outcome_id"] == "older-advanced"


def test_resumable_selection_uses_recency_for_equal_state():
    rows = [
        {"outcome_id": "old", "status": "IMPLEMENTING", "updated_at": 10},
        {"outcome_id": "new", "status": "IMPLEMENTING", "updated_at": 20},
    ]
    assert devops._select_resumable(rows)["outcome_id"] == "new"


def test_resumable_selection_excludes_terminal_rows():
    rows = [{"outcome_id": "done", "status": "COMPLETED", "updated_at": 99}]
    assert devops._select_resumable(rows) is None


def test_preflight_does_not_regress_implementing_row(monkeypatch):
    store = devops.DevOpsStore()
    row = {"outcome_id": "x", "status": "IMPLEMENTING", "repository_root": "C:/repo", "remote": "origin"}
    monkeypatch.setattr(store, "get", lambda _: row)
    monkeypatch.setattr(devops, "preflight", lambda *args, **kwargs: devops.Preflight("C:/repo", "main", "url", ()))
    updates = []
    monkeypatch.setattr(store, "update", lambda *args, **kwargs: updates.append((args, kwargs)))
    devops.DevOpsEngine(store).bind_and_preflight("x")
    assert updates == []


@pytest.mark.parametrize("status", ["IMPLEMENTING", "VALIDATING", "COMMITTING"])
def test_resume_allows_only_persisted_owned_dirty_paths(monkeypatch, status):
    store = devops.DevOpsStore()
    row = {
        "outcome_id": "x", "status": status, "repository_root": "C:/repo",
        "remote": "origin", "dirty_snapshot": "[]", "owned_paths": '["v4-test.txt"]',
    }
    monkeypatch.setattr(store, "get", lambda _: row)
    monkeypatch.setattr(devops, "preflight", lambda *args, **kwargs: devops.Preflight("C:/repo", "main", "url", ("v4-test.txt",)))
    updates = []
    monkeypatch.setattr(store, "update", lambda *args, **kwargs: updates.append((args, kwargs)))
    result = devops.DevOpsEngine(store).bind_and_preflight("x")
    assert result.dirty_files == ("v4-test.txt",)
    assert updates == []


def test_resume_owned_plus_unrelated_dirty_path_blocks(monkeypatch):
    store = devops.DevOpsStore()
    row = {
        "outcome_id": "x", "status": "VALIDATING", "repository_root": "C:/repo",
        "remote": "origin", "dirty_snapshot": "[]", "owned_paths": '["v4-test.txt"]',
    }
    monkeypatch.setattr(store, "get", lambda _: row)
    monkeypatch.setattr(devops, "preflight", lambda *args, **kwargs: devops.Preflight("C:/repo", "main", "url", ("v4-test.txt", "unrelated.txt")))
    updates = []
    monkeypatch.setattr(store, "update", lambda *args, **kwargs: updates.append((args, kwargs)))
    with pytest.raises(RuntimeError, match="unrelated"):
        devops.DevOpsEngine(store).bind_and_preflight("x")
    assert updates[-1][0][1] == "BLOCKED"


def test_existing_owned_branch_resumes_planning_as_implementing(monkeypatch):
    store = devops.DevOpsStore()
    row = {"outcome_id": "x", "status": "PLANNING", "repository_root": "C:/repo", "working_branch": "feat/x", "base_branch": "main"}
    monkeypatch.setattr(store, "get", lambda _: row)
    monkeypatch.setattr(devops, "_git", lambda *args, **kwargs: "feat/x" if args[-1] == "--show-current" else "")
    updates = []
    monkeypatch.setattr(store, "update", lambda *args, **kwargs: updates.append((args, kwargs)))
    assert devops.DevOpsEngine(store).create_or_resume_branch("x") == "feat/x"
    assert updates[-1][0][1] == "IMPLEMENTING"


def test_preflight_binds_real_repo_and_reports_clean(tmp_path):
    devops._git(tmp_path, "init")
    devops._git(tmp_path, "config", "user.email", "test@example.invalid")
    devops._git(tmp_path, "config", "user.name", "Hermes Test")
    devops._git(tmp_path, "remote", "add", "origin", "https://example.invalid/hermes.git")
    result = devops.preflight(str(tmp_path))
    assert result.root == str(tmp_path.resolve())
    assert result.remote.endswith("hermes.git")
    assert result.dirty_files == ()


def test_porcelain_dirty_paths_drop_status_prefixes():
    assert devops._dirty_paths([" M unrelated.txt", "?? new.txt"]) == ("unrelated.txt", "new.txt")


def test_exact_windows_porcelain_path_matches_owned_path(tmp_path):
    assert devops._dirty_paths(["?? v4-test.txt\r\n"]) == ("v4-test.txt",)
    assert devops._canonical_repo_path(tmp_path, "v4-test.txt") == "v4-test.txt"
    assert devops._canonical_repo_path(tmp_path, str(tmp_path / "v4-test.txt")) == "v4-test.txt"
    assert devops._canonical_repo_path(tmp_path, "v4\\test.txt") == "v4/test.txt"


@pytest.mark.parametrize("porcelain", ["?? v4-test.txt", " M v4-test.txt", "M  v4-test.txt", "A  v4-test.txt"])
def test_supported_porcelain_states_are_normalized_for_ownership(tmp_path, porcelain):
    path = tmp_path / "v4-test.txt"
    assert devops._canonical_path_set(tmp_path, devops._dirty_paths([porcelain])) == {"v4-test.txt"}
    assert devops._canonical_path_set(tmp_path, [str(path)]) == {"v4-test.txt"}


def test_false_positive_block_recovers_only_with_owned_dirty_path(monkeypatch):
    store = devops.DevOpsStore()
    row = {
        "outcome_id": "x", "status": "BLOCKED", "repository_root": "C:/repo", "remote": "origin",
        "dirty_snapshot": '["v4-test.txt"]', "owned_paths": '["v4-test.txt"]',
        "error_message": "Unrelated dirty worktree changes require review",
    }
    monkeypatch.setattr(store, "get", lambda _: row)
    monkeypatch.setattr(devops, "preflight", lambda *args, **kwargs: devops.Preflight("C:/repo", "main", "url", ("v4-test.txt",)))
    updates = []
    monkeypatch.setattr(store, "update", lambda *args, **kwargs: updates.append((args, kwargs)))
    devops.DevOpsEngine(store).bind_and_preflight("x")
    assert updates[-1][0][1] == "VALIDATING"


def test_arbitrary_blocked_outcome_does_not_reopen(monkeypatch):
    store = devops.DevOpsStore()
    row = {
        "outcome_id": "x", "status": "BLOCKED", "repository_root": "C:/repo", "remote": "origin",
        "dirty_snapshot": "[]", "owned_paths": '["v4-test.txt"]', "error_message": "auth unavailable",
    }
    monkeypatch.setattr(store, "get", lambda _: row)
    monkeypatch.setattr(devops, "preflight", lambda *args, **kwargs: devops.Preflight("C:/repo", "main", "url", ("v4-test.txt",)))
    updates = []
    monkeypatch.setattr(store, "update", lambda *args, **kwargs: updates.append((args, kwargs)))
    with pytest.raises(RuntimeError, match="unrelated"):
        devops.DevOpsEngine(store).bind_and_preflight("x")
    assert updates[-1][0][1] == "BLOCKED"


def test_simple_implementation_writes_only_bound_file(tmp_path, monkeypatch):
    monkeypatch.setattr(devops, "get_hermes_home", lambda: tmp_path.parent / ".hermes-home")
    devops._git(tmp_path, "init", "-b", "main")
    devops._git(tmp_path, "config", "user.email", "test@example.invalid")
    devops._git(tmp_path, "config", "user.name", "Hermes Test")
    (tmp_path / "README.md").write_text("initial", encoding="utf-8")
    devops._git(tmp_path, "add", "--", "README.md")
    devops._git(tmp_path, "commit", "-m", "initial")
    devops._git(tmp_path, "switch", "-c", "feat/test")
    store = devops.DevOpsStore()
    row = store.create(session_key="s", chat_id="1", project_name="sandbox", repository_root=str(tmp_path), remote="origin", base_branch="main", working_branch="feat/test", request='Create a harmless file named v4-test.txt containing "Hermes V4 DevOps PASS"')
    store.update(row["outcome_id"], "IMPLEMENTING", dirty_snapshot="[]")
    owned = devops.DevOpsEngine(store).implement(row["outcome_id"])
    assert owned == ("v4-test.txt",)
    assert (tmp_path / "v4-test.txt").read_text(encoding="utf-8") == "Hermes V4 DevOps PASS"
    assert store.get(row["outcome_id"])["status"] == "VALIDATING"
    assert devops.DevOpsEngine(store).validate_artifact_change(row["outcome_id"]) == ("v4-test.txt",)
    assert store.get(row["outcome_id"])["status"] == "COMMITTING"
    store.update(row["outcome_id"], "COMMITTING", owned_paths=json.dumps(["v4-test.txt"]))
    sha = devops.DevOpsEngine(store).commit_owned(row["outcome_id"], owned, "feat: add V4 sandbox test file")
    assert len(sha) == 40
    assert devops._git(tmp_path, "show", "--format=", "--name-only", "HEAD").strip() == "v4-test.txt"


def test_artifact_validation_failure_blocks_without_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(devops, "get_hermes_home", lambda: tmp_path.parent / ".hermes-home")
    devops._git(tmp_path, "init", "-b", "main")
    devops._git(tmp_path, "config", "user.email", "test@example.invalid")
    devops._git(tmp_path, "config", "user.name", "Hermes Test")
    (tmp_path / "README.md").write_text("initial", encoding="utf-8")
    devops._git(tmp_path, "add", "--", "README.md")
    devops._git(tmp_path, "commit", "-m", "initial")
    store = devops.DevOpsStore()
    row = store.create(session_key="s", chat_id="1", project_name="sandbox", repository_root=str(tmp_path), remote="origin", base_branch="main", working_branch="feat/test", request='Create a harmless file named v4-test.txt containing "expected"')
    store.update(row["outcome_id"], "VALIDATING", dirty_snapshot="[]", owned_paths=json.dumps(["v4-test.txt"]))
    (tmp_path / "v4-test.txt").write_text("wrong", encoding="utf-8")
    with pytest.raises(RuntimeError, match="required validation failed"):
        devops.DevOpsEngine(store).validate_artifact_change(row["outcome_id"])
    assert store.get(row["outcome_id"])["status"] == "BLOCKED"


def test_implementation_without_scoped_change_blocks(monkeypatch):
    store = devops.DevOpsStore()
    row = {"outcome_id": "x", "status": "IMPLEMENTING", "repository_root": "C:/repo", "dirty_snapshot": "[]", "request": "do something unspecified"}
    monkeypatch.setattr(store, "get", lambda _: row)
    updates = []
    monkeypatch.setattr(store, "update", lambda *args, **kwargs: updates.append((args, kwargs)))
    with pytest.raises(RuntimeError, match="no scoped changes"):
        devops.DevOpsEngine(store).implement("x")
    assert updates[-1][0][1] == "BLOCKED"


def test_commit_owned_rejects_outside_root(monkeypatch, tmp_path):
    store = devops.DevOpsStore()
    row = {"outcome_id": "x", "status": "COMMITTING", "repository_root": str(tmp_path), "dirty_snapshot": "[]", "owned_paths": "[\"../outside.txt\"]"}
    monkeypatch.setattr(store, "get", lambda _: row)
    engine = devops.DevOpsEngine(store)
    with pytest.raises(PermissionError):
        engine.commit_owned("x", ["../outside.txt"], "bad")


def test_persisted_commit_sha_resumes_to_pushing_without_new_commit(monkeypatch, tmp_path):
    store = devops.DevOpsStore()
    row = {
        "outcome_id": "x", "status": "COMMITTING", "repository_root": str(tmp_path),
        "dirty_snapshot": "[]", "owned_paths": '["v4-test.txt"]',
        "commit_sha": "a" * 40, "commit_at": 123.0,
    }
    monkeypatch.setattr(store, "get", lambda _: row)
    updates = []
    monkeypatch.setattr(store, "update", lambda *args, **kwargs: updates.append((args, kwargs)))
    sha = devops.DevOpsEngine(store).commit_owned("x", ["v4-test.txt"], "test")
    assert sha == "a" * 40
    assert updates[-1][0][1] == "PUSHING"


def test_proven_legacy_owned_baseline_contamination_is_repaired(tmp_path, monkeypatch):
    devops._git(tmp_path, "init", "-b", "feat/test")
    devops._git(tmp_path, "config", "user.email", "test@example.invalid")
    devops._git(tmp_path, "config", "user.name", "Hermes Test")
    (tmp_path / "v4-test.txt").write_text("Hermes V4 DevOps PASS", encoding="utf-8")
    store = devops.DevOpsStore()
    row = {
        "outcome_id": "x", "status": "COMMITTING", "repository_root": str(tmp_path),
        "working_branch": "feat/test", "dirty_snapshot": '["v4-test.txt"]',
        "owned_paths": '["v4-test.txt"]', "implementation_started_at": 1.0,
        "implementation_finished_at": 2.0,
        "validation_results": '[{"name":"artifact:v4-test.txt","passed":true}, {"name":"scoped-worktree","passed":true}]',
    }
    monkeypatch.setattr(store, "get", lambda _: row)
    updates = []
    monkeypatch.setattr(store, "update", lambda *args, **kwargs: updates.append((args, kwargs)))
    assert devops.DevOpsEngine(store)._repair_legacy_baseline(row, tmp_path, {"v4-test.txt"})
    assert updates[-1][1]["dirty_snapshot"] == "[]"
    assert updates[-1][1]["initial_dirty_snapshot"] == "[]"


def test_legacy_contamination_with_unexpected_dirty_path_does_not_repair(tmp_path, monkeypatch):
    devops._git(tmp_path, "init", "-b", "feat/test")
    devops._git(tmp_path, "config", "user.email", "test@example.invalid")
    devops._git(tmp_path, "config", "user.name", "Hermes Test")
    (tmp_path / "v4-test.txt").write_text("Hermes V4 DevOps PASS", encoding="utf-8")
    (tmp_path / "unrelated.txt").write_text("user", encoding="utf-8")
    row = {
        "outcome_id": "x", "status": "COMMITTING", "repository_root": str(tmp_path),
        "working_branch": "feat/test", "dirty_snapshot": '["v4-test.txt"]',
        "owned_paths": '["v4-test.txt"]', "implementation_started_at": 1.0,
        "implementation_finished_at": 2.0,
        "validation_results": '[{"passed":true}]',
    }
    store = devops.DevOpsStore()
    monkeypatch.setattr(store, "get", lambda _: row)
    assert not devops.DevOpsEngine(store)._repair_legacy_baseline(row, tmp_path, {"v4-test.txt"})


def test_dirty_preflight_blocks_without_mutation(monkeypatch):
    store = devops.DevOpsStore()
    row = {"outcome_id": "x", "repository_root": "C:/repo", "remote": "origin"}
    monkeypatch.setattr(store, "get", lambda _: row)
    monkeypatch.setattr(devops, "preflight", lambda *a, **k: devops.Preflight("C:/repo", "main", "url", (" M user.txt",)))
    updated = []
    monkeypatch.setattr(store, "update", lambda *a, **k: updated.append((a, k)))
    with pytest.raises(RuntimeError, match="unrelated"):
        devops.DevOpsEngine(store).bind_and_preflight("x")
    assert updated[-1][0][1] == "BLOCKED"


def test_merge_and_deploy_are_never_implicit():
    engine = devops.DevOpsEngine()
    with pytest.raises(PermissionError):
        engine.merge_after_approval("x")
    with pytest.raises(PermissionError):
        engine.deploy_after_approval("x")


def test_merge_requires_waiting_approval_then_uses_explicit_gh_call(monkeypatch, tmp_path):
    store = devops.DevOpsStore()
    row = {"outcome_id": "x", "status": "WAITING_FOR_APPROVAL", "pr_number": 12, "repository_root": str(tmp_path), "checks_status": "PASS", "mergeability": "MERGEABLE"}
    monkeypatch.setattr(store, "get", lambda _: row)
    calls = []
    monkeypatch.setattr(devops, "_gh", lambda *args, **kwargs: calls.append(args) or "")
    monkeypatch.setattr(store, "update", lambda *args, **kwargs: calls.append(("update", args, kwargs)))
    devops.DevOpsEngine(store).merge_after_approval("x")
    assert calls[0][1:] == ("pr", "merge", "12", "--merge")
    assert any(call[0] == "update" and call[1][1] == "COMPLETED" for call in calls if isinstance(call, tuple) and call and call[0] == "update")


def test_checks_classify_pending_pass_and_fail(monkeypatch, tmp_path):
    store = devops.DevOpsStore()
    row = {"outcome_id": "x", "pr_number": 12, "repository_root": str(tmp_path)}
    monkeypatch.setattr(store, "get", lambda _: row)
    seen = []
    monkeypatch.setattr(store, "update", lambda *a, **k: seen.append(k))
    values = iter((
        "[{\"state\":\"PENDING\"}]", "[{\"state\":\"PENDING\"}]",
        "[{\"state\":\"SUCCESS\"}]", "[{\"state\":\"SUCCESS\"}]",
        "[{\"state\":\"FAILURE\"}]", "[{\"state\":\"FAILURE\"}]",
    ))
    monkeypatch.setattr(devops, "_gh", lambda *a, **k: next(values))
    engine = devops.DevOpsEngine(store)
    assert engine.inspect_checks("x")["status"] == "PENDING"
    assert engine.inspect_checks("x")["status"] == "PASS"
    assert engine.inspect_checks("x")["status"] == "FAIL"


@pytest.mark.parametrize(
    ("all_checks", "required_checks", "expected"),
    [
        ([], [], "NO_CHECKS_REQUIRED"),
        ([{"state": "PENDING"}], [], "OPTIONAL_PENDING"),
        ([{"state": "PENDING"}], [{"state": "PENDING"}], "PENDING"),
        ([{"state": "SUCCESS"}], [{"state": "SUCCESS"}], "PASS"),
        ([{"state": "FAILURE"}], [{"state": "FAILURE"}], "FAIL"),
        ([{"state": "CANCELLED"}], [{"state": "CANCELLED"}], "FAIL"),
    ],
)
def test_check_policy_distinguishes_required_and_optional(monkeypatch, tmp_path, all_checks, required_checks, expected):
    store = devops.DevOpsStore()
    row = {"outcome_id": "x", "pr_number": 1, "repository_root": str(tmp_path)}
    monkeypatch.setattr(store, "get", lambda _: row)
    updates = []
    monkeypatch.setattr(store, "update", lambda *a, **k: updates.append((a, k)))
    values = iter((json.dumps(all_checks), json.dumps(required_checks)))
    monkeypatch.setattr(devops, "_gh", lambda *a, **k: next(values))
    result = devops.DevOpsEngine(store).inspect_checks("x")
    assert result["status"] == expected
    expected_state = "BLOCKED" if expected == "FAIL" else "WAITING_FOR_CHECKS" if expected == "PENDING" else "WAITING_FOR_APPROVAL"
    assert updates[-1][0][1] == expected_state
