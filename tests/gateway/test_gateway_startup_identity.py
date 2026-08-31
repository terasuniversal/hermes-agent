"""Durable identity recorded by detached Windows gateway starts."""

import os


def test_gateway_pid_record_contains_startup_identity(monkeypatch):
    from gateway import status

    monkeypatch.setenv("HERMES_GATEWAY_SOURCE_ROOT", r"C:\Hermes\hermes-agent")
    monkeypatch.setenv("HERMES_GATEWAY_SOURCE_BRANCH", "main")
    monkeypatch.setenv("HERMES_GATEWAY_SOURCE_COMMIT", "abc123")
    monkeypatch.setenv("HERMES_GATEWAY_SOURCE_DIRTY", "0")

    record = status._build_pid_record()

    assert record["source_root"] == r"C:\Hermes\hermes-agent"
    assert record["source_branch"] == "main"
    assert record["source_commit"] == "abc123"
    assert record["source_dirty"] == "0"
    assert record["python_executable"] == os.sys.executable
    assert record["pid"] == os.getpid()
    assert record["parent_pid"] == os.getppid()
