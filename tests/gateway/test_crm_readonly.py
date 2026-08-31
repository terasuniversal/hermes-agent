import asyncio
from types import SimpleNamespace

import pytest

from gateway.crm_readonly import CRMReadOnly, MODULES
from gateway.project_memory import ProjectMemoryStore


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.project_memory.get_hermes_home", lambda: tmp_path / "home")
    monkeypatch.setattr("gateway.crm_readonly.get_hermes_home", lambda: tmp_path / "home")
    return tmp_path


def test_explicit_crm_registration_and_module_inventory(home):
    root = home / "crm"
    root.mkdir()
    project = CRMReadOnly().register("TERAS CRM", str(root))
    assert project["project_type"] == "crm"
    assert project["workspace_root"] == str(root.resolve())
    assert len(CRMReadOnly().modules(project["project_id"])) == len(MODULES)


def test_status_and_targeted_module_audit_are_read_only(home):
    root = home / "crm"
    root.mkdir()
    (root / "sales_leads.py").write_text("# read only fixture", encoding="utf-8")
    project = CRMReadOnly().register("TERAS CRM", str(root))
    before = sorted(p.name for p in root.iterdir())
    report = CRMReadOnly().audit(project["project_id"], "Sales")
    assert report["overall"] == "HEALTHY"
    assert report["modules"][0]["status"] == "VERIFIED"
    assert report["metrics"]["full_repo_scan_avoided"] is True
    assert report["metrics"]["targeted_files"] >= 1
    assert sorted(p.name for p in root.iterdir()) == before


def test_module_audit_report_is_scoped(home):
    root = home / "crm"
    root.mkdir()
    (root / "sales_leads.py").write_text("# read only fixture", encoding="utf-8")
    project = CRMReadOnly().register("TERAS CRM", str(root))
    report = CRMReadOnly().audit(project["project_id"], "Sales")
    from gateway.crm_readonly import format_report

    rendered = format_report(report, title="Sales audit")
    assert rendered.startswith("Sales audit\nOverall: HEALTHY")
    assert "CRM TERAS\nOverall: HEALTHY" not in rendered


def test_missing_root_fails_closed_without_fallback(home):
    project = ProjectMemoryStore().create("TERAS CRM", str(home / "missing"), project_type="crm")
    with pytest.raises(FileNotFoundError):
        CRMReadOnly().audit(project["project_id"])


def test_mutation_requests_are_rejected():
    assert "read-only" in CRMReadOnly().mutation_message()


@pytest.mark.parametrize("verb", ["migrate database", "fix sales", "update staff role", "deploy", "commit changes"])
def test_mutation_verbs_have_single_read_only_response(verb):
    assert CRMReadOnly().mutation_message() == "V6.0 CRM mode is read-only. Create an Outcome/DevOps task for implementation."


def test_project_local_crm_binding_survives_restart(home):
    root = home / "crm"
    root.mkdir()
    project = CRMReadOnly().register("TERAS CRM", str(root))
    ProjectMemoryStore().switch("telegram:crm", "TERAS CRM")
    reopened = CRMReadOnly()
    assert reopened.selected("telegram:crm")["project_id"] == project["project_id"]


def test_telegram_handler_requires_explicit_registration(home):
    from gateway.run import GatewayRunner
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._session_key_for_source = lambda _: "telegram:none"
    event = SimpleNamespace(source=SimpleNamespace(chat_id="1", user_id="u", thread_id=""), get_command_args=lambda: "status")
    result = asyncio.run(runner._handle_crm_command(event))
    assert "not registered" in result
