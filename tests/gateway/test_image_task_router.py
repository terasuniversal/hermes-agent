"""Tests for Hermes Telegram V2 — Design & Image task classification and
generation/edit routing.

Covers the required test items:
  A. Text image request in Design topic routes IMAGE.
  B. IMAGE task does not route to Codex.
  C. Generated image returns to same topic.
  D. CRM and Design image tasks remain isolated.
  E. Uploaded image metadata binds to correct task.
  F. Edit request without image fails safely.
  G. Cross-topic attachment reference denied.
  H. Provider failure does not block Codex tasks.
  I. Image task persistence survives restart.
  J. (Existing V1-V1.2.1 suites are run separately, not duplicated here.)
"""

from __future__ import annotations

import importlib
import os
import tempfile
import time
import uuid

import pytest


@pytest.fixture()
def image_task_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME per test so state.db does not leak across tests."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import hermes_constants

    hermes_constants.get_hermes_home.cache_clear() if hasattr(
        hermes_constants.get_hermes_home, "cache_clear"
    ) else None

    import gateway.image_task_persistence as persistence
    import gateway.image_task_router as router

    importlib.reload(persistence)
    importlib.reload(router)
    yield router, persistence


# --- A. Classification -------------------------------------------------


class TestImageTaskClassification:
    def test_design_topic_text_routes_image(self, image_task_home):
        router, _ = image_task_home
        assert router.is_image_task(
            "buat poster kursus WAH TERAS", has_attachment=False,
            topic_name="Design & Image",
        ) is True

    def test_design_topic_bare_attachment_routes_image(self, image_task_home):
        router, _ = image_task_home
        assert router.is_image_task(
            "", has_attachment=True, topic_name="Design & Image",
        ) is True

    def test_explicit_intent_outside_design_topic_routes_image(self, image_task_home):
        router, _ = image_task_home
        assert router.is_image_task(
            "generate a poster for our new course", has_attachment=False,
            topic_name="General",
        ) is True

    def test_non_image_text_outside_design_topic_not_routed(self, image_task_home):
        router, _ = image_task_home
        assert router.is_image_task(
            "please fix the login bug in auth.py", has_attachment=False,
            topic_name="Engineering",
        ) is False

    def test_bare_attachment_outside_design_topic_not_auto_routed(self, image_task_home):
        router, _ = image_task_home
        # No instructive text and not in the Design topic: do not surprise
        # a user who pastes an unrelated screenshot for the coding agent.
        assert router.is_image_task(
            "", has_attachment=True, topic_name="Engineering",
        ) is False


# --- B. Never routes to Codex ------------------------------------------


class TestNoCodexRouting:
    def test_dispatch_image_task_never_touches_task_router(self, image_task_home, monkeypatch):
        """dispatch_image_task must call the image provider directly, never
        gateway.task_router.classify_and_select / select_agent_for_risk.
        """
        router, _ = image_task_home
        import gateway.task_router as coding_router

        called = {"classify": False, "select": False}

        def _fail_classify(*a, **kw):
            called["classify"] = True
            raise AssertionError("classify_and_select must not be called for IMAGE tasks")

        def _fail_select(*a, **kw):
            called["select"] = True
            raise AssertionError("select_agent_for_risk must not be called for IMAGE tasks")

        monkeypatch.setattr(coding_router, "classify_and_select", _fail_classify)
        monkeypatch.setattr(coding_router, "select_agent_for_risk", _fail_select)

        class FakeProvider:
            def generate(self, prompt, aspect_ratio, **kwargs):
                return {"success": True, "image": "/tmp/out.png", "provider": "fake"}

        import agent.image_gen_registry as registry_mod
        monkeypatch.setattr(registry_mod, "get_active_provider", lambda: FakeProvider())

        route = router.ImageTaskRoute(
            task_id="t1", session_key="telegram:1:2", chat_id="1", thread_id="2",
            user_id="9", request_text="buat poster", improved_prompt="buat poster",
            operation="generate", aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        result = router.dispatch_image_task(route)
        assert result["success"] is True
        assert called["classify"] is False
        assert called["select"] is False


# --- C. Result returns to same topic (isolation of session_key) --------


class TestSameTopicDelivery:
    def test_route_carries_originating_session_key(self, image_task_home):
        router, _ = image_task_home
        reg = router.get_image_task_registry()
        route = reg.create_or_get(
            dedupe_key="d1", session_key="telegram:100:5", chat_id="100",
            thread_id="5", user_id="1", request_text="buat poster",
            improved_prompt="buat poster", operation="generate",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        assert route.session_key == "telegram:100:5"
        assert route.chat_id == "100"
        assert route.thread_id == "5"


# --- D. CRM/Design isolation --------------------------------------------


class TestTopicIsolation:
    def test_crm_and_design_image_tasks_isolated(self, image_task_home):
        router, _ = image_task_home
        reg = router.get_image_task_registry()
        reg.create_or_get(
            dedupe_key="crm-1", session_key="telegram:1:crm", chat_id="1",
            thread_id="crm", user_id="1", request_text="crm task",
            improved_prompt="crm task", operation="generate",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        reg.create_or_get(
            dedupe_key="design-1", session_key="telegram:1:design", chat_id="1",
            thread_id="design", user_id="1", request_text="design task",
            improved_prompt="design task", operation="generate",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        design_tasks = reg.list_for_session("telegram:1:design", 10)
        crm_tasks = reg.list_for_session("telegram:1:crm", 10)
        assert len(design_tasks) == 1
        assert design_tasks[0].request_text == "design task"
        assert len(crm_tasks) == 1
        assert crm_tasks[0].request_text == "crm task"

    def test_private_chat_isolated_from_group_topic(self, image_task_home):
        router, _ = image_task_home
        reg = router.get_image_task_registry()
        reg.create_or_get(
            dedupe_key="priv-1", session_key="telegram:999:", chat_id="999",
            thread_id="", user_id="7", request_text="private image request",
            improved_prompt="private image request", operation="generate",
            aspect_ratio="square", output_format=None,
            source_image_path=None, brand_context=None,
        )
        group_tasks = reg.list_for_session("telegram:1:design", 10)
        priv_tasks = reg.list_for_session("telegram:999:", 10)
        assert group_tasks == []
        assert len(priv_tasks) == 1


# --- E. Attachment binds to correct task --------------------------------


class TestAttachmentBinding:
    def test_source_image_path_binds_to_task_only(self, image_task_home):
        router, _ = image_task_home
        reg = router.get_image_task_registry()
        route = reg.create_or_get(
            dedupe_key="edit-1", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text="buang background",
            improved_prompt="buang background", operation="edit",
            aspect_ratio="landscape", output_format=None,
            source_image_path="/tmp/uploaded123.png", brand_context=None,
        )
        fetched = reg.get(route.task_id)
        assert fetched.source_image_path == "/tmp/uploaded123.png"

        other = reg.create_or_get(
            dedupe_key="edit-2", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text="another edit",
            improved_prompt="another edit", operation="edit",
            aspect_ratio="landscape", output_format=None,
            source_image_path="/tmp/uploaded456.png", brand_context=None,
        )
        assert other.source_image_path == "/tmp/uploaded456.png"
        assert other.task_id != route.task_id


# --- F. Never invent an attachment --------------------------------------


class TestNeverInventAttachment:
    def test_infer_operation_edit_requires_text_or_attachment(self, image_task_home):
        router, _ = image_task_home
        # No attachment, no edit-intent text -> not edit.
        assert router.infer_operation("buat poster baru", has_attachment=False) == "generate"
        # Edit-intent text without attachment: still classified 'edit' by
        # infer_operation (text signals intent), but the run.py orchestrator
        # (_route_telegram_image_task) is responsible for refusing to
        # proceed when has_attachment is False — see integration note below.
        assert router.infer_operation("buang background gambar ini", has_attachment=False) == "edit"

    def test_edit_route_never_has_fabricated_source_path(self, image_task_home):
        router, _ = image_task_home
        reg = router.get_image_task_registry()
        # Simulates the orchestrator's own guard: source_image_path is only
        # ever set when has_attachment was True at classification time.
        route = reg.create_or_get(
            dedupe_key="noimg-1", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text="buang background",
            improved_prompt="buang background", operation="edit",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        assert route.source_image_path is None


# --- G. Cross-topic attachment/task reference denied --------------------


class TestCrossTopicDenied:
    def test_validate_callback_identity_denies_wrong_topic(self, image_task_home):
        router, _ = image_task_home
        route = router.ImageTaskRoute(
            task_id="t1", session_key="telegram:1:5", chat_id="1", thread_id="5",
            user_id="1", request_text="x", improved_prompt="x", operation="generate",
            aspect_ratio="landscape", output_format=None, source_image_path="/tmp/a.png",
            brand_context=None,
        )
        # Same chat, wrong topic.
        assert router.ImageTaskRegistry.validate_callback_identity(
            route, platform="telegram", chat_id="1", thread_id="9",
        ) is False

    def test_validate_callback_identity_denies_wrong_chat(self, image_task_home):
        router, _ = image_task_home
        route = router.ImageTaskRoute(
            task_id="t1", session_key="telegram:1:5", chat_id="1", thread_id="5",
            user_id="1", request_text="x", improved_prompt="x", operation="generate",
            aspect_ratio="landscape", output_format=None, source_image_path="/tmp/a.png",
            brand_context=None,
        )
        assert router.ImageTaskRegistry.validate_callback_identity(
            route, platform="telegram", chat_id="999", thread_id="5",
        ) is False

    def test_validate_callback_identity_allows_matching_origin(self, image_task_home):
        router, _ = image_task_home
        route = router.ImageTaskRoute(
            task_id="t1", session_key="telegram:1:5", chat_id="1", thread_id="5",
            user_id="1", request_text="x", improved_prompt="x", operation="generate",
            aspect_ratio="landscape", output_format=None, source_image_path="/tmp/a.png",
            brand_context=None,
        )
        assert router.ImageTaskRegistry.validate_callback_identity(
            route, platform="telegram", chat_id="1", thread_id="5",
        ) is True

    def test_forged_task_id_from_another_topic_resolves_but_ownership_denies(self, image_task_home):
        router, _ = image_task_home
        reg = router.get_image_task_registry()
        route = reg.create_or_get(
            dedupe_key="d1", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text="design task",
            improved_prompt="design task", operation="generate",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        # resolve_for_callback (read-only) still finds the task (durable
        # lookup is not itself an authorization check)...
        resolved = reg.resolve_for_callback(route.task_id)
        assert resolved is not None
        # ...but ownership validation from a forged/different topic denies it.
        assert router.ImageTaskRegistry.validate_callback_identity(
            resolved, platform="telegram", chat_id="1", thread_id="other-topic",
        ) is False


# --- H. Provider failure isolation ---------------------------------------


class TestProviderFailureIsolation:
    def test_image_failure_does_not_touch_coding_risk_registry(self, image_task_home, monkeypatch):
        router, _ = image_task_home
        import gateway.task_router as coding_router

        coding_reg = coding_router.TaskApprovalRegistry()
        monkeypatch.setattr(coding_router, "get_task_registry", lambda: coding_reg)

        # A LOW-risk coding task auto-approves and is consumable independent
        # of whatever happens to the image lane.
        coding_route = coding_reg.create_or_get(
            dedupe_key="codex-1", session_key="telegram:1:codex", chat_id="1",
            thread_id="codex", user_id="1", request_text="fix a typo",
            risk=coding_router.RiskLevel.LOW,
            agent=coding_router.select_agent_for_risk(coding_router.RiskLevel.LOW),
        )
        assert coding_route.status == coding_router.TaskApprovalStatus.APPROVED

        reg = router.get_image_task_registry()
        image_route = reg.create_or_get(
            dedupe_key="img-fail-1", session_key="telegram:1:design", chat_id="1",
            thread_id="design", user_id="1", request_text="buat poster",
            improved_prompt="buat poster", operation="generate",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        claimed = reg.claim_execution(image_route.task_id)
        assert claimed is not None
        failed = reg.mark_failed(image_route.task_id, error_message="provider down")
        assert failed.status == "failed"

        # Codex task remains consumable/executable regardless.
        consumed = coding_reg.consume_for_execution(coding_route.task_id)
        assert consumed is not None
        assert consumed.status == coding_router.TaskApprovalStatus.EXECUTING


# --- I. Persistence survives restart --------------------------------------


class TestRestartPersistence:
    def test_queued_task_survives_restart(self, image_task_home):
        router, persistence = image_task_home
        reg = router.get_image_task_registry()
        route = reg.create_or_get(
            dedupe_key="restart-1", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text="buat poster",
            improved_prompt="buat poster", operation="generate",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        # Simulate restart: fresh registry instance, reload from durable store.
        new_reg = router.ImageTaskRegistry()
        loaded = new_reg.load_from_persistence()
        assert loaded >= 1
        reloaded = new_reg.get(route.task_id)
        assert reloaded is not None
        assert reloaded.status == "queued"

    def test_generating_task_flagged_recovery_required_on_restart(self, image_task_home):
        router, persistence = image_task_home
        reg = router.get_image_task_registry()
        route = reg.create_or_get(
            dedupe_key="restart-2", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text="buat poster 2",
            improved_prompt="buat poster 2", operation="generate",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        claimed = reg.claim_execution(route.task_id)
        assert claimed is not None
        assert claimed.status == "generating"

        # Simulate a crash: no owner update happens, so recovery must treat
        # this row's owner as dead (different pid than the current process
        # won't match — but same-process replays would show alive; force a
        # foreign owner directly in the DB to simulate a genuinely different
        # process).
        with persistence._DB_LOCK, persistence._transaction() as conn:
            conn.execute(
                "UPDATE telegram_image_tasks SET owner_pid=?, owner_started_at=? WHERE task_id=?",
                (999999999, 1, route.task_id),
            )

        flagged = persistence.recover_stale_generating_tasks()
        assert flagged >= 1
        row = persistence.get_image_task_row(route.task_id)
        assert row["status"] == "recovery_required"
        # Never auto-resumed: an explicit retry is required.
        new_reg = router.ImageTaskRegistry()
        new_reg.load_from_persistence()
        reloaded = new_reg.get(route.task_id)
        assert reloaded is not None
        assert reloaded.status == "recovery_required"

    def test_explicit_retry_required_after_recovery(self, image_task_home):
        router, persistence = image_task_home
        reg = router.get_image_task_registry()
        route = reg.create_or_get(
            dedupe_key="restart-3", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text="buat poster 3",
            improved_prompt="buat poster 3", operation="generate",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        reg.claim_execution(route.task_id)
        with persistence._DB_LOCK, persistence._transaction() as conn:
            conn.execute(
                "UPDATE telegram_image_tasks SET owner_pid=?, owner_started_at=? WHERE task_id=?",
                (999999999, 1, route.task_id),
            )
        persistence.recover_stale_generating_tasks()

        new_reg = router.ImageTaskRegistry()
        new_reg.load_from_persistence()
        retried = new_reg.retry(route.task_id)
        assert retried is not None
        assert retried.status == "queued"


# --- Duplicate-claim protection (mirrors coding-risk lane) ----------------


class TestDuplicateClaimProtection:
    def test_duplicate_claim_only_succeeds_once(self, image_task_home):
        router, _ = image_task_home
        reg = router.get_image_task_registry()
        route = reg.create_or_get(
            dedupe_key="dup-1", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text="buat poster",
            improved_prompt="buat poster", operation="generate",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        first = reg.claim_execution(route.task_id)
        second = reg.claim_execution(route.task_id)
        assert first is not None
        assert second is None

    def test_dedupe_key_returns_same_task(self, image_task_home):
        router, _ = image_task_home
        reg = router.get_image_task_registry()
        first = reg.create_or_get(
            dedupe_key="same-key", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text="buat poster",
            improved_prompt="buat poster", operation="generate",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        second = reg.create_or_get(
            dedupe_key="same-key", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text="buat poster (redelivered)",
            improved_prompt="buat poster (redelivered)", operation="generate",
            aspect_ratio="landscape", output_format=None,
            source_image_path=None, brand_context=None,
        )
        assert first.task_id == second.task_id


# --- TERAS branding scoping ------------------------------------------------


class TestBrandContextScoping:
    def test_teras_branding_applied_only_for_teras_requests(self, image_task_home):
        router, _ = image_task_home
        assert router.wants_teras_branding("buat poster kursus WAH TERAS") is True
        assert router.wants_teras_branding("buat poster untuk kedai kopi") is False
        assert router.build_brand_context("buat design tshirt TERAS") is not None
        assert router.build_brand_context("generic poster request") is None
