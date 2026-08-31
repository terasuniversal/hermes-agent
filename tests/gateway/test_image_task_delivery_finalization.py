"""End-to-end-ish Telegram IMAGE delivery and artifact regressions."""

from types import SimpleNamespace

import pytest

from gateway.config import Platform
from tests.gateway.test_telegram_topic_mode import _make_event, _make_runner


@pytest.fixture()
def image_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import hermes_constants

    if hasattr(hermes_constants.get_hermes_home, "cache_clear"):
        hermes_constants.get_hermes_home.cache_clear()
    import gateway.image_task_persistence as persistence
    import gateway.image_task_router as router

    router._registry = None
    yield router, persistence


def _route(router, *, source_path=None):
    return router.get_image_task_registry().create_or_get(
        dedupe_key=None,
        session_key="telegram:208214988:5",
        chat_id="208214988",
        thread_id="5",
        user_id="208214988",
        request_text="generate a poster",
        improved_prompt="generate a poster",
        operation="edit" if source_path else "generate",
        aspect_ratio="landscape",
        output_format=None,
        source_image_path=source_path,
        brand_context=None,
    )


@pytest.mark.asyncio
async def test_generate_success_persists_and_delivers_once(image_runtime, monkeypatch, tmp_path):
    router, persistence = image_runtime
    runner = _make_runner()
    output = tmp_path / "generated.png"
    output.write_bytes(b"png")
    adapter = runner.adapters[Platform.TELEGRAM]
    adapter.send_image_file.return_value = SimpleNamespace(success=True, message_id="42")
    route = _route(router)
    claimed = router.get_image_task_registry().claim_execution(route.task_id)

    monkeypatch.setattr(
        "gateway.image_task_router.dispatch_image_task",
        lambda _route: {"success": True, "image": str(output), "provider": "fal"},
    )
    await runner._run_image_task(claimed, source=_make_event("x", thread_id="5").source)

    row = persistence.get_image_task_row(route.task_id)
    assert row["status"] == "ready"
    assert row["result_image_path"] == str(output)
    assert row["provider"] == "fal"
    assert row["delivery_status"] == "delivered"
    assert row["delivery_attempts"] == 1
    adapter.send_image_file.assert_awaited_once()


def test_edit_dispatch_passes_persisted_source_to_image_provider(image_runtime, monkeypatch, tmp_path):
    router, _ = image_runtime
    source = tmp_path / "source.png"
    source.write_bytes(b"png")
    captured = {}

    class FakeProvider:
        def generate(self, prompt, aspect_ratio, **kwargs):
            captured.update(kwargs)
            return {"success": True, "image": str(tmp_path / "edited.png"), "provider": "fal"}

    monkeypatch.setattr("agent.image_gen_registry.get_active_provider", lambda: FakeProvider())
    route = _route(router, source_path=str(source))
    result = router.dispatch_image_task(route)
    assert result["success"] is True
    assert captured["image_url"] == str(source)


@pytest.mark.asyncio
async def test_delivery_failure_is_durable_and_not_automatically_retried(image_runtime, monkeypatch, tmp_path):
    router, persistence = image_runtime
    runner = _make_runner()
    output = tmp_path / "generated.png"
    output.write_bytes(b"png")
    adapter = runner.adapters[Platform.TELEGRAM]
    adapter.send_image_file.return_value = SimpleNamespace(success=False, error="telegram unavailable")
    route = _route(router)
    claimed = router.get_image_task_registry().claim_execution(route.task_id)
    monkeypatch.setattr(
        "gateway.image_task_router.dispatch_image_task",
        lambda _route: {"success": True, "image": str(output), "provider": "fal"},
    )

    await runner._run_image_task(claimed, source=_make_event("x", thread_id="5").source)
    row = persistence.get_image_task_row(route.task_id)
    assert row["delivery_status"] == "failed"
    assert row["delivery_attempts"] == 1
    assert persistence.claim_delivery(route.task_id) is False
    adapter.send_image_file.assert_awaited_once()


@pytest.mark.asyncio
async def test_duplicate_delivery_claim_cannot_send_completed_image_twice(image_runtime, tmp_path):
    router, persistence = image_runtime
    route = _route(router)
    output = tmp_path / "generated.png"
    output.write_bytes(b"png")
    claimed = router.get_image_task_registry().claim_execution(route.task_id)
    assert claimed is not None
    assert persistence.mark_ready(route.task_id, result_image_path=str(output), provider="fal")
    assert persistence.claim_delivery(route.task_id) is True
    assert persistence.mark_delivered(
        route.task_id, telegram_message_id="42", chat_id=route.chat_id,
        message_thread_id=route.thread_id,
    )
    assert persistence.claim_delivery(route.task_id) is False


def test_restart_does_not_reload_delivered_image_for_resend(image_runtime, tmp_path):
    router, persistence = image_runtime
    route = _route(router)
    output = tmp_path / "generated.png"
    output.write_bytes(b"png")
    registry = router.get_image_task_registry()
    assert registry.claim_execution(route.task_id) is not None
    assert persistence.mark_ready(route.task_id, result_image_path=str(output), provider="fal")
    assert persistence.claim_delivery(route.task_id) is True
    assert persistence.mark_delivered(
        route.task_id, telegram_message_id="42", chat_id=route.chat_id,
        message_thread_id=route.thread_id,
    )
    fresh_registry = router.ImageTaskRegistry()
    assert fresh_registry.load_from_persistence() == 0
    assert fresh_registry.get(route.task_id) is None


@pytest.mark.asyncio
async def test_missing_edit_source_fails_durably_without_provider_call(image_runtime, monkeypatch, tmp_path):
    router, persistence = image_runtime
    runner = _make_runner()
    event = _make_event("Edit this attached image", thread_id="5")
    event.media_urls = [str(tmp_path / "missing.png")]
    event.media_types = ["image/png"]
    provider_calls = {"count": 0}

    async def _must_not_run(*args, **kwargs):
        provider_calls["count"] += 1

    monkeypatch.setattr(runner, "_run_image_task", _must_not_run)
    assert await runner._route_telegram_image_task(
        source=event.source,
        session_key=runner._session_key_for_source(event.source),
        message_text=event.text,
        event=event,
    ) is True
    rows = persistence.list_image_tasks_for_session("telegram:208214988:5")
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"
    assert "source image is unavailable" in rows[0]["error_message"]
    assert provider_calls["count"] == 0
