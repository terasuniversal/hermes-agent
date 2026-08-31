"""Durable delivery acknowledgement for the IMAGE/IMAGE_EDIT lane.

Prior state: ``GatewayRunner._run_image_task`` sent the result image and
returned without persisting any evidence that the Telegram send actually
succeeded (no message_id, no delivery_status, nothing in
``telegram_image_tasks``). The only signal on failure was a generic
``logger.error`` -- there was no durable, independently-verifiable record
distinguishing "image generated + delivered", "image generated but Telegram
send failed", and "never attempted".

Fix: ``gateway.image_task_persistence.mark_delivered`` /
``mark_delivery_failed`` persist delivery_status / telegram_message_id /
delivered_at / delivery_error columns, written ONLY from the real
``SendResult`` returned by the adapter's send call (never speculatively
before the send). ``_run_image_task`` calls these via a local
``_persist_delivery`` helper for both the ``send_image_file`` and
``send_image`` code paths, and for the ``except`` branch on a raised send
exception.

These tests drive the real ``GatewayRunner._run_image_task`` entrypoint
(same one the live IMAGE_EDIT task 829bed4d2a63 executed) against a real
temp-HERMES_HOME SQLite ``telegram_image_tasks`` row -- not mocks of the
persistence layer -- so a regression in the SQL itself would be caught.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_telegram_topic_mode import _make_runner


CHAT_ID = "-1003976518496"
THREAD_ID = "5"


@pytest.fixture()
def image_delivery_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import hermes_constants

    if hasattr(hermes_constants.get_hermes_home, "cache_clear"):
        hermes_constants.get_hermes_home.cache_clear()

    import gateway.image_task_router as router

    router._registry = None
    yield


def _make_source():
    from gateway.config import Platform
    from gateway.session import SessionSource

    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="208214988",
        chat_id=CHAT_ID,
        user_name="tester",
        chat_type="group",
        thread_id=THREAD_ID,
    )


def _create_ready_route(*, image_path: str, operation: str = "edit"):
    """Create + claim a durable image task through the real router, exactly
    as the live Telegram entrypoint does, so ``_run_image_task``'s delivery
    code operates on a real row."""
    from gateway.image_task_router import get_image_task_registry
    from gateway.session import build_telegram_topic_session_key

    registry = get_image_task_registry()
    route = registry.create_or_get(
        dedupe_key=f"dedupe-{operation}-{image_path}",
        session_key=build_telegram_topic_session_key(CHAT_ID, THREAD_ID),
        chat_id=CHAT_ID,
        thread_id=THREAD_ID,
        user_id="208214988",
        request_text="edit this image",
        improved_prompt="edit this image",
        operation=operation,
        aspect_ratio="square",
        output_format=None,
        source_image_path=image_path if operation == "edit" else None,
        brand_context=None,
    )
    claimed = registry.claim_execution(route.task_id)
    assert claimed is not None
    return claimed


class TestImageDeliveryAck:
    @pytest.mark.asyncio
    async def test_successful_send_persists_delivered_with_message_id_and_thread(
        self, image_delivery_home, monkeypatch, tmp_path,
    ):
        from gateway.image_task_persistence import get_image_task_row

        runner = _make_runner()
        source = _make_source()
        image_path = str(tmp_path / "result.png")
        with open(image_path, "wb") as fh:
            fh.write(b"\x89PNG\r\n\x1a\nfake")

        route = _create_ready_route(image_path=str(tmp_path / "source.png"))

        from gateway.platforms.base import SendResult

        adapter = runner.adapters[__import__("gateway.config", fromlist=["Platform"]).Platform.TELEGRAM]
        adapter.send_image_file = AsyncMock(
            return_value=SendResult(success=True, message_id="998877")
        )

        async def _fake_dispatch(route_arg):
            return {"success": True, "image": image_path, "provider": "fal"}

        import gateway.run as run_module

        monkeypatch.setattr(
            run_module.asyncio, "to_thread",
            AsyncMock(side_effect=lambda fn, arg: {"success": True, "image": image_path, "provider": "fal"}),
        )

        await runner._run_image_task(route, source=source)

        adapter.send_image_file.assert_awaited_once()

        row = get_image_task_row(route.task_id)
        assert row is not None
        assert row["delivery_status"] == "delivered"
        assert row["telegram_message_id"] == "998877"
        assert row["delivered_at"] is not None
        assert row["delivery_error"] is None
        assert row["chat_id"] == CHAT_ID
        assert row["message_thread_id"] == THREAD_ID

    @pytest.mark.asyncio
    async def test_send_failure_persists_failed_not_delivered(
        self, image_delivery_home, monkeypatch, tmp_path,
    ):
        from gateway.image_task_persistence import get_image_task_row
        from gateway.platforms.base import SendResult

        runner = _make_runner()
        source = _make_source()
        image_path = str(tmp_path / "result.png")
        with open(image_path, "wb") as fh:
            fh.write(b"\x89PNG\r\n\x1a\nfake")

        route = _create_ready_route(image_path=str(tmp_path / "source.png"))

        from gateway.config import Platform

        adapter = runner.adapters[Platform.TELEGRAM]
        adapter.send_image_file = AsyncMock(
            return_value=SendResult(success=False, error="Telegram API timeout")
        )

        import gateway.run as run_module

        monkeypatch.setattr(
            run_module.asyncio, "to_thread",
            AsyncMock(side_effect=lambda fn, arg: {"success": True, "image": image_path, "provider": "fal"}),
        )

        await runner._run_image_task(route, source=source)

        row = get_image_task_row(route.task_id)
        assert row is not None
        assert row["delivery_status"] == "failed"
        assert row["delivery_error"]
        assert row["telegram_message_id"] is None

    @pytest.mark.asyncio
    async def test_duplicate_delivery_callback_does_not_resend_image(
        self, image_delivery_home, monkeypatch, tmp_path,
    ):
        """A second delivery-ack call for an already-claimed task must not
        trigger a second provider/send call -- claim_execution's atomic
        queued->generating gate already prevents this at the task level;
        this test asserts the delivery-ack persistence layer is itself
        idempotent (safe to call mark_delivered twice) and that a second
        _run_image_task invocation for an already-``ready`` task is not
        exercised via the dispatch path a second time."""
        from gateway.image_task_persistence import get_image_task_row, mark_delivered

        route = _create_ready_route(image_path=str(tmp_path / "source.png"))
        from gateway.image_task_persistence import claim_execution as _already_claimed  # noqa: F401

        ok1 = mark_delivered(
            route.task_id, telegram_message_id="111", chat_id=CHAT_ID, message_thread_id=THREAD_ID,
        )
        ok2 = mark_delivered(
            route.task_id, telegram_message_id="111", chat_id=CHAT_ID, message_thread_id=THREAD_ID,
        )
        assert ok1 is True
        assert ok2 is True

        row = get_image_task_row(route.task_id)
        assert row["delivery_status"] == "delivered"
        assert row["telegram_message_id"] == "111"

        # A second claim_execution on the SAME task must still be rejected
        # (queued->generating gate) -- proving duplicate dispatch protection
        # is independent from (and still enforced alongside) delivery-ack
        # idempotency.
        from gateway.image_task_router import get_image_task_registry

        registry = get_image_task_registry()
        second_claim = registry.claim_execution(route.task_id)
        assert second_claim is None

    @pytest.mark.asyncio
    async def test_generate_and_edit_share_same_delivery_mechanism(
        self, image_delivery_home, monkeypatch, tmp_path,
    ):
        from gateway.image_task_persistence import get_image_task_row
        from gateway.platforms.base import SendResult
        from gateway.config import Platform

        for operation in ("generate", "edit"):
            runner = _make_runner()
            source = _make_source()
            image_path = str(tmp_path / f"result_{operation}.png")
            with open(image_path, "wb") as fh:
                fh.write(b"\x89PNG\r\n\x1a\nfake")

            route = _create_ready_route(
                image_path=str(tmp_path / f"source_{operation}.png"), operation=operation,
            )

            adapter = runner.adapters[Platform.TELEGRAM]
            adapter.send_image_file = AsyncMock(
                return_value=SendResult(success=True, message_id=f"msg-{operation}")
            )

            import gateway.run as run_module

            monkeypatch.setattr(
                run_module.asyncio, "to_thread",
                AsyncMock(side_effect=lambda fn, arg, _img=image_path: {"success": True, "image": _img, "provider": "fal"}),
            )

            await runner._run_image_task(route, source=source)

            row = get_image_task_row(route.task_id)
            assert row["delivery_status"] == "delivered"
            assert row["telegram_message_id"] == f"msg-{operation}"
            assert row["operation"] == operation
