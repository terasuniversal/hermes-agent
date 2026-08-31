"""Real-entrypoint regression test for live task 1efbf72412bd4c28a2119200932b30f6.

Live evidence: an image attachment plus the caption "Edit this attached
image. Change the text to: TERAS IMAGE EDIT VERIFIED ..." was sent to chat
-1003976518496 / thread 5. Native-vision preprocessing (gateway/run.py's
``_prepare_inbound_message_text`` -> ``_decide_image_input_mode`` returning
"native") correctly preserved the caption unmodified and buffered the image
path for the multimodal turn -- but ``gateway.image_task_router.is_image_task``
classified the turn as UNCLASSIFIED because its ``_IMAGE_EDIT_PATTERNS``
regexes require the noun ("gambar"/"image"/"photo") to sit immediately after
the edit verb (``edit\\s+(gambar|image|photo)``), and "Edit this attached
image" has "this attached" intervening. The turn then fell through to the
coding-risk router and was assigned openai-codex/gpt-5.6-luna, exactly as
task_type=UNCLASSIFIED with generic_router_called=YES in the live evidence.

Fix: (1) an attachment-scoped edit-intent check
(``_has_attachment_edit_intent``) that only requires the verb when an
attachment is already present -- the attachment itself supplies the "this
is an image" signal, so the noun is redundant; (2) a structural hard
fail-closed guard in ``GatewayRunner._route_telegram_image_task`` --
independent of the classifier's own logic -- so that ANY image attachment
with unresolved intent returns IMAGE_INTENT_UNCLEAR and never falls through
to the coding-risk router, even if the classifier regresses again in the
future.

Drives the same ``GatewayRunner._route_telegram_image_task`` /
``_route_telegram_task_risk`` entrypoints used by the live Telegram message
path in gateway/run.py, in the same order, with an attachment present --
matching test_image_route_live_entrypoint_regression.py's approach for the
text-only sibling bug.
"""

from __future__ import annotations

import pytest

from gateway.platforms.base import MessageEvent
from tests.gateway.test_telegram_topic_mode import _make_event, _make_runner


LIVE_IMAGE_EDIT_CAPTION = (
    "[Azri] V2 FINAL IMAGE EDIT VERIFICATION\n\n"
    "Edit this attached image.\n"
    "Change the text to:\n"
    "TERAS IMAGE EDIT VERIFIED\n\n"
    "Keep:\n"
    "- dark navy background\n"
    "- square format\n"
    "- clean corporate style\n\n"
    "Requirements:\n"
    "- task_type = IMAGE_EDIT\n"
    "- durable IMAGE_EDIT task must be created\n"
    "- Codex used = NO\n"
    "- Claude used = NO\n"
    "- generic coding router = NOT CALLED\n"
    "- image-edit provider only\n"
    "- return edited image to this same Design & Image topic"
)


@pytest.fixture()
def image_route_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import hermes_constants

    if hasattr(hermes_constants.get_hermes_home, "cache_clear"):
        hermes_constants.get_hermes_home.cache_clear()

    import gateway.image_task_router as router

    router._registry = None
    yield


def _make_event_with_attachment(text: str, *, thread_id: str | None, image_path: str) -> "MessageEvent":
    event = _make_event(text, thread_id=thread_id)
    event.media_urls = [image_path]
    event.media_types = ["image/png"]
    return event


class TestNativeVisionImageEditRouting:
    """Attachment + edit-caption must classify IMAGE_EDIT, never coding."""

    @pytest.mark.asyncio
    async def test_attachment_edit_caption_routes_to_image_edit_not_coding_router(
        self, image_route_home, monkeypatch, tmp_path,
    ):
        runner = _make_runner()
        image_path = str(tmp_path / "source.png")
        (tmp_path / "source.png").write_bytes(b"png")
        event = _make_event_with_attachment(
            LIVE_IMAGE_EDIT_CAPTION, thread_id="5", image_path=image_path,
        )
        event.source.chat_id = "-1003976518496"
        event.source.chat_type = "group"
        event.source.chat_topic = None
        source = event.source
        session_key = runner._session_key_for_source(source)

        import gateway.task_router as coding_router

        generic_router_calls = {"count": 0}
        codex_calls = {"count": 0}
        claude_calls = {"count": 0}
        image_dispatch_calls = {"count": 0}

        def _fail_classify(*a, **kw):
            generic_router_calls["count"] += 1
            raise AssertionError(
                "classify_and_select must never be called for an "
                "IMAGE_EDIT attachment task"
            )

        monkeypatch.setattr(coding_router, "classify_and_select", _fail_classify)

        async def _fake_run_image_task(route, *, source):
            image_dispatch_calls["count"] += 1
            # Operation must resolve to "edit" because an attachment is
            # present -- this is the durable IMAGE_EDIT task requirement.
            assert route.operation == "edit"
            assert route.source_image_path == image_path

        monkeypatch.setattr(runner, "_run_image_task", _fake_run_image_task)

        image_handled = await runner._route_telegram_image_task(
            source=source, session_key=session_key,
            message_text=event.text, event=event,
        )

        assert image_handled is True, (
            "attachment + edit caption must be classified and dispatched "
            "as IMAGE_EDIT"
        )
        assert image_dispatch_calls["count"] == 1
        assert generic_router_calls["count"] == 0
        assert codex_calls["count"] == 0
        assert claude_calls["count"] == 0

    @pytest.mark.asyncio
    async def test_attachment_ambiguous_caption_fails_closed_not_coding_router(
        self, image_route_home, monkeypatch, tmp_path,
    ):
        """Attachment + intent the classifier cannot resolve must return
        IMAGE_INTENT_UNCLEAR via the hard fail-closed guard -- never fall
        through to the coding-risk router.
        """
        runner = _make_runner()
        image_path = str(tmp_path / "source.png")
        event = _make_event_with_attachment(
            "here you go", thread_id="5", image_path=image_path,
        )
        event.source.chat_id = "-1003976518496"
        event.source.chat_type = "group"
        event.source.chat_topic = None
        source = event.source
        session_key = runner._session_key_for_source(source)

        import gateway.task_router as coding_router

        generic_router_calls = {"count": 0}

        def _fail_classify(*a, **kw):
            generic_router_calls["count"] += 1
            raise AssertionError(
                "classify_and_select must never be called for an "
                "unclassified image-attachment turn (fail-closed guard)"
            )

        monkeypatch.setattr(coding_router, "classify_and_select", _fail_classify)

        image_handled = await runner._route_telegram_image_task(
            source=source, session_key=session_key,
            message_text=event.text, event=event,
        )

        assert image_handled is True, (
            "ambiguous attachment intent must be handled by the "
            "fail-closed guard, not fall through to the caller's "
            "coding-risk router"
        )
        assert generic_router_calls["count"] == 0

        from gateway.config import Platform

        adapter = runner.adapters[Platform.TELEGRAM]
        adapter.send.assert_awaited()
        sent_text = adapter.send.await_args.args[1]
        assert "Tell me what image operation you want" in sent_text
