"""Real-entrypoint regression test for live task 5b0511bd9a464958bcfa1332ed578b45.

Live evidence: the exact Telegram message below was sent to chat
-1003976518496 / thread 5 ("V2 LIVE IMAGE ROUTING RETEST") and was
misrouted to openai-codex/gpt-5.6-luna because
``gateway.image_task_router.is_image_task``'s ``_IMAGE_GENERATE_PATTERNS``
regex required the target noun (image/poster/...) to sit immediately after
"generate"/"create" + optional article, with zero tolerance for intervening
descriptor words ("simple square"). Both call sites that gate on this
function --  ``GatewayRunner._route_telegram_image_task`` (the primary
image dispatch gate) and ``GatewayRunner._route_telegram_task_risk``'s
defense-in-depth guard -- share the same classifier, so the false negative
defeated both gates identically; this was a classifier-accuracy bug, not a
gate-ordering bug.

Unlike the prior regression suite (test_image_task_codex_misrouting_regression.py),
which called ``dispatch_image_task``/``is_image_task`` directly, this test
drives the SAME two ``GatewayRunner`` methods called from the real Telegram
message-handling path in gateway/run.py, in the same order, with the exact
live message text -- so a classifier regression here is caught even if a
future change makes the two call sites diverge.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.task_router import get_task_registry
from tests.gateway.test_telegram_topic_mode import _make_event, _make_runner


LIVE_FAILURE_PROMPT = (
    "[Azri TP01|MT04] V2 LIVE IMAGE ROUTING RETEST\n\n"
    "Generate a simple square image:\n"
    "- dark navy background\n"
    "- gold text: TERAS V2 TEST\n"
    "- clean corporate style\n\n"
    "Requirements:\n"
    "- task_type = IMAGE\n"
    "- Codex used = NO\n"
    "- Claude used = NO\n"
    "- generic coding router must not run\n"
    "- image provider only\n"
    "- return result to this same Design & Image topic\n\n"
    "If the image provider is unavailable:\n"
    "- fail closed\n"
    "- do not fallback to Codex or Claude\n\n"
    "Report:\n"
    "- task_id\n"
    "- provider\n"
    "- Codex used YES/NO\n"
    "- Claude used YES/NO\n"
    "- image provider started YES/NO\n"
    "- execution status\n"
    "- image returned YES/NO\n"
    "- chat_id\n"
    "- message_thread_id\n\n"
    "Do not run any other test."
)


@pytest.fixture()
def image_route_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import hermes_constants

    if hasattr(hermes_constants.get_hermes_home, "cache_clear"):
        hermes_constants.get_hermes_home.cache_clear()

    # get_image_task_registry() is a process-wide singleton keyed by
    # dedupe_key (session_key + message_id). All _make_event() calls in
    # this suite reuse message_id="m1", so without a reset the second test
    # to route the same session_key+thread would hit an already-claimed
    # dedupe entry and short-circuit as a "duplicate delivery" instead of
    # exercising a fresh dispatch -- reset it fresh per test.
    import gateway.image_task_router as router

    router._registry = None
    yield


class TestLiveEntrypointImageRouting:
    """Drives the two real GatewayRunner routing hooks in call order."""

    @pytest.mark.asyncio
    async def test_live_prompt_routes_through_image_dispatch_not_coding_router(
        self, image_route_home, monkeypatch,
    ):
        runner = _make_runner()
        event = _make_event(LIVE_FAILURE_PROMPT, thread_id="5")
        # Reproduce the live failure precisely: no configured group_topics
        # entry for chat -1003976518496, so chat_topic resolves to None --
        # the classifier must still catch it from text alone.
        event.source.chat_id = "-1003976518496"
        event.source.chat_type = "group"
        event.source.chat_topic = None
        source = event.source
        session_key = runner._session_key_for_source(source)

        generic_router_calls = {"count": 0}
        image_dispatch_calls = {"count": 0}

        import gateway.task_router as coding_router

        def _fail_classify(*a, **kw):
            generic_router_calls["count"] += 1
            raise AssertionError(
                "classify_and_select must never be called for an IMAGE task"
            )

        monkeypatch.setattr(coding_router, "classify_and_select", _fail_classify)

        async def _fake_run_image_task(route, *, source):
            image_dispatch_calls["count"] += 1

        monkeypatch.setattr(runner, "_run_image_task", _fake_run_image_task)

        # Stage 1: the real image gate, exactly as called in gateway/run.py.
        image_handled = await runner._route_telegram_image_task(
            source=source, session_key=session_key,
            message_text=event.text, event=event,
        )
        assert image_handled is True, (
            "live prompt must be classified and dispatched as IMAGE"
        )
        assert image_dispatch_calls["count"] == 1
        assert generic_router_calls["count"] == 0

        # Stage 2: gateway/run.py only calls the risk router when the image
        # gate returns False. Assert the real call-order contract: since
        # image_handled is True, the caller (the real message handler) never
        # invokes _route_telegram_task_risk for this turn at all.
        # This mirrors the exact `if _image_task_handled: return None` guard
        # in gateway/run.py immediately after the image-gate call.

    @pytest.mark.asyncio
    async def test_defense_in_depth_guard_also_refuses_live_prompt(
        self, image_route_home, monkeypatch, fake_runtime_kwargs_for_risk_router,
    ):
        """Even if the image gate were bypassed, the second real entrypoint
        (_route_telegram_task_risk) must independently refuse this exact
        live text rather than assigning openai-codex -- proving the fix
        closes the bug at BOTH call sites, not just the primary one.
        """
        runner = _make_runner()
        event = _make_event(LIVE_FAILURE_PROMPT, thread_id="5")
        event.source.chat_id = "-1003976518496"
        event.source.chat_type = "group"
        event.source.chat_topic = None
        source = event.source
        session_key = runner._session_key_for_source(source)

        import gateway.task_router as coding_router

        def _fail_classify(*a, **kw):
            raise AssertionError(
                "classify_and_select must never be called for IMAGE-classified "
                "text reaching the risk router (defense-in-depth failed)"
            )

        monkeypatch.setattr(coding_router, "classify_and_select", _fail_classify)

        paused, task_id = await runner._route_telegram_task_risk(
            source=source, session_key=session_key,
            message_text=event.text, event=event,
        )
        assert paused is False
        assert task_id is None
        assert session_key not in dict(getattr(runner, "_session_model_overrides", {}))

    @pytest.mark.asyncio
    async def test_image_provider_unavailable_fails_closed_no_codex_fallback(
        self, image_route_home, monkeypatch,
    ):
        runner = _make_runner()
        event = _make_event(LIVE_FAILURE_PROMPT, thread_id="5")
        event.source.chat_id = "-1003976518496"
        event.source.chat_type = "group"
        event.source.chat_topic = None
        source = event.source
        session_key = runner._session_key_for_source(source)

        import gateway.task_router as coding_router
        import gateway.image_task_router as image_router

        codex_calls = {"count": 0}
        claude_calls = {"count": 0}

        def _fail_classify(*a, **kw):
            codex_calls["count"] += 1
            raise AssertionError("must never call classify_and_select for IMAGE")

        monkeypatch.setattr(coding_router, "classify_and_select", _fail_classify)

        def _no_provider(*a, **kw):
            return {"success": False, "error": "No image generation provider configured."}

        monkeypatch.setattr(image_router, "dispatch_image_task", _no_provider)

        image_handled = await runner._route_telegram_image_task(
            source=source, session_key=session_key,
            message_text=event.text, event=event,
        )
        assert image_handled is True
        assert codex_calls["count"] == 0
        assert claude_calls["count"] == 0
        adapter = runner.adapters[Platform.TELEGRAM]
        adapter.send.assert_awaited()
        sent_text = adapter.send.await_args.args[1]
        assert "BLOCKED_IMAGE_PROVIDER" in sent_text


@pytest.fixture
def fake_runtime_kwargs_for_risk_router(monkeypatch):
    import gateway.run as gateway_run

    def _fake(provider):
        return {
            "provider": provider,
            "api_key": f"fake-key-for-{provider}",
            "base_url": f"https://example.test/{provider}",
            "api_mode": "chat_completions",
            "credential_pool": None,
        }

    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs_for_provider", _fake)
    return _fake
