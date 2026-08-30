"""Regression tests for the live IMAGE-misrouted-to-Codex incident
(task_id 060a6e171c494de3b0eda9ad9c0cbd2e, chat -1003976518496, thread 5).

Live evidence: an IMAGE-classified prompt ("Generate a simple square
image...") was routed to openai-codex/gpt-5.6-luna instead of the image
provider — the coding-risk task_router assigned an agent for text that
should have short-circuited through gateway.image_task_router and never
reached classify_and_select() at all.

These tests cover the required regression items:
  1. IMAGE text request -> image router only (never coding router).
  2. IMAGE request never calls Codex (classify_and_select not invoked).
  3. IMAGE request never calls Claude/anthropic.
  4. Image provider unavailable -> fail closed, no model fallback.
  5. IMAGE persistence provider cannot become openai-codex/claude/anthropic.
  6. Design topic IMAGE returns through the image path (route carries the
     originating topic's session_key, never a coding-agent AgentSelection).
  7. Live regression target prompt classifies as IMAGE.
"""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture()
def image_regression_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import hermes_constants

    if hasattr(hermes_constants.get_hermes_home, "cache_clear"):
        hermes_constants.get_hermes_home.cache_clear()

    import gateway.image_task_persistence as persistence
    import gateway.image_task_router as router
    import gateway.task_router as coding_router

    importlib.reload(persistence)
    importlib.reload(router)
    yield router, persistence, coding_router


# --- 1/2/3. IMAGE never reaches the coding classifier / Codex / Claude ---


LIVE_REGRESSION_PROMPT = (
    "Generate a simple square image:\n"
    "dark navy background\n"
    "gold text: TERAS V2 TEST\n"
    "clean corporate style"
)


class TestImageNeverReachesCodingRouter:
    def test_live_regression_prompt_classifies_as_image_in_design_topic(
        self, image_regression_home,
    ):
        router, _persistence, _coding = image_regression_home
        assert router.is_image_task(
            LIVE_REGRESSION_PROMPT, has_attachment=False, topic_name="Design & Image",
        ) is True

    def test_dispatch_image_task_never_calls_classify_and_select(
        self, image_regression_home, monkeypatch,
    ):
        router, _persistence, coding_router = image_regression_home

        def _fail(*a, **kw):
            raise AssertionError(
                "classify_and_select must never be called for an IMAGE task"
            )

        monkeypatch.setattr(coding_router, "classify_and_select", _fail)

        class FakeProvider:
            def generate(self, prompt, aspect_ratio, **kwargs):
                return {"success": True, "image": "/tmp/out.png", "provider": "fal"}

        import agent.image_gen_registry as registry_mod
        monkeypatch.setattr(registry_mod, "get_active_provider", lambda: FakeProvider())

        route = router.ImageTaskRoute(
            task_id="regress-1", session_key="telegram:-1003976518496:5",
            chat_id="-1003976518496", thread_id="5", user_id="1",
            request_text=LIVE_REGRESSION_PROMPT,
            improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
            aspect_ratio="square", output_format=None, source_image_path=None,
            brand_context=None,
        )
        result = router.dispatch_image_task(route)
        assert result["success"] is True
        assert result["provider"] == "fal"

    def test_dispatch_image_task_never_calls_select_agent_for_risk(
        self, image_regression_home, monkeypatch,
    ):
        router, _persistence, coding_router = image_regression_home

        def _fail(*a, **kw):
            raise AssertionError(
                "select_agent_for_risk must never be called for an IMAGE task"
            )

        monkeypatch.setattr(coding_router, "select_agent_for_risk", _fail)

        class FakeProvider:
            def generate(self, prompt, aspect_ratio, **kwargs):
                return {"success": True, "image": "/tmp/out.png", "provider": "fal"}

        import agent.image_gen_registry as registry_mod
        monkeypatch.setattr(registry_mod, "get_active_provider", lambda: FakeProvider())

        route = router.ImageTaskRoute(
            task_id="regress-2", session_key="telegram:-1003976518496:5",
            chat_id="-1003976518496", thread_id="5", user_id="1",
            request_text=LIVE_REGRESSION_PROMPT,
            improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
            aspect_ratio="square", output_format=None, source_image_path=None,
            brand_context=None,
        )
        result = router.dispatch_image_task(route)
        assert result["success"] is True

    def test_coding_risk_router_refuses_image_classified_text(
        self, image_regression_home,
    ):
        """The defense-in-depth guard added to
        gateway.run._route_telegram_task_risk: if IMAGE-classified text
        somehow still reached that function (the bug class from the live
        incident), it must refuse to classify/route it rather than
        silently assigning openai-codex. Exercised directly against the
        importable guard condition (is_image_task) since
        _route_telegram_task_risk itself lives on the gateway runner and
        requires a full adapter/source fixture — the guard's precondition
        is what this test pins down.
        """
        router, _persistence, _coding = image_regression_home
        assert router.is_image_task(
            LIVE_REGRESSION_PROMPT, has_attachment=False, topic_name="Design & Image",
        ) is True
        # An event carrying this text and topic must never fall through to
        # classify_and_select — verified structurally in
        # test_dispatch_image_task_never_calls_classify_and_select above,
        # and by source-inspection here that the guard exists in run.py.
        import inspect
        import gateway.run as run_mod

        src = inspect.getsource(run_mod)
        assert "is_image_task" in src
        assert (
            "refusing to route IMAGE-classified text" in src
        ), "the defense-in-depth guard in _route_telegram_task_risk was removed"


# --- 4. Provider unavailable -> fail closed, no model fallback -----------


class TestProviderUnavailableFailsClosed:
    def test_no_provider_configured_returns_failure_not_fallback(
        self, image_regression_home, monkeypatch,
    ):
        router, _persistence, _coding = image_regression_home

        import agent.image_gen_registry as registry_mod
        monkeypatch.setattr(registry_mod, "get_active_provider", lambda: None)

        route = router.ImageTaskRoute(
            task_id="regress-3", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text=LIVE_REGRESSION_PROMPT,
            improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
            aspect_ratio="square", output_format=None, source_image_path=None,
            brand_context=None,
        )
        result = router.dispatch_image_task(route)
        assert result["success"] is False
        assert "no image generation provider" in result["error"].lower()
        # No provider/agent field anywhere in the failure result that could
        # be mistaken for a coding-agent identifier.
        assert result.get("provider") != "openai-codex"
        assert "agent" not in result

    def test_provider_exception_fails_closed_no_fallback_field(
        self, image_regression_home, monkeypatch,
    ):
        router, _persistence, _coding = image_regression_home

        class BrokenProvider:
            def generate(self, prompt, aspect_ratio, **kwargs):
                raise RuntimeError("upstream image API down")

        import agent.image_gen_registry as registry_mod
        monkeypatch.setattr(registry_mod, "get_active_provider", lambda: BrokenProvider())

        route = router.ImageTaskRoute(
            task_id="regress-4", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text=LIVE_REGRESSION_PROMPT,
            improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
            aspect_ratio="square", output_format=None, source_image_path=None,
            brand_context=None,
        )
        result = router.dispatch_image_task(route)
        assert result["success"] is False
        assert "upstream image API down" in result["error"]


# --- 5. IMAGE persistence provider can never become a coding provider ----


class TestPersistenceProviderIsolation:
    def test_upsert_image_task_rejects_openai_codex_provider(
        self, image_regression_home,
    ):
        _router, persistence, _coding = image_regression_home
        with pytest.raises(ValueError, match="openai-codex"):
            persistence.upsert_image_task(
                task_id="regress-5", platform="telegram", chat_id="1",
                message_thread_id="5", session_key="telegram:1:5", user_id="1",
                dedupe_key=None, request_text=LIVE_REGRESSION_PROMPT,
                improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
                aspect_ratio="square", output_format=None,
                source_image_path=None, brand_context=None, status="queued",
                provider="openai-codex",
            )

    def test_upsert_image_task_rejects_claude_and_anthropic_provider(
        self, image_regression_home,
    ):
        _router, persistence, _coding = image_regression_home
        for bad_provider in ("claude", "anthropic", "Claude", "ANTHROPIC"):
            with pytest.raises(ValueError):
                persistence.upsert_image_task(
                    task_id=f"regress-bad-{bad_provider}", platform="telegram",
                    chat_id="1", message_thread_id="5", session_key="telegram:1:5",
                    user_id="1", dedupe_key=None, request_text=LIVE_REGRESSION_PROMPT,
                    improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
                    aspect_ratio="square", output_format=None,
                    source_image_path=None, brand_context=None, status="queued",
                    provider=bad_provider,
                )

    def test_upsert_image_task_accepts_real_image_provider(
        self, image_regression_home,
    ):
        _router, persistence, _coding = image_regression_home
        # Must not raise.
        persistence.upsert_image_task(
            task_id="regress-6", platform="telegram", chat_id="1",
            message_thread_id="5", session_key="telegram:1:5", user_id="1",
            dedupe_key=None, request_text=LIVE_REGRESSION_PROMPT,
            improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
            aspect_ratio="square", output_format=None,
            source_image_path=None, brand_context=None, status="ready",
            provider="fal",
        )
        row = persistence.get_image_task_row("regress-6")
        assert row is not None
        assert row["provider"] == "fal"
        assert row["task_type"] == "IMAGE"

    def test_upsert_image_task_task_type_always_image(
        self, image_regression_home,
    ):
        _router, persistence, _coding = image_regression_home
        persistence.upsert_image_task(
            task_id="regress-7", platform="telegram", chat_id="1",
            message_thread_id="5", session_key="telegram:1:5", user_id="1",
            dedupe_key=None, request_text=LIVE_REGRESSION_PROMPT,
            improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
            aspect_ratio="square", output_format=None,
            source_image_path=None, brand_context=None, status="queued",
        )
        row = persistence.get_image_task_row("regress-7")
        assert row["task_type"] == "IMAGE"
        assert row["provider"] is None

    def test_mark_ready_rejects_coding_provider_at_persistence_layer(
        self, image_regression_home,
    ):
        _router, persistence, _coding = image_regression_home
        persistence.upsert_image_task(
            task_id="regress-8", platform="telegram", chat_id="1",
            message_thread_id="5", session_key="telegram:1:5", user_id="1",
            dedupe_key=None, request_text=LIVE_REGRESSION_PROMPT,
            improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
            aspect_ratio="square", output_format=None,
            source_image_path=None, brand_context=None, status="generating",
        )
        with pytest.raises(ValueError):
            persistence.mark_ready(
                "regress-8", result_image_path="/tmp/x.png", provider="openai-codex",
            )

    def test_registry_mark_ready_degrades_coding_provider_to_none(
        self, image_regression_home,
    ):
        """The in-memory registry's mark_ready (used on the delivery path,
        which must not raise/block delivering an already-generated image)
        degrades a forbidden provider to None rather than raising.
        """
        router, _persistence, _coding = image_regression_home
        reg = router.get_image_task_registry()
        route = reg.create_or_get(
            dedupe_key="regress-9", session_key="telegram:1:5", chat_id="1",
            thread_id="5", user_id="1", request_text=LIVE_REGRESSION_PROMPT,
            improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
            aspect_ratio="square", output_format=None, source_image_path=None,
            brand_context=None,
        )
        reg.claim_execution(route.task_id)
        result = reg.mark_ready(
            route.task_id, result_image_path="/tmp/x.png", provider="openai-codex",
        )
        assert result is not None
        assert result.provider != "openai-codex"
        assert result.provider is None


# --- 6. Design topic IMAGE returns through the image path ----------------


class TestDesignTopicReturnsThroughImagePath:
    def test_route_from_design_topic_carries_image_task_type(
        self, image_regression_home,
    ):
        router, _persistence, _coding = image_regression_home
        reg = router.get_image_task_registry()
        route = reg.create_or_get(
            dedupe_key="regress-10", session_key="telegram:-1003976518496:5",
            chat_id="-1003976518496", thread_id="5", user_id="1",
            request_text=LIVE_REGRESSION_PROMPT,
            improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
            aspect_ratio="square", output_format=None, source_image_path=None,
            brand_context=None,
        )
        assert route.task_type == "IMAGE"
        assert route.session_key == "telegram:-1003976518496:5"
        assert route.chat_id == "-1003976518496"
        assert route.thread_id == "5"
        assert route.provider is None  # pending, correctly not openai-codex

    def test_end_to_end_dispatch_persists_real_provider_not_codex(
        self, image_regression_home, monkeypatch,
    ):
        router, persistence, _coding = image_regression_home

        class FakeProvider:
            def generate(self, prompt, aspect_ratio, **kwargs):
                return {"success": True, "image": "/tmp/out.png", "provider": "fal"}

        import agent.image_gen_registry as registry_mod
        monkeypatch.setattr(registry_mod, "get_active_provider", lambda: FakeProvider())

        reg = router.get_image_task_registry()
        route = reg.create_or_get(
            dedupe_key="regress-11", session_key="telegram:-1003976518496:5",
            chat_id="-1003976518496", thread_id="5", user_id="1",
            request_text=LIVE_REGRESSION_PROMPT,
            improved_prompt=LIVE_REGRESSION_PROMPT, operation="generate",
            aspect_ratio="square", output_format=None, source_image_path=None,
            brand_context=None,
        )
        claimed = reg.claim_execution(route.task_id)
        assert claimed is not None
        result = router.dispatch_image_task(claimed)
        assert result["success"] is True
        assert result["provider"] == "fal"

        ready = reg.mark_ready(
            route.task_id, result_image_path=result["image"], provider=result["provider"],
        )
        assert ready.provider == "fal"
        assert ready.provider != "openai-codex"

        row = persistence.get_image_task_row(route.task_id)
        assert row["provider"] == "fal"
        assert row["task_type"] == "IMAGE"
        assert row["status"] == "ready"
