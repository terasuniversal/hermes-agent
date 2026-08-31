from gateway.smart_routing import ProviderAvailability, choose_route
from gateway.outcome_mode import OutcomeEngine, OutcomeStore


def task(text, **extra):
    return {"title": "task", "objective": text, "route": "openai-codex", **extra}


def test_low_routes_to_codex():
    route = choose_route(task("write a README"))
    assert (route.provider, route.model, route.risk_level) == ("openai-codex", "gpt-5.6-luna", "LOW")
    assert not route.approval_required


def test_medium_routes_to_codex_even_when_limited():
    route = choose_route(task("perform an implementation change to the documentation"), availability={"openai-codex": ProviderAvailability.LIMITED})
    assert route.provider == "openai-codex"
    assert route.risk_level == "MEDIUM"


def test_high_and_critical_require_claude_without_codex_fallback():
    for text in ("change RBAC authentication", "drop the production database"):
        route = choose_route(task(text))
        assert route.provider == "anthropic"
        assert route.approval_required
        assert "fallback" in route.fallback_policy


def test_unavailable_claude_blocks_high_risk():
    route = choose_route(task("delete production records"), availability={"anthropic": ProviderAvailability.UNAVAILABLE})
    assert route.route == "blocked"
    assert route.provider == "anthropic"


def test_unavailable_codex_blocks_routine_work_without_claude_fallback():
    route = choose_route(task("write a README"), availability={"openai-codex": ProviderAvailability.UNAVAILABLE})
    assert route.route == "blocked"
    assert route.provider == "openai-codex"
    assert "Claude" in route.fallback_policy


def test_persisted_route_is_stable():
    first = choose_route(task("write docs"))
    second = choose_route(task("write docs"), previous={"provider": first.provider, "model": first.model, "risk_level": first.risk_level.lower(), "route": first.route, "route_reason": first.reason, "fallback_policy": first.fallback_policy, "route_decided_at": first.decided_at})
    assert second == first


def test_image_route_never_uses_text_models():
    route = choose_route(task("edit image", route="image", provider="image-provider", model="image-model"))
    assert route.provider == "image-provider"
    assert route.fallback_policy == "no text-model fallback"


def test_unavailable_image_provider_fails_closed():
    route = choose_route(task("edit image", route="image", provider="image-provider", model="image-model"), availability={"image-provider": ProviderAvailability.UNAVAILABLE})
    assert route.route == "blocked"
    assert route.reason == "Image provider unavailable"


def test_route_metadata_survives_store_reopen(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.outcome_mode._db_path", lambda: tmp_path / "state.db")
    root = tmp_path / "project"
    root.mkdir()
    store = OutcomeStore()
    outcome = store.create(session_key="s", chat_id="1", thread_id="", user_id="u", request="write documentation", project_name="project", project_root=str(root))
    result = OutcomeEngine(store, lambda *_: "ok", router=choose_route).run(outcome["outcome_id"])
    assert result["status"] == "COMPLETED"
    reopened = OutcomeStore().tasks(outcome["outcome_id"])
    assert reopened[0]["provider"] == "openai-codex"
    assert reopened[0]["route"] == "codex"
    assert reopened[0]["route_reason"]
