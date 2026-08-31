from gateway.smart_routing import ProviderAvailability, choose_route


def task(text, **extra):
    return {"title": "task", "objective": text, "route": "openai-codex", **extra}


def test_low_routes_to_codex():
    route = choose_route(task("write a README"))
    assert (route.provider, route.model, route.risk_level) == ("openai-codex", "gpt-5.6-luna", "LOW")
    assert not route.approval_required


def test_medium_routes_to_codex_even_when_limited():
    route = choose_route(task("implement a moderately large documentation change"), availability={"openai-codex": ProviderAvailability.LIMITED})
    assert route.provider == "openai-codex"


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


def test_persisted_route_is_stable():
    first = choose_route(task("write docs"))
    second = choose_route(task("write docs"), previous={"provider": first.provider, "model": first.model, "risk_level": first.risk_level.lower(), "route": first.route, "route_reason": first.reason, "fallback_policy": first.fallback_policy, "route_decided_at": first.decided_at})
    assert second == first


def test_image_route_never_uses_text_models():
    route = choose_route(task("edit image", route="image", provider="image-provider", model="image-model"))
    assert route.provider == "image-provider"
    assert route.fallback_policy == "no text-model fallback"
