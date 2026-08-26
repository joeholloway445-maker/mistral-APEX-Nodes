"""
Tests for the APEX MoE router and KNOLL validator in mistral-APEX-Nodes.
Run with: pytest tests/test_apex_knoll.py
"""

import pytest

from mistral_inference.apex_knoll import (
    MISTRAL_7B,
    MISTRAL_LARGE,
    MISTRAL_NEMO,
    RouteDecision,
    ValidationResult,
    heuristic_route,
    process_workflow_request,
    route_task,
    validate_payload,
)


# ── heuristic_route ────────────────────────────────────────────────────────────

class TestHeuristicRoute:
    def test_security_high_returns_large(self):
        assert heuristic_route("audit all logs", "security", "high") == MISTRAL_LARGE

    def test_security_medium_returns_nemo(self):
        assert heuristic_route("check for vulnerabilities", "security", "medium") == MISTRAL_NEMO

    def test_code_low_returns_7b(self):
        assert heuristic_route("write a function", "code", "low") == MISTRAL_7B

    def test_code_high_returns_large(self):
        assert heuristic_route("refactor entire module", "code", "high") == MISTRAL_LARGE

    def test_creative_high_returns_nemo(self):
        assert heuristic_route("write a story", "creative", "high") == MISTRAL_NEMO

    def test_creative_low_returns_7b(self):
        assert heuristic_route("short poem", "creative", "low") == MISTRAL_7B

    def test_chat_returns_7b(self):
        assert heuristic_route("hello", "chat", "low") == MISTRAL_7B

    def test_vision_returns_nemo(self):
        assert heuristic_route("analyze image", "vision", "medium") == MISTRAL_NEMO

    def test_intent_knoll_fallback_returns_large(self):
        assert heuristic_route("knoll validation pass", "general", "medium") == MISTRAL_LARGE

    def test_intent_dream_fallback_returns_nemo(self):
        assert heuristic_route("dream simulation flow", "general", "medium") == MISTRAL_NEMO

    def test_intent_code_fallback_medium_returns_nemo(self):
        assert heuristic_route("debug the code", "general", "medium") == MISTRAL_NEMO

    def test_default_low_returns_7b(self):
        assert heuristic_route("some task", "general", "low") == MISTRAL_7B

    def test_default_medium_returns_nemo(self):
        assert heuristic_route("some task", "general", "medium") == MISTRAL_NEMO


class TestRouteTask:
    def test_returns_route_decision(self):
        result = route_task("analyze code", "code", "high")
        assert isinstance(result, RouteDecision)
        assert result.model == MISTRAL_LARGE
        assert result.category == "code"
        assert result.budget_tier == "high"
        assert "category='code'" in result.reasoning

    def test_reasoning_contains_model(self):
        result = route_task("chat message", "chat", "low")
        assert MISTRAL_7B in result.reasoning


# ── validate_payload ───────────────────────────────────────────────────────────

class TestValidatePayload:
    def test_clean_payload_passes(self):
        result = validate_payload({"intent": "analyze logs", "category": "analysis"})
        assert result.ok is True
        assert result.violations == []

    def test_forbidden_key_password(self):
        result = validate_payload({"user": {"password": "secret123"}})
        assert result.ok is False
        assert any("password" in v.lower() for v in result.violations)

    def test_forbidden_key_api_key(self):
        result = validate_payload({"api_key": "sk-abc"})
        assert result.ok is False

    def test_forbidden_key_nested(self):
        result = validate_payload({"a": {"b": {"api-key": "val"}}})
        assert result.ok is False

    def test_ssrf_localhost_blocked(self):
        result = validate_payload({"url": "http://localhost/admin"})
        assert result.ok is False
        assert any("SSRF" in v for v in result.violations)

    def test_ssrf_private_ip_blocked(self):
        result = validate_payload({"callback": "http://192.168.1.1/secret"})
        assert result.ok is False

    def test_ssrf_metadata_service_blocked(self):
        result = validate_payload({"url": "http://169.254.169.254/latest/meta-data"})
        assert result.ok is False

    def test_ssrf_public_url_allowed(self):
        result = validate_payload({"url": "https://api.anthropic.com/v1/messages"})
        assert result.ok is True

    def test_payload_size_limit(self):
        big = {"data": "x" * (300 * 1024)}
        result = validate_payload(big)
        assert result.ok is False
        assert any("byte limit" in v for v in result.violations)

    def test_list_payload_checked(self):
        result = validate_payload([{"password": "oops"}])
        assert result.ok is False

    def test_empty_payload_passes(self):
        result = validate_payload({})
        assert result.ok is True

    def test_returns_validation_result(self):
        assert isinstance(validate_payload({}), ValidationResult)


# ── process_workflow_request ───────────────────────────────────────────────────

class TestProcessWorkflowRequest:
    def test_clean_request_returns_model(self):
        result = process_workflow_request(
            {"intent": "analyze logs", "data": "some log data"},
            intent="analyze logs",
            category="analysis",
            budget_tier="medium",
        )
        assert result["ok"] is True
        assert result["model"] == MISTRAL_NEMO
        assert result["violations"] == []

    def test_invalid_payload_returns_not_ok(self):
        result = process_workflow_request({"password": "secret"})
        assert result["ok"] is False
        assert result["model"] is None
        assert len(result["violations"]) > 0

    def test_ssrf_in_payload_rejected(self):
        result = process_workflow_request({"url": "http://127.0.0.1:8080/admin"})
        assert result["ok"] is False

    def test_intent_from_payload_used_when_not_supplied(self):
        result = process_workflow_request({"intent": "knoll check"})
        assert result["ok"] is True
        assert result["model"] == MISTRAL_LARGE

    def test_budget_tier_flows_through(self):
        result = process_workflow_request(
            {"task": "code review"},
            intent="code review",
            category="code",
            budget_tier="low",
        )
        assert result["budget_tier"] == "low"
        assert result["model"] == MISTRAL_7B
