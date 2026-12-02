"""Regression tests for Claude model selection without external API calls."""

from unittest.mock import patch

from app.llm.anthropic_client import AnthropicLlmClient
from app.llm.claude_client import ClaudeLlmClient


HAIKU_MODEL = "claude-haiku-4-5-20251001"


def test_claude_default_is_haiku(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only-key")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    with patch("app.llm.claude_client.Anthropic"):
        assert ClaudeLlmClient().model == HAIKU_MODEL


def test_claude_environment_override_still_works(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "custom-model")
    with patch("app.llm.claude_client.Anthropic"):
        assert ClaudeLlmClient().model == "custom-model"


def test_claude_explicit_model_still_works(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "custom-model")
    with patch("app.llm.claude_client.Anthropic"):
        assert ClaudeLlmClient(model="explicit-model").model == "explicit-model"


def test_legacy_anthropic_client_defaults_to_haiku(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-only-key")
    with patch("app.llm.anthropic_client.Anthropic"):
        assert AnthropicLlmClient().model == HAIKU_MODEL
