"""Tests for the OpenAI-compatible backend (no network, no `openai` import needed)."""

from __future__ import annotations

from typing import Any

import pytest

from mind2web_vqg.models.api import APIModel


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Choice:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.message = _Message(content)
        self.finish_reason = finish_reason


class _Response:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.choices = [_Choice(content, finish_reason)]


class _Completions:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.content = content
        self.finish_reason = finish_reason
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> _Response:
        self.kwargs = kwargs
        return _Response(self.content, self.finish_reason)


class _Chat:
    def __init__(self, completions: _Completions) -> None:
        self.completions = completions


class _Client:
    def __init__(self, completions: _Completions) -> None:
        self.chat = _Chat(completions)


def _model(content: str, *, completion_tokens: bool) -> tuple[APIModel, _Completions]:
    completions = _Completions(content)
    model = object.__new__(APIModel)
    model.client = _Client(completions)
    model.model = "openai/gpt-oss-20b"
    model.temperature = 0.7
    model.max_tokens = 2048
    model.system_prompt = None
    model.extra_body = {"reasoning_effort": "low"}
    model.top_p = 1.0
    model.seed = None
    model.completion_tokens = completion_tokens
    return model, completions


def test_completion_tokens_uses_max_completion_tokens() -> None:
    model, completions = _model("Which section contains Add?", completion_tokens=True)
    assert model.generate("prompt") == "Which section contains Add?"
    assert completions.kwargs["max_completion_tokens"] == 2048
    assert "max_tokens" not in completions.kwargs
    assert completions.kwargs["extra_body"] == {"reasoning_effort": "low"}


def test_non_reasoning_model_still_uses_max_tokens() -> None:
    model, completions = _model("Which section contains Add?", completion_tokens=False)
    assert model.generate("prompt") == "Which section contains Add?"
    assert completions.kwargs["max_tokens"] == 2048
    assert "max_completion_tokens" not in completions.kwargs


def test_empty_reasoning_response_raises_a_clear_error() -> None:
    model, _ = _model("", completion_tokens=True)
    with pytest.raises(RuntimeError, match="empty response"):
        model.generate("prompt")
