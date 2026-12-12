"""Baseline that calls an LLM API (OpenAI or a compatible endpoint).

Supports images through the OpenAI vision format, so the same class works for
``gpt-4o-mini`` and for a local vLLM/SGLang server that exposes
``http://localhost:8000/v1``.
"""

from __future__ import annotations

import base64
import mimetypes
import os
from pathlib import Path

from mind2web_vqg.models.base import QuestionGenerator


def _data_url(path: str | Path) -> str:
    """Encode a local image as a ``data:image/...;base64,...`` URL."""
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


class APIModel(QuestionGenerator):
    """Thin wrapper around the OpenAI Chat Completions API.

    Requires ``OPENAI_API_KEY`` (see ``.env.example``). Install: ``uv sync --extra api``.

    For a local server, leave ``OPENAI_API_KEY`` empty and set
    ``OPENAI_BASE_URL=http://localhost:8000/v1``.  The suite can also pass
    ``base_url`` / ``api_key`` explicitly, which is how one run compares models from
    different OpenAI-compatible providers (Groq, OpenAI, a local server, ...).
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        system_prompt: str | None = None,
        extra_body: dict | None = None,
        top_p: float = 1.0,
        seed: int | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        completion_tokens: bool = False,
    ) -> None:
        from openai import OpenAI  # lazy import so the `api` extra is optional

        self.client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY",
            base_url=base_url or os.environ.get("OPENAI_BASE_URL") or None,
        )
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.extra_body = extra_body
        self.top_p = top_p
        self.seed = seed
        self.completion_tokens = completion_tokens

    def set_seed(self, seed: int | None) -> None:
        self.seed = seed

    def generate(self, prompt: str, image: str | Path | None = None) -> str:
        messages: list[dict] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        if image is None:
            content: str | list[dict] = prompt
        else:
            content = [
                {"type": "image_url", "image_url": {"url": _data_url(image)}},
                {"type": "text", "text": prompt},
            ]
        messages.append({"role": "user", "content": content})

        token_param = "max_completion_tokens" if self.completion_tokens else "max_tokens"
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            token_param: self.max_tokens,
            "extra_body": self.extra_body,
        }
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if self.seed is not None:
            kwargs["seed"] = self.seed
        resp = self.client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
        choice = resp.choices[0]
        content = (choice.message.content or "").strip()
        if not content:
            finish = getattr(choice, "finish_reason", None)
            raise RuntimeError(
                f"{self.model} returned an empty response"
                + (f" (finish_reason={finish})" if finish else "")
                + "; reasoning models may have used all tokens. Increase "
                "max_new_tokens (e.g. 2048) or set model_options.<model>.extra_body "
                "reasoning_effort to 'low'."
            )
        return content
