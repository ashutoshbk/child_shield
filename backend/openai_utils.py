"""Shared OpenAI JSON chat completion helper for vision and RAG endpoints."""

from __future__ import annotations

import json
from typing import Any

DEFAULT_OPENAI_MODEL = "gpt-6-luna"


def create_json_completion(
    client: Any,
    *,
    model: str,
    messages: list[dict[str, Any]],
    max_completion_tokens: int,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Execute an OpenAI JSON-mode chat completion with GPT-6 parameter compatibility."""
    request_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "response_format": {"type": "json_object"},
        "temperature": temperature,
        "max_completion_tokens": max_completion_tokens,
    }
    if model.startswith("gpt-6"):
        request_kwargs["reasoning_effort"] = "none"

    resp = client.chat.completions.create(**request_kwargs)
    return json.loads(resp.choices[0].message.content or "{}")
