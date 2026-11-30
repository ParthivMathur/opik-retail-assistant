"""One JSON-mode LLM call through LiteLLM, logged to Opik as an `llm` span with token usage."""
from __future__ import annotations

import json
from typing import Any

import litellm
import opik
from opik import opik_context

from retail import config

litellm.drop_params = True  # e.g. reasoning_effort on models that don't take it


def chat_json(messages: list[dict], *, name: str, model: str | None = None) -> dict[str, Any]:
    """Call the model, parse its JSON reply. Logged as a child span named `name`."""

    @opik.track(name=name, type="llm")
    def _call(messages: list[dict]) -> dict[str, Any]:
        mdl = model or config.AGENT_MODEL
        resp = litellm.completion(
            model=mdl,
            messages=messages,
            response_format={"type": "json_object"},
            reasoning_effort=config.REASONING_EFFORT,
        )
        text = resp.choices[0].message.content or "{}"
        u = getattr(resp, "usage", None)
        opik_context.update_current_span(
            model=mdl.split("/", 1)[-1],
            provider=mdl.split("/", 1)[0] if "/" in mdl else "openai",
            usage={
                "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
                "total_tokens": getattr(u, "total_tokens", 0) or 0,
            } if u else None,
        )
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"_parse_error": True, "raw": text}

    return _call(messages)
