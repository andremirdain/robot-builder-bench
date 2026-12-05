"""Claude through the Messages API, with the official ``anthropic`` SDK.

Two routes use this class: Anthropic's own API (``anthropic:<model>``, credentials from the
environment as the SDK resolves them) and a gateway that speaks the Messages API
(``vercel-anthropic:<model>``: base URL of the gateway, key from ``AI_GATEWAY_API_KEY``, upstream
pinned to Anthropic so that no other host of the model answers).

Request settings, on purpose: thinking and effort are left at the provider's defaults (nothing is
sent); no fallback model is configured, so a refusal is recorded as a refusal and no other model
ever answers for the one being measured. The conversation is append-only: every response is sent
back unchanged, thinking blocks included.
"""

from __future__ import annotations

import os

from model_runner.backends.base import Backend, BackendError, ToolCall, ToolResult, Turn, Usage

STOPS = {"tool_use": "tool_calls", "end_turn": "end", "max_tokens": "max_tokens", "refusal": "refusal"}
CACHE = {"type": "ephemeral"}


class AnthropicBackend(Backend):
    provider = "anthropic"

    def __init__(self, model: str, max_output_tokens: int, base_url: str | None = None, api_key_env: str | None = None, extra_body: dict | None = None, provider: str | None = None):
        super().__init__(model, max_output_tokens)
        import anthropic

        self._sdk = anthropic
        options = {"max_retries": 4, "timeout": 1800.0}
        if base_url:
            options["base_url"] = base_url
        if api_key_env:
            if not os.environ.get(api_key_env):
                raise BackendError(f"the environment variable {api_key_env} is not set")
            options["api_key"] = os.environ[api_key_env]
        self.client = anthropic.Anthropic(**options)
        self.extra_body = extra_body or None
        self.base_url = base_url
        if provider:
            self.provider = provider

    def settings(self) -> dict:
        return {"max_output_tokens": self.max_output_tokens, "thinking": "provider default", "effort": "provider default", "fallback_model": None, "prompt_caching": "explicit, 5 minutes", "route": self.base_url or "provider's own API", "extra_body": self.extra_body}

    def start(self, system: str, tools: list[dict]) -> None:
        self.system = [{"type": "text", "text": system, "cache_control": CACHE}]
        self.tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        self.messages: list[dict] = []

    def send(self, user_text: str | None = None, results: list[ToolResult] | None = None) -> Turn:
        if results is not None:
            content = [{"type": "tool_result", "tool_use_id": r.call.id, "content": r.text, **({"is_error": True} if r.is_error else {})} for r in results]
        else:
            content = [{"type": "text", "text": user_text}]
        # One moving cache breakpoint at the end of the newest user message. Moving a marker is not
        # an edit of the conversation: the content of earlier messages is untouched.
        for message in self.messages:
            if message["role"] == "user":
                for block in message["content"]:
                    block.pop("cache_control", None)
        content[-1]["cache_control"] = CACHE
        self.messages.append({"role": "user", "content": content})
        sdk = self._sdk
        try:
            with self.client.messages.stream(model=self.model, max_tokens=self.max_output_tokens, system=self.system, tools=self.tools, messages=self.messages, **({"extra_body": self.extra_body} if self.extra_body else {})) as stream:
                message = stream.get_final_message()
        except sdk.AuthenticationError as error:
            raise BackendError(f"authentication failed ({error.status_code}); check the key in the environment") from None
        except sdk.RateLimitError as error:
            raise BackendError(f"rate limited after retries ({error.status_code}): {error.message}") from None
        except sdk.APIStatusError as error:
            raise BackendError(f"the API answered {error.status_code}: {error.message}") from None
        except sdk.APIConnectionError as error:
            raise BackendError(f"could not reach the API: {type(error).__name__}") from None
        self.messages.append({"role": "assistant", "content": message.content})
        calls = [ToolCall(block.id, block.name, block.input if isinstance(block.input, dict) else None) for block in message.content if block.type == "tool_use"]
        text = "\n".join(block.text for block in message.content if block.type == "text")
        used = message.usage
        usage = Usage(input=used.input_tokens or 0, cached_input=getattr(used, "cache_read_input_tokens", 0) or 0, cache_write=getattr(used, "cache_creation_input_tokens", 0) or 0, output=used.output_tokens or 0)
        return Turn(text, calls, usage, STOPS.get(message.stop_reason, "other"), served_model=message.model, raw=message.to_dict())
