"""Any model on OpenRouter through its Chat Completions API, with the official ``openai`` SDK.

Route ``openrouter:<model id>``, for example ``openrouter:google/gemini-4-neon``. Base URL
``https://openrouter.ai/api/v1``, key from ``OPENROUTER_API_KEY`` and from nowhere else.

Request settings, on purpose. A request carries the model, the messages, the tools, the output-token
limit (``max_tokens``: the name every pinned endpoint lists as supported; it covers reasoning and
visible output together) and OpenRouter's ``provider`` routing object, which allows only the model's
own lab and turns fallbacks off, so ``google/...`` is served by Google (its Gemini API), ``openai/...``
by OpenAI and ``anthropic/...`` by Anthropic, or the request fails. No ``models`` fallback list is sent. Temperature,
top_p and reasoning are left at the provider's defaults (nothing is sent) unless a reasoning effort
is asked for, which goes out as OpenRouter's ``reasoning: {"effort": ...}``. Usage, cost and
``reasoning_details`` come back with every response without asking. No app name, site URL, user id
or session id is sent, and a request hook drops every header that is not on a short list, so the
SDK's platform headers and anything it reads from ``OPENAI_*`` environment variables stay home.

The request is not streamed: OpenRouter sends the status once the provider has accepted the request
and whitespace while the model works, and only the whole message has ``reasoning_details`` in the
form that can be sent back. The conversation is append-only: every assistant message goes back
exactly as it was received, ``reasoning_details`` included, which Gemini and OpenAI reasoning models
need to keep their reasoning across tool calls.
"""

from __future__ import annotations

import json
import os

from model_runner.backends.base import Backend, BackendError, ToolCall, ToolResult, Turn, Usage

BASE_URL = "https://openrouter.ai/api/v1"
KEY_ENV = "OPENROUTER_API_KEY"
STOPS = {"tool_calls": "tool_calls", "stop": "end", "length": "max_tokens", "content_filter": "refusal"}
# OpenRouter's provider slug of each lab's own API. A base slug does not match the paid speed tiers
# of the same provider (openai/fast, anthropic/fast, google-ai-studio/priority, ...).
UPSTREAM = {"google": "google-ai-studio", "openai": "openai", "anthropic": "anthropic"}
EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")  # the values of reasoning.effort in OpenRouter's API reference
# Typed errors that mean the model or a filter around it declined, not that the service failed:
# a refusal that arrives as an error is still recorded as a refusal.
DECLINED = {"refusal", "content_policy_violation"}
# The only headers a request leaves with. The user agent is the SDK's own ("OpenAI/Python <version>").
SENT_HEADERS = {"host", "accept", "accept-encoding", "connection", "content-type", "content-length", "user-agent", "authorization"}


def _bare_headers(request) -> None:
    """Request hook: drop what the SDK adds about the machine (OS, architecture, Python version) and
    what it picks up from the environment (OPENAI_ORG_ID, OPENAI_PROJECT_ID, OPENAI_CUSTOM_HEADERS)."""
    for name in [name for name in request.headers if name.lower() not in SENT_HEADERS]:
        del request.headers[name]


def _error_type(failure) -> str | None:
    """OpenRouter's typed code of an error object (``metadata.error_type``), the same for every provider."""
    metadata = failure.get("metadata") if isinstance(failure, dict) else None
    return metadata.get("error_type") if isinstance(metadata, dict) else None


class OpenRouterBackend(Backend):
    provider = "openrouter"

    def __init__(self, model: str, max_output_tokens: int, reasoning_effort: str | None = None, http_client=None):
        super().__init__(model, max_output_tokens)
        import openai

        self._sdk = openai
        lab = model.partition("/")[0]
        if lab not in UPSTREAM:
            raise BackendError(f"no upstream is pinned for {model!r}; the labs with one are: {', '.join(UPSTREAM)}")
        if reasoning_effort is not None and reasoning_effort not in EFFORTS:
            raise BackendError(f"unknown reasoning effort {reasoning_effort!r}; OpenRouter lists: {', '.join(EFFORTS)}")
        if not os.environ.get(KEY_ENV):
            raise BackendError(f"the environment variable {KEY_ENV} is not set")
        http_client = http_client or openai.DefaultHttpxClient()
        http_client.event_hooks["request"].append(_bare_headers)
        # The key is passed explicitly: with api_key=None the SDK would send OPENAI_API_KEY to OpenRouter.
        self.client = openai.OpenAI(base_url=BASE_URL, api_key=os.environ[KEY_ENV], max_retries=4, timeout=1800.0, http_client=http_client)
        self.reasoning_effort = reasoning_effort
        self.extra_body: dict = {"provider": {"only": [UPSTREAM[lab]], "allow_fallbacks": False}}
        if reasoning_effort is not None:
            self.extra_body["reasoning"] = {"effort": reasoning_effort}

    def settings(self) -> dict:
        return {"max_output_tokens": self.max_output_tokens, "reasoning_effort": self.reasoning_effort or "provider default", "temperature": "provider default", "top_p": "provider default", "fallback_model": None, "prompt_caching": "provider default (nothing sent)", "streaming": False, "route": BASE_URL, "extra_body": self.extra_body}

    def start(self, system: str, tools: list[dict]) -> None:
        self.tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in tools]
        self.messages: list[dict] = [{"role": "system", "content": system}]

    def send(self, user_text: str | None = None, results: list[ToolResult] | None = None) -> Turn:
        if results is not None:
            self.messages.extend({"role": "tool", "tool_call_id": r.call.id, "content": r.text} for r in results)
        else:
            self.messages.append({"role": "user", "content": user_text})
        sdk = self._sdk
        try:
            completion = self.client.chat.completions.create(model=self.model, messages=self.messages, tools=self.tools, max_tokens=self.max_output_tokens, extra_body=self.extra_body)
        except sdk.AuthenticationError as error:
            raise BackendError(f"authentication failed ({error.status_code}); check {KEY_ENV} in the environment") from None
        except sdk.RateLimitError as error:
            raise BackendError(f"rate limited after retries ({error.status_code}): {self._clean(error.message)}") from None
        except sdk.APIStatusError as error:  # error.body is the error object of the response
            kind = _error_type(error.body)
            if kind in DECLINED:
                return Turn("", [], Usage(), "refusal", raw={"error": error.body})
            raise BackendError(f"the API answered {error.status_code}{f' ({kind})' if kind else ''}: {self._clean(error.message)}") from None
        except sdk.APIConnectionError as error:
            raise BackendError(f"could not reach the API: {type(error).__name__}") from None
        except (sdk.APIError, ValueError) as error:
            raise BackendError(f"the API answered with something that could not be read: {type(error).__name__}") from None
        # The SDK does not validate or convert what it parses, so this is the response body as it was sent.
        body = completion.to_dict(warnings=False) if isinstance(completion, sdk.BaseModel) else None
        if not isinstance(body, dict):
            raise BackendError("the API answered 200 with a body that is not a JSON object")
        # A failure after the provider accepted the request arrives with status 200: an error object
        # in place of the choices, or on the choice next to partial output.
        choices = body.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        failure = body.get("error") or choice.get("error")
        if failure or not isinstance(choice.get("message"), dict):
            if _error_type(failure) in DECLINED:
                return Turn("", [], Usage(), "refusal", raw=body)
            failure = failure if isinstance(failure, dict) else {}
            raise BackendError(f"the API answered 200 with an error in the body ({failure.get('code')}, {_error_type(failure)}): {self._clean(str(failure.get('message') or 'no choices in the response'))}")
        message = choice["message"]
        self.messages.append(message)  # unchanged: reasoning_details must go back exactly as they came
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            try:
                args = json.loads(function.get("arguments") or "{}")
                problem = None if isinstance(args, dict) else "The arguments were valid JSON but not a JSON object."
            except (ValueError, TypeError) as error:
                args, problem = None, f"The arguments were not valid JSON ({error})."
            calls.append(ToolCall(call.get("id") or "", function.get("name") or "", args if problem is None else None, problem))
        content = message.get("content")
        if isinstance(content, list):
            content = "\n".join(part.get("text") or "" for part in content if isinstance(part, dict) and part.get("type") == "text")
        return Turn(content or "", calls, self._usage(body.get("usage") or {}), STOPS.get(choice.get("finish_reason"), "other"), served_model=body.get("model"), raw=body)

    def _usage(self, used: dict) -> Usage:
        """prompt_tokens counts the whole prompt; cache reads and writes are parts of it. completion_tokens includes reasoning."""
        prompt_details, completion_details = used.get("prompt_tokens_details") or {}, used.get("completion_tokens_details") or {}
        cached, written = prompt_details.get("cached_tokens") or 0, prompt_details.get("cache_write_tokens") or 0
        cost = used.get("cost")  # what OpenRouter charged, in credits, which are US dollars
        if used.get("is_byok"):
            # With the account's own provider key OpenRouter charges only its fee and the lab bills the
            # inference itself: add OpenRouter's figure for that, or fall back to the price table.
            upstream = (used.get("cost_details") or {}).get("upstream_inference_cost")
            cost = cost + upstream if isinstance(cost, (int, float)) and isinstance(upstream, (int, float)) else None
        return Usage(input=max((used.get("prompt_tokens") or 0) - cached - written, 0), cached_input=cached, cache_write=written, output=used.get("completion_tokens") or 0, reasoning=completion_details.get("reasoning_tokens") or 0, reported_cost_usd=float(cost) if isinstance(cost, (int, float)) else None)

    def _clean(self, text: str) -> str:
        """Error text for the record, with the key removed in case a server ever echoes it."""
        return text.replace(os.environ.get(KEY_ENV) or "\0", f"<{KEY_ENV}>")
