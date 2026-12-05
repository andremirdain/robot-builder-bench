"""The OpenRouter back end against canned Chat Completions responses. No network, no key.

Every request goes to an ``httpx2.MockTransport`` handed to the SDK through ``http_client=``, so the
tests see the request exactly as it would leave the machine (URL, headers, JSON body) and answer it
with the response shapes OpenRouter documents.
"""

from __future__ import annotations

import copy
import json

import httpx2
import pytest

from model_runner import pricing
from model_runner.backends import ROUTES, make
from model_runner.backends.base import BackendError, ToolResult, Usage
from model_runner.backends.openrouter_backend import BASE_URL, SENT_HEADERS, OpenRouterBackend

FAKE_KEY = "sk-or-v1-" + "0" * 64  # the shape of a key, not a key
TOOLS = [
    {"name": "write_file", "description": "Write a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "check", "description": "Check the design.", "parameters": {"type": "object", "properties": {"seed": {"type": "integer"}}, "required": []}},
]
REASONING_DETAILS = [
    {"type": "reasoning.summary", "summary": "Write the design, then check it.", "id": "rs_1", "format": "openai-responses-v1", "index": 0},
    {"type": "reasoning.encrypted", "data": "gAAAAAB" + "x" * 600, "id": "rs_1", "format": "openai-responses-v1", "index": 1},
    {"type": "reasoning.text", "text": "Step by step.", "signature": None, "id": None, "format": "google-gemini-v1", "index": 2},
]
USAGE = {"prompt_tokens": 1000, "completion_tokens": 250, "total_tokens": 1250, "cost": 0.00675, "is_byok": False, "prompt_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 100, "audio_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 200}, "cost_details": {"upstream_inference_cost": None, "upstream_inference_prompt_cost": 0.003, "upstream_inference_completions_cost": 0.00375}}


def completion(message: dict | None = None, finish: str | None = "stop", usage: dict | None = None, **extra) -> dict:
    """A non-streaming chat completion as OpenRouter returns it, extra fields and nulls included."""
    message = message or {"role": "assistant", "content": "Done.", "refusal": None, "reasoning": None}
    return {"id": "gen-1795000000-abc", "object": "chat.completion", "created": 1795000000, "model": "google/gemini-4-neon-20261118", "provider": "Google AI Studio", "system_fingerprint": None, "choices": [{"index": 0, "finish_reason": finish, "native_finish_reason": "STOP", "logprobs": None, "message": message}], "usage": USAGE if usage is None else usage, **extra}


def tool_call_message(*calls: tuple[str, str, str]) -> dict:
    return {"role": "assistant", "content": None, "refusal": None, "reasoning": "Write the design, then check it.", "reasoning_details": copy.deepcopy(REASONING_DETAILS), "tool_calls": [{"id": call_id, "index": i, "type": "function", "function": {"name": name, "arguments": arguments}} for i, (call_id, name, arguments) in enumerate(calls)]}


class Server:
    """Answers each request with the next canned reply and keeps what was asked."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, httpx2.Response):
            return reply
        # OpenRouter sends whitespace while a non-streaming call is in progress, then the JSON.
        return httpx2.Response(200, text=" \n \n" + json.dumps(reply), headers={"content-type": "application/json"})

    def body(self, index: int = -1) -> dict:
        return json.loads(self.requests[index].content)


def error(status: int, message: str, error_type: str | None = None) -> httpx2.Response:
    body = {"error": {"code": status, "message": message, **({"metadata": {"error_type": error_type}} if error_type else {})}}
    return httpx2.Response(status, json=body)


def backend(server: Server, model: str = "google/gemini-4-neon", **options) -> OpenRouterBackend:
    made = OpenRouterBackend(model, 32_000, http_client=httpx2.Client(transport=httpx2.MockTransport(server)), **options)
    made.start("You are the system prompt.", TOOLS)
    return made


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    """A fake key, none of the SDK's own variables, and no waiting between retries."""
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    for name in ("OPENAI_API_KEY", "OPENAI_ADMIN_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_BASE_URL", "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("time.sleep", lambda seconds: None)


# -- the request ------------------------------------------------------------------------------------


def test_missing_key_is_a_backend_error_that_names_the_variable(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-must-never-be-used")
    with pytest.raises(BackendError, match="OPENROUTER_API_KEY"):
        OpenRouterBackend("google/gemini-4-neon", 32_000)
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    with pytest.raises(BackendError, match="OPENROUTER_API_KEY"):
        OpenRouterBackend("google/gemini-4-neon", 32_000)


def test_request_carries_the_conversation_the_tools_the_limit_and_the_pin_and_nothing_else():
    server = Server(completion())
    made = backend(server)
    made.send(user_text="Build the arm.")
    request, body = server.requests[0], server.body(0)
    assert request.method == "POST" and str(request.url) == "https://openrouter.ai/api/v1/chat/completions" == BASE_URL + "/chat/completions"
    assert set(body) == {"model", "messages", "tools", "max_tokens", "provider"}  # no temperature, top_p, reasoning, models, user, session_id, stream
    assert body["model"] == "google/gemini-4-neon" and body["max_tokens"] == 32_000
    assert body["messages"] == [{"role": "system", "content": "You are the system prompt."}, {"role": "user", "content": "Build the arm."}]
    assert body["tools"] == [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in TOOLS]
    assert body["provider"] == {"only": ["google-ai-studio"], "allow_fallbacks": False}


@pytest.mark.parametrize("model, upstream", [("google/gemini-4-neon", "google-ai-studio"), ("openai/gpt-6.2-astra", "openai"), ("anthropic/claude-fable-5.2", "anthropic")])
def test_upstream_is_pinned_to_the_models_own_lab_with_fallbacks_off(model, upstream):
    server = Server(completion())
    made = backend(server, model)
    made.send(user_text="Hello.")
    assert server.body()["provider"] == {"only": [upstream], "allow_fallbacks": False}
    assert "models" not in server.body()
    settings = made.settings()
    assert settings["extra_body"] == {"provider": {"only": [upstream], "allow_fallbacks": False}}
    assert settings["max_output_tokens"] == 32_000 and settings["fallback_model"] is None and settings["route"] == BASE_URL
    assert settings["reasoning_effort"] == settings["temperature"] == settings["top_p"] == "provider default"


def test_a_lab_without_a_pinned_upstream_is_refused_before_any_request():
    with pytest.raises(BackendError, match="no upstream is pinned"):
        OpenRouterBackend("meta-llama/llama-3.3-70b-instruct", 32_000)


def test_reasoning_effort_is_sent_only_when_asked_for_and_recorded():
    server = Server(completion())
    made = backend(server, "openai/gpt-6.2-astra", reasoning_effort="xhigh")
    made.send(user_text="Hello.")
    body = server.body()
    assert body["reasoning"] == {"effort": "xhigh"}
    assert set(body) == {"model", "messages", "tools", "max_tokens", "provider", "reasoning"} and "reasoning_effort" not in body
    assert made.settings()["reasoning_effort"] == "xhigh" and made.settings()["extra_body"]["reasoning"] == {"effort": "xhigh"}
    with pytest.raises(BackendError, match="unknown reasoning effort"):
        OpenRouterBackend("openai/gpt-6.2-astra", 32_000, reasoning_effort="highest")


def test_no_identifying_header_leaves_the_machine(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-must-never-be-used")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-private")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-private")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Title: My App\nHTTP-Referer: https://example.com")
    server = Server(completion())
    backend(server).send(user_text="Hello.")
    headers = server.requests[0].headers
    assert {name.lower() for name in headers} <= SENT_HEADERS
    for name in ("http-referer", "x-title", "x-openrouter-title", "x-openrouter-categories", "openai-organization", "openai-project", "x-session-id", "x-stainless-os", "x-stainless-arch", "x-stainless-runtime-version"):
        assert name not in headers
    assert headers["authorization"] == f"Bearer {FAKE_KEY}"  # the OpenRouter key, never OPENAI_API_KEY
    assert headers["user-agent"].startswith("OpenAI/Python ")  # the SDK's own name, no app name
    assert "private" not in str(dict(headers)) and "example.com" not in str(dict(headers))


def test_the_key_is_not_kept_or_shown_by_the_back_end():
    made = backend(Server(completion()))
    assert FAKE_KEY not in json.dumps(made.settings()) and FAKE_KEY not in repr(made)
    assert not [name for name, value in vars(made).items() if value == FAKE_KEY]


# -- tool calls and the conversation ----------------------------------------------------------------


def test_tool_calls_are_parsed_and_bad_arguments_do_not_crash():
    message = tool_call_message(
        ("call_a", "write_file", '{"path": "design.json", "content": "{}"}'),
        ("call_b", "check", '{"seed": 1'),  # cut off: not valid JSON
        ("call_c", "check", "[1, 2]"),  # valid JSON, not an object
        ("call_d", "check", ""),  # a call without arguments
        ("call_e", "check", {"seed": 1}),  # an object where the API promises a string
    )
    turn = backend(Server(completion(message, finish="tool_calls"))).send(user_text="Build the arm.")
    assert turn.stop == "tool_calls" and turn.text == ""
    a, b, c, d, e = turn.tool_calls
    assert (a.id, a.name, a.args, a.error) == ("call_a", "write_file", {"path": "design.json", "content": "{}"}, None)
    assert (b.id, b.name, b.args) == ("call_b", "check", None) and "not valid JSON" in b.error
    assert (c.id, c.name, c.args) == ("call_c", "check", None) and "not a JSON object" in c.error
    assert (d.id, d.name, d.args, d.error) == ("call_d", "check", {}, None)
    assert (e.id, e.name, e.args) == ("call_e", "check", None) and e.error


def test_tool_results_go_back_as_tool_messages_and_the_assistant_message_goes_back_unchanged():
    first = completion(tool_call_message(("call_a", "write_file", '{"path": "design.json", "content": "{}"}'), ("call_b", "check", "{}")), finish="tool_calls")
    canned = copy.deepcopy(first)
    server = Server(first, completion())
    made = backend(server, "openai/gpt-6.2-astra")
    turn = made.send(user_text="Build the arm.")
    final = made.send(results=[ToolResult(turn.tool_calls[0], "wrote design.json"), ToolResult(turn.tool_calls[1], "error: the design has no base", is_error=True)])
    assert final.stop == "end" and final.text == "Done." and final.tool_calls == []

    sent = server.body(1)["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool", "tool"]
    assert sent[:2] == server.body(0)["messages"]  # append-only: what was sent before is sent again as it was
    assert sent[2] == canned["choices"][0]["message"]  # every field, nulls and unknown ones included
    assert sent[2]["reasoning_details"] == REASONING_DETAILS
    assert sent[3] == {"role": "tool", "tool_call_id": "call_a", "content": "wrote design.json"}
    assert sent[4] == {"role": "tool", "tool_call_id": "call_b", "content": "error: the design has no base"}
    assert server.body(1)["tools"] == server.body(0)["tools"]  # the tools go with every request
    assert [m["role"] for m in made.messages] == ["system", "user", "assistant", "tool", "tool", "assistant"]


def test_a_user_message_after_a_turn_without_tool_calls_is_appended():
    server = Server(completion(), completion())
    made = backend(server)
    made.send(user_text="Build the arm.")
    made.send(user_text="Please use the tools.")
    assert [m["role"] for m in server.body(1)["messages"]] == ["system", "user", "assistant", "user"]
    assert server.body(1)["messages"][2] == {"role": "assistant", "content": "Done.", "refusal": None, "reasoning": None}


def test_the_turn_names_the_served_model_and_keeps_the_response_as_it_came():
    canned = completion(tool_call_message(("call_a", "check", "{}")), finish="tool_calls", openrouter_metadata={"strategy": "direct"})
    turn = backend(Server(copy.deepcopy(canned))).send(user_text="Build the arm.")
    assert turn.served_model == "google/gemini-4-neon-20261118"
    assert turn.raw == canned
    json.dumps(turn.raw)  # a plain dict, ready for the transcript


def test_content_given_as_parts_is_joined():
    message = {"role": "assistant", "content": [{"type": "text", "text": "First."}, {"type": "text", "text": "Second."}]}
    assert backend(Server(completion(message))).send(user_text="Hello.").text == "First.\nSecond."


# -- usage, cost, stop reasons ------------------------------------------------------------------------


def test_usage_and_the_reported_cost_are_read():
    usage = backend(Server(completion())).send(user_text="Hello.").usage
    # 1000 prompt tokens of which 600 were read from the cache and 100 written to it; 250 output tokens of which 200 reasoning
    assert usage == Usage(input=300, cached_input=600, cache_write=100, output=250, reasoning=200, reported_cost_usd=0.00675)
    assert pricing.cost_usd("openrouter", "google/gemini-4-neon", usage) == 0.00675  # the reported charge wins over the price table


def test_usage_without_details_or_cost_falls_back_to_the_price_table():
    usage = backend(Server(completion(usage={"prompt_tokens": 2_000_000, "completion_tokens": 1_000_000, "total_tokens": 3_000_000}))).send(user_text="Hello.").usage
    assert usage == Usage(input=2_000_000, output=1_000_000) and usage.reported_cost_usd is None
    assert pricing.cost_usd("openrouter", "google/gemini-4-neon", usage) == pytest.approx(2 * 3.00 + 15.00)
    assert backend(Server(completion(usage={}))).send(user_text="Hello.").usage == Usage()


def test_with_the_accounts_own_provider_key_the_upstream_cost_is_added():
    byok = {**USAGE, "is_byok": True, "cost": 0.0003, "cost_details": {"upstream_inference_cost": 0.0065}}
    assert backend(Server(completion(usage=byok))).send(user_text="Hello.").usage.reported_cost_usd == pytest.approx(0.0068)
    unknown = {**USAGE, "is_byok": True, "cost": 0.0, "cost_details": {"upstream_inference_cost": None}}
    assert backend(Server(completion(usage=unknown))).send(user_text="Hello.").usage.reported_cost_usd is None


def test_prices_and_aliases_for_the_openrouter_ids():
    assert pricing.PRICES["gemini-4-neon"] == {"input": 3.00, "cached_input": 0.15, "cache_write": 0.0, "output": 15.00}
    assert pricing.canonical("google/gemini-4-neon") == "gemini-4-neon"
    assert pricing.canonical("openai/gpt-6.2-astra") == "gpt-6.2-astra"
    assert pricing.canonical("anthropic/claude-fable-5.2") == "claude-fable-5-2"
    million = Usage(input=1_000_000, cached_input=1_000_000, output=1_000_000)
    assert pricing.cost_usd("openrouter", "google/gemini-4-neon", million) == pytest.approx(3.00 + 0.15 + 15.00)
    assert pricing.cost_usd("openrouter", "openai/gpt-6.2-astra", million) == pytest.approx(8.00 + 0.40 + 40.00)
    assert pricing.cost_usd("openrouter", "anthropic/claude-fable-5.2", million) == pytest.approx(8.00 + 0.20 + 40.00)


@pytest.mark.parametrize("finish, stop", [("tool_calls", "tool_calls"), ("stop", "end"), ("length", "max_tokens"), ("content_filter", "refusal"), ("error", "other"), ("something_new", "other"), (None, "other")])
def test_finish_reasons_map_to_stops(finish, stop):
    assert backend(Server(completion(finish=finish))).send(user_text="Hello.").stop == stop


def test_a_refusal_in_the_message_is_a_refusal():
    message = {"role": "assistant", "content": None, "refusal": "I can't help with that."}
    turn = backend(Server(completion(message, finish="content_filter"))).send(user_text="Hello.")
    assert turn.stop == "refusal" and turn.tool_calls == [] and turn.raw["choices"][0]["message"]["refusal"] == "I can't help with that."


def test_reasoning_that_used_the_whole_limit_is_max_tokens_with_no_text():
    usage = {"prompt_tokens": 50, "completion_tokens": 32_000, "total_tokens": 32_050, "completion_tokens_details": {"reasoning_tokens": 32_000}}
    turn = backend(Server(completion({"role": "assistant", "content": ""}, finish="length", usage=usage))).send(user_text="Hello.")
    assert (turn.stop, turn.text, turn.usage.output, turn.usage.reasoning) == ("max_tokens", "", 32_000, 32_000)


# -- failures -----------------------------------------------------------------------------------------


def test_401_is_a_backend_error_without_the_key():
    server = Server(error(401, f"Invalid API key: {FAKE_KEY} is not an OpenRouter API key"))
    with pytest.raises(BackendError) as failure:
        backend(server).send(user_text="Hello.")
    assert "authentication failed (401)" in str(failure.value) and "OPENROUTER_API_KEY" in str(failure.value)
    assert FAKE_KEY not in str(failure.value) and len(server.requests) == 1  # not retried


@pytest.mark.parametrize("status", [429, 500, 502, 503, 524, 529])
def test_429_and_5xx_are_retried_then_a_backend_error_without_the_key(status):
    server = Server(error(status, f"Upstream said no to {FAKE_KEY}", "rate_limit_exceeded" if status == 429 else "provider_unavailable"))
    with pytest.raises(BackendError) as failure:
        backend(server).send(user_text="Hello.")
    assert str(status) in str(failure.value) and "Upstream said no" in str(failure.value)
    assert FAKE_KEY not in str(failure.value) and FAKE_KEY not in repr(failure.value)
    assert failure.value.__cause__ is None  # the SDK's own error, which holds the request, is not chained
    assert len(server.requests) == 5  # the first attempt and max_retries=4


def test_a_retry_that_succeeds_is_one_turn():
    server = Server(error(503, "No provider available"), completion())
    made = backend(server)
    assert made.send(user_text="Hello.").text == "Done."
    assert len(server.requests) == 2 and [m["role"] for m in made.messages] == ["system", "user", "assistant"]


@pytest.mark.parametrize("status", [400, 402, 403, 404])
def test_other_statuses_are_backend_errors_and_not_retried(status):
    server = Server(error(status, "No endpoints found matching your data policy", "invalid_request"))
    with pytest.raises(BackendError, match=rf"the API answered {status} \(invalid_request\): .*No endpoints found"):
        backend(server).send(user_text="Hello.")
    assert len(server.requests) == 1


def test_no_connection_is_a_backend_error():
    server = Server(httpx2.ConnectError("no route to host"))
    with pytest.raises(BackendError, match="could not reach the API"):
        backend(server).send(user_text="Hello.")
    assert len(server.requests) == 5


def test_an_error_in_a_200_body_is_a_backend_error():
    only_error = {"id": "gen-1", "error": {"code": 502, "message": "Provider disconnected mid-stream", "metadata": {"error_type": "provider_unavailable"}}}
    with pytest.raises(BackendError, match="502.*provider_unavailable.*Provider disconnected"):
        backend(Server(only_error)).send(user_text="Hello.")
    on_choice = completion({"role": "assistant", "content": "partial out"}, finish="error")
    on_choice["choices"][0]["error"] = {"code": 504, "message": "The provider timed out", "metadata": {"error_type": "timeout"}}
    made = backend(Server(on_choice))
    with pytest.raises(BackendError, match="504.*timeout.*timed out"):
        made.send(user_text="Hello.")
    assert [m["role"] for m in made.messages] == ["system", "user"]  # the partial message is not kept
    with pytest.raises(BackendError, match="no choices"):
        backend(Server({"id": "gen-1", "object": "chat.completion", "choices": []})).send(user_text="Hello.")


def test_a_body_that_is_not_a_chat_completion_is_a_backend_error():
    for reply in (httpx2.Response(200, text="<html>gateway</html>", headers={"content-type": "text/html"}), httpx2.Response(200, text="{not json", headers={"content-type": "application/json"})):
        with pytest.raises(BackendError):
            backend(Server(reply)).send(user_text="Hello.")


@pytest.mark.parametrize("error_type", ["refusal", "content_policy_violation"])
def test_a_refusal_reported_as_an_error_is_recorded_as_a_refusal(error_type):
    turn = backend(Server(error(403, "The model refused to respond", error_type))).send(user_text="Hello.")
    assert (turn.stop, turn.text, turn.tool_calls, turn.usage) == ("refusal", "", [], Usage())
    assert turn.raw == {"error": {"code": 403, "message": "The model refused to respond", "metadata": {"error_type": error_type}}}
    in_body = {"id": "gen-1", "error": {"code": 403, "message": "Blocked by a content filter", "metadata": {"error_type": error_type}}}
    assert backend(Server(in_body)).send(user_text="Hello.").stop == "refusal"
    with pytest.raises(BackendError, match="the API answered 403"):  # a guardrail or a permission is not a refusal
        backend(Server(error(403, "Key lacks permission", "permission_denied"))).send(user_text="Hello.")


# -- the route ----------------------------------------------------------------------------------------


def test_make_builds_the_back_end_for_the_route(tmp_path):
    assert "openrouter" in ROUTES
    for model in ("google/gemini-4-neon", "openai/gpt-6.2-astra", "anthropic/claude-fable-5.2"):
        made = make(f"openrouter:{model}", "t1_reach", tmp_path, 16_000)
        assert isinstance(made, OpenRouterBackend) and (made.provider, made.model, made.max_output_tokens) == ("openrouter", model, 16_000)
        assert made.client.max_retries == 4 and made.client.timeout == 1800.0 and str(made.client.base_url).rstrip("/") == BASE_URL
        assert made.settings()["reasoning_effort"] == "provider default" and "reasoning" not in made.extra_body
    asked = make("openrouter:google/gemini-4-neon", "t1_reach", tmp_path, 16_000, reasoning_effort="xhigh")
    assert asked.settings()["reasoning_effort"] == "xhigh" and asked.extra_body["reasoning"] == {"effort": "xhigh"}
    assert make("fake:idle", "t1_reach", tmp_path, 16_000, reasoning_effort="xhigh").provider == "fake"  # other routes ignore it
