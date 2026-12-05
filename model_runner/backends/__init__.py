"""One adapter per way of reaching a model. ``make`` turns ``route:model`` into a backend.

    fake:reference | fake:idle | fake:broken     scripted stand-ins, free, never a model result
    anthropic:<model id>                         Anthropic's own API, credentials from the environment
    vercel-anthropic:<gateway model id>          the same Messages API through Vercel's AI Gateway,
                                                 key from AI_GATEWAY_API_KEY, upstream pinned to Anthropic
    openrouter:<lab>/<model id>                  OpenRouter's Chat Completions API, key from OPENROUTER_API_KEY,
                                                 upstream pinned to the model's own lab, fallbacks off
"""

from __future__ import annotations

from model_runner.backends.base import Backend, BackendError

ROUTES = ("fake", "anthropic", "vercel-anthropic", "openrouter")
GATEWAY_URL = "https://ai-gateway.vercel.sh"


def make(spec: str, task_id: str, repo_root, max_output_tokens: int, reasoning_effort: str | None = None) -> Backend:
    """``reasoning_effort`` is used by the openrouter route only; None leaves reasoning at the provider default."""
    route, _, model = spec.partition(":")
    if not model:
        raise BackendError(f"a model is written route:model, for example fake:reference; got {spec!r}")
    if route == "fake":
        from model_runner.backends.fake import FakeBackend

        return FakeBackend(model, task_id, repo_root)
    if route == "anthropic":
        from model_runner.backends.anthropic_backend import AnthropicBackend

        return AnthropicBackend(model, max_output_tokens)
    if route == "vercel-anthropic":
        from model_runner.backends.anthropic_backend import AnthropicBackend

        return AnthropicBackend(model, max_output_tokens, base_url=GATEWAY_URL, api_key_env="AI_GATEWAY_API_KEY", extra_body={"providerOptions": {"gateway": {"only": ["anthropic"]}}}, provider="vercel-anthropic")
    if route == "openrouter":
        from model_runner.backends.openrouter_backend import OpenRouterBackend

        return OpenRouterBackend(model, max_output_tokens, reasoning_effort=reasoning_effort)
    raise BackendError(f"unknown route {route!r}; there are: {', '.join(ROUTES)}")
