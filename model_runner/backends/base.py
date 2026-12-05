"""What every model back end looks like to the loop.

The loop is provider-neutral. A back end keeps the conversation in its provider's own format
(thinking blocks, reasoning items and thought signatures must be sent back unchanged, and each
provider spells them differently) and exposes two calls: ``start`` and ``send``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict | None  # None when the provider returned arguments that are not a JSON object
    error: str | None = None


@dataclass
class ToolResult:
    call: ToolCall
    text: str
    is_error: bool = False


@dataclass
class Usage:
    """Token counts of one response. ``input`` is the part billed at the full input price."""

    input: int = 0
    cached_input: int = 0  # read from the provider's prompt cache
    cache_write: int = 0  # written to the cache (Anthropic bills these separately)
    output: int = 0  # everything billed as output, reasoning included
    reasoning: int = 0  # the part of ``output`` that was reasoning, when the provider says
    reported_cost_usd: float | None = None  # some gateways return the charge with the response

    def add(self, other: "Usage") -> None:
        self.input += other.input
        self.cached_input += other.cached_input
        self.cache_write += other.cache_write
        self.output += other.output
        self.reasoning += other.reasoning
        if other.reported_cost_usd is not None:
            self.reported_cost_usd = (self.reported_cost_usd or 0.0) + other.reported_cost_usd

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Turn:
    """One response of the model."""

    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    stop: str  # "tool_calls", "end", "max_tokens", "refusal" or "other"
    served_model: str | None = None  # the model id the provider says answered
    raw: dict = field(default_factory=dict)  # the provider's response, for the log


class BackendError(Exception):
    """The provider could not be reached or rejected the request. The attempt ends and says so."""


class Backend:
    """Base class. ``provider`` and ``model`` identify what is being measured."""

    provider = "base"

    def __init__(self, model: str, max_output_tokens: int):
        self.model = model
        self.max_output_tokens = max_output_tokens

    def settings(self) -> dict:
        """Request settings that are not the provider's default, for the record."""
        return {"max_output_tokens": self.max_output_tokens}

    def start(self, system: str, tools: list[dict]) -> None:
        raise NotImplementedError

    def send(self, user_text: str | None = None, results: list[ToolResult] | None = None) -> Turn:
        """Send either a user message or the results of the previous turn's tool calls."""
        raise NotImplementedError


OPAQUE_KEYS = {"signature", "encrypted_content", "thought_signature", "thoughtSignature", "data"}


def trim_for_log(value, limit: int = 400):
    """A copy of a provider response with opaque blobs shortened, so transcripts stay readable."""
    if isinstance(value, dict):
        return {k: (f"<{len(v)} chars>" if k in OPAQUE_KEYS and isinstance(v, (str, bytes)) and len(v) > limit else trim_for_log(v, limit)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [trim_for_log(v, limit) for v in value]
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return value
