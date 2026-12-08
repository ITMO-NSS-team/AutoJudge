"""Immutable transport settings for evaluation clients."""

from dataclasses import dataclass
from typing import Self


@dataclass(frozen=True)
class TransportSettings:
    endpoint: str = "https://openrouter.ai/api/v1/chat/completions"
    api_model: str = ""
    provider: str = ""
    max_output_tokens: int = 1_000_000
    request_concurrency: int = 4
    reasoning_enabled: bool = False
    reasoning_effort: str | None = None
    no_reasoning: bool = False
    structured_outputs: bool = False

    @classmethod
    def deepseek_go(
        cls,
        *,
        max_output_tokens: int = 1_000_000,
        structured_outputs: bool = False,
    ) -> Self:
        return cls(
            endpoint=(
                "https://opencode.ai/inference/go/openai/v1/chat/completions"
            ),
            api_model="deepseek-v4.1-flash",
            provider="go",
            max_output_tokens=max_output_tokens,
            reasoning_enabled=True,
            structured_outputs=structured_outputs,
        )
