"""Immutable identities and transport settings shared by experiment entry points."""

from dataclasses import dataclass
from pathlib import Path

from run_accounting import identity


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
    def deepseek_go(cls, *, max_output_tokens: int = 1_000_000, structured_outputs: bool = False):
        return cls(
            endpoint="https://opencode.ai/inference/go/openai/v1/chat/completions",
            api_model="deepseek-v4.1-flash",
            provider="go",
            max_output_tokens=max_output_tokens,
            reasoning_enabled=True,
            structured_outputs=structured_outputs,
        )


@dataclass(frozen=True)
class ExperimentConfig:
    base: Path
    tag: str
    judges: int
    model: str = "deepseek/deepseek-v4.1-flash"
    subsets: tuple[str, ...] = ("hand", "algo")
    pool_mode: str = "per-trace"
    date: str = "08.12.2026"

    def __post_init__(self):
        if not self.subsets or len(self.subsets) != len(set(self.subsets)):
            raise ValueError("Subsets must be nonempty and unique")
        if self.judges < 1:
            raise ValueError("At least one intermediate judge is required")
        if self.pool_mode not in ("per-trace", "reused"):
            raise ValueError("Unknown pool mode")

    @property
    def root(self) -> Path:
        return (
            self.base
            / ("artifacts-" + self.tag)
            / self.model.replace("/", "__")
            / f"judges-{self.judges}"
        )

    @property
    def run_id(self) -> str:
        return identity(self.root)["run_id"]

    @property
    def status_path(self) -> Path:
        return self.base / (self.tag + "-status.json")

    @property
    def protocol_path(self) -> Path:
        return self.base / (self.tag + "-protocol.json")
