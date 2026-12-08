"""Local experiment identities and artifact paths."""

from dataclasses import dataclass
from pathlib import Path

from experiments.open_models.tracking.run_identity_and_costs import identity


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
