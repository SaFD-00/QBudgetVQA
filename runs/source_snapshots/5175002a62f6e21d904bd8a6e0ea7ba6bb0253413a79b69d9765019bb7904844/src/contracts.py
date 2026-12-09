"""Small interfaces shared by policies, inference, and the experiment runner."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class View:
    image: Any
    token_limit: int
    label: str = "overview"
    bbox: tuple[int, int, int, int] | None = None


@dataclass
class CallResult:
    text: str
    answer: str | None
    choice_logits: dict[str, float]
    usage: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PolicyResult:
    answer: str
    calls: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

