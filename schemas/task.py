from dataclasses import asdict, dataclass, field
from typing import Any, Literal


TaskStatus = Literal["success", "partial", "error"]
FindingSeverity = Literal["info", "low", "medium", "high"]


@dataclass(slots=True)
class AgentTask:
    task_id: str
    from_agent: str
    to_agent: str
    task_type: str
    instructions: str = ""
    input_refs: dict[str, list[str]] = field(default_factory=dict)
    expected_output: str | None = None
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ReviewFinding:
    target: str
    problem: str
    severity: FindingSeverity = "medium"
    suggested_action: str | None = None
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentResult:
    task_id: str
    agent: str
    status: TaskStatus
    output: Any | None = None
    findings: list[ReviewFinding] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
