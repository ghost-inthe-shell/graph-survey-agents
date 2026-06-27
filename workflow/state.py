from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, TextIO


WorkflowStatus = Literal["created", "running", "success", "partial", "error"]
WorkflowStage = Literal[
    "discovery",
    "planning",
    "search",
    "dedupe",
    "profile",
    "relation",
    "graph",
    "verify",
    "diagram",
]


@dataclass(slots=True)
class WorkflowEvent:
    """ Represents an event in the workflow, such as a status update or error message. """
    stage: WorkflowStage | str
    message: str
    level: Literal["info", "warning", "error"] = "info"
    agent: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format(self) -> str:
        return format_workflow_event(self)


@dataclass(slots=True)
class GraphSurveyState:
    """ Represents the state of a graph survey workflow. """
    topic: str
    scope: str = ""
    status: WorkflowStatus = "created"

    discovery: dict[str, Any] | None = None
    plan: dict[str, Any] | None = None
    coverage_report: dict[str, Any] | None = None
    branch_results: list[dict[str, Any]] = field(default_factory=list)
    search_results: list[dict[str, Any]] = field(default_factory=list)
    papers: list[dict[str, Any]] = field(default_factory=list)
    survey_papers: list[dict[str, Any]] = field(default_factory=list)
    profiles: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    graph: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    verification_history: list[dict[str, Any]] = field(default_factory=list)
    graph_patch: dict[str, Any] | None = None
    graph_patch_ops: list[dict[str, Any]] = field(default_factory=list)
    diagram: dict[str, Any] | None = None

    events: list[WorkflowEvent] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    verbose: bool = False
    rollout_path: str | None = None
    readable_log_path: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def mark_running(self) -> None:
        self.status = "running"
        self.touch()

    def mark_success(self) -> None:
        self.status = "success"
        self.touch()

    def mark_partial(self, message: str | None = None) -> None:
        self.status = "partial"
        if message:
            self.add_event("verify", message, level="warning")
        self.touch()

    def mark_error(self, message: str) -> None:
        self.status = "error"
        self.errors.append(message)
        self.add_event("workflow", message, level="error")
        self.touch()

    def add_event(
        self,
        stage: WorkflowStage | str,
        message: str,
        *,
        level: Literal["info", "warning", "error"] = "info",
        agent: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        event = WorkflowEvent(
            stage=stage,
            message=message,
            level=level,
            agent=agent,
            data=data or {},
        )
        self.events.append(event)
        self.touch()
        if self.verbose:
            print(format_workflow_event(event))

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def summary(self) -> dict[str, Any]:
        graph = self.graph or {}
        verification = self.verification or {}
        diagram = self.diagram or {}
        findings = verification.get("findings") or []
        coverage = self.coverage_report or {}
        graph_patch = self.graph_patch or {}
        return {
            "topic": self.topic,
            "scope": self.scope,
            "status": self.status,
            "discovery_status": (self.discovery or {}).get("status"),
            "coverage_status": coverage.get("status"),
            "coverage_issue_count": len(coverage.get("issues") or []),
            "branch_count": len(self.branch_results),
            "paper_count": len(self.papers),
            "survey_count": len(self.survey_papers),
            "profile_count": len(self.profiles),
            "edge_count": len(self.edges),
            "node_count": len(graph.get("nodes") or []),
            "finding_count": len(findings),
            "verification_status": verification.get("status"),
            "verification_count": len(self.verification_history),
            "graph_patch_status": graph_patch.get("status"),
            "graph_patch_op_count": len(self.graph_patch_ops),
            "diagram_format": diagram.get("format"),
            "event_count": len(self.events),
            "error_count": len(self.errors),
            "rollout_path": self.rollout_path,
            "readable_log_path": self.readable_log_path,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def format_summary(
        self,
        *,
        include_events: bool = True,
        max_events: int | None = 20,
        include_errors: bool = True,
    ) -> str:
        summary = self.summary()
        lines = [
            "Graph Survey Workflow Summary",
            f"Topic: {summary['topic']}",
            f"Scope: {summary['scope'] or '(none)'}",
            f"Status: {summary['status']}",
            f"Discovery: {summary['discovery_status'] or '(none)'}",
            (
                "Coverage: "
                f"{summary['coverage_status'] or '(none)'} "
                f"(issues={summary['coverage_issue_count']})"
            ),
            (
                "Counts: "
                f"branches={summary['branch_count']}, "
                f"papers={summary['paper_count']}, "
                f"surveys={summary['survey_count']}, "
                f"profiles={summary['profile_count']}, "
                f"edges={summary['edge_count']}, "
                f"nodes={summary['node_count']}, "
                f"findings={summary['finding_count']}"
            ),
            (
                "Verification: "
                f"{summary['verification_status'] or '(none)'} "
                f"(runs={summary['verification_count']}, "
                f"patch={summary['graph_patch_status'] or '(none)'}, "
                f"ops={summary['graph_patch_op_count']})"
            ),
            f"Diagram: {summary['diagram_format'] or '(none)'}",
            f"Rollout log: {summary['rollout_path'] or '(none)'}",
            f"Readable log: {summary['readable_log_path'] or '(none)'}",
            f"Events: {summary['event_count']}",
        ]
        if include_errors and self.errors:
            lines.append("Errors:")
            lines.extend(f"- {error}" for error in self.errors)
        if include_events:
            lines.append("Recent events:")
            lines.extend(self.format_events(max_events=max_events).splitlines() or ["(none)"])
        return "\n".join(lines)

    def format_events(
        self,
        *,
        max_events: int | None = None,
        level: Literal["info", "warning", "error"] | None = None,
        stage: str | None = None,
    ) -> str:
        events = self.events
        if level:
            events = [event for event in events if event.level == level]
        if stage:
            events = [event for event in events if event.stage == stage]
        if max_events is not None:
            events = events[-max_events:]
        return "\n".join(format_workflow_event(event) for event in events)

    def print_summary(
        self,
        *,
        include_events: bool = True,
        max_events: int | None = 20,
        include_errors: bool = True,
        file: TextIO | None = None,
    ) -> None:
        print(
            self.format_summary(
                include_events=include_events,
                max_events=max_events,
                include_errors=include_errors,
            ),
            file=file,
        )

    def print_events(
        self,
        *,
        max_events: int | None = None,
        level: Literal["info", "warning", "error"] | None = None,
        stage: str | None = None,
        file: TextIO | None = None,
    ) -> None:
        print(
            self.format_events(max_events=max_events, level=level, stage=stage),
            file=file,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("verbose", None)
        return data


def format_workflow_event(event: WorkflowEvent) -> str:
    agent = f" agent={event.agent}" if event.agent else ""
    data = f" data={event.data}" if event.data else ""
    return f"{event.created_at} [{event.level}] {event.stage}{agent}: {event.message}{data}"
