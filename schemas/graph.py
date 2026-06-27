from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal
import re

from .paper import PaperCard


NodeKind = Literal["paper", "method", "model", "dataset", "benchmark", "task", "concept"]

RelationType = Literal[
    "extends",
    "improves",
    "simplifies",
    "replaces",
    "combines",
    "contrasts_with",
    "inspired_by",
    "parallel_branch",
    "introduces_component",
    "removes_assumption",
    "adapts_to_new_backbone",
    "unifies",
    "uses",
    "evaluates_on",
    "temporal_before",
    "unknown",
]

RelationStatus = Literal["proposed", "verified", "needs_review", "rejected"]


@dataclass(slots=True)
class GraphNode:
    node_id: str
    label: str
    kind: NodeKind = "paper"
    paper_id: str | None = None
    description: str = ""
    aliases: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class Evidence:
    source_id: str
    text: str = ""
    url: str | None = None
    locator: str | None = None
    note: str = ""
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RelationEdge:
    source: str
    target: str
    relation_type: RelationType
    claim: str
    edge_id: str | None = None
    evidence: list[Evidence] = field(default_factory=list)
    confidence: float | None = None
    status: RelationStatus = "proposed"
    rationale: str = ""
    discovered_by: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.edge_id is None:
            self.edge_id = make_edge_id(self.source, self.relation_type, self.target)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ResearchGraph:
    topic: str
    papers: list[PaperCard] = field(default_factory=list)
    nodes: list[GraphNode] = field(default_factory=list)
    edges: list[RelationEdge] = field(default_factory=list)
    scope: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
    )
    extra: dict[str, Any] = field(default_factory=dict)

    def add_paper(self, paper: PaperCard) -> None:
        self.papers.append(paper)

    def add_node(self, node: GraphNode) -> None:
        self.nodes.append(node)

    def add_edge(self, edge: RelationEdge) -> None:
        self.edges.append(edge)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_edge_id(source: str, relation_type: str, target: str) -> str:
    raw = f"{source}_{relation_type}_{target}".lower()
    return re.sub(r"[^a-z0-9]+", "_", raw).strip("_")
