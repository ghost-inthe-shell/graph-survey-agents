from dataclasses import asdict, dataclass, field
from typing import Any, Literal


PublicationType = Literal[
    "preprint",
    "conference",
    "journal",
    "workshop",
    "book_chapter",
    "thesis",
    "unknown",
]


@dataclass(slots=True)
class PaperCard:
    # Core fields
    paper_id: str
    title: str
    source: str
    authors: list[str] = field(default_factory=list)
    # Optional fields
    year: int | None = None
    published_date: str | None = None
    updated_date: str | None = None
    publication_type: PublicationType = "unknown"
    venue: str | None = None
    abstract: str = ""
    doi: str | None = None
    arxiv_id: str | None = None
    url: str | None = None
    pdf_url: str | None = None
    categories: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    citation_count: int | None = None
    source_platforms: list[str] = field(default_factory=list)
    fetched_at: str | None = None

    short_name: str | None = None
    problem: str | None = None
    method: str | None = None
    core_contribution: str | None = None
    limitations: str | None = None
    code_url: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.source_platforms and self.source:
            self.source_platforms.append(self.source)

    @property
    def display_name(self) -> str:
        return self.short_name or self.title

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
