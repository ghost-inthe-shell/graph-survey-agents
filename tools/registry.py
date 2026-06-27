import json
import threading
from collections.abc import Iterable
from copy import deepcopy
from typing import Any

from .base import Tool


class ToolDisabledError(RuntimeError):
    """Raised when a tool is disabled by the circuit breaker."""


class ToolRegistry:
    """A registry for tools that can be used by an agent."""

    _health_lock = threading.Lock()
    _disabled_tools: dict[str, str] = {}

    def __init__(
        self,
        tools: Iterable[Tool] | None = None,
        *,
        max_result_chars: int = 24_000,
        full_result_items: int = 8,
        summary_result_items: int = 40,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self.max_result_chars = max_result_chars
        self.full_result_items = full_result_items
        self.summary_result_items = summary_result_items
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            # raise ValueError(f"Tool already registered: {tool.name}")
            print(f"Warning: Tool already registered, overwriting: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"Unknown tool: {name}") from exc

    def list(self) -> list[Tool]:
        return [
            tool
            for name, tool in self._tools.items()
            if not self.is_disabled(name)
        ]

    @classmethod
    def disable(cls, name: str, reason: str) -> None:
        with cls._health_lock:
            cls._disabled_tools[name] = reason

    @classmethod
    def enable(cls, name: str) -> None:
        with cls._health_lock:
            cls._disabled_tools.pop(name, None)

    @classmethod
    def disabled_reason(cls, name: str) -> str | None:
        with cls._health_lock:
            return cls._disabled_tools.get(name)

    @classmethod
    def reset_health(cls) -> None:
        with cls._health_lock:
            cls._disabled_tools.clear()

    def is_disabled(self, name: str) -> bool:
        return self.disabled_reason(name) is not None

    def execute(self, name: str, arguments: dict) -> str:
        reason = self.disabled_reason(name)
        if reason:
            raise ToolDisabledError(f"Tool {name} is disabled: {reason}")
        try:
            result = self.get(name).run(**arguments)
        except Exception as exc:
            if _is_auth_401(exc):
                self.disable(name, str(exc))
            raise
        return compact_tool_result(
            result,
            max_chars=self.max_result_chars,
            full_items=self.full_result_items,
            summary_items=self.summary_result_items,
        )


def compact_tool_result(
    result: str,
    *,
    max_chars: int = 24_000,
    full_items: int = 8,
    summary_items: int = 40,
) -> str:
    """Reduce oversized tool JSON before it is fed back to the model."""

    if max_chars < 0 or len(result) <= max_chars:
        return result
    try:
        data = json.loads(result)
    except Exception:
        return _truncate_text_result(result, max_chars)

    for candidate_full_items in _result_item_budgets(full_items):
        compacted = _compact_json_value(
            data,
            full_items=candidate_full_items,
            summary_items=summary_items,
        )
        text = json.dumps(compacted, ensure_ascii=False, indent=2)
        if len(text) <= max_chars:
            return text
    return _truncate_text_result(text, max_chars)


def _compact_json_value(value: Any, *, full_items: int, summary_items: int) -> Any:
    if isinstance(value, dict):
        data = deepcopy(value)
        for key in ("papers", "results", "data", "items"):
            if isinstance(data.get(key), list) and _looks_like_paper_list(data[key]):
                _compact_paper_list(data, key, full_items=full_items, summary_items=summary_items)
        for key in ("edges", "citations", "references"):
            if isinstance(data.get(key), list):
                _compact_generic_list(data, key, full_items=full_items, summary_items=summary_items)
        for key, item in list(data.items()):
            if isinstance(item, str):
                data[key] = _truncate_field(key, item)
            elif isinstance(item, (dict, list)):
                data[key] = _compact_nested_value(item)
        return data
    if isinstance(value, list):
        if _looks_like_paper_list(value):
            data = {"papers": deepcopy(value)}
            _compact_paper_list(data, "papers", full_items=full_items, summary_items=summary_items)
            return data
        return [_compact_nested_value(item) for item in value[:full_items]]
    return value


def _compact_nested_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _compact_nested_value(_truncate_field(key, item) if isinstance(item, str) else item)
            for key, item in value.items()
            if key not in {"bibtex"}
        }
    if isinstance(value, list):
        if len(value) <= 12:
            return [_compact_nested_value(item) for item in value]
        return {
            "truncated": True,
            "original_count": len(value),
            "items": [_compact_nested_value(item) for item in value[:12]],
        }
    return value


def _compact_paper_list(
    data: dict[str, Any],
    key: str,
    *,
    full_items: int,
    summary_items: int,
) -> None:
    papers = data.get(key) or []
    if not isinstance(papers, list) or len(papers) <= full_items:
        data[key] = [_compact_paper(paper) for paper in papers]
        return

    kept = [_compact_paper(paper) for paper in papers[:full_items]]
    omitted = [
        _paper_summary(paper)
        for paper in papers[full_items : full_items + summary_items]
        if isinstance(paper, dict)
    ]
    data[key] = kept
    data[f"omitted_{key}_summaries"] = omitted
    data["tool_result_truncation"] = {
        "truncated": True,
        "original_chars_reason": "tool result exceeded context budget",
        "original_count": len(papers),
        "full_items_returned": len(kept),
        "summary_items_returned": len(omitted),
        "note": (
            "Only the first items keep full metadata; remaining candidates are "
            "summarized by title/year/citation/source so an agent can decide "
            "whether a targeted follow-up lookup is needed."
        ),
    }


def _compact_generic_list(
    data: dict[str, Any],
    key: str,
    *,
    full_items: int,
    summary_items: int,
) -> None:
    items = data.get(key) or []
    if not isinstance(items, list) or len(items) <= full_items:
        data[key] = [_compact_nested_value(item) for item in items]
        return
    data[key] = [_compact_nested_value(item) for item in items[:full_items]]
    data[f"omitted_{key}_count"] = len(items) - full_items
    data[f"omitted_{key}_summaries"] = [
        _edge_or_item_summary(item)
        for item in items[full_items : full_items + summary_items]
    ]


def _compact_paper(paper: Any) -> Any:
    if not isinstance(paper, dict):
        return paper
    keep = deepcopy(paper)
    for key in (
        "abstract",
        "summary",
        "text",
        "content",
        "tldr",
        "problem",
        "method",
        "core_contribution",
        "limitations",
    ):
        if isinstance(keep.get(key), str):
            keep[key] = _truncate_field(key, keep[key])
    for key in (
        "author_details",
        "referenced_works",
        "related_works",
        "counts_by_year",
        "topics",
        "citation_contexts",
    ):
        value = keep.get(key)
        if isinstance(value, list) and len(value) > 12:
            keep[key] = {
                "truncated": True,
                "original_count": len(value),
                "items": value[:12],
            }
    return keep


def _paper_summary(paper: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_id": paper.get("paper_id"),
        "title": paper.get("title") or paper.get("display_name"),
        "year": paper.get("year") or paper.get("publication_year"),
        "citation_count": (
            paper.get("citation_count")
            if paper.get("citation_count") is not None
            else paper.get("cited_by_count")
        ),
        "source": paper.get("source"),
        "venue": paper.get("venue"),
        "doi": paper.get("doi"),
        "arxiv_id": paper.get("arxiv_id"),
        "url": paper.get("url"),
    }


def _edge_or_item_summary(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    return {
        key: item.get(key)
        for key in (
            "edge_id",
            "source",
            "target",
            "relation_type",
            "claim",
            "paper_id",
            "title",
            "year",
            "citation_count",
        )
        if key in item
    } or _compact_nested_value(item)


def _looks_like_paper_list(items: list[Any]) -> bool:
    sample = [item for item in items[:5] if isinstance(item, dict)]
    if not sample:
        return False
    return any(
        any(key in item for key in ("title", "paper_id", "paperId", "doi", "arxiv_id"))
        for item in sample
    )


def _truncate_field(key: str, text: str) -> str:
    limits = {
        "abstract": 1400,
        "summary": 1000,
        "text": 1200,
        "content": 1200,
        "tldr": 600,
        "problem": 600,
        "method": 800,
        "core_contribution": 800,
        "limitations": 600,
        "claim": 400,
        "evidence": 700,
    }
    limit = limits.get(key, 1200)
    if len(text) <= limit:
        return text
    return text[: limit - 15] + "...[truncated]"


def _truncate_text_result(text: str, max_chars: int) -> str:
    return json.dumps(
        {
            "status": "truncated",
            "original_chars": len(text),
            "text": text[: max(0, max_chars - 300)],
            "note": "Tool result exceeded context budget and was hard-truncated.",
        },
        ensure_ascii=False,
        indent=2,
    )


def _is_auth_401(exc: Exception) -> bool:
    text = str(exc).lower()
    return "http 401" in text or "401:" in text or "invalid token" in text


def _result_item_budgets(full_items: int) -> list[int]:
    values = [full_items, max(3, full_items // 2), 1]
    deduped = []
    for value in values:
        if value not in deduped:
            deduped.append(value)
    return deduped
