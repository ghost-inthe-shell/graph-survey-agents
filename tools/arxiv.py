import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any

from .base import Tool
from .config import ToolConfig, load_tool_config


ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}


class ArxivSearchTool(Tool):
    _lock = threading.Lock()
    _last_request_at = 0.0

    def __init__(
        self,
        *,
        config: ToolConfig | None = None,
        timeout: int | None = None,
        min_request_interval: float | None = None,
        user_agent: str | None = None,
    ) -> None:
        config = config or load_tool_config()
        super().__init__(
            name="arxiv_search",
            description=(
                "Search arXiv papers through the official Atom API. Use raw "
                "arXiv query syntax when possible, e.g. "
                'all:"program synthesis", cat:cs.AI, '
                'ti:"tool use", or au:lecun.'
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Search query. Raw arXiv syntax is accepted. "
                            "Plain text is converted to an all:\"...\" query."
                        ),
                    },
                    "id_list": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional exact arXiv IDs, e.g. ['1706.03762'].",
                    },
                    "categories": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional arXiv categories such as cs.CV, cs.LG.",
                    },
                    "date_from": {
                        "type": "string",
                        "description": "Optional start date in YYYY-MM-DD.",
                    },
                    "date_to": {
                        "type": "string",
                        "description": "Optional end date in YYYY-MM-DD.",
                    },
                    "start": {
                        "type": "integer",
                        "description": "0-based pagination offset.",
                        "default": 0,
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results to return. Keep small for agent use.",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 50,
                    },
                    "sort_by": {
                        "type": "string",
                        "enum": ["relevance", "lastUpdatedDate", "submittedDate"],
                        "default": "relevance",
                    },
                    "sort_order": {
                        "type": "string",
                        "enum": ["ascending", "descending"],
                        "default": "descending",
                    },
                },
            },
        )
        self.timeout = timeout if timeout is not None else config.arxiv_timeout
        self.min_request_interval = (
            min_request_interval
            if min_request_interval is not None
            else config.arxiv_min_request_interval
        )
        self.user_agent = user_agent or config.user_agent

    def run(self, **kwargs: Any) -> str:
        """
        Run the arXiv search tool with the given parameters.
        Returns a JSON string containing the search results.
        """
        query = str(kwargs.get("query") or "").strip()
        id_list = _coerce_string_list(kwargs.get("id_list"))
        categories = _coerce_string_list(kwargs.get("categories"))
        date_from = kwargs.get("date_from")
        date_to = kwargs.get("date_to")
        start = _coerce_int(kwargs.get("start"), default=0)
        max_results = min(_coerce_int(kwargs.get("max_results"), default=10), 50)
        sort_by = kwargs.get("sort_by") or "relevance"
        sort_order = kwargs.get("sort_order") or "descending"

        if not query and not id_list and not categories:
            raise ValueError("Provide query, id_list, or categories.")
        if start < 0:
            # print("start must be >= 0. Setting to 0.")
            # start = 0
            raise ValueError("start must be >= 0.")
        if max_results < 1:
            # print("max_results must be >= 1. Setting to 1.")
            # max_results = 1
            raise ValueError("max_results must be >= 1.")
        if sort_by not in {"relevance", "lastUpdatedDate", "submittedDate"}:
            raise ValueError("sort_by must be relevance, lastUpdatedDate, or submittedDate.")
        if sort_order not in {"ascending", "descending"}:
            raise ValueError("sort_order must be ascending or descending.")

        search_query = self._build_search_query(
            query=query,
            categories=categories,
            date_from=str(date_from) if date_from else None,
            date_to=str(date_to) if date_to else None,
        )

        params: dict[str, Any] = {
            "start": start,
            "max_results": max_results,
            "sortBy": sort_by,
            "sortOrder": sort_order,
        }
        if search_query:
            params["search_query"] = search_query
        if id_list:
            params["id_list"] = ",".join(id_list)

        xml_text = self._request(params)
        parsed = self._parse_feed(xml_text)
        parsed.update(
            {
                "status": "success",
                "source": "arxiv",
                "query": search_query,
                "id_list": id_list,
                "start": start,
                "max_results": max_results,
                "sort_by": sort_by,
                "sort_order": sort_order,
            },
        )
        return json.dumps(parsed, ensure_ascii=False, indent=2)

    def _build_search_query(
        self,
        *,
        query: str,
        categories: list[str],
        date_from: str | None,
        date_to: str | None,
    ) -> str:
        parts = []
        if query:
            parts.append(_normalize_query(query))
        if categories:
            cat_query = " OR ".join(f"cat:{category}" for category in categories)
            parts.append(f"({cat_query})")
        date_filter = _build_date_filter(date_from, date_to)
        if date_filter:
            parts.append(date_filter)
        return " AND ".join(parts)

    def _request(self, params: dict[str, Any]) -> str:
        query_string = urllib.parse.urlencode(params, quote_via=urllib.parse.quote_plus)
        url = f"{ARXIV_API_URL}?{query_string}"

        with self._lock:
            # Ensure we respect the minimum request interval to avoid hitting arXiv's rate limits.
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < self.min_request_interval:
                time.sleep(self.min_request_interval - elapsed)
            self.__class__._last_request_at = time.monotonic()

            request = urllib.request.Request(
                url,
                headers={"User-Agent": self.user_agent},
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return response.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                raise RuntimeError(f"arXiv HTTP {exc.code}: {exc.reason}") from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(f"arXiv network error: {exc.reason}") from exc
            except TimeoutError as exc:
                raise RuntimeError(f"arXiv request timed out after {self.timeout}s") from exc

    def _parse_feed(self, xml_text: str) -> dict[str, Any]:
        """
        Parse the Atom XML feed returned by the arXiv API.
        Returns a dictionary with the following keys:
            - total_results: Total number of results available.
            - start_index: The index of the first result returned.
            - items_per_page: The number of results returned in this feed.
            - results_count: The number of papers returned in this feed.
            - papers: A list of paper dictionaries.
        """
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            raise RuntimeError(f"Malformed arXiv XML response: {exc}") from exc

        papers = []
        for entry in root.findall("atom:entry", ARXIV_NS):
            paper = _parse_entry(entry)
            if paper.get("title", "").lower() == "error":
                raise RuntimeError(paper.get("summary") or "Unknown arXiv API error")
            papers.append(paper)

        return {
            "total_results": _optional_int(_text(root, "opensearch:totalResults")),
            "start_index": _optional_int(_text(root, "opensearch:startIndex")),
            "items_per_page": _optional_int(_text(root, "opensearch:itemsPerPage")),
            "results_count": len(papers),
            "papers": papers,
        }


def _parse_entry(entry: ET.Element) -> dict[str, Any]:
    """
    Parse an individual <entry> element from the arXiv Atom feed.
    Returns a dictionary with the following keys:
        - arxiv_id: The arXiv ID without version (e.g., 1706.03762).
        - versioned_id: The arXiv ID with version (e.g., 1706.03762v1).
        - version: The version number (e.g., 1).
        - title: The paper title.
        - authors: A list of author names.
        - summary: The paper abstract.
        - published: The publication date (ISO 8601).
        - updated: The last updated date (ISO 8601).
        - year: The publication year as an integer.
        - categories: A list of category strings.
        - primary_category: The primary category string.
        - comment: The arXiv comment field, if present.
        - journal_ref: The journal reference, if present.
        - doi: The DOI, if present.
        - abs_url: The URL to the abstract page.
        - pdf_url: The URL to the PDF.
        - links: A list of link dictionaries with href, rel, title, and type.
    """
    raw_id = _text(entry, "atom:id") or ""
    versioned_id = _extract_arxiv_id(raw_id)
    arxiv_id, version = _split_version(versioned_id)

    links = []
    abs_url = ""
    pdf_url = ""
    for link in entry.findall("atom:link", ARXIV_NS):
        href = link.get("href", "")
        rel = link.get("rel", "")
        title = link.get("title", "")
        link_type = link.get("type", "")
        links.append({"href": href, "rel": rel, "title": title, "type": link_type})
        if rel == "alternate":
            abs_url = href
        if title == "pdf" or link_type == "application/pdf":
            pdf_url = href

    categories = [
        category.get("term", "")
        for category in entry.findall("atom:category", ARXIV_NS)
        if category.get("term")
    ]
    primary_category_el = entry.find("arxiv:primary_category", ARXIV_NS)
    primary_category = primary_category_el.get("term") if primary_category_el is not None else None

    published = _text(entry, "atom:published")
    updated = _text(entry, "atom:updated")

    return {
        "arxiv_id": arxiv_id,
        "versioned_id": versioned_id,
        "version": version,
        "title": _clean_text(_text(entry, "atom:title")),
        "authors": [
            _clean_text(_text(author, "atom:name"))
            for author in entry.findall("atom:author", ARXIV_NS)
            if _text(author, "atom:name")
        ],
        "summary": _clean_text(_text(entry, "atom:summary")),
        "published": published,
        "updated": updated,
        "year": _extract_year(published),
        "categories": categories,
        "primary_category": primary_category,
        "comment": _clean_text(_text(entry, "arxiv:comment")),
        "journal_ref": _clean_text(_text(entry, "arxiv:journal_ref")),
        "doi": _clean_text(_text(entry, "arxiv:doi")),
        "abs_url": abs_url or (f"https://arxiv.org/abs/{versioned_id}" if versioned_id else ""),
        "pdf_url": pdf_url or (f"https://arxiv.org/pdf/{versioned_id}" if versioned_id else ""),
        "links": links,
    }


def _normalize_query(query: str) -> str:
    query = query.strip()
    if _looks_like_arxiv_query(query):
        return query
    escaped = query.replace('"', '\\"')
    return f'all:"{escaped}"'


def _looks_like_arxiv_query(query: str) -> bool:
    return bool(
        re.search(r"\b(ti|au|abs|co|jr|cat|rn|id|all|submittedDate):", query)
        or re.search(r"\b(AND|OR|ANDNOT)\b", query)
        or query.startswith("(")
    )


def _build_date_filter(date_from: str | None, date_to: str | None) -> str:
    """
    Build an arXiv date filter for the search query.
    The arXiv API uses the format submittedDate:[YYYYMMDDHHMM TO YYYYMMDDHHMM].
    If date_from is None, it defaults to 000000000000
    If date_to is None, it defaults to 999912312359
    """
    if not date_from and not date_to:
        return ""
    start = _date_to_arxiv_timestamp(date_from, end_of_day=False) if date_from else "000000000000"
    end = _date_to_arxiv_timestamp(date_to, end_of_day=True) if date_to else "999912312359"
    return f"submittedDate:[{start} TO {end}]"


def _date_to_arxiv_timestamp(value: str, *, end_of_day: bool) -> str:
    parsed = datetime.strptime(value, "%Y-%m-%d")
    suffix = "2359" if end_of_day else "0000"
    return parsed.strftime("%Y%m%d") + suffix


def _text(parent: ET.Element, path: str) -> str | None:
    found = parent.find(path, ARXIV_NS)
    return found.text if found is not None else None


def _clean_text(value: str | None) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def _extract_arxiv_id(raw: str) -> str:
    return raw.strip().rstrip("/").split("/abs/")[-1]


def _split_version(arxiv_id: str) -> tuple[str, str | None]:
    match = re.search(r"v(\d+)$", arxiv_id)
    if not match:
        return arxiv_id, None
    return arxiv_id[: match.start()], match.group(1)


def _extract_year(value: str | None) -> int | None:
    if not value or len(value) < 4:
        return None
    try:
        return int(value[:4])
    except ValueError:
        return None


def _optional_int(value: str | None) -> int | None:
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


def _coerce_int(value: Any, *, default: int) -> int:
    if value is None:
        return default
    return int(value)


def _coerce_string_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Search arXiv API and return clean JSON")
    parser.add_argument("--query", type=str, help="Search query string (e.g., 'au:einstein AND ti:relativity')")
    parser.add_argument("--id_list", type=str, help="Comma-separated list of arXiv IDs")
    parser.add_argument("--categories", type=str, help="Comma-separated list of arXiv categories (e.g., cs.CV, cs.LG)")
    parser.add_argument("--date_from", type=str, help="Start date in YYYY-MM-DD")
    parser.add_argument("--date_to", type=str, help="End date in YYYY-MM-DD")
    parser.add_argument("--start", type=int, default=0, help="Pagination offset")
    parser.add_argument("--max_results", type=int, default=10, help="Number of results to return")
    parser.add_argument("--sort_by", type=str, choices=["relevance", "lastUpdatedDate", "submittedDate"], default="relevance", help="Sort by")
    parser.add_argument("--sort_order", type=str, choices=["ascending", "descending"], default="descending", help="Sort order")
    parser.add_argument("--output", type=str, help="Output file path (optional). If not provided, prints to stdout.")

    args = parser.parse_args()
    tool = ArxivSearchTool()
    result_json = tool.run(
        query=args.query,
        id_list=args.id_list.split(",") if args.id_list else [],
        categories=args.categories.split(",") if args.categories else [],
        date_from=args.date_from,
        date_to=args.date_to,
        start=args.start,
        max_results=args.max_results,
        sort_by=args.sort_by,
        sort_order=args.sort_order,
    )
    if args.output:
        with open(args.output, "w") as f:
            f.write(result_json)
    else:
        print(result_json)
