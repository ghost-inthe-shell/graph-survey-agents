import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .base import Tool
from .config import ToolConfig, load_tool_config


DBLP_BASE_URL = "https://dblp.org"
DBLP_ENDPOINTS = {
    "publication": "/search/publ/api",
    "author": "/search/author/api",
    "venue": "/search/venue/api",
}


class DblpSearchTool(Tool):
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
            name="dblp_search",
            description=(
                "Search dblp computer-science bibliography metadata. Use this "
                "for CS publication title lookup, venue/year/DOI validation, "
                "author profile lookup, and venue normalization. dblp does not "
                "provide abstracts, citation graphs, semantic search, or PDFs."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "dblp query string. Best for title keywords, author names, "
                            "or venue names. Multiple terms are AND-like; use | for OR."
                        ),
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["publication", "author", "venue"],
                        "default": "publication",
                        "description": "Which dblp search endpoint to use.",
                    },
                    "start": {
                        "type": "integer",
                        "default": 0,
                        "description": "0-based result offset.",
                    },
                    "max_results": {
                        "type": "integer",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 1000,
                    },
                    "completions": {
                        "type": "integer",
                        "default": 0,
                        "minimum": 0,
                        "maximum": 1000,
                        "description": (
                            "Number of completion suggestions. Keep 0 for agent use "
                            "to reduce response size."
                        ),
                    },
                    "format": {
                        "type": "string",
                        "enum": ["json"],
                        "default": "json",
                        "description": "Only json is returned by this tool.",
                    },
                },
                "required": ["query"],
            },
        )
        self.timeout = timeout if timeout is not None else config.dblp_timeout
        self.min_request_interval = (
            min_request_interval
            if min_request_interval is not None
            else config.dblp_min_request_interval
        )
        self.user_agent = user_agent or config.user_agent

    def run(self, **kwargs: Any) -> str:
        query = _normalize_query(str(kwargs.get("query") or ""))
        if not query:
            raise ValueError("Provide query.")

        mode = str(kwargs.get("mode") or "publication").strip().lower()
        if mode not in DBLP_ENDPOINTS:
            raise ValueError("mode must be publication, author, or venue.")

        start = _coerce_int(kwargs.get("start"), default=0)
        if start < 0:
            raise ValueError("start must be >= 0.")

        max_results = min(_coerce_int(kwargs.get("max_results"), default=10), 1000)
        if max_results < 1:
            raise ValueError("max_results must be >= 1.")

        completions = min(_coerce_int(kwargs.get("completions"), default=0), 1000)
        if completions < 0:
            raise ValueError("completions must be >= 0.")

        data = self._request_json(
            DBLP_ENDPOINTS[mode],
            {
                "q": query,
                "format": "json",
                "h": max_results,
                "f": start,
                "c": completions,
            },
        )
        parsed = _parse_response(data, mode)
        parsed.update(
            {
                "status": "success",
                "source": "dblp",
                "mode": mode,
                "query": query,
                "start": start,
                "max_results": max_results,
                "completions": completions,
            },
        )
        return json.dumps(parsed, ensure_ascii=False, indent=2)

    def _request_json(self, path: str, params: dict[str, Any], *, max_retries: int = 3) -> dict[str, Any]:
        clean_params = {key: value for key, value in params.items() if value not in (None, "")}
        url = f"{DBLP_BASE_URL}{path}?{urllib.parse.urlencode(clean_params)}"

        with self._lock:
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < self.min_request_interval:
                time.sleep(self.min_request_interval - elapsed)

            for attempt in range(max_retries + 1):
                self.__class__._last_request_at = time.monotonic()
                request = urllib.request.Request(
                    url,
                    headers={
                        "Accept": "application/json",
                        "User-Agent": self.user_agent,
                    },
                )
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        text = response.read().decode("utf-8")
                        return json.loads(text)
                except urllib.error.HTTPError as exc:
                    if exc.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                        time.sleep(_retry_delay(exc, attempt))
                        continue
                    raise RuntimeError(f"dblp HTTP {exc.code}: {_read_error_message(exc)}") from exc
                except urllib.error.URLError as exc:
                    if attempt < max_retries:
                        time.sleep(float(2**attempt))
                        continue
                    raise RuntimeError(f"dblp network error: {exc.reason}") from exc
                except TimeoutError as exc:
                    if attempt < max_retries:
                        time.sleep(float(2**attempt))
                        continue
                    raise RuntimeError(f"dblp request timed out after {self.timeout}s") from exc
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Malformed dblp JSON response: {exc}") from exc

        raise RuntimeError("dblp request failed after retries.")


def _parse_response(data: dict[str, Any], mode: str) -> dict[str, Any]:
    result = data.get("result") or {}
    hits = result.get("hits") or {}
    raw_hits = _as_list(hits.get("hit"))
    items = [_parse_hit(hit, mode) for hit in raw_hits if isinstance(hit, dict)]
    items = [item for item in items if item]
    return {
        "total_results": _optional_int(hits.get("@total")),
        "computed_results": _optional_int(hits.get("@computed")),
        "sent_results": _optional_int(hits.get("@sent")),
        "first_result": _optional_int(hits.get("@first")),
        "results_count": len(items),
        "query_status": (result.get("status") or {}).get("@code"),
        "query_time_ms": _optional_float((result.get("time") or {}).get("text")),
        "papers": items if mode == "publication" else [],
        "authors": items if mode == "author" else [],
        "venues": items if mode == "venue" else [],
    }


def _parse_hit(hit: dict[str, Any], mode: str) -> dict[str, Any]:
    info = hit.get("info") or {}
    if mode == "publication":
        return _parse_publication_hit(hit, info)
    if mode == "author":
        return _parse_author_hit(hit, info)
    return _parse_venue_hit(hit, info)


def _parse_publication_hit(hit: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    title = _clean_title(info.get("title"))
    dblp_key = info.get("key") or _key_from_url(info.get("url"))
    year = _optional_int(info.get("year"))
    ee = _first_text(info.get("ee"))
    doi = _normalize_doi(info.get("doi") or _doi_from_url(ee))
    dblp_url = info.get("url") or (f"https://dblp.org/rec/{dblp_key}" if dblp_key else "")
    paper_id = f"dblp:{dblp_key}" if dblp_key else f"dblp:{hit.get('@id') or _slug(title)}"
    return {
        "paper_id": paper_id,
        "dblp_id": hit.get("@id"),
        "dblp_key": dblp_key,
        "title": title,
        "source": "dblp",
        "authors": _parse_authors(info.get("authors")),
        "author_details": _parse_author_details(info.get("authors")),
        "year": year,
        "published_date": f"{year:04d}-01-01" if year else None,
        "publication_type": info.get("type"),
        "venue": info.get("venue"),
        "pages": info.get("pages"),
        "volume": info.get("volume"),
        "number": info.get("number"),
        "doi": doi,
        "url": dblp_url,
        "dblp_url": dblp_url,
        "ee": ee,
        "ee_urls": [_text_value(item) for item in _as_list(info.get("ee")) if _text_value(item)],
        "pdf_url": "",
        "abstract": "",
        "citation_count": None,
        "reference_count": None,
        "influential_citation_count": None,
        "source_platforms": ["dblp"],
        "extra": {
            "score": hit.get("@score"),
            "access": info.get("access"),
            "raw_url": hit.get("url"),
        },
    }


def _parse_author_hit(hit: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    aliases = info.get("aliases") or {}
    return {
        "dblp_id": hit.get("@id"),
        "name": info.get("author") or info.get("name") or "",
        "url": info.get("url") or "",
        "dblp_url": info.get("url") or "",
        "notes_or_aliases": [_text_value(item) for item in _as_list(aliases.get("alias"))],
        "source_platforms": ["dblp"],
        "extra": {"score": hit.get("@score"), "raw_url": hit.get("url")},
    }


def _parse_venue_hit(hit: dict[str, Any], info: dict[str, Any]) -> dict[str, Any]:
    return {
        "dblp_id": hit.get("@id"),
        "venue": info.get("venue") or info.get("name") or "",
        "type": info.get("type"),
        "url": info.get("url") or "",
        "dblp_url": info.get("url") or "",
        "source_platforms": ["dblp"],
        "extra": {"score": hit.get("@score"), "raw_url": hit.get("url")},
    }


def _parse_authors(value: Any) -> list[str]:
    return [
        name
        for item in _as_list((value or {}).get("author") if isinstance(value, dict) else value)
        if (name := _text_value(item))
    ]


def _parse_author_details(value: Any) -> list[dict[str, Any]]:
    details = []
    for item in _as_list((value or {}).get("author") if isinstance(value, dict) else value):
        if isinstance(item, dict):
            details.append(
                {
                    "name": item.get("text") or "",
                    "pid": item.get("@pid"),
                    "orcid": item.get("@orcid"),
                },
            )
        elif item:
            details.append({"name": str(item), "pid": None, "orcid": None})
    return details


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _text_value(value: Any) -> str:
    if isinstance(value, dict):
        return str(value.get("text") or "").strip()
    return str(value or "").strip()


def _first_text(value: Any) -> str:
    for item in _as_list(value):
        text = _text_value(item)
        if text:
            return text
    return ""


def _clean_title(value: Any) -> str:
    title = _text_value(value)
    return re.sub(r"\s+", " ", title).strip()


def _normalize_query(query: str) -> str:
    return re.sub(r"\s+", " ", query).strip()


def _normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip()
    return text.removeprefix("https://doi.org/").removeprefix("http://doi.org/") or None


def _doi_from_url(value: str | None) -> str | None:
    if not value:
        return None
    match = re.search(r"doi\.org/(10\.[^?#\s]+)", value, flags=re.IGNORECASE)
    return match.group(1) if match else None


def _key_from_url(value: str | None) -> str:
    if not value:
        return ""
    text = value.strip()
    if "/rec/" in text:
        return text.split("/rec/", 1)[1].strip("/")
    return text.strip("/")


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:80] or "unknown"


def _coerce_int(value: Any, *, default: int) -> int:
    if value is None or value == "":
        return default
    return int(value)


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _read_error_message(exc: urllib.error.HTTPError) -> str:
    try:
        data = exc.read().decode("utf-8")
    except Exception:
        return str(exc.reason)
    return data[:500] or str(exc.reason)


def _retry_delay(exc: urllib.error.HTTPError, attempt: int) -> float:
    retry_after = exc.headers.get("Retry-After")
    if retry_after and retry_after.isdigit():
        return float(retry_after)
    return float(2**attempt)
