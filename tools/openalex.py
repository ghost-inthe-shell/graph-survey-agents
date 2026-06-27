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


OPENALEX_API_BASE = "https://api.openalex.org"
DEFAULT_SELECT = ",".join(
    [
        "id",
        "doi",
        "ids",
        "title",
        "display_name",
        "publication_year",
        "publication_date",
        "type",
        "cited_by_count",
        "fwci",
        "citation_normalized_percentile",
        "authorships",
        "primary_location",
        "best_oa_location",
        "open_access",
        "abstract_inverted_index",
        "referenced_works",
        "referenced_works_count",
        "related_works",
        "topics",
        "primary_topic",
        "keywords",
        "counts_by_year",
        "is_retracted",
    ],
)


class OpenAlexSearchTool(Tool):
    _lock = threading.Lock()
    _last_request_at = 0.0

    def __init__(
        self,
        *,
        config: ToolConfig | None = None,
        api_key: str | None = None,
        email: str | None = None,
        timeout: int | None = None,
        min_request_interval: float | None = None,
        user_agent: str | None = None,
    ) -> None:
        config = config or load_tool_config()
        super().__init__(
            name="openalex_search",
            description=(
                "Search OpenAlex works for scholarly metadata, citation counts, "
                "referenced works, related works, topics, DOI, venue, and open-access links. "
                "Use this when graph-building needs importance or citation signals."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Text query for works search.",
                    },
                    "search_mode": {
                        "type": "string",
                        "enum": ["keyword", "exact", "semantic"],
                        "default": "keyword",
                        "description": (
                            "keyword maps to search, exact maps to search.exact, "
                            "semantic maps to search.semantic."
                        ),
                    },
                    "work_id": {
                        "type": "string",
                        "description": (
                            "Optional exact work lookup. Accepts W..., "
                            "https://openalex.org/W..., doi:10..., or raw DOI."
                        ),
                    },
                    "filter": {
                        "type": "string",
                        "description": (
                            "Optional raw OpenAlex filter expression for advanced filters. "
                            "Prefer from_year/to_year for publication-year constraints."
                        ),
                    },
                    "from_year": {
                        "type": "integer",
                        "description": "Optional first publication year.",
                    },
                    "to_year": {
                        "type": "integer",
                        "description": "Optional last publication year.",
                    },
                    "from_publication_date": {
                        "type": "string",
                        "description": "Optional start date in YYYY-MM-DD.",
                    },
                    "to_publication_date": {
                        "type": "string",
                        "description": "Optional end date in YYYY-MM-DD.",
                    },
                    "work_type": {
                        "type": "string",
                        "description": "Optional OpenAlex work type, e.g. article, preprint, dataset.",
                    },
                    "open_access_only": {
                        "type": "boolean",
                        "default": False,
                    },
                    "has_pdf": {
                        "type": "boolean",
                        "default": False,
                    },
                    "has_abstract": {
                        "type": "boolean",
                        "default": False,
                    },
                    "min_citations": {
                        "type": "integer",
                        "description": "Optional lower bound for cited_by_count.",
                    },
                    "sort": {
                        "type": "string",
                        "default": "relevance_score:desc",
                        "description": (
                            "OpenAlex sort expression, e.g. relevance_score:desc, "
                            "cited_by_count:desc, publication_date:desc."
                        ),
                    },
                    "page": {
                        "type": "integer",
                        "default": 1,
                    },
                    "max_results": {
                        "type": "integer",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 100,
                    },
                    "select": {
                        "type": "string",
                        "description": "Optional top-level OpenAlex fields to return.",
                    },
                },
            },
        )
        self.api_key = api_key if api_key is not None else config.openalex_api_key
        self.email = email if email is not None else config.openalex_email
        self.timeout = timeout if timeout is not None else config.openalex_timeout
        self.min_request_interval = (
            min_request_interval
            if min_request_interval is not None
            else config.openalex_min_request_interval
        )
        self.user_agent = user_agent or config.user_agent

    def run(self, **kwargs: Any) -> str:
        work_id = str(kwargs.get("work_id") or "").strip()
        select = str(kwargs.get("select") or DEFAULT_SELECT).strip()

        if work_id:
            path = f"/works/{_quote_work_id(work_id)}"
            data = self._request_json(path, {"select": select})
            return json.dumps(
                {
                    "status": "success",
                    "source": "openalex",
                    "mode": "single_work",
                    "work_id": work_id,
                    "paper": _parse_work(data),
                },
                ensure_ascii=False,
                indent=2,
            )

        query = str(kwargs.get("query") or "").strip()
        raw_filter = str(kwargs.get("filter") or "").strip()
        if not query and not raw_filter:
            raise ValueError("Provide query, filter, or work_id.")

        search_mode = _normalize_search_mode(str(kwargs.get("search_mode") or "keyword").strip())
        if search_mode not in {"keyword", "exact", "semantic"}:
            raise ValueError("search_mode must be keyword, exact, or semantic.")

        page = _coerce_int(kwargs.get("page"), default=1)
        if page < 1:
            raise ValueError("page must be >= 1.")

        max_results = min(
            _coerce_int(
                kwargs.get("max_results", kwargs.get("per_page")),
                default=10,
            ),
            100,
        )
        if max_results < 1:
            raise ValueError("max_results must be >= 1.")
        if search_mode == "semantic":
            max_results = min(max_results, 50)

        params: dict[str, Any] = {
            "per-page": max_results,
            "page": page,
            "select": select,
        }
        if query:
            params[_search_param(search_mode)] = query
        filter_expr = _build_filter(
            raw_filter=raw_filter,
            from_year=kwargs.get("from_year"),
            to_year=kwargs.get("to_year"),
            from_publication_date=kwargs.get("from_publication_date"),
            to_publication_date=kwargs.get("to_publication_date"),
            work_type=kwargs.get("work_type"),
            open_access_only=_coerce_bool(kwargs.get("open_access_only")),
            has_pdf=_coerce_bool(kwargs.get("has_pdf")),
            has_abstract=_coerce_bool(kwargs.get("has_abstract")),
            min_citations=kwargs.get("min_citations"),
        )
        if filter_expr:
            params["filter"] = filter_expr
        sort = str(kwargs.get("sort") or "").strip()
        if sort:
            params["sort"] = sort

        min_interval = max(self.min_request_interval, 1.0) if search_mode == "semantic" else None
        data = self._request_json("/works", params, min_request_interval=min_interval)
        papers = [_parse_work(work) for work in data.get("results", [])]
        return json.dumps(
            {
                "status": "success",
                "source": "openalex",
                "mode": "search",
                "query": query,
                "search_mode": search_mode,
                "filter": filter_expr,
                "sort": sort or None,
                "page": page,
                "max_results": max_results,
                "meta": data.get("meta", {}),
                "results_count": len(papers),
                "papers": papers,
            },
            ensure_ascii=False,
            indent=2,
        )

    def _request_json(
        self,
        path: str,
        params: dict[str, Any],
        *,
        min_request_interval: float | None = None,
        max_retries: int = 3,
    ) -> dict[str, Any]:
        clean_params = {key: value for key, value in params.items() if value not in (None, "")}
        if self.email:
            clean_params["mailto"] = self.email
        if self.api_key:
            clean_params["api_key"] = self.api_key

        query_string = urllib.parse.urlencode(clean_params)
        url = f"{OPENALEX_API_BASE}{path}"
        if query_string:
            url = f"{url}?{query_string}"

        with self._lock:
            interval = (
                min_request_interval
                if min_request_interval is not None
                else self.min_request_interval
            )
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < interval:
                time.sleep(interval - elapsed)

            for attempt in range(max_retries + 1):
                self.__class__._last_request_at = time.monotonic()
                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": self.user_agent},
                )
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        return json.loads(response.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    if exc.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                        time.sleep(2**attempt)
                        continue
                    message = _read_error_message(exc)
                    raise RuntimeError(f"OpenAlex HTTP {exc.code}: {message}") from exc
                except urllib.error.URLError as exc:
                    raise RuntimeError(f"OpenAlex network error: {exc.reason}") from exc
                except TimeoutError as exc:
                    raise RuntimeError(f"OpenAlex request timed out after {self.timeout}s") from exc
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Malformed OpenAlex JSON response: {exc}") from exc

        raise RuntimeError("OpenAlex request failed after retries.")


def _parse_work(work: dict[str, Any]) -> dict[str, Any]:
    openalex_url = work.get("id") or ""
    openalex_id = _short_openalex_id(openalex_url)
    authorships = work.get("authorships") or []
    authors = [
        author_name
        for authorship in authorships
        if (author_name := (authorship.get("author") or {}).get("display_name"))
    ]

    author_details = []
    for authorship in authorships:
        author = authorship.get("author") or {}
        institutions = authorship.get("institutions") or []
        author_details.append(
            {
                "id": _short_openalex_id(author.get("id") or ""),
                "name": author.get("display_name"),
                "orcid": author.get("orcid"),
                "institutions": [
                    {
                        "id": _short_openalex_id(institution.get("id") or ""),
                        "name": institution.get("display_name"),
                        "country_code": institution.get("country_code"),
                        "type": institution.get("type"),
                    }
                    for institution in institutions
                ],
            },
        )

    primary_location = work.get("primary_location") or {}
    best_oa_location = work.get("best_oa_location") or {}
    open_access = work.get("open_access") or {}
    primary_topic = _parse_topic(work.get("primary_topic") or {})
    topics = [_parse_topic(topic) for topic in work.get("topics") or []]
    keywords = [
        keyword.get("display_name")
        for keyword in work.get("keywords") or []
        if keyword.get("display_name")
    ]

    doi = _normalize_doi(work.get("doi"))
    title = work.get("title") or work.get("display_name") or ""
    referenced_works = [_short_openalex_id(work_id) for work_id in work.get("referenced_works") or []]
    related_works = [_short_openalex_id(work_id) for work_id in work.get("related_works") or []]

    categories = _dedupe(
        [
            primary_topic.get("display_name"),
            *(topic.get("display_name") for topic in topics),
            *keywords,
        ],
    )

    return {
        "paper_id": f"openalex:{openalex_id}" if openalex_id else "",
        "openalex_id": openalex_id,
        "openalex_url": openalex_url,
        "title": title,
        "source": "openalex",
        "authors": authors,
        "author_details": author_details,
        "year": work.get("publication_year"),
        "published_date": work.get("publication_date"),
        "publication_type": work.get("type"),
        "venue": _location_source_name(primary_location) or _location_source_name(best_oa_location),
        "abstract": _reconstruct_abstract(work.get("abstract_inverted_index")),
        "doi": doi,
        "url": _landing_url(primary_location) or _landing_url(best_oa_location) or _doi_url(doi) or openalex_url,
        "pdf_url": _pdf_url(best_oa_location) or _pdf_url(primary_location) or open_access.get("oa_url"),
        "categories": categories[:10],
        "keywords": keywords,
        "citation_count": work.get("cited_by_count"),
        "fwci": work.get("fwci"),
        "citation_normalized_percentile": work.get("citation_normalized_percentile"),
        "counts_by_year": work.get("counts_by_year") or [],
        "referenced_works": referenced_works,
        "referenced_works_count": work.get("referenced_works_count"),
        "related_works": related_works,
        "topics": topics,
        "primary_topic": primary_topic or None,
        "open_access": {
            "is_oa": open_access.get("is_oa"),
            "oa_status": open_access.get("oa_status"),
            "oa_url": open_access.get("oa_url"),
            "any_repository_has_fulltext": open_access.get("any_repository_has_fulltext"),
        },
        "is_retracted": work.get("is_retracted"),
        "ids": work.get("ids") or {},
        "source_platforms": ["openalex"],
    }


def _build_filter(
    *,
    raw_filter: str,
    from_year: Any,
    to_year: Any,
    from_publication_date: Any,
    to_publication_date: Any,
    work_type: Any,
    open_access_only: bool,
    has_pdf: bool,
    has_abstract: bool,
    min_citations: Any,
) -> str:
    parts = []
    if raw_filter:
        parts.extend(_split_raw_filter(raw_filter))
    if from_publication_date:
        parts.append(f"from_publication_date:{_date_string(from_publication_date)}")
    elif from_year:
        parts.append(f"from_publication_date:{int(from_year):04d}-01-01")
    if to_publication_date:
        parts.append(f"to_publication_date:{_date_string(to_publication_date)}")
    elif to_year:
        parts.append(f"to_publication_date:{int(to_year):04d}-12-31")
    if work_type:
        parts.append(f"type:{str(work_type).strip()}")
    if open_access_only:
        parts.append("is_oa:true")
    if has_pdf:
        parts.append("has_pdf_url:true")
    if has_abstract:
        parts.append("has_abstract:true")
    if min_citations is not None and str(min_citations).strip() != "":
        parts.append(f"cited_by_count:>{int(min_citations)}")
    return ",".join(part for part in parts if part)


def _split_raw_filter(raw_filter: str) -> list[str]:
    filter_text = raw_filter.removeprefix("filter=").strip()
    parts = []
    for part in (item.strip() for item in filter_text.split(",") if item.strip()):
        parts.extend(_normalize_filter_part(part))
    return parts


def _normalize_filter_part(part: str) -> list[str]:
    normalized = re.sub(r"\s+", "", part)
    match = re.fullmatch(r"publication_year:(\d{4})-(\d{4})", normalized)
    if match:
        start, end = match.groups()
        return [
            f"from_publication_date:{start}-01-01",
            f"to_publication_date:{end}-12-31",
        ]

    match = re.fullmatch(r"publication_year:>=(\d{4})", normalized)
    if match:
        return [f"from_publication_date:{match.group(1)}-01-01"]

    match = re.fullmatch(r"publication_year:>(\d{4})", normalized)
    if match:
        return [f"from_publication_date:{int(match.group(1)) + 1:04d}-01-01"]

    match = re.fullmatch(r"publication_year:<=(\d{4})", normalized)
    if match:
        return [f"to_publication_date:{match.group(1)}-12-31"]

    match = re.fullmatch(r"publication_year:<(\d{4})", normalized)
    if match:
        return [f"to_publication_date:{int(match.group(1)) - 1:04d}-12-31"]

    return [part]


def _search_param(search_mode: str) -> str:
    return {
        "keyword": "search",
        "exact": "search.exact",
        "semantic": "search.semantic",
    }[search_mode]


def _normalize_search_mode(value: str) -> str:
    normalized = value.strip().lower().replace("-", "_")
    if normalized in {"title", "match_title", "exact_title"}:
        return "exact"
    return normalized


def _quote_work_id(work_id: str) -> str:
    value = work_id.strip()
    if value.startswith("https://api.openalex.org/works/"):
        value = value.rsplit("/", 1)[-1]
    elif value.startswith("https://openalex.org/"):
        value = value.rsplit("/", 1)[-1]
    elif value.startswith("https://doi.org/"):
        value = f"doi:{value.removeprefix('https://doi.org/')}"
    elif value.lower().startswith("doi:"):
        value = f"doi:{value[4:]}"
    elif value.startswith("10."):
        value = f"doi:{value}"
    return urllib.parse.quote(value, safe=":")


def _reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index:
        return ""
    positions = []
    for word, indexes in inverted_index.items():
        for index in indexes:
            positions.append((index, word))
    positions.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positions)


def _parse_topic(topic: dict[str, Any]) -> dict[str, Any]:
    if not topic:
        return {}
    return {
        "id": _short_openalex_id(topic.get("id") or ""),
        "display_name": topic.get("display_name"),
        "score": topic.get("score"),
        "subfield": _taxonomy_part(topic.get("subfield")),
        "field": _taxonomy_part(topic.get("field")),
        "domain": _taxonomy_part(topic.get("domain")),
    }


def _taxonomy_part(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if not value:
        return None
    return {
        "id": _short_openalex_id(value.get("id") or ""),
        "display_name": value.get("display_name"),
    }


def _location_source_name(location: dict[str, Any]) -> str | None:
    source = location.get("source") or {}
    return source.get("display_name")


def _landing_url(location: dict[str, Any]) -> str | None:
    return location.get("landing_page_url")


def _pdf_url(location: dict[str, Any]) -> str | None:
    return location.get("pdf_url")


def _short_openalex_id(value: str) -> str:
    if not value:
        return ""
    return value.strip().rstrip("/").rsplit("/", 1)[-1]


def _normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    return value.removeprefix("https://doi.org/").removeprefix("http://doi.org/")


def _doi_url(doi: str | None) -> str | None:
    return f"https://doi.org/{doi}" if doi else None


def _date_string(value: Any) -> str:
    text = str(value).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError("OpenAlex publication dates must use YYYY-MM-DD.")
    return text


def _coerce_int(value: Any, *, default: int) -> int:
    if value is None or value == "":
        return default
    return int(value)


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _dedupe(values: list[Any]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        if not value:
            continue
        text = str(value)
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


def _read_error_message(exc: urllib.error.HTTPError) -> str:
    try:
        data = json.loads(exc.read().decode("utf-8"))
    except Exception:
        return exc.reason
    return data.get("message") or data.get("error") or exc.reason
