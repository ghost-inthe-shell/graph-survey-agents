import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .base import Tool
from .config import ToolConfig, load_tool_config


S2_GRAPH_BASE = "https://api.semanticscholar.org/graph/v1"
S2_AUTH_X_API_KEY = "x-api-key"
S2_AUTH_BEARER = "bearer"
DEFAULT_PAPER_FIELDS = ",".join(
    [
        "paperId",
        "corpusId",
        "externalIds",
        "url",
        "title",
        "abstract",
        "venue",
        "publicationVenue",
        "year",
        "publicationDate",
        "referenceCount",
        "citationCount",
        "influentialCitationCount",
        "isOpenAccess",
        "openAccessPdf",
        "fieldsOfStudy",
        "s2FieldsOfStudy",
        "publicationTypes",
        "journal",
        "citationStyles",
        "authors",
        "tldr",
    ],
)
DEFAULT_CITATION_FIELDS = ",".join(
    [
        "contexts",
        "intents",
        "isInfluential",
        "citingPaper.paperId",
        "citingPaper.corpusId",
        "citingPaper.externalIds",
        "citingPaper.url",
        "citingPaper.title",
        "citingPaper.year",
        "citingPaper.authors",
        "citingPaper.citationCount",
    ],
)
DEFAULT_REFERENCE_FIELDS = ",".join(
    [
        "contexts",
        "intents",
        "isInfluential",
        "citedPaper.paperId",
        "citedPaper.corpusId",
        "citedPaper.externalIds",
        "citedPaper.url",
        "citedPaper.title",
        "citedPaper.year",
        "citedPaper.authors",
        "citedPaper.citationCount",
    ],
)


class SemanticScholarSearchTool(Tool):
    _lock = threading.Lock()
    _last_request_at = 0.0

    def __init__(
        self,
        *,
        config: ToolConfig | None = None,
        api_key: str | None = None,
        api_key_file: str | None = None,
        base_url: str | None = None,
        auth_scheme: str | None = None,
        timeout: int | None = None,
        min_request_interval: float | None = None,
        user_agent: str | None = None,
    ) -> None:
        config = config or load_tool_config()
        super().__init__(
            name="semantic_scholar_search",
            description=(
                "Search Semantic Scholar papers and fetch paper details, citations, "
                "or references. Use this for citation counts, influential citations, "
                "external IDs, open-access PDFs, TLDRs, and citation contexts."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Text query for paper search, or title when match_title is true.",
                    },
                    "paper_id": {
                        "type": "string",
                        "description": (
                            "Optional exact paper lookup. Accepts S2 paperId, "
                            "CorpusId:..., DOI:..., ARXIV:..., PMID:..., PMCID:..., "
                            "URL:..., raw DOI, or raw arXiv ID."
                        ),
                    },
                    "relation": {
                        "type": "string",
                        "enum": ["citations", "references"],
                        "description": (
                            "When paper_id is provided, fetch papers citing it or papers it references."
                        ),
                    },
                    "match_title": {
                        "type": "boolean",
                        "default": False,
                        "description": "Use /paper/search/match to find the best title match.",
                    },
                    "year": {
                        "type": "string",
                        "description": "Optional year filter, e.g. 2020, 2018-2022, 2020-, or -2020.",
                    },
                    "publication_date_or_year": {
                        "type": "string",
                        "description": "Optional Semantic Scholar publicationDateOrYear range.",
                    },
                    "publication_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional types such as Review, JournalArticle, Conference.",
                    },
                    "fields_of_study": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional fields, e.g. Computer Science, Medicine.",
                    },
                    "venue": {
                        "type": "string",
                        "description": "Optional venue filter.",
                    },
                    "min_citation_count": {
                        "type": "integer",
                        "description": "Optional lower bound for citationCount.",
                    },
                    "open_access_pdf_only": {
                        "type": "boolean",
                        "default": False,
                    },
                    "offset": {
                        "type": "integer",
                        "default": 0,
                    },
                    "max_results": {
                        "type": "integer",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 100,
                    },
                    "fields": {
                        "type": "string",
                        "description": "Optional comma-separated Semantic Scholar fields.",
                    },
                },
            },
        )
        self.api_key = (
            api_key
            if api_key is not None
            else config.semantic_scholar_api_key
        )
        self.base_url = _normalize_base_url(
            base_url
            if base_url is not None
            else config.semantic_scholar_base_url,
        )
        self.auth_scheme = _normalize_auth_scheme(
            auth_scheme
            if auth_scheme is not None
            else config.semantic_scholar_auth_scheme,
        )
        self.timeout = timeout if timeout is not None else config.semantic_scholar_timeout
        self.min_request_interval = (
            min_request_interval
            if min_request_interval is not None
            else config.semantic_scholar_min_request_interval
        )
        self.user_agent = user_agent or config.user_agent

    def run(self, **kwargs: Any) -> str:
        paper_id = str(kwargs.get("paper_id") or "").strip()
        relation = str(kwargs.get("relation") or "").strip()
        fields = str(kwargs.get("fields") or DEFAULT_PAPER_FIELDS).strip()

        if relation:
            if relation not in {"citations", "references"}:
                raise ValueError("relation must be citations or references.")
            if not paper_id:
                raise ValueError("paper_id is required when relation is provided.")
            return self._run_relation(paper_id, relation, kwargs)

        if paper_id:
            data = self._request_json(
                f"/paper/{_normalize_paper_id(paper_id)}",
                {"fields": fields},
            )
            return json.dumps(
                {
                    "status": "success",
                    "source": "semantic_scholar",
                    "mode": "paper_detail",
                    "paper_id": paper_id,
                    "paper": _parse_paper(data),
                },
                ensure_ascii=False,
                indent=2,
            )

        query = str(kwargs.get("query") or "").strip()
        if not query:
            raise ValueError("Provide query or paper_id.")

        if _coerce_bool(kwargs.get("match_title")):
            data = self._request_json(
                "/paper/search/match",
                {"query": query, "fields": fields},
                not_found_ok=True,
            )
            match_data = _first_dict(data)
            paper = _parse_paper(match_data.get("data") or match_data) if match_data else None
            return json.dumps(
                {
                    "status": "success",
                    "source": "semantic_scholar",
                    "mode": "match_title",
                    "query": query,
                    "paper": paper,
                    "match_score": match_data.get("matchScore") if match_data else None,
                },
                ensure_ascii=False,
                indent=2,
            )

        params = self._build_search_params(kwargs, fields)
        data = self._request_json("/paper/search", params)
        search_data = _normalize_search_response(data)
        papers = [
            parsed
            for paper in _as_list(search_data.get("data"))
            if (parsed := _parse_paper(paper))
        ]
        return json.dumps(
            {
                "status": "success",
                "source": "semantic_scholar",
                "mode": "search",
                "query": query,
                "total": search_data.get("total"),
                "offset": search_data.get("offset"),
                "next": search_data.get("next"),
                "results_count": len(papers),
                "papers": papers,
            },
            ensure_ascii=False,
            indent=2,
        )

    def _build_search_params(self, kwargs: dict[str, Any], fields: str) -> dict[str, Any]:
        max_results = min(_coerce_int(kwargs.get("max_results"), default=10), 100)
        if max_results < 1:
            raise ValueError("max_results must be >= 1.")
        offset = _coerce_int(kwargs.get("offset"), default=0)
        if offset < 0:
            raise ValueError("offset must be >= 0.")

        params: dict[str, Any] = {
            "query": str(kwargs.get("query") or "").strip(),
            "limit": max_results,
            "offset": offset,
            "fields": fields,
        }
        if kwargs.get("year"):
            params["year"] = str(kwargs["year"]).strip()
        if kwargs.get("publication_date_or_year"):
            params["publicationDateOrYear"] = str(kwargs["publication_date_or_year"]).strip()
        if kwargs.get("venue"):
            params["venue"] = str(kwargs["venue"]).strip()
        if kwargs.get("min_citation_count") is not None:
            params["minCitationCount"] = int(kwargs["min_citation_count"])
        publication_types = _coerce_string_list(kwargs.get("publication_types"))
        if publication_types:
            params["publicationTypes"] = ",".join(publication_types)
        fields_of_study = _coerce_string_list(kwargs.get("fields_of_study"))
        if fields_of_study:
            params["fieldsOfStudy"] = ",".join(fields_of_study)
        if _coerce_bool(kwargs.get("open_access_pdf_only")):
            params["openAccessPdf"] = ""
        return params

    def _run_relation(self, paper_id: str, relation: str, kwargs: dict[str, Any]) -> str:
        max_results = min(_coerce_int(kwargs.get("max_results"), default=20), 100)
        if max_results < 1:
            raise ValueError("max_results must be >= 1.")
        offset = _coerce_int(kwargs.get("offset"), default=0)
        if offset < 0:
            raise ValueError("offset must be >= 0.")
        default_fields = (
            DEFAULT_CITATION_FIELDS
            if relation == "citations"
            else DEFAULT_REFERENCE_FIELDS
        )
        fields = str(kwargs.get("fields") or default_fields).strip()
        params: dict[str, Any] = {
            "fields": fields,
            "limit": max_results,
            "offset": offset,
        }
        if kwargs.get("publication_date_or_year"):
            params["publicationDateOrYear"] = str(kwargs["publication_date_or_year"]).strip()

        data = _as_dict(
            self._request_json(f"/paper/{_normalize_paper_id(paper_id)}/{relation}", params),
        )
        raw_edges = _as_list(data.get("data"))
        edges = [
            _parse_relation_item(item, relation)
            for item in raw_edges
            if isinstance(item, dict)
        ]
        return json.dumps(
            {
                "status": "success",
                "source": "semantic_scholar",
                "mode": relation,
                "paper_id": paper_id,
                "offset": data.get("offset"),
                "next": data.get("next"),
                "results_count": len(edges),
                "edges": edges,
            },
            ensure_ascii=False,
            indent=2,
        )

    def _request_json(
        self,
        path: str,
        params: dict[str, Any],
        *,
        max_retries: int = 3,
        not_found_ok: bool = False,
    ) -> dict[str, Any]:
        clean_params = {key: value for key, value in params.items() if value is not None}
        query_string = urllib.parse.urlencode(clean_params)
        url = f"{self.base_url}{path}"
        if query_string:
            url = f"{url}?{query_string}"

        with self._lock:
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < self.min_request_interval:
                time.sleep(self.min_request_interval - elapsed)

            use_api_key = self.api_key
            retried_without_key = False
            for attempt in range(max_retries + 1):
                self.__class__._last_request_at = time.monotonic()
                request = urllib.request.Request(
                    url,
                    headers=_headers(self.user_agent, use_api_key, self.auth_scheme),
                )
                try:
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        if retried_without_key:
                            self.api_key = None
                        return json.loads(response.read().decode("utf-8"))
                except urllib.error.HTTPError as exc:
                    if exc.code == 404 and not_found_ok:
                        return {}
                    if exc.code in {401, 403} and use_api_key and not retried_without_key:
                        use_api_key = None
                        retried_without_key = True
                        continue
                    if exc.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                        time.sleep(_retry_delay(exc, attempt))
                        continue
                    message = _read_error_message(exc)
                    raise RuntimeError(f"Semantic Scholar HTTP {exc.code}: {message}") from exc
                except urllib.error.URLError as exc:
                    raise RuntimeError(f"Semantic Scholar network error: {exc.reason}") from exc
                except TimeoutError as exc:
                    raise RuntimeError(
                        f"Semantic Scholar request timed out after {self.timeout}s",
                    ) from exc
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Malformed Semantic Scholar JSON response: {exc}") from exc

        raise RuntimeError("Semantic Scholar request failed after retries.")


def _parse_paper(paper: Any) -> dict[str, Any] | None:
    paper = _first_dict(paper)
    if not paper:
        return None
    external_ids = _as_dict(paper.get("externalIds"))
    open_access_pdf = _as_dict(paper.get("openAccessPdf"))
    authors = [
        author.get("name")
        for author in _as_dict_list(paper.get("authors"))
        if author.get("name")
    ]
    author_details = [
        {
            "author_id": author.get("authorId"),
            "name": author.get("name"),
            "url": author.get("url"),
        }
        for author in _as_dict_list(paper.get("authors"))
    ]
    s2_fields = [
        item.get("category")
        for item in _as_dict_list(paper.get("s2FieldsOfStudy"))
        if item.get("category")
    ]
    fields = _dedupe([*_as_list(paper.get("fieldsOfStudy")), *s2_fields])
    tldr = paper.get("tldr")
    citation_styles = _as_dict(paper.get("citationStyles"))
    paper_id = paper.get("paperId") or ""

    return {
        "paper_id": f"semantic_scholar:{paper_id}" if paper_id else "",
        "semantic_scholar_id": paper_id,
        "corpus_id": paper.get("corpusId"),
        "title": paper.get("title") or "",
        "source": "semantic_scholar",
        "authors": authors,
        "author_details": author_details,
        "year": paper.get("year"),
        "published_date": paper.get("publicationDate"),
        "publication_type": _first(_as_list(paper.get("publicationTypes"))),
        "publication_types": _as_list(paper.get("publicationTypes")),
        "venue": paper.get("venue") or _venue_name(paper.get("publicationVenue")),
        "publication_venue": paper.get("publicationVenue"),
        "journal": paper.get("journal"),
        "abstract": paper.get("abstract") or "",
        "doi": external_ids.get("DOI"),
        "arxiv_id": external_ids.get("ArXiv"),
        "pubmed_id": external_ids.get("PubMed"),
        "url": paper.get("url"),
        "pdf_url": open_access_pdf.get("url"),
        "open_access": {
            "is_oa": paper.get("isOpenAccess"),
            "status": open_access_pdf.get("status"),
            "license": open_access_pdf.get("license"),
        },
        "categories": fields,
        "fields_of_study": _as_list(paper.get("fieldsOfStudy")),
        "s2_fields_of_study": _as_list(paper.get("s2FieldsOfStudy")),
        "citation_count": paper.get("citationCount"),
        "reference_count": paper.get("referenceCount"),
        "influential_citation_count": paper.get("influentialCitationCount"),
        "external_ids": external_ids,
        "tldr": tldr.get("text") if isinstance(tldr, dict) else tldr,
        "bibtex": citation_styles.get("bibtex"),
        "source_platforms": ["semantic_scholar"],
    }


def _parse_relation_item(item: dict[str, Any], relation: str) -> dict[str, Any]:
    paper_key = "citingPaper" if relation == "citations" else "citedPaper"
    return {
        "relation": relation,
        "contexts": _as_list(item.get("contexts")),
        "intents": _as_list(item.get("intents")),
        "is_influential": item.get("isInfluential"),
        "paper": _parse_paper(item.get(paper_key)),
    }


def _normalize_paper_id(value: str) -> str:
    text = value.strip()
    upper = text.upper()
    if text.startswith(("DOI:", "ARXIV:", "CorpusId:", "MAG:", "ACL:", "PMID:", "PMCID:", "URL:")):
        return urllib.parse.quote(text, safe=":")
    if text.startswith("10."):
        return urllib.parse.quote(f"DOI:{text}", safe=":")
    if _looks_like_arxiv_id(text):
        return urllib.parse.quote(f"ARXIV:{text}", safe=":")
    if upper.startswith("HTTPS://DOI.ORG/"):
        return urllib.parse.quote(f"DOI:{text.split('doi.org/', 1)[1]}", safe=":")
    return urllib.parse.quote(text, safe=":")


def _looks_like_arxiv_id(value: str) -> bool:
    return bool(
        len(value) >= 7
        and (
            value[:4].isdigit()
            and "." in value
            or "/" in value
        ),
    )


def _normalize_search_response(value: Any) -> dict[str, Any]:
    if isinstance(value, list):
        return {"data": value, "total": len(value)}
    data = _as_dict(value)
    if isinstance(data.get("data"), dict):
        data = dict(data)
        data["data"] = [data["data"]]
    elif "data" not in data and any(key in data for key in ("paperId", "title", "corpusId")):
        data = {"data": [data], "total": 1}
    return data


def _first_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                return item
    return {}


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _as_dict_list(value: Any) -> list[dict[str, Any]]:
    return [item for item in _as_list(value) if isinstance(item, dict)]


def _headers(user_agent: str, api_key: str | None, auth_scheme: str = S2_AUTH_X_API_KEY) -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        "User-Agent": user_agent,
    }
    if api_key:
        if auth_scheme == S2_AUTH_BEARER:
            headers["Authorization"] = f"Bearer {api_key}"
        else:
            headers["x-api-key"] = api_key
    return headers


def _normalize_base_url(value: str | None) -> str:
    base_url = (value or S2_GRAPH_BASE).strip().rstrip("/")
    if not base_url:
        return S2_GRAPH_BASE
    if base_url.endswith("/graph/v1"):
        return base_url
    return f"{base_url}/graph/v1"


def _normalize_auth_scheme(value: str | None) -> str:
    text = (value or S2_AUTH_X_API_KEY).strip().lower().replace("_", "-")
    if text in {"bearer", "authorization-bearer", "authorization"}:
        return S2_AUTH_BEARER
    if text in {"x-api-key", "x-api", "api-key", "official"}:
        return S2_AUTH_X_API_KEY
    raise ValueError("semantic_scholar auth_scheme must be x-api-key or bearer.")


# def _read_api_key_file(path: str | None) -> str | None:
#     if not path:
#         return None
#     key_path = Path(path)
#     candidates = [key_path]
#     if not key_path.is_absolute():
#         candidates.append(Path(__file__).resolve().parents[2] / key_path)
#         candidates.append(Path(__file__).resolve().parents[3] / key_path)
#     for candidate in candidates:
#         try:
#             token = candidate.read_text(encoding="utf-8").strip()
#         except FileNotFoundError:
#             continue
#         return token or None
#     return None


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


def _coerce_string_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def _read_error_message(exc: urllib.error.HTTPError) -> str:
    try:
        data = json.loads(exc.read().decode("utf-8"))
    except Exception:
        return exc.reason
    if not isinstance(data, dict):
        return str(data) or exc.reason
    return data.get("message") or data.get("error") or exc.reason


def _retry_delay(exc: urllib.error.HTTPError, attempt: int) -> float:
    retry_after = exc.headers.get("Retry-After")
    if retry_after and retry_after.isdigit():
        return float(retry_after)
    return float(2**attempt)


def _first(values: list[Any]) -> Any | None:
    return values[0] if values else None


def _venue_name(value: Any) -> str | None:
    value = _as_dict(value)
    if not value:
        return None
    if value.get("name"):
        return value["name"]
    alternate_names = _as_list(value.get("alternate_names"))
    return alternate_names[0] if alternate_names else None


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
