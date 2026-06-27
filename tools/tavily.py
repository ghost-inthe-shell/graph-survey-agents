import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from .base import Tool
from .config import ToolConfig, load_tool_config


TAVILY_API_BASE = "https://api.tavily.com"
TAVILY_SEARCH_PATH = "/search"
TAVILY_EXTRACT_PATH = "/extract"

_TAVILY_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0


class TavilySearchTool(Tool):
    def __init__(
        self,
        *,
        config: ToolConfig | None = None,
        api_key: str | None = None,
        timeout: int | None = None,
        min_request_interval: float | None = None,
        preferred_domains: list[str] | tuple[str, ...] | None = None,
        exclude_domains: list[str] | tuple[str, ...] | None = None,
        user_agent: str | None = None,
    ) -> None:
        config = config or load_tool_config()
        super().__init__(
            name="tavily_search",
            description=(
                "Search the public web with Tavily. Use this for recent or non-indexed "
                "academic context such as project pages, official blogs, code releases, "
                "news, and web discovery gaps. Treat results as leads; verify papers with "
                "arXiv, OpenAlex, Semantic Scholar, or fetched paper content before using "
                "them as graph evidence."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Web search query.",
                    },
                    "search_depth": {
                        "type": "string",
                        "enum": ["basic", "advanced"],
                        "default": "basic",
                        "description": "Tavily search depth. advanced costs more but can improve recall.",
                    },
                    "topic": {
                        "type": "string",
                        "enum": ["general", "news"],
                        "default": "general",
                        "description": "Use news only for recent news-like searches.",
                    },
                    "max_results": {
                        "type": "integer",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 20,
                    },
                    "include_answer": {
                        "type": "boolean",
                        "default": False,
                        "description": "Ask Tavily to include a generated answer.",
                    },
                    "include_raw_content": {
                        "type": "boolean",
                        "default": False,
                        "description": "Include raw page content when Tavily provides it.",
                    },
                    "include_images": {
                        "type": "boolean",
                        "default": False,
                    },
                    "include_image_descriptions": {
                        "type": "boolean",
                        "default": False,
                    },
                    "include_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Only include results from these domains.",
                    },
                    "prefer_config_domains": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "When true and include_domains is omitted, use the configured "
                            "preferred Tavily domains as a soft official/academic whitelist."
                        ),
                    },
                    "exclude_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Exclude results from these domains.",
                    },
                    "time_range": {
                        "type": "string",
                        "description": "Optional recency filter, e.g. day, week, month, year, d, w, m, y.",
                    },
                    "days": {
                        "type": "integer",
                        "description": "Optional number of days for news searches.",
                    },
                    "start_date": {
                        "type": "string",
                        "description": "Optional start date in YYYY-MM-DD when supported by Tavily.",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "Optional end date in YYYY-MM-DD when supported by Tavily.",
                    },
                    "country": {
                        "type": "string",
                        "description": "Optional country hint when supported by Tavily.",
                    },
                    "chunks_per_source": {
                        "type": "integer",
                        "description": "Optional chunks per source for advanced search.",
                    },
                    "raw_content_max_chars": {
                        "type": "integer",
                        "default": 4000,
                        "minimum": 0,
                        "maximum": 100000,
                        "description": "Maximum raw_content characters to keep per result.",
                    },
                },
                "required": ["query"],
            },
        )
        self.api_key = api_key if api_key is not None else config.tavily_api_key
        self.timeout = timeout if timeout is not None else config.tavily_timeout
        self.min_request_interval = (
            min_request_interval
            if min_request_interval is not None
            else config.tavily_min_request_interval
        )
        self.preferred_domains = tuple(
            config.tavily_preferred_domains
            if preferred_domains is None
            else preferred_domains,
        )
        self.exclude_domains = tuple(
            config.tavily_exclude_domains
            if exclude_domains is None
            else exclude_domains,
        )
        self.user_agent = user_agent or config.user_agent

    def run(self, **kwargs: Any) -> str:
        query = str(kwargs.get("query") or "").strip()
        if not query:
            raise ValueError("query is required.")

        search_depth = str(kwargs.get("search_depth") or "basic").strip()
        if search_depth not in {"basic", "advanced"}:
            raise ValueError("search_depth must be basic or advanced.")
        topic = str(kwargs.get("topic") or "general").strip()
        if topic not in {"general", "news"}:
            raise ValueError("topic must be general or news.")

        max_results = min(_coerce_int(kwargs.get("max_results"), default=10), 20)
        if max_results < 1:
            raise ValueError("max_results must be >= 1.")
        raw_content_max_chars = min(
            _coerce_int(kwargs.get("raw_content_max_chars"), default=4000),
            100000,
        )
        if raw_content_max_chars < 0:
            raise ValueError("raw_content_max_chars must be >= 0.")

        payload: dict[str, Any] = {
            "query": query,
            "search_depth": search_depth,
            "topic": topic,
            "max_results": max_results,
            "include_answer": _coerce_bool(kwargs.get("include_answer")),
            "include_raw_content": _coerce_bool(kwargs.get("include_raw_content")),
            "include_images": _coerce_bool(kwargs.get("include_images")),
            "include_image_descriptions": _coerce_bool(
                kwargs.get("include_image_descriptions"),
            ),
        }
        include_domains = _coerce_string_list(kwargs.get("include_domains"))
        if not include_domains and _coerce_bool(kwargs.get("prefer_config_domains")):
            include_domains = list(self.preferred_domains)
        exclude_domains = _coerce_string_list(kwargs.get("exclude_domains"))
        if not exclude_domains:
            exclude_domains = list(self.exclude_domains)
        _add_if_present(payload, "include_domains", include_domains)
        _add_if_present(payload, "exclude_domains", exclude_domains)
        _add_if_present(payload, "time_range", _optional_string(kwargs.get("time_range")))
        _add_if_present(payload, "days", kwargs.get("days"))
        _add_if_present(payload, "start_date", _optional_string(kwargs.get("start_date")))
        _add_if_present(payload, "end_date", _optional_string(kwargs.get("end_date")))
        _add_if_present(payload, "country", _optional_string(kwargs.get("country")))
        _add_if_present(payload, "chunks_per_source", kwargs.get("chunks_per_source"))

        data = _post_json(
            TAVILY_SEARCH_PATH,
            payload,
            api_key=self.api_key,
            timeout=self.timeout,
            min_request_interval=self.min_request_interval,
            user_agent=self.user_agent,
        )
        results = [
            _parse_search_result(result, raw_content_max_chars)
            for result in data.get("results", [])
            if isinstance(result, dict)
        ]
        return json.dumps(
            {
                "status": "success",
                "source": "tavily",
                "mode": "search",
                "query": query,
                "topic": topic,
                "search_depth": search_depth,
                "results_count": len(results),
                "include_domains": include_domains,
                "exclude_domains": exclude_domains,
                "answer": data.get("answer"),
                "follow_up_questions": data.get("follow_up_questions") or [],
                "images": data.get("images") or [],
                "response_time": data.get("response_time"),
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        )


class TavilyExtractTool(Tool):
    def __init__(
        self,
        *,
        config: ToolConfig | None = None,
        api_key: str | None = None,
        timeout: int | None = None,
        min_request_interval: float | None = None,
        user_agent: str | None = None,
    ) -> None:
        config = config or load_tool_config()
        super().__init__(
            name="tavily_extract",
            description=(
                "Extract readable content from one or more public URLs with Tavily. "
                "Use this for official project pages, blogs, documentation, and web pages "
                "that paper_fetch cannot parse well. Prefer paper_fetch for paper PDFs, "
                "arXiv HTML, DOI, and open-access paper content."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Single URL to extract. Alias for urls.",
                    },
                    "urls": {
                        "oneOf": [
                            {"type": "string"},
                            {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        ],
                        "description": "One URL or a list of URLs to extract.",
                    },
                    "extract_depth": {
                        "type": "string",
                        "enum": ["basic", "advanced"],
                        "default": "basic",
                    },
                    "format": {
                        "type": "string",
                        "enum": ["markdown", "text"],
                        "default": "markdown",
                    },
                    "include_images": {
                        "type": "boolean",
                        "default": False,
                    },
                    "include_favicon": {
                        "type": "boolean",
                        "default": False,
                    },
                    "max_chars": {
                        "type": "integer",
                        "default": 20000,
                        "minimum": 100,
                        "maximum": 100000,
                        "description": "Maximum extracted content characters to keep per URL.",
                    },
                },
            },
        )
        self.api_key = api_key if api_key is not None else config.tavily_api_key
        self.timeout = timeout if timeout is not None else config.tavily_timeout
        self.min_request_interval = (
            min_request_interval
            if min_request_interval is not None
            else config.tavily_min_request_interval
        )
        self.user_agent = user_agent or config.user_agent

    def run(self, **kwargs: Any) -> str:
        urls = _coerce_string_list(kwargs.get("urls") or kwargs.get("url"))
        if not urls:
            raise ValueError("url or urls is required.")
        if len(urls) > 20:
            raise ValueError("tavily_extract accepts at most 20 URLs per call.")

        extract_depth = str(kwargs.get("extract_depth") or "basic").strip()
        if extract_depth not in {"basic", "advanced"}:
            raise ValueError("extract_depth must be basic or advanced.")
        output_format = str(kwargs.get("format") or "markdown").strip()
        if output_format not in {"markdown", "text"}:
            raise ValueError("format must be markdown or text.")

        max_chars = min(_coerce_int(kwargs.get("max_chars"), default=20000), 100000)
        if max_chars < 100:
            raise ValueError("max_chars must be >= 100.")

        payload = {
            "urls": urls,
            "extract_depth": extract_depth,
            "format": output_format,
            "include_images": _coerce_bool(kwargs.get("include_images")),
            "include_favicon": _coerce_bool(kwargs.get("include_favicon")),
        }
        data = _post_json(
            TAVILY_EXTRACT_PATH,
            payload,
            api_key=self.api_key,
            timeout=self.timeout,
            min_request_interval=self.min_request_interval,
            user_agent=self.user_agent,
        )
        results = [
            _parse_extract_result(result, max_chars)
            for result in data.get("results", [])
            if isinstance(result, dict)
        ]
        failed_results = data.get("failed_results") or []
        return json.dumps(
            {
                "status": "success" if results else "error",
                "source": "tavily",
                "mode": "extract",
                "extract_depth": extract_depth,
                "format": output_format,
                "requested_urls": urls,
                "results_count": len(results),
                "failed_count": len(failed_results),
                "results": results,
                "failed_results": failed_results,
            },
            ensure_ascii=False,
            indent=2,
        )


def _post_json(
    path: str,
    payload: dict[str, Any],
    *,
    api_key: str | None,
    timeout: int,
    min_request_interval: float,
    user_agent: str,
    max_retries: int = 3,
) -> dict[str, Any]:
    if not api_key:
        raise ValueError(
            "Tavily API key is required. Set it in ToolConfig, "
            "tool_config.local.json, or TAVILY_API_KEY.",
        )

    global _LAST_REQUEST_AT
    url = f"{TAVILY_API_BASE}{path}"
    use_body_auth = False

    with _TAVILY_LOCK:
        elapsed = time.monotonic() - _LAST_REQUEST_AT
        if elapsed < min_request_interval:
            time.sleep(min_request_interval - elapsed)

        for attempt in range(max_retries + 1):
            _LAST_REQUEST_AT = time.monotonic()
            request_payload = _clean_payload(payload)
            if use_body_auth:
                request_payload["api_key"] = api_key

            request = urllib.request.Request(
                url,
                data=json.dumps(request_payload).encode("utf-8"),
                headers={
                    "Accept": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": user_agent,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                message = _read_error_message(exc)
                if exc.code in {401, 403} and not use_body_auth:
                    use_body_auth = True
                    continue
                if exc.code in {429, 500, 502, 503, 504} and attempt < max_retries:
                    time.sleep(_retry_delay(exc, attempt))
                    continue
                raise RuntimeError(f"Tavily HTTP {exc.code}: {message}") from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(f"Tavily network error: {exc.reason}") from exc
            except TimeoutError as exc:
                raise RuntimeError(f"Tavily request timed out after {timeout}s") from exc
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Malformed Tavily JSON response: {exc}") from exc

    raise RuntimeError("Tavily request failed after retries.")


def _parse_search_result(result: dict[str, Any], max_chars: int) -> dict[str, Any]:
    raw_content = result.get("raw_content")
    raw_text = raw_content if isinstance(raw_content, str) else ""
    return {
        "title": result.get("title") or "",
        "url": result.get("url") or "",
        "content": result.get("content") or "",
        "score": result.get("score"),
        "published_date": result.get("published_date"),
        "favicon": result.get("favicon"),
        "raw_content": _truncate(raw_text, max_chars) if raw_text else "",
        "raw_content_char_count": len(raw_text) if raw_text else 0,
        "raw_content_truncated": bool(raw_text and len(raw_text) > max_chars),
        "source_platforms": ["tavily"],
    }


def _parse_extract_result(result: dict[str, Any], max_chars: int) -> dict[str, Any]:
    raw_content = result.get("raw_content") or result.get("content") or ""
    raw_text = raw_content if isinstance(raw_content, str) else ""
    return {
        "url": result.get("url") or "",
        "title": result.get("title"),
        "content": _truncate(raw_text, max_chars),
        "char_count": len(raw_text),
        "content_truncated": len(raw_text) > max_chars,
        "images": result.get("images") or [],
        "favicon": result.get("favicon"),
        "source_platforms": ["tavily"],
    }


def _clean_payload(payload: dict[str, Any]) -> dict[str, Any]:
    clean = {}
    for key, value in payload.items():
        if value is None or value == "" or value == []:
            continue
        clean[key] = value
    return clean


def _add_if_present(payload: dict[str, Any], key: str, value: Any) -> None:
    if value is None or value == "" or value == []:
        return
    payload[key] = value


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _coerce_int(value: Any, *, default: int) -> int:
    if value is None or value == "":
        return default
    return int(value)


def _coerce_bool(value: Any, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _coerce_string_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n\n[Content truncated due to length.]"


def _read_error_message(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8")
    except Exception:
        return exc.reason
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return raw or exc.reason
    if isinstance(data, dict):
        detail = data.get("detail") or data.get("message") or data.get("error")
        if detail:
            return str(detail)
    return raw or exc.reason


def _retry_delay(exc: urllib.error.HTTPError, attempt: int) -> float:
    retry_after = exc.headers.get("Retry-After")
    if retry_after and retry_after.isdigit():
        return float(retry_after)
    return float(2**attempt)
