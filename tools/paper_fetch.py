import hashlib
import io
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .base import Tool
from .config import ToolConfig, load_tool_config


UNPAYWALL_BASE_URL = "https://api.unpaywall.org/v2"
DEFAULT_OUTPUT_DIR = "downloads/papers"
SECTION_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "related works",
    "method",
    "methods",
    "approach",
    "experiments",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
    "references",
}


@dataclass(frozen=True)
class FetchCandidate:
    url: str
    kind: str
    source: str
    note: str = ""
    license: str | None = None
    version: str | None = None
    host_type: str | None = None


class PaperFetchTool(Tool):
    _lock = threading.Lock()
    _last_request_at = 0.0

    def __init__(
        self,
        *,
        config: ToolConfig | None = None,
        unpaywall_email: str | None = None,
        timeout: int | None = None,
        min_request_interval: float | None = None,
        max_bytes: int | None = None,
        output_dir: str | Path | None = None,
        user_agent: str | None = None,
    ) -> None:
        config = config or load_tool_config()
        default_output_dir = str(output_dir or config.paper_fetch_output_dir)
        super().__init__(
            name="paper_fetch",
            description=(
                "Fetch paper content or open-access full-text locations. "
                "Supports arXiv HTML/PDF, direct URLs, and DOI-to-OA resolution via Unpaywall."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "doi": {
                        "type": "string",
                        "description": "Optional DOI. DOI lookup uses Unpaywall and requires an email.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional title query for Unpaywall title search when DOI is unavailable.",
                    },
                    "arxiv_id": {
                        "type": "string",
                        "description": "Optional arXiv ID such as 1706.03762 or 1706.03762v7.",
                    },
                    "url": {
                        "type": "string",
                        "description": "Optional direct landing page, HTML, or PDF URL.",
                    },
                    "pdf_url": {
                        "type": "string",
                        "description": "Optional direct PDF URL.",
                    },
                    "prefer": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["html", "pdf", "landing"]},
                        "default": ["html", "pdf"],
                        "description": "Preferred fetch order.",
                    },
                    "download": {
                        "type": "boolean",
                        "default": True,
                        "description": "Save fetched original content under output_dir.",
                    },
                    "extract_text": {
                        "type": "boolean",
                        "default": True,
                        "description": "Extract text from HTML/text/PDF when possible.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "default": 20000,
                        "minimum": 1000,
                        "maximum": 100000,
                    },
                    "return_content": {
                        "type": "string",
                        "enum": ["sections", "text", "both", "none"],
                        "default": "sections",
                        "description": (
                            "Which extracted content to include in JSON. "
                            "Default sections avoids returning both full text and sections."
                        ),
                    },
                    "output_dir": {
                        "type": "string",
                        "default": default_output_dir,
                    },
                    "unpaywall_email": {
                        "type": "string",
                        "description": "Optional contact email for Unpaywall. Prefer environment variables.",
                    },
                    "include_unpaywall_record": {
                        "type": "boolean",
                        "default": False,
                    },
                },
            },
        )
        self.unpaywall_email = (
            unpaywall_email
            if unpaywall_email is not None
            else config.unpaywall_email
        )
        self.timeout = timeout if timeout is not None else config.paper_fetch_timeout
        self.min_request_interval = (
            min_request_interval
            if min_request_interval is not None
            else config.paper_fetch_min_request_interval
        )
        self.max_bytes = (
            max_bytes
            if max_bytes is not None
            else config.paper_fetch_max_bytes
        )
        self.output_dir = default_output_dir
        self.user_agent = user_agent or config.user_agent

    def run(self, **kwargs: Any) -> str:
        doi = _normalize_doi(kwargs.get("doi"))
        title = str(kwargs.get("title") or "").strip()
        arxiv_id = _normalize_arxiv_id(kwargs.get("arxiv_id"))
        url = str(kwargs.get("url") or "").strip()
        pdf_url = str(kwargs.get("pdf_url") or "").strip()
        prefer = _coerce_prefer(kwargs.get("prefer"))
        download = _coerce_bool(kwargs.get("download"), default=True)
        extract_text = _coerce_bool(kwargs.get("extract_text"), default=True)
        max_chars = min(_coerce_int(kwargs.get("max_chars"), default=20000), 100000)
        return_content = _coerce_return_content(kwargs.get("return_content"))
        output_dir = Path(str(kwargs.get("output_dir") or self.output_dir))
        include_unpaywall_record = _coerce_bool(kwargs.get("include_unpaywall_record"))
        email = str(kwargs.get("unpaywall_email") or self.unpaywall_email or "").strip()

        if not any([doi, title, arxiv_id, url, pdf_url]):
            raise ValueError("Provide doi, title, arxiv_id, url, or pdf_url.")

        warnings: list[str] = []
        unpaywall_record = None
        candidates: list[FetchCandidate] = []

        if pdf_url:
            candidates.append(FetchCandidate(_require_http_url(pdf_url), "pdf", "direct_url"))
        if url:
            candidates.append(FetchCandidate(_require_http_url(url), "auto", "direct_url"))
        if arxiv_id:
            candidates.extend(_arxiv_candidates(arxiv_id, prefer))
        if doi:
            if email:
                try:
                    unpaywall_record = self._lookup_unpaywall(doi, email)
                    candidates.extend(_unpaywall_candidates(unpaywall_record, prefer))
                except Exception as exc:
                    warnings.append(f"Unpaywall lookup failed: {exc}")
            else:
                warnings.append(
                    "Unpaywall email is missing; DOI-based OA lookup was skipped. "
                    "Set it in ToolConfig, tool_config.local.json, or UNPAYWALL_EMAIL.",
                )
            if "landing" in prefer:
                candidates.append(FetchCandidate(f"https://doi.org/{doi}", "landing", "doi"))
        if title and not candidates:
            if email:
                try:
                    unpaywall_record = self._search_unpaywall_title(title, email)
                    candidates.extend(_unpaywall_candidates(unpaywall_record, prefer))
                except Exception as exc:
                    warnings.append(f"Unpaywall title search failed: {exc}")
            else:
                warnings.append(
                    "Unpaywall email is missing; title-based OA lookup was skipped.",
                )

        candidates = _dedupe_candidates(candidates, prefer)
        attempts = []
        for candidate in candidates:
            try:
                result = self._fetch_candidate(
                    candidate,
                    output_dir=output_dir,
                    download=download,
                    extract_text=extract_text,
                    max_chars=max_chars,
                    return_content=return_content,
                )
                result["status"] = "success"
                result["requested"] = {
                    "doi": doi,
                    "title": title or None,
                    "arxiv_id": arxiv_id,
                    "url": url or None,
                    "pdf_url": pdf_url or None,
                }
                result["warnings"] = [*warnings, *result.get("warnings", [])]
                if include_unpaywall_record and unpaywall_record:
                    result["unpaywall"] = _slim_unpaywall_record(unpaywall_record)
                return json.dumps(result, ensure_ascii=False, indent=2)
            except Exception as exc:
                attempts.append({"url": candidate.url, "source": candidate.source, "error": str(exc)})

        return json.dumps(
            {
                "status": "error",
                "requested": {
                    "doi": doi,
                    "title": title or None,
                    "arxiv_id": arxiv_id,
                    "url": url or None,
                    "pdf_url": pdf_url or None,
                },
                "warnings": warnings,
                "attempts": attempts,
                "message": "No fetch candidate produced usable content.",
            },
            ensure_ascii=False,
            indent=2,
        )

    def _lookup_unpaywall(self, doi: str, email: str) -> dict[str, Any]:
        path = f"/{urllib.parse.quote(doi, safe='')}"
        return self._request_json(f"{UNPAYWALL_BASE_URL}{path}", {"email": email})

    def _search_unpaywall_title(self, title: str, email: str) -> dict[str, Any]:
        data = self._request_json(
            f"{UNPAYWALL_BASE_URL}/search/",
            {"query": title, "email": email, "is_oa": "true"},
        )
        results = data.get("results") or []
        if not results:
            raise RuntimeError("Unpaywall returned no title search results.")
        response = results[0].get("response") or results[0]
        if not isinstance(response, dict):
            raise RuntimeError("Unpaywall title search response was malformed.")
        return response

    def _request_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        raw = self._request_bytes(url, params=params).decode("utf-8")
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Malformed JSON response from {url}: {exc}") from exc

    def _request_bytes(self, url: str, *, params: dict[str, Any] | None = None) -> bytes:
        if params:
            query = urllib.parse.urlencode(params)
            separator = "&" if "?" in url else "?"
            url = f"{url}{separator}{query}"
        _require_http_url(url)
        with self._lock:
            elapsed = time.monotonic() - self._last_request_at
            if elapsed < self.min_request_interval:
                time.sleep(self.min_request_interval - elapsed)
            self.__class__._last_request_at = time.monotonic()

            request = urllib.request.Request(
                url,
                headers={"User-Agent": self.user_agent, "Accept": "*/*"},
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    content_length = response.headers.get("Content-Length")
                    if content_length and int(content_length) > self.max_bytes:
                        raise RuntimeError(f"Response exceeds max_bytes: {content_length}")
                    data = response.read(self.max_bytes + 1)
                    if len(data) > self.max_bytes:
                        raise RuntimeError(f"Response exceeds max_bytes: {self.max_bytes}")
                    return data
            except urllib.error.HTTPError as exc:
                raise RuntimeError(f"HTTP {exc.code}: {exc.reason}") from exc
            except urllib.error.URLError as exc:
                raise RuntimeError(f"Network error: {exc.reason}") from exc
            except TimeoutError as exc:
                raise RuntimeError(f"Request timed out after {self.timeout}s") from exc

    def _fetch_candidate(
        self,
        candidate: FetchCandidate,
        *,
        output_dir: Path,
        download: bool,
        extract_text: bool,
        max_chars: int,
        return_content: str,
    ) -> dict[str, Any]:
        data = self._request_bytes(candidate.url)
        kind = _infer_kind(candidate, data)
        warnings: list[str] = []
        local_path = None
        text_path = None
        text = ""

        if download:
            suffix = ".pdf" if kind == "pdf" else ".html" if kind == "html" else ".bin"
            local_path = _save_bytes(output_dir, candidate.url, data, suffix)

        if extract_text:
            if kind == "pdf":
                if not data.startswith(b"%PDF-"):
                    raise RuntimeError("PDF candidate did not return PDF bytes.")
                text, pdf_warnings = _extract_pdf_text(data)
                warnings.extend(pdf_warnings)
            elif kind == "html":
                text = _html_to_text(_decode_bytes(data))
            else:
                text = _decode_bytes(data)

        text = _clean_text(text)
        truncated = len(text) > max_chars
        preview = text[:max_chars]
        if text and download:
            text_path = _save_text(output_dir, candidate.url, text)
        result = {
            "source": candidate.source,
            "content_type": kind,
            "url": candidate.url,
            "note": candidate.note,
            "license": candidate.license,
            "version": candidate.version,
            "host_type": candidate.host_type,
            "local_path": local_path,
            "text_path": text_path,
            "byte_count": len(data),
            "char_count": len(text),
            "text_truncated": truncated,
            "warnings": warnings,
        }
        if return_content in {"text", "both"}:
            result["text"] = preview
        if return_content in {"sections", "both"}:
            result["sections"] = _extract_sections(preview)
        return result


def _arxiv_candidates(arxiv_id: str, prefer: list[str]) -> list[FetchCandidate]:
    candidates = []
    for kind in prefer:
        if kind == "html":
            candidates.append(
                FetchCandidate(
                    f"https://arxiv.org/html/{arxiv_id}",
                    "html",
                    "arxiv",
                    "arXiv HTML is not available for every paper.",
                ),
            )
        elif kind == "pdf":
            candidates.append(FetchCandidate(f"https://arxiv.org/pdf/{arxiv_id}", "pdf", "arxiv"))
        elif kind == "landing":
            candidates.append(FetchCandidate(f"https://arxiv.org/abs/{arxiv_id}", "html", "arxiv"))
    return candidates


def _unpaywall_candidates(record: dict[str, Any] | None, prefer: list[str]) -> list[FetchCandidate]:
    if not record:
        return []
    candidates = []
    locations = []
    best = record.get("best_oa_location")
    if isinstance(best, dict):
        locations.append(best)
    for location in record.get("oa_locations") or []:
        if isinstance(location, dict):
            locations.append(location)

    for kind in prefer:
        for location in locations:
            if kind == "pdf" and location.get("url_for_pdf"):
                candidates.append(_location_candidate(location, "pdf", "unpaywall"))
            elif kind in {"html", "landing"}:
                landing = location.get("url_for_landing_page") or location.get("url")
                if landing:
                    candidates.append(_location_candidate(location, "auto", "unpaywall", url=landing))

    doi_url = record.get("doi_url")
    if doi_url and "landing" in prefer:
        candidates.append(FetchCandidate(doi_url, "landing", "unpaywall", "DOI landing page."))
    return candidates


def _location_candidate(
    location: dict[str, Any],
    kind: str,
    source: str,
    *,
    url: str | None = None,
) -> FetchCandidate:
    selected_url = url or location.get("url_for_pdf") or location.get("url_for_landing_page") or location.get("url")
    return FetchCandidate(
        _require_http_url(selected_url),
        kind,
        source,
        note=location.get("evidence") or "",
        license=location.get("license"),
        version=location.get("version"),
        host_type=location.get("host_type"),
    )


def _infer_kind(candidate: FetchCandidate, data: bytes) -> str:
    if candidate.kind in {"html", "pdf"}:
        return candidate.kind
    url_path = urllib.parse.urlsplit(candidate.url).path.lower()
    prefix = data[:100].lstrip().lower()
    if data.startswith(b"%PDF-") or url_path.endswith(".pdf"):
        return "pdf"
    if prefix.startswith(b"<!doctype html") or prefix.startswith(b"<html") or b"<body" in prefix:
        return "html"
    return "text"


def _extract_pdf_text(data: bytes) -> tuple[str, list[str]]:
    try:
        from pypdf import PdfReader
    except Exception:
        return "", ["pypdf is not installed; PDF was downloaded but text was not extracted."]
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(page for page in pages if page), []
    except Exception as exc:
        return "", [f"PDF text extraction failed: {exc}"]


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip_depth = 0
        self.skip_tags: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {
            "script",
            "style",
            "noscript",
            "nav",
            "header",
            "footer",
            "aside",
            "dialog",
            "form",
            "button",
            "svg",
        } or _is_hidden_tag(attrs):
            self.skip_depth += 1
            self.skip_tags.append(tag)
        if tag in {"p", "div", "br", "li", "section", "article", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.skip_tags and tag == self.skip_tags[-1]:
            self.skip_tags.pop()
            self.skip_depth -= 1
        if tag in {"p", "div", "li", "section", "article", "h1", "h2", "h3", "h4"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)


def _html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(_preferred_html_region(html))
    return _drop_noisy_lines(parser.text())


def _preferred_html_region(html: str) -> str:
    lower = html.lower()
    for start_marker, end_marker in (
        ("<article", "</article>"),
        ('class="ltx_page_content"', "</article>"),
        ("class='ltx_page_content'", "</article>"),
        ("<main", "</main>"),
    ):
        start = lower.find(start_marker)
        if start == -1:
            continue
        if start_marker.startswith("class="):
            tag_start = lower.rfind("<", 0, start)
            start = tag_start if tag_start != -1 else start
        end = lower.find(end_marker, start)
        if end != -1:
            return html[start : end + len(end_marker)]
    return html


def _is_hidden_tag(attrs: list[tuple[str, str | None]]) -> bool:
    attr_map = {name.lower(): (value or "").lower() for name, value in attrs}
    if "hidden" in attr_map:
        return True
    style = attr_map.get("style", "")
    return "display:none" in style.replace(" ", "")


def _drop_noisy_lines(text: str) -> str:
    noisy_exact = {
        "report github issue",
        "submit without github",
        "submit in github",
        "back to abstract",
        "view pdf",
        "download pdf",
        "why html?",
        "report issue",
    }
    kept = []
    for line in text.splitlines():
        normalized = re.sub(r"\s+", " ", line).strip()
        if not normalized:
            kept.append(line)
            continue
        lower = normalized.lower()
        if lower in noisy_exact:
            continue
        if lower.startswith("content selection saved."):
            continue
        kept.append(line)
    return "\n".join(kept)


def _decode_bytes(data: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_sections(text: str) -> list[dict[str, Any]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    sections: list[dict[str, Any]] = []
    current_title = None
    current_lines: list[str] = []
    for line in lines:
        heading = _normalized_heading(line)
        if heading in SECTION_HEADINGS:
            if current_title and current_lines:
                body = "\n".join(current_lines).strip()
                sections.append({"title": current_title, "text": body, "char_count": len(body)})
            current_title = line[:80]
            current_lines = []
            continue
        if current_title:
            current_lines.append(line)
    if current_title and current_lines:
        body = "\n".join(current_lines).strip()
        sections.append({"title": current_title, "text": body, "char_count": len(body)})
    return sections[:12]


def _normalized_heading(line: str) -> str:
    line = re.sub(r"^\d+(\.\d+)*\s*", "", line)
    line = re.sub(r"[^A-Za-z ]+", "", line)
    return re.sub(r"\s+", " ", line).strip().lower()


def _clean_text(value: str) -> str:
    value = re.sub(r"[ \t\r\f\v]+", " ", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _save_bytes(output_dir: Path, url: str, data: bytes, suffix: str) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{_safe_file_stem(url)}{suffix}"
    path.write_bytes(data)
    return str(path)


def _save_text(output_dir: Path, url: str, text: str) -> str:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{_safe_file_stem(url)}.txt"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _safe_file_stem(value: str) -> str:
    parsed = urllib.parse.urlsplit(value)
    name = parsed.path.rstrip("/").rsplit("/", 1)[-1] or "paper"
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:80].strip("._-") or "paper"
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
    return f"{name}_{digest}"


def _dedupe_candidates(candidates: list[FetchCandidate], prefer: list[str]) -> list[FetchCandidate]:
    seen = set()
    deduped = []
    for candidate in candidates:
        if candidate.url in seen:
            continue
        seen.add(candidate.url)
        deduped.append(candidate)
    return deduped


def _slim_unpaywall_record(record: dict[str, Any]) -> dict[str, Any]:
    best = record.get("best_oa_location") or {}
    return {
        "doi": record.get("doi"),
        "title": record.get("title"),
        "year": record.get("year"),
        "is_oa": record.get("is_oa"),
        "oa_status": record.get("oa_status"),
        "journal_name": record.get("journal_name"),
        "publisher": record.get("publisher"),
        "best_oa_location": {
            "url_for_pdf": best.get("url_for_pdf"),
            "url_for_landing_page": best.get("url_for_landing_page"),
            "license": best.get("license"),
            "version": best.get("version"),
            "host_type": best.get("host_type"),
        },
    }


def _require_http_url(value: str | None) -> str:
    if not value:
        raise ValueError("URL is empty.")
    parsed = urllib.parse.urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported URL: {value}")
    return value


def _normalize_doi(value: Any) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    text = text.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    text = text.removeprefix("doi:").removeprefix("DOI:")
    return text if text.startswith("10.") else None


def _normalize_arxiv_id(value: Any) -> str | None:
    if not value:
        return None
    text = str(value).strip()
    text = text.removeprefix("ARXIV:").removeprefix("arXiv:")
    text = text.removeprefix("https://arxiv.org/abs/").removeprefix("https://arxiv.org/pdf/")
    return text.removesuffix(".pdf").strip("/") or None


def _coerce_prefer(value: Any) -> list[str]:
    values = _coerce_string_list(value) or ["html", "pdf"]
    result = []
    for item in values:
        if item not in {"html", "pdf", "landing"}:
            continue
        if item not in result:
            result.append(item)
    return result or ["html", "pdf"]


def _coerce_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _coerce_int(value: Any, *, default: int) -> int:
    if value is None or value == "":
        return default
    return int(value)


def _coerce_return_content(value: Any) -> str:
    text = str(value or "sections").strip().lower()
    if text not in {"sections", "text", "both", "none"}:
        raise ValueError("return_content must be sections, text, both, or none.")
    return text


def _coerce_string_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]
