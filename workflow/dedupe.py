import re
from collections.abc import Iterable, Mapping
from typing import Any


IDENTITY_FIELDS = (
    "doi",
    "arxiv_id",
    "semantic_scholar_id",
    "openalex_id",
    "corpus_id",
)
LIST_FIELDS = {
    "authors",
    "author_details",
    "categories",
    "keywords",
    "source_platforms",
    "referenced_works",
    "related_works",
    "topics",
    "counts_by_year",
    "publication_types",
    "fields_of_study",
    "s2_fields_of_study",
    "citation_contexts",
    "branch_ids",
    "branch_names",
}
MAX_FIELDS = {
    "citation_count",
    "reference_count",
    "referenced_works_count",
    "influential_citation_count",
}
LONGER_TEXT_FIELDS = {
    "abstract",
    "summary",
    "problem",
    "method",
    "core_contribution",
    "limitations",
    "tldr",
}


def dedupe_papers(papers: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate paper-like dicts and return merged dict records."""

    return merge_paper_records(papers)


def merge_paper_records(papers: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    index: dict[str, int] = {}

    for raw in papers:
        paper = _normalize_record(dict(raw))
        keys = _identity_keys(paper)
        existing_index = _find_existing_index(keys, index)
        if existing_index is None:
            paper["paper_id"] = canonical_paper_id(paper)
            paper.setdefault("extra", {})
            paper["extra"].setdefault("merged_from", [])
            _remember_keys(keys, len(merged), index)
            merged.append(paper)
            continue

        merged[existing_index] = _merge_two(merged[existing_index], paper)
        merged[existing_index]["paper_id"] = canonical_paper_id(merged[existing_index])
        _remember_keys(_identity_keys(merged[existing_index]), existing_index, index)

    return merged


def canonical_paper_id(paper: Mapping[str, Any]) -> str:
    """ Return a canonical paper ID based on available identifiers in the paper dict.
    The order of preference is: DOI, arXiv ID, Semantic Scholar ID, OpenAlex ID, title+year, paper_id.
    If no identifiers are available, returns "paper:unknown".
    """
    doi = _normalize_doi(paper.get("doi"))
    if doi:
        return f"doi:{doi}"

    arxiv_id = _normalize_arxiv_id(paper.get("arxiv_id") or _id_from_paper_id(paper, "arxiv"))
    if arxiv_id:
        return f"arxiv:{arxiv_id}"

    semantic_scholar_id = _clean_string(
        paper.get("semantic_scholar_id") or _id_from_paper_id(paper, "semantic_scholar"),
    )
    if semantic_scholar_id:
        return f"semantic_scholar:{semantic_scholar_id}"

    openalex_id = _clean_string(paper.get("openalex_id") or _id_from_paper_id(paper, "openalex"))
    if openalex_id:
        return f"openalex:{openalex_id}"

    title_key = _title_key(paper.get("title"))
    if title_key:
        year = paper.get("year") or ""
        return f"title:{title_key}:{year}".rstrip(":")

    paper_id = _clean_string(paper.get("paper_id"))
    return paper_id or "paper:unknown"


def _normalize_record(paper: dict[str, Any]) -> dict[str, Any]:
    if "abstract" not in paper and paper.get("summary"):
        paper["abstract"] = paper.get("summary")
    paper["doi"] = _normalize_doi(paper.get("doi"))
    paper["arxiv_id"] = _normalize_arxiv_id(
        paper.get("arxiv_id") or _id_from_paper_id(paper, "arxiv"),
    )
    paper["semantic_scholar_id"] = _clean_string(
        paper.get("semantic_scholar_id") or _id_from_paper_id(paper, "semantic_scholar"),
    )
    paper["openalex_id"] = _clean_string(
        paper.get("openalex_id") or _id_from_paper_id(paper, "openalex"),
    )
    source = _clean_string(paper.get("source"))
    platforms = _coerce_list(paper.get("source_platforms"))
    if source:
        platforms.append(source)
    paper["source_platforms"] = _dedupe_list(platforms)
    return paper


def _merge_two(base: dict[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in incoming.items():
        if _is_empty(value):
            continue
        if key in LIST_FIELDS:
            result[key] = _dedupe_list([*_coerce_list(result.get(key)), *_coerce_list(value)])
        elif key in MAX_FIELDS:
            result[key] = _max_optional_int(result.get(key), value)
        elif key in LONGER_TEXT_FIELDS:
            result[key] = _longer_text(result.get(key), value)
        elif isinstance(result.get(key), dict) and isinstance(value, Mapping):
            result[key] = _merge_dicts(result[key], value)
        elif _is_empty(result.get(key)):
            result[key] = value

    result["source_platforms"] = _dedupe_list(
        [
            *_coerce_list(base.get("source_platforms")),
            *_coerce_list(incoming.get("source_platforms")),
            _clean_string(base.get("source")),
            _clean_string(incoming.get("source")),
        ],
    )
    result["extra"] = _merge_extra(base, incoming)
    return result


def _merge_dicts(base: Mapping[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in incoming.items():
        if _is_empty(value):
            continue
        if _is_empty(result.get(key)):
            result[key] = value
    return result


def _merge_extra(base: Mapping[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    result = _merge_dicts(base.get("extra") or {}, incoming.get("extra") or {})
    merged_from = _coerce_list(result.get("merged_from"))
    for paper in (base, incoming):
        source = _clean_string(paper.get("source"))
        paper_id = _clean_string(paper.get("paper_id"))
        if source or paper_id:
            merged_from.append({"source": source or None, "paper_id": paper_id or None})
    result["merged_from"] = _dedupe_list(merged_from)
    return result


def _identity_keys(paper: Mapping[str, Any]) -> list[str]:
    keys = []
    doi = _normalize_doi(paper.get("doi"))
    if doi:
        keys.append(f"doi:{doi}")
    arxiv_id = _normalize_arxiv_id(paper.get("arxiv_id") or _id_from_paper_id(paper, "arxiv"))
    if arxiv_id:
        keys.append(f"arxiv:{arxiv_id}")
    semantic_scholar_id = _clean_string(
        paper.get("semantic_scholar_id") or _id_from_paper_id(paper, "semantic_scholar"),
    )
    if semantic_scholar_id:
        keys.append(f"semantic_scholar:{semantic_scholar_id}")
    openalex_id = _clean_string(paper.get("openalex_id") or _id_from_paper_id(paper, "openalex"))
    if openalex_id:
        keys.append(f"openalex:{openalex_id}")
    title_key = _title_key(paper.get("title"))
    year = paper.get("year")
    if title_key and year:
        keys.append(f"title:{title_key}:{year}")
    return keys


def _find_existing_index(keys: list[str], index: Mapping[str, int]) -> int | None:
    for key in keys:
        if key in index:
            return index[key]
    return None


def _remember_keys(keys: list[str], paper_index: int, index: dict[str, int]) -> None:
    for key in keys:
        index[key] = paper_index


def _id_from_paper_id(paper: Mapping[str, Any], prefix: str) -> str | None:
    paper_id = _clean_string(paper.get("paper_id"))
    marker = f"{prefix}:"
    if paper_id.lower().startswith(marker):
        return paper_id[len(marker) :]
    return None


def _normalize_doi(value: Any) -> str | None:
    text = _clean_string(value)
    if not text:
        return None
    text = text.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    text = text.removeprefix("doi:").removeprefix("DOI:")
    return text.lower() if text.startswith("10.") else None


def _normalize_arxiv_id(value: Any) -> str | None:
    text = _clean_string(value)
    if not text:
        return None
    text = text.removeprefix("ARXIV:").removeprefix("arXiv:")
    text = text.removeprefix("https://arxiv.org/abs/").removeprefix("https://arxiv.org/pdf/")
    text = text.removesuffix(".pdf").strip("/")
    text = re.sub(r"v\d+$", "", text)
    return text or None


def _title_key(value: Any) -> str:
    text = _clean_string(value).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_string(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _is_empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def _coerce_list(value: Any) -> list[Any]:
    if _is_empty(value):
        return []
    return list(value) if isinstance(value, list) else [value]


def _dedupe_list(values: Iterable[Any]) -> list[Any]:
    seen = set()
    result = []
    for value in values:
        if _is_empty(value):
            continue
        key = _stable_key(value)
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


def _stable_key(value: Any) -> str:
    if isinstance(value, Mapping):
        return repr(sorted(value.items()))
    return str(value).lower()


def _max_optional_int(left: Any, right: Any) -> int | None:
    values = []
    for value in (left, right):
        if _is_empty(value):
            continue
        values.append(int(value))
    return max(values) if values else None


def _longer_text(left: Any, right: Any) -> str:
    left_text = _clean_string(left)
    right_text = _clean_string(right)
    return right_text if len(right_text) > len(left_text) else left_text
