import re
from collections.abc import Mapping
from typing import Any


def build_coverage_report(
    *,
    plan: Mapping[str, Any] | None,
    discovery: Mapping[str, Any] | None,
    papers: list[dict[str, Any]],
    survey_papers: list[dict[str, Any]],
    branch_results: list[dict[str, Any]],
    target_papers: int,
    min_papers_per_branch: int = 2,
) -> dict[str, Any]:
    plan = plan if isinstance(plan, Mapping) else {}
    discovery = discovery if isinstance(discovery, Mapping) else {}
    branches = _plan_branches(plan)
    paper_index = [_paper_match_index(paper) for paper in [*papers, *survey_papers]]
    main_counts = _count_main_papers_by_branch(papers, branches)
    branch_result_index = _branch_results_by_id(branch_results)
    branch_coverage = []
    issues = []
    missing_must_have = []

    for branch in branches:
        branch_id = branch["branch_id"]
        paper_count = main_counts.get(branch_id, 0)
        branch_issues = []
        status = "pass"
        if paper_count < min_papers_per_branch:
            status = "warning"
            branch_issues.append(
                {
                    "issue_type": "branch_undercovered",
                    "severity": "medium",
                    "branch_id": branch_id,
                    "branch_name": branch["name"],
                    "message": (
                        f"Branch has {paper_count} main papers; "
                        f"requires at least {min_papers_per_branch}."
                    ),
                },
            )
        result = branch_result_index.get(branch_id)
        result_status = str((result or {}).get("status") or "").lower()
        if result and result_status == "error":
            status = "warning"
            branch_issues.append(
                {
                    "issue_type": "branch_search_error",
                    "severity": "high",
                    "branch_id": branch_id,
                    "branch_name": branch["name"],
                    "message": f"Branch search/profile failed: {result.get('errors') or []}",
                },
            )
        elif result and result_status == "empty":
            status = "warning"
            branch_issues.append(
                {
                    "issue_type": "branch_search_empty",
                    "severity": "medium",
                    "branch_id": branch_id,
                    "branch_name": branch["name"],
                    "message": "Branch search completed but returned no main papers.",
                },
            )
        for missing_branch in _missing_branch_names(result):
            status = "warning"
            branch_issues.append(
                {
                    "issue_type": "search_reported_missing_branch",
                    "severity": "medium",
                    "branch_id": branch_id,
                    "branch_name": branch["name"],
                    "message": f"Search reported missing branch: {missing_branch}",
                },
            )

        missing_titles = []
        for title in branch.get("anchor_papers", []):
            if not _matches_any(title, paper_index):
                missing_titles.append(title)
                missing_must_have.append(
                    {
                        "source": "plan.anchor_papers",
                        "branch_id": branch_id,
                        "branch_name": branch["name"],
                        "title": title,
                    },
                )
        if missing_titles:
            status = "warning"
            branch_issues.append(
                {
                    "issue_type": "missing_must_have",
                    "severity": "medium",
                    "branch_id": branch_id,
                    "branch_name": branch["name"],
                    "missing_titles": missing_titles,
                    "message": f"Missing suggested anchor papers: {', '.join(missing_titles)}",
                },
            )

        issues.extend(branch_issues)
        branch_coverage.append(
            {
                "branch_id": branch_id,
                "branch_name": branch["name"],
                "paper_count": paper_count,
                "required_count": min_papers_per_branch,
                "must_have_count": len(branch.get("anchor_papers", [])),
                "anchor_count": len(branch.get("anchor_papers", [])),
                "missing_must_have": missing_titles,
                "missing_anchor_papers": missing_titles,
                "status": status,
                "issues": branch_issues,
            },
        )

    discovery_must_checks = [
        *(discovery.get("must_check_papers") or []),
        *(discovery.get("must_check_leads") or []),
    ]
    for item in discovery_must_checks:
        title = _paper_hint_title(item)
        if title and not _matches_any(title, paper_index):
            missing_must_have.append(
                {
                    "source": "discovery.must_check_leads",
                    "branch_id": None,
                    "branch_name": None,
                    "title": title,
                    "hint_url": item.get("hint_url") if isinstance(item, Mapping) else None,
                },
            )
            issues.append(
                {
                    "issue_type": "missing_discovery_must_check",
                    "severity": "medium",
                    "branch_id": None,
                    "branch_name": None,
                    "missing_titles": [title],
                    "message": f"Missing discovery must-check paper: {title}",
                },
            )

    status = "pass" if not issues else "warning"
    return {
        "status": status,
        "branch_coverage": branch_coverage,
        "missing_must_have": missing_must_have,
        "issues": issues,
        "supplemental_tasks": [],
        "attempts": 0,
        "target_papers": target_papers,
        "min_papers_per_branch": min_papers_per_branch,
        "notes": [],
    }


def coverage_passed(report: Mapping[str, Any] | None) -> bool:
    return bool(report and str(report.get("status") or "").lower() == "pass")


def _plan_branches(plan: Mapping[str, Any]) -> list[dict[str, Any]]:
    branches = []
    for index, raw in enumerate(plan.get("branches") or []):
        if not isinstance(raw, Mapping):
            continue
        branch_id = str(raw.get("branch_id") or raw.get("id") or f"branch_{index + 1:03d}").strip()
        name = str(raw.get("name") or branch_id).strip()
        branches.append(
            {
                "branch_index": index,
                "branch_id": branch_id,
                "name": name or branch_id,
                "description": str(raw.get("description") or "").strip(),
                "seed_terms": _string_list(raw.get("seed_terms")),
                "anchor_papers": _anchor_papers(raw),
                "must_have_papers": _anchor_papers(raw),
            },
        )
    if branches:
        return branches
    return [_global_branch(plan)]


def _global_branch(plan: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "branch_index": 0,
        "branch_id": "main",
        "name": str(plan.get("topic") or "main"),
        "description": str(plan.get("scope") or "General literature branch."),
        "seed_terms": _string_list(plan.get("seed_terms")),
        "anchor_papers": [],
        "must_have_papers": [],
    }


def _anchor_papers(raw: Mapping[str, Any]) -> list[str]:
    values = []
    for key in ("anchor_papers", "suggested_anchor_papers", "must_have_papers"):
        values.extend(_string_list(raw.get(key)))
    return _dedupe_text(values)


def _count_main_papers_by_branch(
    papers: list[dict[str, Any]],
    branches: list[dict[str, Any]],
) -> dict[str, int]:
    counts = {branch["branch_id"]: 0 for branch in branches}
    if len(branches) == 1:
        only_branch = branches[0]["branch_id"]
        for paper in papers:
            branch_ids = _string_list(paper.get("branch_ids"))
            if not branch_ids or only_branch in branch_ids:
                counts[only_branch] += 1
        return counts

    for paper in papers:
        for branch_id in _string_list(paper.get("branch_ids")):
            if branch_id in counts:
                counts[branch_id] += 1
    return counts


def _branch_results_by_id(branch_results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {}
    for branch_result in branch_results:
        branch_id = str(branch_result.get("branch_id") or "").strip()
        if branch_id:
            result[branch_id] = branch_result
    return result


def _missing_branch_names(branch_result: Mapping[str, Any] | None) -> list[str]:
    if not branch_result:
        return []
    search_result = branch_result.get("search_result") or {}
    if not isinstance(search_result, Mapping):
        return []
    return _string_list(search_result.get("missing_branches"))


def _paper_hint_title(item: Any) -> str:
    if isinstance(item, Mapping):
        return str(item.get("title") or item.get("name") or "").strip()
    return str(item or "").strip()


def _paper_match_index(paper: Mapping[str, Any]) -> dict[str, Any]:
    identifiers = set()
    for key in (
        "paper_id",
        "doi",
        "arxiv_id",
        "openalex_id",
        "semantic_scholar_id",
        "corpus_id",
    ):
        value = _normalize_identifier(paper.get(key))
        if value:
            identifiers.add(value)
    title = str(paper.get("title") or paper.get("short_name") or "").strip()
    return {
        "identifiers": identifiers,
        "title": title,
        "title_key": _title_key(title),
        "tokens": _title_tokens(title),
    }


def _matches_any(needle: str, paper_index: list[dict[str, Any]]) -> bool:
    needle = str(needle or "").strip()
    if not needle:
        return False
    needle_identifier = _normalize_identifier(needle)
    needle_title_key = _title_key(needle)
    needle_tokens = _title_tokens(needle)
    for paper in paper_index:
        if needle_identifier and needle_identifier in paper["identifiers"]:
            return True
        title_key = paper["title_key"]
        if needle_title_key and (
            needle_title_key == title_key
            or needle_title_key in title_key
            or title_key in needle_title_key
        ):
            return True
        if _token_overlap(needle_tokens, paper["tokens"]) >= 0.75:
            return True
    return False


def _normalize_identifier(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    text = text.removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    text = text.removeprefix("doi:")
    text = text.removeprefix("https://arxiv.org/abs/").removeprefix("https://arxiv.org/pdf/")
    text = text.removeprefix("https://openalex.org/")
    text = text.removeprefix("https://api.openalex.org/works/")
    return text.removesuffix(".pdf").strip("/")


def _title_key(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _title_tokens(value: Any) -> set[str]:
    return {
        token
        for token in _title_key(value).split()
        if len(token) > 1 and token not in {"the", "and", "for", "with", "from"}
    }


def _token_overlap(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / max(1, min(len(left), len(right)))


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    return [str(item).strip() for item in items if str(item).strip()]


def _dedupe_text(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result
