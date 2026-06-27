import json
import threading
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_ROLLOUT_DIR = Path("runs") / "rollouts"


class RolloutLogger:
    """JSONL logger for model turns, tool calls, and workflow stage data."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        readable_path: str | Path | None = None,
        write_readable: bool = True,
        max_text_chars: int = 50_000,
        include_tool_schemas: bool = False,
        include_raw_response: bool = False,
    ) -> None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.path = Path(path) if path else DEFAULT_ROLLOUT_DIR / f"{timestamp}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.readable_path = (
            None
            if not write_readable
            else (
                Path(readable_path)
                if readable_path
                else self.path.with_name(f"{self.path.stem}.readable.md")
            )
        )
        if self.readable_path:
            self.readable_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_text_chars = max_text_chars
        self.include_tool_schemas = include_tool_schemas
        self.include_raw_response = include_raw_response
        self.sequence = 0
        self._lock = threading.Lock()

    def log(self, event_type: str, **payload: Any) -> None:
        with self._lock:
            self.sequence += 1
            record = {
                "seq": self.sequence,
                "time": datetime.now(timezone.utc).isoformat(),
                "event": event_type,
                **self._jsonable(payload),
            }
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._write_readable(record)

    def log_workflow_start(self, *, topic: str, scope: str, options: dict[str, Any]) -> None:
        self.log("workflow_start", topic=topic, scope=scope, options=options)

    def log_workflow_end(self, *, summary: dict[str, Any], errors: list[str]) -> None:
        self.log("workflow_end", summary=summary, errors=errors)

    def log_stage_input(self, *, stage: str, agent: str | None, payload: Any) -> None:
        self.log("stage_input", stage=stage, agent=agent, payload=payload)

    def log_stage_output(self, *, stage: str, agent: str | None, output: Any) -> None:
        self.log("stage_output", stage=stage, agent=agent, output=output)

    def log_agent_request(
        self,
        *,
        stage: str | None,
        agent: str,
        turn: int,
        system: str | None,
        messages: Any,
        tools: Any,
    ) -> None:
        tool_payload = (
            [tool.to_openai_schema() for tool in tools]
            if self.include_tool_schemas
            else [{"name": tool.name, "description": tool.description} for tool in tools]
        )
        self.log(
            "agent_request",
            stage=stage,
            agent=agent,
            turn=turn,
            system=system,
            messages=messages,
            tools=tool_payload,
        )

    def log_agent_response(self, *, stage: str | None, agent: str, turn: int, response: Any) -> None:
        payload = {
            "stage": stage,
            "agent": agent,
            "turn": turn,
            "content": getattr(response, "content", ""),
            "tool_calls": getattr(response, "tool_calls", ()),
            "model": getattr(response, "model", None),
            "usage": _extract_usage(getattr(response, "raw", None)),
        }
        if self.include_raw_response:
            payload["raw"] = getattr(response, "raw", None)
        self.log("agent_response", **payload)

    def log_tool_call(self, *, stage: str | None, agent: str, turn: int, tool_call: Any) -> None:
        self.log("tool_call", stage=stage, agent=agent, turn=turn, tool_call=tool_call)

    def log_tool_result(
        self,
        *,
        stage: str | None,
        agent: str,
        turn: int,
        tool_call: Any,
        result: str,
        error: str | None = None,
    ) -> None:
        self.log(
            "tool_result",
            stage=stage,
            agent=agent,
            turn=turn,
            tool_call=tool_call,
            result=result,
            error=error,
        )

    def log_json_repair(
        self,
        *,
        stage: str | None,
        agent: str,
        attempt: int,
        error: str,
    ) -> None:
        self.log("json_repair", stage=stage, agent=agent, attempt=attempt, error=error)

    def _jsonable(self, value: Any) -> Any:
        if isinstance(value, str):
            return _truncate(value, self.max_text_chars)
        if value is None or isinstance(value, (bool, int, float)):
            return value
        if isinstance(value, Path):
            return str(value)
        if is_dataclass(value):
            return self._jsonable(asdict(value))
        if isinstance(value, dict):
            return {str(key): self._jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [self._jsonable(item) for item in value]
        if hasattr(value, "model_dump"):
            try:
                return self._jsonable(value.model_dump())
            except Exception:
                pass
        if hasattr(value, "to_dict"):
            try:
                return self._jsonable(value.to_dict())
            except Exception:
                pass
        return _truncate(repr(value), self.max_text_chars)

    def _write_readable(self, record: dict[str, Any]) -> None:
        if not self.readable_path:
            return
        lines = _format_readable_record(record)
        if not lines:
            return
        with self.readable_path.open("a", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")


def _truncate(text: str, max_chars: int) -> str | dict[str, Any]:
    if max_chars < 0 or len(text) <= max_chars:
        return text
    return {
        "truncated": True,
        "original_chars": len(text),
        "text": text[:max_chars],
    }


def _extract_usage(raw: Any) -> Any:
    if raw is None:
        return None
    usage = getattr(raw, "usage", None)
    if usage is None and isinstance(raw, dict):
        usage = raw.get("usage")
    if hasattr(usage, "model_dump"):
        try:
            return usage.model_dump()
        except Exception:
            return repr(usage)
    return usage


def _format_readable_record(record: dict[str, Any]) -> list[str]:
    event = str(record.get("event") or "")
    seq = record.get("seq")
    timestamp = record.get("time")
    if event == "workflow_start":
        options = record.get("options") or {}
        return [
            f"# Graph Survey Readable Log",
            "",
            f"- rollout_seq: {seq}",
            f"- started_at: {timestamp}",
            f"- topic: {_clip(record.get('topic'))}",
            f"- scope: {_clip(record.get('scope') or '(none)')}",
            (
                "- options: "
                f"target_papers={options.get('target_papers')}, "
                f"max_branches={options.get('max_branches')}, "
                f"branch_search={options.get('enable_branch_search')}, "
                f"coverage_gate={options.get('enable_coverage_gate')}"
            ),
            "",
        ]
    if event == "workflow_end":
        summary = record.get("summary") or {}
        return [
            f"## {seq}. Workflow End",
            (
                "- summary: "
                f"status={summary.get('status')}, "
                f"branches={summary.get('branch_count')}, "
                f"papers={summary.get('paper_count')}, "
                f"surveys={summary.get('survey_count')}, "
                f"profiles={summary.get('profile_count')}, "
                f"edges={summary.get('edge_count')}, "
                f"nodes={summary.get('node_count')}, "
                f"verification={summary.get('verification_status')}"
            ),
            *(_bullet_list("errors", record.get("errors") or []) if record.get("errors") else []),
            "",
        ]
    if event == "stage_input":
        return _format_stage_input_record(record)
    if event == "stage_output":
        return _format_stage_output_record(record)
    if event == "agent_request":
        return _format_agent_request_record(record)
    if event == "agent_response":
        return _format_agent_response_record(record)
    if event == "tool_call":
        return _format_tool_call_record(record)
    if event == "tool_result":
        return _format_tool_result_record(record)
    if event == "json_repair":
        return [
            f"### {seq}. JSON Repair - {record.get('stage') or '(unknown stage)'}",
            f"- agent: {record.get('agent')}",
            f"- attempt: {record.get('attempt')}",
            f"- error: {_clip(record.get('error'), 500)}",
            "",
        ]
    return []


def _format_stage_input_record(record: dict[str, Any]) -> list[str]:
    stage = str(record.get("stage") or "")
    payload = _parse_jsonish(record.get("payload"))
    lines = [
        f"## {record.get('seq')}. Stage Input - {stage}",
        f"- agent: {record.get('agent') or '(workflow)'}",
    ]
    if isinstance(payload, dict):
        if stage in {"branch_pipeline", "coverage_gap_fill"} or stage.endswith("gap_fill"):
            lines.extend(_summarize_branch_tasks(payload.get("branch_tasks") or payload.get("tasks") or []))
        elif stage == "relation":
            lines.append(f"- relation_inputs: {len(payload.get('relation_inputs') or [])}")
            lines.append(f"- existing_edges: {len(payload.get('existing_edges') or [])}")
        elif stage == "graph":
            lines.append(f"- papers: {len(payload.get('papers') or [])}")
            lines.append(f"- edges: {len(payload.get('edges') or [])}")
            lines.append(f"- survey_papers: {len(payload.get('survey_papers') or [])}")
        elif stage == "verify":
            graph = payload.get("graph") or {}
            lines.append(f"- graph_nodes: {len(graph.get('nodes') or [])}")
            lines.append(f"- graph_edges: {len(graph.get('edges') or [])}")
            lines.append(
                f"- coverage_status: {(payload.get('coverage_report') or {}).get('status') or '(none)'}",
            )
        elif stage == "graph_patch":
            lines.extend(_summarize_patch_suggestions(payload.get("patch_suggestions") or []))
        else:
            lines.extend(_summarize_payload_keys(payload))
    else:
        lines.append(f"- payload: {_clip(payload)}")
    lines.append("")
    return lines


def _format_stage_output_record(record: dict[str, Any]) -> list[str]:
    stage = str(record.get("stage") or "")
    output = _parse_jsonish(record.get("output"))
    lines = [
        f"## {record.get('seq')}. Stage Output - {stage}",
        f"- agent: {record.get('agent') or '(workflow)'}",
    ]
    lines.extend(_summarize_stage_payload(stage, output))
    lines.append("")
    return lines


def _format_agent_request_record(record: dict[str, Any]) -> list[str]:
    tools = record.get("tools") or []
    tool_names = [
        str(tool.get("name") if isinstance(tool, dict) else tool)
        for tool in tools
    ]
    messages = record.get("messages") or []
    return [
        f"### {record.get('seq')}. Agent Request - {record.get('stage') or '(no stage)'}",
        f"- agent: {record.get('agent')} turn={record.get('turn')}",
        f"- messages: {len(messages)}",
        f"- tools: {', '.join(tool_names) if tool_names else '(none)'}",
        "",
    ]


def _format_agent_response_record(record: dict[str, Any]) -> list[str]:
    content = record.get("content") or ""
    parsed = _parse_jsonish(content)
    lines = [
        f"### {record.get('seq')}. Agent Response - {record.get('stage') or '(no stage)'}",
        f"- agent: {record.get('agent')} turn={record.get('turn')}",
    ]
    usage = record.get("usage")
    if usage:
        lines.append(f"- usage: {_compact_json(usage, 500)}")
    tool_calls = record.get("tool_calls") or []
    if tool_calls:
        names = [
            _tool_name(tool_call)
            for tool_call in tool_calls
        ]
        lines.append(f"- tool_calls: {', '.join(names)}")
    if isinstance(parsed, (dict, list)):
        lines.extend(_summarize_stage_payload(str(record.get("stage") or ""), parsed))
    elif content:
        lines.append("- content:")
        lines.extend(_indent_block(_clip(content, 1600)))
    else:
        lines.append("- content: (empty)")
    lines.append("")
    return lines


def _format_tool_call_record(record: dict[str, Any]) -> list[str]:
    tool_call = record.get("tool_call") or {}
    name = _tool_name(tool_call)
    args = _tool_args(tool_call)
    query = _tool_query(args)
    lines = [
        f"### {record.get('seq')}. Tool Call - {record.get('stage') or '(no stage)'}",
        f"- agent: {record.get('agent')} turn={record.get('turn')}",
        f"- tool: {name}",
        f"- query: {_clip(query or '(none)', 800)}",
    ]
    extras = _tool_arg_extras(args)
    if extras:
        lines.append(f"- extras: {extras}")
    lines.append("")
    return lines


def _format_tool_result_record(record: dict[str, Any]) -> list[str]:
    tool_call = record.get("tool_call") or {}
    data = _parse_jsonish(record.get("result"))
    lines = [
        f"### {record.get('seq')}. Tool Result - {record.get('stage') or '(no stage)'}",
        f"- agent: {record.get('agent')} turn={record.get('turn')}",
        f"- tool: {_tool_name(tool_call)}",
    ]
    if record.get("error"):
        lines.append(f"- error: {_clip(record.get('error'), 500)}")
    lines.extend(_summarize_tool_result(data))
    lines.append("")
    return lines


def _summarize_stage_payload(stage: str, payload: Any) -> list[str]:
    if isinstance(payload, dict):
        if stage == "planning":
            return _summarize_plan(payload)
        if stage.startswith("search") or stage in {"dedupe"}:
            return _summarize_paper_collection(payload)
        if stage.startswith("profile"):
            return _summarize_profiles(payload.get("profiles") or [])
        if stage == "branch_pipeline" or "branch" in stage:
            return _summarize_branch_results_payload(payload)
        if stage == "coverage":
            return _summarize_coverage(payload)
        if stage == "relation":
            return _summarize_edges(payload.get("edges") or [], title="edges")
        if stage == "graph":
            return [
                *_summarize_nodes(payload.get("nodes") or []),
                *_summarize_edges(payload.get("edges") or [], title="edges"),
            ]
        if stage == "verify":
            return _summarize_verification(payload)
        if stage == "graph_patch":
            return _summarize_graph_patch(payload)
        if stage == "diagram":
            return _summarize_diagram(payload)
        if "profiles" in payload:
            return _summarize_profiles(payload.get("profiles") or [])
        if "edges" in payload or "nodes" in payload:
            return [
                *_summarize_nodes(payload.get("nodes") or []),
                *_summarize_edges(payload.get("edges") or [], title="edges"),
            ]
        if "papers" in payload or "survey_papers" in payload:
            return _summarize_paper_collection(payload)
        return _summarize_payload_keys(payload)
    if isinstance(payload, list):
        if payload and all(isinstance(item, dict) and ("source" in item or "target" in item) for item in payload):
            return _summarize_edges(payload, title="items")
        return _bullet_list("items", [_clip(_compact_json(item), 300) for item in payload[:12]], total=len(payload))
    return [f"- output: {_clip(payload)}"]


def _summarize_tool_result(data: Any) -> list[str]:
    if isinstance(data, dict):
        paper_lines = _summarize_papers(_collect_paper_like_items(data), title="papers")
        if paper_lines:
            return paper_lines
        if "results" in data and isinstance(data["results"], list):
            return _summarize_search_results(data["results"])
        if "edges" in data:
            return _summarize_edges(data.get("edges") or [], title="returned_edges")
        if data.get("content_type") or data.get("sections"):
            return _summarize_fetch_result(data)
        return _summarize_payload_keys(data)
    if isinstance(data, list):
        return _summarize_search_results(data)
    if isinstance(data, str):
        return [f"- result: {_clip(data, 800)}"]
    return [f"- result: {_clip(data)}"]


def _summarize_plan(plan: dict[str, Any]) -> list[str]:
    lines = []
    branches = plan.get("branches") or []
    lines.append(f"- branches: {len(branches)}")
    for branch in branches[:12]:
        if not isinstance(branch, dict):
            continue
        anchors = branch.get("anchor_papers") or branch.get("suggested_anchor_papers") or branch.get("must_have_papers") or []
        lines.append(
            "  - "
            f"{branch.get('branch_id')}: {_clip(branch.get('name') or '', 120)}"
            + (f" | anchors={_join_short(anchors, 3)}" if anchors else "")
        )
    queries = plan.get("search_queries") or []
    lines.append(f"- search_queries: {len(queries)}")
    for query in queries[:12]:
        if isinstance(query, dict):
            lines.append(
                "  - "
                f"{query.get('branch_id') or 'main'} / {query.get('source') or 'unknown'}: "
                f"{_clip(query.get('query') or query.get('filter') or '', 180)}"
            )
    return lines


def _summarize_branch_tasks(tasks: Any) -> list[str]:
    if not isinstance(tasks, list):
        return [f"- branch_tasks: {_clip(tasks)}"]
    lines = [f"- branch_tasks: {len(tasks)}"]
    for task in tasks[:12]:
        item = task if isinstance(task, dict) else _parse_jsonish(task)
        if not isinstance(item, dict):
            lines.append(f"  - {_clip(item)}")
            continue
        queries = item.get("search_queries") or []
        query_texts = [
            _clip(query.get("query") or query.get("filter") or "", 120)
            for query in queries
            if isinstance(query, dict)
        ]
        lines.append(
            "  - "
            f"{item.get('branch_id')}: {_clip(item.get('name') or '', 100)} "
            f"target={item.get('target_papers')} "
            f"importance={item.get('importance')} "
            f"role={item.get('role')} "
            f"depth={item.get('search_depth')} "
            f"iterations={item.get('search_iterations')} "
            f"queries={_join_short(query_texts, 2)}"
        )
    return lines


def _summarize_branch_results_payload(payload: dict[str, Any]) -> list[str]:
    results = (
        payload.get("new_branch_results")
        or payload.get("branch_results")
        or []
    )
    lines = []
    if isinstance(results, list):
        lines.append(f"- branch_results: {len(results)}")
        for result in results[:12]:
            if not isinstance(result, dict):
                continue
            lines.append(
                "  - "
                f"{result.get('branch_id')}: status={result.get('status')} "
                f"papers={result.get('paper_count')} "
                f"surveys={result.get('survey_count')} "
                f"profiles={result.get('profile_count')}"
            )
            papers = result.get("papers") or []
            for paper_line in _paper_lines(papers, limit=3):
                lines.append(f"    - {paper_line}")
    aggregate = payload.get("aggregate") or {}
    if isinstance(aggregate, dict):
        lines.append(
            "- aggregate: "
            f"papers={len(aggregate.get('papers') or [])}, "
            f"surveys={len(aggregate.get('survey_papers') or [])}, "
            f"profiles={len(aggregate.get('profiles') or [])}"
        )
    elif "papers" in payload or "profiles" in payload:
        lines.extend(_summarize_paper_collection(payload))
    return lines or _summarize_payload_keys(payload)


def _summarize_paper_collection(payload: dict[str, Any]) -> list[str]:
    lines = []
    if "papers" in payload:
        lines.extend(_summarize_papers(payload.get("papers") or [], title="papers"))
    if "survey_papers" in payload:
        lines.extend(_summarize_papers(payload.get("survey_papers") or [], title="survey_papers"))
    if "profiles" in payload:
        lines.extend(_summarize_profiles(payload.get("profiles") or []))
    if not lines:
        lines.extend(_summarize_payload_keys(payload))
    return lines


def _summarize_papers(papers: Any, *, title: str = "papers", limit: int = 12) -> list[str]:
    if not isinstance(papers, list):
        return []
    lines = [f"- {title}: {len(papers)}"]
    for line in _paper_lines(papers, limit=limit):
        lines.append(f"  - {line}")
    return lines


def _paper_lines(papers: Any, *, limit: int = 12) -> list[str]:
    if not isinstance(papers, list):
        return []
    lines = []
    for paper in papers[:limit]:
        if not isinstance(paper, dict):
            continue
        lines.append(_format_paper_line(paper))
    if len(papers) > limit:
        lines.append(f"... {len(papers) - limit} more")
    return lines


def _format_paper_line(paper: dict[str, Any]) -> str:
    title = _paper_title(paper)
    year = paper.get("year") or _year_from_date(paper.get("published") or paper.get("published_date"))
    citation = _citation_text(paper)
    source = paper.get("source") or paper.get("source_platform") or paper.get("venue")
    parts = [_clip(title, 180)]
    if year:
        parts.append(str(year))
    if citation:
        parts.append(citation)
    if source:
        parts.append(f"source={_clip(source, 80)}")
    return " | ".join(parts)


def _summarize_profiles(profiles: Any, *, limit: int = 12) -> list[str]:
    if not isinstance(profiles, list):
        return []
    lines = [f"- profiles: {len(profiles)}"]
    for profile in profiles[:limit]:
        if not isinstance(profile, dict):
            continue
        title = _paper_title(profile)
        header = f"{_clip(title, 160)}"
        if profile.get("year"):
            header += f" ({profile.get('year')})"
        if profile.get("short_name"):
            header += f" [{_clip(profile.get('short_name'), 60)}]"
        lines.append(f"  - {header}")
        for key in ("problem", "method", "core_contribution", "limitations"):
            value = profile.get(key)
            if value:
                lines.append(f"    - {key}: {_clip(value, 220)}")
        keywords = profile.get("keywords") or []
        branches = profile.get("branch_ids") or []
        if keywords:
            lines.append(f"    - keywords: {_join_short(keywords, 6)}")
        if branches:
            lines.append(f"    - branches: {_join_short(branches, 6)}")
    if len(profiles) > limit:
        lines.append(f"  - ... {len(profiles) - limit} more")
    return lines


def _summarize_nodes(nodes: Any, *, limit: int = 20) -> list[str]:
    if not isinstance(nodes, list):
        return []
    lines = [f"- nodes: {len(nodes)}"]
    for node in nodes[:limit]:
        if not isinstance(node, dict):
            continue
        label = node.get("label") or node.get("title") or node.get("name") or node.get("node_id") or node.get("id")
        node_id = node.get("node_id") or node.get("id")
        node_type = node.get("node_type") or node.get("type")
        year = node.get("year")
        lines.append(
            "  - "
            f"{node_id}: {_clip(label, 140)}"
            + (f" | type={node_type}" if node_type else "")
            + (f" | year={year}" if year else "")
        )
    if len(nodes) > limit:
        lines.append(f"  - ... {len(nodes) - limit} more")
    return lines


def _summarize_edges(edges: Any, *, title: str = "edges", limit: int = 24) -> list[str]:
    if not isinstance(edges, list):
        return []
    lines = [f"- {title}: {len(edges)}"]
    for edge in edges[:limit]:
        if not isinstance(edge, dict):
            continue
        source = edge.get("source") or edge.get("source_id") or edge.get("from")
        target = edge.get("target") or edge.get("target_id") or edge.get("to")
        relation = edge.get("relation_type") or edge.get("relation") or edge.get("type")
        claim = edge.get("claim") or edge.get("evidence") or edge.get("reason")
        confidence = edge.get("confidence")
        line = f"{source} -> {target} | {relation or 'relation'}"
        if confidence is not None:
            line += f" | confidence={confidence}"
        if claim:
            line += f" | {_clip(claim, 220)}"
        lines.append(f"  - {line}")
    if len(edges) > limit:
        lines.append(f"  - ... {len(edges) - limit} more")
    return lines


def _summarize_coverage(report: dict[str, Any]) -> list[str]:
    lines = [
        f"- status: {report.get('status')}",
        f"- issues: {len(report.get('issues') or [])}",
    ]
    for issue in (report.get("issues") or [])[:16]:
        if isinstance(issue, dict):
            lines.append(
                "  - "
                f"{issue.get('severity') or 'unknown'} / {issue.get('issue_type') or 'issue'}: "
                f"{_clip(issue.get('message') or issue.get('target') or issue, 240)}"
            )
    return lines


def _summarize_verification(data: dict[str, Any]) -> list[str]:
    lines = [
        f"- status: {data.get('status')}",
        f"- findings: {len(data.get('findings') or [])}",
    ]
    for finding in (data.get("findings") or [])[:16]:
        if isinstance(finding, dict):
            lines.append(
                "  - "
                f"{finding.get('severity') or 'unknown'} / {finding.get('type') or finding.get('issue_type') or 'finding'}: "
                f"{_clip(finding.get('message') or finding.get('reason') or finding, 260)}"
            )
    patch_lines = _summarize_patch_suggestions(data.get("patch_suggestions") or [])
    if patch_lines:
        lines.extend(patch_lines)
    return lines


def _summarize_patch_suggestions(suggestions: Any) -> list[str]:
    if not isinstance(suggestions, list):
        return []
    lines = [f"- patch_suggestions: {len(suggestions)}"]
    for item in suggestions[:16]:
        if isinstance(item, dict):
            lines.append(
                "  - "
                f"{item.get('op')}: target={item.get('target') or item.get('source_node_id') or ''} "
                f"reason={_clip(item.get('reason') or item.get('note') or '', 180)}"
            )
    return lines


def _summarize_graph_patch(result: dict[str, Any]) -> list[str]:
    lines = [
        f"- status: {result.get('status')}",
        f"- applied: {len(result.get('applied') or [])}",
        f"- skipped: {len(result.get('skipped') or [])}",
    ]
    for key in ("applied", "skipped"):
        for item in (result.get(key) or [])[:12]:
            lines.append(f"  - {key}: {_clip(_compact_json(item), 260)}")
    return lines


def _summarize_diagram(data: dict[str, Any]) -> list[str]:
    lines = [f"- format: {data.get('format') or '(unknown)'}"]
    mermaid = data.get("mermaid")
    if isinstance(mermaid, str):
        mermaid_lines = mermaid.splitlines()
        lines.append(f"- mermaid_lines: {len(mermaid_lines)}")
        lines.append("- mermaid_preview:")
        lines.extend(_indent_block("\n".join(mermaid_lines[:20])))
    notes = data.get("notes") or []
    if notes:
        lines.extend(_bullet_list("notes", notes, total=len(notes)))
    return lines


def _summarize_fetch_result(data: dict[str, Any]) -> list[str]:
    lines = [
        f"- source: {data.get('source') or '(unknown)'}",
        f"- content_type: {data.get('content_type') or '(unknown)'}",
        f"- url: {_clip(data.get('url') or data.get('pdf_url') or '', 240)}",
    ]
    sections = data.get("sections") or []
    if isinstance(sections, list):
        titles = [
            section.get("heading") or section.get("title") or f"section_{index + 1}"
            for index, section in enumerate(sections[:8])
            if isinstance(section, dict)
        ]
        if titles:
            lines.append(f"- sections: {_join_short(titles, 8)}")
    return lines


def _summarize_search_results(results: Any) -> list[str]:
    if not isinstance(results, list):
        return []
    lines = [f"- results: {len(results)}"]
    for item in results[:12]:
        if isinstance(item, dict):
            title = item.get("title") or item.get("name") or item.get("url") or item.get("paperId")
            citation = _citation_text(item)
            lines.append(
                "  - "
                + " | ".join(part for part in [_clip(title, 180), citation] if part)
            )
        else:
            lines.append(f"  - {_clip(item, 180)}")
    if len(results) > 12:
        lines.append(f"  - ... {len(results) - 12} more")
    return lines


def _collect_paper_like_items(data: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for key in ("papers", "paper", "results", "data", "items"):
        value = data.get(key)
        if isinstance(value, dict):
            candidates.append(value)
        elif isinstance(value, list):
            candidates.extend(item for item in value if isinstance(item, dict))
    paper_like = []
    for item in candidates:
        if "paper" in item and isinstance(item["paper"], dict):
            paper_like.append(item["paper"])
        elif any(key in item for key in ("title", "display_name", "paperId", "doi", "arxiv_id")):
            paper_like.append(item)
        elif "citingPaper" in item and isinstance(item["citingPaper"], dict):
            paper_like.append(item["citingPaper"])
        elif "citedPaper" in item and isinstance(item["citedPaper"], dict):
            paper_like.append(item["citedPaper"])
    return paper_like


def _summarize_payload_keys(payload: dict[str, Any]) -> list[str]:
    lines = []
    for key, value in payload.items():
        if isinstance(value, list):
            lines.append(f"- {key}: list[{len(value)}]")
        elif isinstance(value, dict):
            lines.append(f"- {key}: object[{len(value)}]")
        else:
            lines.append(f"- {key}: {_clip(value, 240)}")
    return lines[:16]


def _tool_name(tool_call: Any) -> str:
    if isinstance(tool_call, dict):
        return str(tool_call.get("name") or "(unknown tool)")
    return str(getattr(tool_call, "name", "(unknown tool)"))


def _tool_args(tool_call: Any) -> dict[str, Any]:
    if isinstance(tool_call, dict):
        args = tool_call.get("arguments") or {}
        return args if isinstance(args, dict) else {}
    args = getattr(tool_call, "arguments", None)
    return args if isinstance(args, dict) else {}


def _tool_query(args: dict[str, Any]) -> str:
    for key in (
        "query",
        "search_query",
        "q",
        "title",
        "doi",
        "arxiv_id",
        "paper_id",
        "work_id",
        "url",
        "pdf_url",
    ):
        value = args.get(key)
        if value:
            return str(value)
    relation = args.get("relation")
    if relation:
        return f"{relation}: {args.get('paper_id') or args.get('doi') or ''}".strip()
    return ""


def _tool_arg_extras(args: dict[str, Any]) -> str:
    keys = (
        "source",
        "search_mode",
        "categories",
        "from_year",
        "to_year",
        "max_results",
        "limit",
        "relation",
        "extract_depth",
    )
    parts = []
    for key in keys:
        value = args.get(key)
        if value not in (None, "", [], {}):
            parts.append(f"{key}={_clip(value, 120)}")
    return ", ".join(parts)


def _paper_title(paper: dict[str, Any]) -> str:
    return str(
        paper.get("title")
        or paper.get("display_name")
        or paper.get("name")
        or paper.get("paperId")
        or paper.get("paper_id")
        or "(untitled)"
    )


def _citation_text(item: dict[str, Any]) -> str:
    for key in (
        "citation_count",
        "cited_by_count",
        "citedByCount",
        "numCitedBy",
        "influential_citation_count",
    ):
        value = item.get(key)
        if value not in (None, ""):
            return f"citations={value}"
    return ""


def _year_from_date(value: Any) -> str:
    text = str(value or "")
    return text[:4] if len(text) >= 4 and text[:4].isdigit() else ""


def _parse_jsonish(value: Any) -> Any:
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ""
        try:
            return json.loads(text)
        except Exception:
            return value
    return value


def _clip(value: Any, max_chars: int = 360) -> str:
    text = value if isinstance(value, str) else _compact_json(value)
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 15)] + "...[truncated]"


def _compact_json(value: Any, max_chars: int | None = None) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        text = str(value)
    if max_chars is not None:
        return _clip(text, max_chars)
    return text


def _join_short(values: Any, limit: int) -> str:
    if not isinstance(values, list):
        values = list(values) if isinstance(values, (tuple, set)) else [values]
    clipped = [_clip(value, 90) for value in values[:limit]]
    if len(values) > limit:
        clipped.append(f"... {len(values) - limit} more")
    return ", ".join(clipped)


def _bullet_list(title: str, values: Any, *, total: int | None = None) -> list[str]:
    if not isinstance(values, list):
        values = [values]
    total_count = total if total is not None else len(values)
    lines = [f"- {title}: {total_count}"]
    for value in values[:12]:
        lines.append(f"  - {_clip(value, 260)}")
    if total_count > 12:
        lines.append(f"  - ... {total_count - 12} more")
    return lines


def _indent_block(text: str) -> list[str]:
    return [f"  {line}" for line in str(text).splitlines()]
