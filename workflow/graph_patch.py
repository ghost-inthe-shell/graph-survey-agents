from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
from typing import Any


ALLOWED_PATCH_OPS = {
    "update_edge",
    "delete_edge",
    "merge_nodes",
    "update_node_label",
    "move_to_notes",
    "add_coverage_note",
}

EDGE_UPDATE_FIELDS = {
    "relation_type",
    "claim",
    "evidence",
    "confidence",
    "status",
    "rationale",
    "notes",
}


def apply_graph_patch(
    graph: Mapping[str, Any] | None,
    patch_suggestions: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Apply verifier-proposed graph patch operations locally and conservatively."""
    if not isinstance(graph, Mapping):
        return None, _result("skipped", skipped_reason="graph is missing")
    patched = deepcopy(dict(graph))
    suggestions = [item for item in patch_suggestions or [] if isinstance(item, dict)]
    result = _result("not_needed" if not suggestions else "applied")

    for index, suggestion in enumerate(suggestions):
        op = str(suggestion.get("op") or suggestion.get("operation") or "").strip()
        if op not in ALLOWED_PATCH_OPS:
            _skip(result, index, op, "unsupported operation")
            continue
        handler = {
            "update_edge": _update_edge,
            "delete_edge": _delete_edge,
            "merge_nodes": _merge_nodes,
            "update_node_label": _update_node_label,
            "move_to_notes": _move_to_notes,
            "add_coverage_note": _add_coverage_note,
        }[op]
        ok, message = handler(patched, suggestion)
        if ok:
            result["applied"].append(_op_record(index, suggestion, message))
        else:
            _skip(result, index, op, message)

    if suggestions and result["skipped"]:
        result["status"] = "partial" if result["applied"] else "skipped"
    return patched, result


def _update_edge(graph: dict[str, Any], suggestion: Mapping[str, Any]) -> tuple[bool, str]:
    target = _target(suggestion)
    edge = _find_edge(graph, target)
    if edge is None:
        return False, f"edge not found: {target}"
    fields = suggestion.get("fields")
    if not isinstance(fields, Mapping):
        return False, "fields must be an object"
    changed = []
    for key, value in fields.items():
        if key not in EDGE_UPDATE_FIELDS:
            continue
        edge[key] = value
        changed.append(key)
    if not changed:
        return False, "no allowed edge fields to update"
    _append_patch_note(edge, suggestion)
    return True, f"updated edge fields: {', '.join(changed)}"


def _delete_edge(graph: dict[str, Any], suggestion: Mapping[str, Any]) -> tuple[bool, str]:
    target = _target(suggestion)
    edges = _list(graph, "edges")
    kept = [edge for edge in edges if not _matches_item(edge, target, ("edge_id", "id"))]
    if len(kept) == len(edges):
        return False, f"edge not found: {target}"
    graph["edges"] = kept
    _add_removed_item(graph, suggestion, item_type="edge")
    return True, f"deleted edge: {target}"


def _merge_nodes(graph: dict[str, Any], suggestion: Mapping[str, Any]) -> tuple[bool, str]:
    source_id = str(
        suggestion.get("source_node_id")
        or suggestion.get("source")
        or suggestion.get("from")
        or "",
    ).strip()
    target_id = str(
        suggestion.get("target_node_id")
        or suggestion.get("target")
        or suggestion.get("to")
        or "",
    ).strip()
    if not source_id or not target_id or source_id == target_id:
        return False, "source_node_id and target_node_id must be different"
    nodes = _list(graph, "nodes")
    source_node = _find_node(graph, source_id)
    target_node = _find_node(graph, target_id)
    if source_node is None or target_node is None:
        return False, "source or target node not found"

    aliases = target_node.setdefault("aliases", [])
    if not isinstance(aliases, list):
        aliases = []
        target_node["aliases"] = aliases
    for alias in [source_node.get("label"), source_node.get("node_id"), *(_as_list(source_node.get("aliases")))]:
        if alias and alias not in aliases:
            aliases.append(alias)

    graph["nodes"] = [node for node in nodes if not _matches_item(node, source_id, ("node_id", "id"))]
    for edge in _list(graph, "edges"):
        if str(edge.get("source") or "") == source_id:
            edge["source"] = target_id
        if str(edge.get("target") or "") == source_id:
            edge["target"] = target_id
    graph["edges"] = _dedupe_edges(
        [
            edge
            for edge in _list(graph, "edges")
            if str(edge.get("source") or "") != str(edge.get("target") or "")
        ],
    )
    _replace_node_id_in_extra(graph.get("extra"), source_id, target_id)
    _add_removed_item(graph, suggestion, item_type="node")
    return True, f"merged node {source_id} into {target_id}"


def _update_node_label(graph: dict[str, Any], suggestion: Mapping[str, Any]) -> tuple[bool, str]:
    target = _target(suggestion)
    label = str(suggestion.get("label") or suggestion.get("new_label") or "").strip()
    if not label:
        return False, "label is missing"
    node = _find_node(graph, target)
    if node is None:
        return False, f"node not found: {target}"
    old_label = node.get("label")
    if old_label and old_label != label:
        aliases = node.setdefault("aliases", [])
        if isinstance(aliases, list) and old_label not in aliases:
            aliases.append(old_label)
    node["label"] = label
    _append_patch_note(node, suggestion)
    return True, f"updated node label: {target}"


def _move_to_notes(graph: dict[str, Any], suggestion: Mapping[str, Any]) -> tuple[bool, str]:
    target = _target(suggestion)
    target_type = str(suggestion.get("target_type") or "").strip().lower()
    note = str(suggestion.get("note") or suggestion.get("message") or suggestion.get("reason") or "").strip()
    if not note:
        note = f"Moved {target} out of the main graph by verifier patch."
    removed = False
    if target_type in {"", "edge"}:
        edges = _list(graph, "edges")
        kept_edges = [edge for edge in edges if not _matches_item(edge, target, ("edge_id", "id"))]
        removed = len(kept_edges) != len(edges)
        if removed:
            graph["edges"] = kept_edges
    if not removed and target_type in {"", "node", "paper"}:
        node = _find_node(graph, target)
        node_id = str((node or {}).get("node_id") or target)
        nodes = _list(graph, "nodes")
        kept_nodes = [node for node in nodes if not _matches_item(node, target, ("node_id", "id", "paper_id"))]
        removed = len(kept_nodes) != len(nodes)
        if removed:
            graph["nodes"] = kept_nodes
            graph["edges"] = [
                edge
                for edge in _list(graph, "edges")
                if str(edge.get("source") or "") != node_id and str(edge.get("target") or "") != node_id
            ]
            _remove_node_id_from_extra(graph.get("extra"), node_id)
    if not removed:
        return False, f"target not found: {target}"
    _add_note(graph, {"target": target, "note": note, "reason": suggestion.get("reason")})
    _add_removed_item(graph, suggestion, item_type=target_type or "unknown")
    return True, f"moved to notes: {target}"


def _add_coverage_note(graph: dict[str, Any], suggestion: Mapping[str, Any]) -> tuple[bool, str]:
    message = str(suggestion.get("message") or suggestion.get("note") or suggestion.get("reason") or "").strip()
    if not message:
        return False, "coverage note is missing"
    extra = _extra(graph)
    notes = extra.setdefault("coverage_notes", [])
    if not isinstance(notes, list):
        notes = []
        extra["coverage_notes"] = notes
    notes.append(message)
    return True, "added coverage note"


def _find_edge(graph: Mapping[str, Any], target: str) -> dict[str, Any] | None:
    for edge in _list(graph, "edges"):
        if _matches_item(edge, target, ("edge_id", "id")):
            return edge
    return None


def _find_node(graph: Mapping[str, Any], target: str) -> dict[str, Any] | None:
    for node in _list(graph, "nodes"):
        if _matches_item(node, target, ("node_id", "id", "paper_id")):
            return node
    return None


def _matches_item(item: Mapping[str, Any], target: str, keys: tuple[str, ...]) -> bool:
    target = str(target or "").strip()
    if not target:
        return False
    return any(str(item.get(key) or "").strip() == target for key in keys)


def _target(suggestion: Mapping[str, Any]) -> str:
    return str(
        suggestion.get("target")
        or suggestion.get("edge_id")
        or suggestion.get("node_id")
        or "",
    ).strip()


def _list(graph: Mapping[str, Any], key: str) -> list[dict[str, Any]]:
    value = graph.get(key)
    return value if isinstance(value, list) else []


def _extra(graph: dict[str, Any]) -> dict[str, Any]:
    extra = graph.setdefault("extra", {})
    if not isinstance(extra, dict):
        extra = {}
        graph["extra"] = extra
    return extra


def _append_patch_note(item: dict[str, Any], suggestion: Mapping[str, Any]) -> None:
    reason = str(suggestion.get("reason") or "").strip()
    if not reason:
        return
    notes = item.setdefault("patch_notes", [])
    if isinstance(notes, list):
        notes.append(reason)


def _add_note(graph: dict[str, Any], note: dict[str, Any]) -> None:
    notes = _extra(graph).setdefault("notes", [])
    if isinstance(notes, list):
        notes.append(note)


def _add_removed_item(graph: dict[str, Any], suggestion: Mapping[str, Any], *, item_type: str) -> None:
    removed = _extra(graph).setdefault("removed_items", [])
    if isinstance(removed, list):
        removed.append(
            {
                "type": item_type,
                "target": _target(suggestion),
                "reason": suggestion.get("reason"),
            },
        )


def _replace_node_id_in_extra(extra: Any, source_id: str, target_id: str) -> None:
    if not isinstance(extra, dict):
        return
    for key in ("branches", "timeline"):
        for item in extra.get(key) or []:
            if not isinstance(item, dict) or not isinstance(item.get("node_ids"), list):
                continue
            node_ids = [target_id if str(node_id) == source_id else node_id for node_id in item["node_ids"]]
            item["node_ids"] = _dedupe_values(node_ids)


def _remove_node_id_from_extra(extra: Any, node_id: str) -> None:
    if not isinstance(extra, dict):
        return
    for key in ("branches", "timeline"):
        for item in extra.get(key) or []:
            if isinstance(item, dict) and isinstance(item.get("node_ids"), list):
                item["node_ids"] = [value for value in item["node_ids"] if str(value) != node_id]


def _dedupe_edges(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    result = []
    for edge in edges:
        key = (
            str(edge.get("edge_id") or ""),
            str(edge.get("source") or ""),
            str(edge.get("target") or ""),
            str(edge.get("relation_type") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(edge)
    return result


def _dedupe_values(values: list[Any]) -> list[Any]:
    seen = set()
    result = []
    for value in values:
        key = str(value)
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _op_record(index: int, suggestion: Mapping[str, Any], message: str) -> dict[str, Any]:
    return {
        "index": index,
        "op": suggestion.get("op") or suggestion.get("operation"),
        "target": _target(suggestion),
        "message": message,
    }


def _skip(result: dict[str, Any], index: int, op: str, reason: str) -> None:
    result["skipped"].append({"index": index, "op": op, "reason": reason})


def _result(status: str, *, skipped_reason: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"status": status, "applied": [], "skipped": []}
    if skipped_reason:
        result["skipped"].append({"index": None, "op": None, "reason": skipped_reason})
    return result
