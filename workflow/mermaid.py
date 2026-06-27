import re


SUBGRAPH_BRACKET_RE = re.compile(r"^(\s*)subgraph\s+([A-Za-z_][\w-]*)\s+\[(.+)\]\s*$")
SUBGRAPH_QUOTED_RE = re.compile(r"^(\s*)subgraph\s+([A-Za-z_][\w-]*)\s*\[\"(.+)\"\]\s*$")
NODE_BRACKET_RE = re.compile(r"(^|[\s;])([A-Za-z_][\w-]*)\s*\[([^\]\"\n][^\]\n]*)\]")
NODE_PAREN_START_RE = re.compile(r"(^|[\s;])([A-Za-z_][\w-]*)\s*\(")
QUOTED_NODE_RE = re.compile(r"(^|[\s;])([A-Za-z_][\w-]*)\s*\[\"([^\"]*)\"\]")


def sanitize_mermaid(mermaid: str) -> str:
    """Normalize common Mermaid flowchart syntax hazards.

    The LLM sometimes emits labels like A[Text (2020)] or A(Text), which some
    renderers parse as shape syntax instead of text. Quoted square labels are
    the safest default for this project.
    """

    lines = []
    for raw_line in mermaid.splitlines():
        line = raw_line.rstrip()
        if line.lstrip().startswith("subgraph "):
            lines.append(_sanitize_subgraph(line))
            continue
        line = NODE_BRACKET_RE.sub(_replace_bracket_node, line)
        line = QUOTED_NODE_RE.sub(_escape_quoted_node, line)
        line = _replace_parenthesis_nodes(line)
        lines.append(line)
    return "\n".join(lines).strip()


def _sanitize_subgraph(line: str) -> str:
    quoted_match = SUBGRAPH_QUOTED_RE.match(line)
    if quoted_match:
        indent, node_id, label = quoted_match.groups()
        return f'{indent}subgraph {node_id}["{_escape_label(label)}"]'

    bracket_match = SUBGRAPH_BRACKET_RE.match(line)
    if bracket_match:
        indent, node_id, label = bracket_match.groups()
        return f'{indent}subgraph {node_id}["{_escape_label(label)}"]'

    return line


def _replace_bracket_node(match: re.Match[str]) -> str:
    prefix, node_id, label = match.groups()
    return f'{prefix}{node_id}["{_escape_label(label)}"]'


def _escape_quoted_node(match: re.Match[str]) -> str:
    prefix, node_id, label = match.groups()
    return f'{prefix}{node_id}["{_escape_label(label)}"]'


def _replace_parenthesis_nodes(line: str) -> str:
    result = []
    index = 0
    while True:
        match = NODE_PAREN_START_RE.search(line, index)
        if not match:
            result.append(line[index:])
            break
        if _inside_double_quotes(line, match.start(2)):
            result.append(line[index : match.end()])
            index = match.end()
            continue
        open_index = line.find("(", match.start(2))
        close_index = _find_matching_paren(line, open_index)
        if close_index == -1:
            result.append(line[index:])
            break
        prefix, node_id = match.group(1), match.group(2)
        label = line[open_index + 1 : close_index]
        result.append(line[index : match.start()])
        result.append(f'{prefix}{node_id}["{_escape_label(label)}"]')
        index = close_index + 1
    return "".join(result)


def _find_matching_paren(line: str, open_index: int) -> int:
    depth = 0
    for index in range(open_index, len(line)):
        char = line[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
    return -1


def _inside_double_quotes(line: str, index: int) -> bool:
    quote_count = 0
    escaped = False
    for char in line[:index]:
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char == '"':
            quote_count += 1
    return quote_count % 2 == 1


def _escape_label(label: str) -> str:
    return (
        re.sub(r"\s+", " ", label.strip())
        .replace("\\", "\\\\")
        .replace('"', '\\"')
    )
