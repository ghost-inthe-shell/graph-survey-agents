import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from graph_survey_agents.agents.base import Agent
from graph_survey_agents.chat_types import ChatMessage, ChatResponse


Validator = Callable[[Any], None]


class JsonValidationError(ValueError):
    """Raised when an agent response is JSON-like but not workflow-valid."""


@dataclass(slots=True)
class JsonRunResult:
    data: Any
    response: ChatResponse
    attempts: int
    repaired: bool = False


def parse_json_object(text: str) -> Any:
    """Parse JSON from an agent response.

    Accepts plain JSON, fenced JSON blocks, or responses with a single embedded
    JSON object/array. Raises JsonValidationError with a compact repair hint.
    """

    cleaned = _strip_code_fence(text.strip())
    candidates = [cleaned]
    embedded = _extract_first_json_value(cleaned)
    if embedded and embedded != cleaned:
        candidates.append(embedded)

    last_error = None
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc

    raise JsonValidationError(f"Response is not valid JSON: {last_error}")


def require_keys(value: Any, keys: Sequence[str], *, label: str = "JSON object") -> None:
    if not isinstance(value, dict):
        raise JsonValidationError(f"{label} must be an object.")
    missing = [key for key in keys if key not in value]
    if missing:
        raise JsonValidationError(f"{label} is missing required keys: {', '.join(missing)}.")


def run_agent_json(
    agent: Agent,
    user_input: str,
    *,
    validator: Validator | None = None,
    max_parse_retries: int = 1,
    history: Sequence[ChatMessage] | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    rollout_logger: Any | None = None,
    rollout_stage: str | None = None,
) -> JsonRunResult:
    """Run an agent and return parsed JSON, asking it to repair malformed JSON.

    The retry is intentionally narrow: it asks for formatting/schema repair and
    does not ask the model to redo the whole task.
    """

    response = agent.run(
        user_input,
        history=history,
        max_tokens=max_tokens,
        temperature=temperature,
        rollout_logger=rollout_logger,
        rollout_stage=rollout_stage,
    )
    attempts = 1
    repaired = False

    while True:
        try:
            data = parse_json_object(response.content)
            if validator:
                validator(data)
            return JsonRunResult(
                data=data,
                response=response,
                attempts=attempts,
                repaired=repaired,
            )
        except JsonValidationError as exc:
            if attempts > max_parse_retries:
                raise
            if rollout_logger:
                rollout_logger.log_json_repair(
                    stage=rollout_stage,
                    agent=agent.name,
                    attempt=attempts,
                    error=str(exc),
                )

            repair_prompt = _repair_prompt(
                original_user_input=user_input,
                invalid_response=response.content,
                error=str(exc),
            )
            response = agent.run(
                repair_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                rollout_logger=rollout_logger,
                rollout_stage=rollout_stage,
                allow_tools=False,
            )
            attempts += 1
            repaired = True


def _repair_prompt(
    *,
    original_user_input: str,
    invalid_response: str,
    error: str,
) -> str:
    return (
        "Your previous answer could not be parsed by the workflow.\n"
        "Do not call tools. Do not add explanations. Return only corrected JSON "
        "that satisfies the requested schema.\n\n"
        f"Parse/validation error:\n{error}\n\n"
        f"Original task:\n{original_user_input}\n\n"
        f"Previous answer:\n{invalid_response}"
    )


def _strip_code_fence(text: str) -> str:
    """ Strip a single code fence from the start and end of a string, if present.
    This is useful for cleaning up LLM responses that are formatted as code blocks.
    """
    lines = text.splitlines()
    if len(lines) >= 2 and lines[0].strip().startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


def _extract_first_json_value(text: str) -> str | None:
    """Extract the first JSON object or array from a string.
    Returns the JSON string if found, or None if no JSON is present.
    This is useful for extracting JSON from LLM responses that may contain
    additional text or formatting.
    """
    start = _first_json_start(text)
    if start is None:
        return None

    opening = text[start]
    closing = "}" if opening == "{" else "]"
    depth = 0
    in_string = False
    escaped = False

    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return text[start : index + 1].strip()
    return None


def _first_json_start(text: str) -> int | None:
    object_start = text.find("{")
    array_start = text.find("[")
    starts = [index for index in (object_start, array_start) if index != -1]
    return min(starts) if starts else None
