from dataclasses import dataclass
from typing import Any, Literal, NotRequired, TypedDict


Role = Literal["system", "user", "assistant", "tool"]


class ChatMessage(TypedDict):
    role: Role
    content: str
    tool_call_id: NotRequired[str]
    tool_name: NotRequired[str]
    tool_calls: NotRequired[list["ToolCall"]]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ChatResponse:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    model: str | None = None
    raw: Any | None = None
