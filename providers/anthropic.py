import os
from collections.abc import Sequence
from typing import Any

from graph_survey_agents.providers.base import LLMProvider
from graph_survey_agents.tools import Tool
from graph_survey_agents.chat_types import ChatMessage, ChatResponse, ToolCall


class AnthropicProvider(LLMProvider):
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        client: Any | None = None,
        **default_kwargs: Any,
    ) -> None:
        self.model = model
        self.default_kwargs = default_kwargs
        if client is not None:
            self.client = client
        else:
            import anthropic

            self.client = anthropic.Anthropic(
                api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"),
            )

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        system: str | None = None,
        tools: Sequence[Tool] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> ChatResponse:
        api_messages = []
        system_parts = [system] if system else []

        for message in messages:
            if message["role"] == "system":
                system_parts.append(message["content"])
                continue
            api_messages.append(self._to_api_message(message))

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or 1000,
            "messages": api_messages,
            **self.default_kwargs,
        }
        if tools:
            kwargs["tools"] = [tool.to_anthropic_schema() for tool in tools]
        if system_parts:
            kwargs["system"] = "\n\n".join(system_parts)
        if temperature is not None:
            kwargs["temperature"] = temperature

        response = self.client.messages.create(**kwargs)
        content = "".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        )
        tool_calls = tuple(
            ToolCall(
                id=block.id,
                name=block.name,
                arguments=block.input if isinstance(block.input, dict) else {},
            )
            for block in response.content
            if getattr(block, "type", None) == "tool_use"
        )
        return ChatResponse(
            content=content,
            tool_calls=tool_calls,
            model=self.model,
            raw=response,
        )

    @staticmethod
    def _to_api_message(message: ChatMessage) -> dict[str, Any]:
        """
        Convert a ChatMessage to the format expected by the Anthropic API.
        If the message contains tool calls, they are converted to the Anthropic tool use format.
        """
        if message["role"] == "tool":
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": message["tool_call_id"],
                        "content": message["content"],
                    },
                ],
            }

        content: list[dict[str, Any]] = []
        if message["content"]:
            content.append({"type": "text", "text": message["content"]})
        for tool_call in message.get("tool_calls", []):
            content.append(
                {
                    "type": "tool_use",
                    "id": tool_call.id,
                    "name": tool_call.name,
                    "input": tool_call.arguments,
                },
            )
        return {"role": message["role"], "content": content}
