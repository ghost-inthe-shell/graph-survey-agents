import os
from collections.abc import Sequence
from typing import Any

from graph_survey_agents.providers.base import LLMProvider
from graph_survey_agents.tools import Tool
from graph_survey_agents.chat_types import ChatMessage, ChatResponse, ToolCall


class OpenAIProvider(LLMProvider):
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
        **default_kwargs: Any,
    ) -> None:
        self.model = model
        self.default_kwargs = default_kwargs
        if client is not None:
            self.client = client
        else:
            from openai import OpenAI

            self.client = OpenAI(
                api_key=api_key or os.environ.get("OPENAI_API_KEY"),
                base_url=base_url,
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
        api_messages = [self._to_api_message(message) for message in messages]
        if system:
            api_messages = [{"role": "system", "content": system}, *api_messages]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": api_messages,
            "stream": False,
            **self.default_kwargs,
        }
        if tools:
            kwargs["tools"] = [tool.to_openai_schema() for tool in tools]
            # Set tool_choice to "auto" to let the model decide which tool to use.
            kwargs["tool_choice"] = "auto"
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature

        response = self.client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        content = message.content or ""
        tool_calls = tuple(
            ToolCall(
                id=tool_call.id,
                name=tool_call.function.name,
                arguments=self._parse_json(tool_call.function.arguments),
            )
            for tool_call in (message.tool_calls or [])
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
        Convert a ChatMessage to the format expected by the OpenAI API.
        If the message contains tool calls, they are converted to the OpenAI function call format.
        """
        if message["role"] == "tool":
            return {
                "role": "tool",
                "tool_call_id": message["tool_call_id"],
                "content": message["content"],
            }

        api_message: dict[str, Any] = {
            "role": message["role"],
            "content": message["content"],
        }
        if message.get("tool_calls"):
            api_message["tool_calls"] = [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.name,
                        "arguments": __import__("json").dumps(tool_call.arguments),
                    },
                }
                for tool_call in message["tool_calls"]
            ]
        return api_message

    @staticmethod
    def _parse_json(value: str) -> dict[str, Any]:
        import json

        try:
            parsed = json.loads(value or "{}")
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
