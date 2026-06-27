from abc import ABC, abstractmethod
from typing import Any


class Tool(ABC):
    name: str
    description: str
    parameters: dict[str, Any]

    def __init__(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.parameters = parameters or {"type": "object", "properties": {}}

    @abstractmethod
    def run(self, **kwargs: Any) -> str:
        """Execute the tool and return result for the model."""

    def to_openai_schema(self) -> dict[str, Any]:
        """
        Convert the tool to OpenAI's function schema.
        From OpenAI's documentation:
        tools: A list of tools the model may call. You can provide either
              [custom tools](https://platform.openai.com/docs/guides/function-calling#custom-tools)
              or [function tools](https://platform.openai.com/docs/guides/function-calling).
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def to_anthropic_schema(self) -> dict[str, Any]:
        """
        Convert the tool to Anthropic's tool schema.
        From Anthropic's documentation:
        Each tool definition includes:
            - `name`: Name of the tool.
            - `description`: Optional, but strongly-recommended description of the tool.
            - `input_schema`: [JSON schema](https://json-schema.org/draft/2020-12) for the
            tool `input` shape that the model will produce in `tool_use` output content
            blocks.
        """
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }
