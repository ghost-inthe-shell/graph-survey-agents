from collections.abc import Sequence
from typing import Any

from graph_survey_agents.providers import LLMProvider
from graph_survey_agents.tools import Tool, ToolRegistry
from graph_survey_agents.tools.registry import ToolDisabledError
from graph_survey_agents.chat_types import ChatMessage, ChatResponse


class Agent:
    def __init__(
        self,
        *,
        name: str,
        llm: LLMProvider,
        system_prompt: str = "",
        tools: Sequence[Tool] | None = None,
        max_tool_rounds: int = 3,
        max_tool_calls: int | None = None,
    ) -> None:
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.tools = ToolRegistry(tools)
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_calls = max_tool_calls

    def register_tool(self, tool: Tool) -> None:
        self.tools.register(tool)

    def run(
        self,
        user_input: str,
        *,
        history: Sequence[ChatMessage] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        rollout_logger: Any | None = None,
        rollout_stage: str | None = None,
        allow_tools: bool = True,
    ) -> ChatResponse:
        messages: list[ChatMessage] = []
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_input})

        executed_tool_calls = 0
        turn = 0
        available_tools = self._available_tools(allow_tools, executed_tool_calls)
        response = self._complete_logged(
            messages,
            available_tools,
            max_tokens,
            temperature,
            rollout_logger=rollout_logger,
            rollout_stage=rollout_stage,
            turn=turn,
        )

        for _ in range(self.max_tool_rounds):
            if not response.tool_calls:
                return response
            if not allow_tools:
                return response

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": list(response.tool_calls),
                },
            )

            for tool_call in response.tool_calls:
                if rollout_logger:
                    rollout_logger.log_tool_call(
                        stage=rollout_stage,
                        agent=self.name,
                        turn=turn,
                        tool_call=tool_call,
                    )
                error = None
                if self.tools.is_disabled(tool_call.name):
                    error = "tool disabled"
                    result = (
                        f"Tool {tool_call.name} is disabled for this run: "
                        f"{self.tools.disabled_reason(tool_call.name)}"
                    )
                elif self.max_tool_calls is not None and executed_tool_calls >= self.max_tool_calls:
                    error = "tool budget exhausted"
                    result = (
                        f"Tool {tool_call.name} was skipped because this agent's "
                        f"tool budget is {self.max_tool_calls} calls."
                    )
                else:
                    executed_tool_calls += 1
                    try:
                        result = self.tools.execute(tool_call.name, tool_call.arguments)
                    except ToolDisabledError as exc:
                        error = "tool disabled"
                        result = str(exc)
                    except Exception as exc:
                        error = str(exc)
                        result = f"Tool {tool_call.name} failed: {exc}"
                if rollout_logger:
                    rollout_logger.log_tool_result(
                        stage=rollout_stage,
                        agent=self.name,
                        turn=turn,
                        tool_call=tool_call,
                        result=result,
                        error=error,
                    )
                messages.append(
                    {
                        "role": "tool",
                        "content": result,
                        "tool_call_id": tool_call.id,
                        "tool_name": tool_call.name,
                    },
                )

            turn += 1
            next_tools = self._available_tools(allow_tools, executed_tool_calls)
            response = self._complete_logged(
                messages,
                next_tools,
                max_tokens,
                temperature,
                rollout_logger=rollout_logger,
                rollout_stage=rollout_stage,
                turn=turn,
            )

        return response

    def _available_tools(self, allow_tools: bool, executed_tool_calls: int) -> list[Tool]:
        if not allow_tools or self.max_tool_calls == 0:
            return []
        if self.max_tool_calls is not None and executed_tool_calls >= self.max_tool_calls:
            return []
        return self.tools.list()

    def _complete_logged(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[Tool],
        max_tokens: int | None,
        temperature: float | None,
        *,
        rollout_logger: Any | None,
        rollout_stage: str | None,
        turn: int,
    ) -> ChatResponse:
        if rollout_logger:
            rollout_logger.log_agent_request(
                stage=rollout_stage,
                agent=self.name,
                turn=turn,
                system=self.system_prompt or None,
                messages=messages,
                tools=tools,
            )
        response = self._complete(messages, tools, max_tokens, temperature)
        if rollout_logger:
            rollout_logger.log_agent_response(
                stage=rollout_stage,
                agent=self.name,
                turn=turn,
                response=response,
            )
        return response

    def _complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[Tool],
        max_tokens: int | None,
        temperature: float | None,
    ) -> ChatResponse:
        return self.llm.complete(
            messages,
            system=self.system_prompt or None,
            tools=tools or None,
            max_tokens=max_tokens,
            temperature=temperature,
        )
