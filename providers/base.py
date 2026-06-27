from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING

from graph_survey_agents.chat_types import ChatMessage, ChatResponse

if TYPE_CHECKING:
    from graph_survey_agents.tools import Tool


class LLMProvider(ABC):
    @abstractmethod
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        system: str | None = None,
        tools: Sequence["Tool"] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> ChatResponse:
        """Return one assistant response for the given conversation."""
