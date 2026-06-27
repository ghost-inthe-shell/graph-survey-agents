import json
from collections.abc import Sequence
from typing import Any

from graph_survey_agents.agents.base import Agent
from graph_survey_agents.prompts.graph_survey import (
    COORDINATOR_SYSTEM_PROMPT,
    DISCOVERY_SYSTEM_PROMPT,
    DIAGRAM_SYSTEM_PROMPT,
    GRAPH_BUILDER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    PROFILER_SYSTEM_PROMPT,
    RELATION_SYSTEM_PROMPT,
    SEARCH_SYSTEM_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
)
from graph_survey_agents.providers import LLMProvider
from graph_survey_agents.tools import (
    ArxivSearchTool,
    DblpSearchTool,
    OpenAlexSearchTool,
    PaperFetchTool,
    SemanticScholarSearchTool,
    TavilySearchTool,
    Tool,
    load_tool_config,
)


class GraphSurveyCoordinatorAgent(Agent):
    def __init__(
        self,
        *,
        llm: LLMProvider,
        name: str = "coordinator",
        tools: Sequence[Tool] | None = None,
        max_tool_rounds: int = 0,
    ) -> None:
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=COORDINATOR_SYSTEM_PROMPT,
            tools=tools,
            max_tool_rounds=max_tool_rounds,
        )

    def make_tasks(
        self,
        topic: str,
        *,
        scope: str = "",
        constraints: str = "",
        max_workers: int = 6,
        **run_kwargs: Any,
    ):
        return self.run(
            _prompt(
                "Create a self-contained multi-agent task plan.",
                {
                    "topic": topic,
                    "scope": scope,
                    "constraints": constraints,
                    "max_workers": max_workers,
                },
            ),
            **run_kwargs,
        )

    def synthesize(self, worker_results: Any, *, topic: str = "", **run_kwargs: Any):
        return self.run(
            _prompt(
                "Synthesize worker results and decide next actions.",
                {"topic": topic, "worker_results": worker_results},
            ),
            **run_kwargs,
        )


class PlanningAgent(Agent):
    def __init__(self, *, llm: LLMProvider, name: str = "planning") -> None:
        super().__init__(name=name, llm=llm, system_prompt=PLANNER_SYSTEM_PROMPT)

    def plan(
        self,
        topic: str,
        *,
        scope: str = "",
        time_window: str = "",
        max_branches: int = 5,
        **run_kwargs: Any,
    ):
        return self.run(
            _prompt(
                "Plan an academic lineage survey.",
                {
                    "topic": topic,
                    "scope": scope,
                    "time_window": time_window,
                    "max_branches": max_branches,
                },
            ),
            **run_kwargs,
        )


class DiscoveryAgent(Agent):
    def __init__(
        self,
        *,
        llm: LLMProvider,
        name: str = "discovery",
        tools: Sequence[Tool] | None = None,
        max_tool_rounds: int = 3,
        max_tool_calls: int | None = 3,
    ) -> None:
        config = load_tool_config()
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=DISCOVERY_SYSTEM_PROMPT,
            tools=list(tools) if tools is not None else _default_discovery_tools(config),
            max_tool_rounds=max_tool_rounds,
            max_tool_calls=max_tool_calls,
        )
        self.preferred_domains = list(config.tavily_preferred_domains)
        self.exclude_domains = list(config.tavily_exclude_domains)

    def discover(
        self,
        topic: str,
        *,
        scope: str = "",
        time_window: str = "",
        **run_kwargs: Any,
    ):
        return self.run(
            _prompt(
                "Refresh external context before planning.",
                {
                    "topic": topic,
                    "scope": scope,
                    "time_window": time_window,
                    "preferred_domains": self.preferred_domains,
                    "exclude_domains": self.exclude_domains,
                },
            ),
            **run_kwargs,
        )


class LiteratureSearchAgent(Agent):
    def __init__(
        self,
        *,
        llm: LLMProvider,
        name: str = "literature_search",
        tools: Sequence[Tool] | None = None,
        max_tool_rounds: int = 2,
        max_tool_calls: int | None = 4,
    ) -> None:
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=SEARCH_SYSTEM_PROMPT,
            tools=list(tools)
            if tools is not None
            else _default_search_tools(),
            max_tool_rounds=max_tool_rounds,
            max_tool_calls=max_tool_calls,
        )

    def search(
        self,
        plan_or_query: Any,
        *,
        target_papers: int = 30,
        **run_kwargs: Any,
    ):
        return self.run(
            _prompt(
                "Search for candidate papers.",
                {"plan_or_query": plan_or_query, "target_papers": target_papers},
            ),
            **run_kwargs,
        )


class PaperProfilerAgent(Agent):
    def __init__(
        self,
        *,
        llm: LLMProvider,
        name: str = "paper_profiler",
        tools: Sequence[Tool] | None = None,
        enable_content_fetch: bool = False,
        max_tool_rounds: int = 3,
        max_tool_calls: int | None = 2,
    ) -> None:
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=PROFILER_SYSTEM_PROMPT,
            tools=(
                list(tools)
                if tools is not None
                else _default_content_tools()
                if enable_content_fetch
                else []
            ),
            max_tool_rounds=max_tool_rounds,
            max_tool_calls=max_tool_calls,
        )

    def profile(self, papers: Any, *, topic: str = "", **run_kwargs: Any):
        return self.run(
            _prompt("Profile papers as PaperCard objects.", {"topic": topic, "papers": papers}),
            **run_kwargs,
        )


class RelationExtractorAgent(Agent):
    def __init__(
        self,
        *,
        llm: LLMProvider,
        name: str = "relation_extractor",
        tools: Sequence[Tool] | None = None,
        enable_content_fetch: bool = False,
        max_tool_rounds: int = 3,
        max_tool_calls: int | None = 2,
    ) -> None:
        super().__init__(
            name=name,
            llm=llm,
            system_prompt=RELATION_SYSTEM_PROMPT,
            tools=(
                list(tools)
                if tools is not None
                else _default_content_tools()
                if enable_content_fetch
                else []
            ),
            max_tool_rounds=max_tool_rounds,
            max_tool_calls=max_tool_calls,
        )

    def extract_relations(
        self,
        relation_inputs: Any,
        *,
        topic: str = "",
        existing_edges: Any | None = None,
        **run_kwargs: Any,
    ):
        return self.run(
            _prompt(
                "Extract evidence-grounded relation edges.",
                {
                    "topic": topic,
                    "relation_inputs": relation_inputs,
                    "existing_edges": existing_edges or [],
                },
            ),
            **run_kwargs,
        )


class GraphBuilderAgent(Agent):
    def __init__(self, *, llm: LLMProvider, name: str = "graph_builder") -> None:
        super().__init__(name=name, llm=llm, system_prompt=GRAPH_BUILDER_SYSTEM_PROMPT)

    def build_graph(
        self,
        *,
        topic: str,
        papers: Any,
        edges: Any,
        scope: str = "",
        **run_kwargs: Any,
    ):
        return self.run(
            _prompt(
                "Build a clean ResearchGraph.",
                {"topic": topic, "scope": scope, "papers": papers, "edges": edges},
            ),
            **run_kwargs,
        )


class GraphVerifierAgent(Agent):
    def __init__(self, *, llm: LLMProvider, name: str = "graph_verifier") -> None:
        super().__init__(name=name, llm=llm, system_prompt=VERIFIER_SYSTEM_PROMPT)

    def verify(self, graph: Any, *, topic: str = "", **run_kwargs: Any):
        return self.run(
            _prompt("Verify a ResearchGraph.", {"topic": topic, "graph": graph}),
            **run_kwargs,
        )


class DiagramAgent(Agent):
    def __init__(self, *, llm: LLMProvider, name: str = "diagram") -> None:
        super().__init__(name=name, llm=llm, system_prompt=DIAGRAM_SYSTEM_PROMPT)

    def render(self, graph: Any, *, format: str = "mermaid", **run_kwargs: Any):
        return self.run(
            _prompt("Render a ResearchGraph as a diagram.", {"format": format, "graph": graph}),
            **run_kwargs,
        )


def _prompt(instruction: str, payload: Any) -> str:
    return f"{instruction}\n\nInput:\n{_json_text(payload)}"


def _json_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def _default_discovery_tools(config: Any | None = None) -> list[Tool]:
    config = config or load_tool_config()
    if not config.tavily_api_key:
        return []
    return [TavilySearchTool(config=config)]


def _default_search_tools() -> list[Tool]:
    config = load_tool_config()
    return [
        ArxivSearchTool(config=config),
        DblpSearchTool(config=config),
        OpenAlexSearchTool(config=config),
        SemanticScholarSearchTool(config=config),
    ]


def _default_content_tools() -> list[Tool]:
    config = load_tool_config()
    return [PaperFetchTool(config=config)]
