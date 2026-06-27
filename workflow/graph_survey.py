import json
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from graph_survey_agents.agents.graph_survey import (
    DiscoveryAgent,
    DiagramAgent,
    GraphBuilderAgent,
    GraphVerifierAgent,
    LiteratureSearchAgent,
    PaperProfilerAgent,
    PlanningAgent,
    RelationExtractorAgent,
)
from graph_survey_agents.providers import LLMProvider
from graph_survey_agents.tools import ToolRegistry

from .coverage import (
    build_coverage_report,
    coverage_passed,
)
from .dedupe import dedupe_papers, merge_paper_records
from .graph_patch import ALLOWED_PATCH_OPS, apply_graph_patch
from .json_utils import JsonValidationError, require_keys, run_agent_json
from .mermaid import sanitize_mermaid
from .rollout import RolloutLogger
from .state import GraphSurveyState


class GraphSurveyWorkflow:
    """Workflow for building an academic lineage graph."""

    def __init__(
        self,
        *,
        llm: LLMProvider | None = None,
        discovery_agent: DiscoveryAgent | None = None,
        planning_agent: PlanningAgent | None = None,
        search_agent: LiteratureSearchAgent | None = None,
        profiler_agent: PaperProfilerAgent | None = None,
        relation_agent: RelationExtractorAgent | None = None,
        graph_builder_agent: GraphBuilderAgent | None = None,
        verifier_agent: GraphVerifierAgent | None = None,
        diagram_agent: DiagramAgent | None = None,
        max_parse_retries: int = 1,
        default_target_papers: int = 30,
        default_diagram_format: str = "mermaid",
        max_planning_branches: int = 5,
        enable_discovery: bool | None = None,
        enable_branch_search: bool = True,
        max_branch_workers: int = 5,
        enable_coverage_gate: bool = True,
        coverage_min_papers_per_branch: int = 2,
        enable_graph_patch: bool = True,
    ) -> None:
        self.discovery_agent = discovery_agent or (
            DiscoveryAgent(llm=llm) if llm is not None else None
        )
        self.planning_agent = planning_agent or PlanningAgent(llm=_require_llm(llm, "planning_agent"))
        self.search_agent = search_agent or LiteratureSearchAgent(llm=_require_llm(llm, "search_agent"))
        self.profiler_agent = profiler_agent or PaperProfilerAgent(llm=_require_llm(llm, "profiler_agent"))
        self.relation_agent = relation_agent or RelationExtractorAgent(llm=_require_llm(llm, "relation_agent"))
        self.graph_builder_agent = graph_builder_agent or GraphBuilderAgent(
            llm=_require_llm(llm, "graph_builder_agent"),
        )
        self.verifier_agent = verifier_agent or GraphVerifierAgent(
            llm=_require_llm(llm, "verifier_agent"),
        )
        self.diagram_agent = diagram_agent or DiagramAgent(llm=_require_llm(llm, "diagram_agent"))
        self.max_parse_retries = max_parse_retries
        self.default_target_papers = default_target_papers
        self.default_diagram_format = default_diagram_format
        self.max_planning_branches = max(1, max_planning_branches)
        self.enable_discovery = enable_discovery
        self.enable_branch_search = enable_branch_search
        self.max_branch_workers = max(1, max_branch_workers)
        self.enable_coverage_gate = enable_coverage_gate
        self.coverage_min_papers_per_branch = max(1, coverage_min_papers_per_branch)
        self.enable_graph_patch = enable_graph_patch
        self.llm = (
            llm
            or getattr(self.search_agent, "llm", None)
            or getattr(self.profiler_agent, "llm", None)
            or getattr(self.planning_agent, "llm", None)
        )

    def run(
        self,
        topic: str,
        *,
        scope: str = "",
        time_window: str = "",
        target_papers: int | None = None,
        diagram_format: str | None = None,
        render_diagram: bool = True,
        enable_discovery: bool | None = None,
        enable_branch_search: bool | None = None,
        max_branch_workers: int | None = None,
        max_branches: int | None = None,
        enable_coverage_gate: bool | None = None,
        enable_graph_patch: bool | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        raise_on_error: bool = True,
        verbose: bool = False,
        print_final_summary: bool = False,
        record_rollout: bool = False,
        rollout_path: str | Path | None = None,
        readable_log_path: str | Path | None = None,
        write_readable_log: bool = True,
        rollout_max_text_chars: int = 50_000,
    ) -> GraphSurveyState:
        ToolRegistry.reset_health()
        state = GraphSurveyState(topic=topic, scope=scope, verbose=verbose)
        rollout_logger = (
            RolloutLogger(
                path=rollout_path,
                readable_path=readable_log_path,
                write_readable=write_readable_log,
                max_text_chars=rollout_max_text_chars,
            )
            if record_rollout
            else None
        )
        if rollout_logger:
            state.rollout_path = str(rollout_logger.path)
            state.readable_log_path = (
                str(rollout_logger.readable_path)
                if rollout_logger.readable_path
                else None
            )
            rollout_logger.log_workflow_start(
                topic=topic,
                scope=scope,
                options={
                    "time_window": time_window,
                    "target_papers": target_papers or self.default_target_papers,
                    "diagram_format": diagram_format or self.default_diagram_format,
                    "render_diagram": render_diagram,
                    "enable_discovery": (
                        enable_discovery
                        if enable_discovery is not None
                        else self.enable_discovery
                    ),
                    "enable_branch_search": (
                        enable_branch_search
                        if enable_branch_search is not None
                        else self.enable_branch_search
                    ),
                    "max_branch_workers": (
                        max_branch_workers
                        if max_branch_workers is not None
                        else self.max_branch_workers
                    ),
                    "max_branches": max_branches or self.max_planning_branches,
                    "enable_coverage_gate": (
                        enable_coverage_gate
                        if enable_coverage_gate is not None
                        else self.enable_coverage_gate
                    ),
                    "coverage_min_papers_per_branch": self.coverage_min_papers_per_branch,
                    "enable_graph_patch": (
                        enable_graph_patch
                        if enable_graph_patch is not None
                        else self.enable_graph_patch
                    ),
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "readable_log_path": state.readable_log_path,
                },
            )
        state.mark_running()

        try:
            if self._should_run_discovery(enable_discovery):
                try:
                    self._run_discovery(
                        state,
                        time_window=time_window,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        rollout_logger=rollout_logger,
                    )
                except Exception as exc:
                    state.discovery = _skipped_discovery(str(exc))
                    state.add_event(
                        "discovery",
                        "Discovery failed; continuing without web context.",
                        level="warning",
                        agent=self.discovery_agent.name if self.discovery_agent else None,
                        data={"error": str(exc)},
                    )
                    if rollout_logger:
                        rollout_logger.log_stage_output(
                            stage="discovery",
                            agent=self.discovery_agent.name if self.discovery_agent else None,
                            output=state.discovery,
                        )
            elif (
                enable_discovery is True or self.enable_discovery is True
            ) and not self._has_discovery_tools():
                state.discovery = _skipped_discovery("No Tavily search tool is configured.")
                state.add_event(
                    "discovery",
                    "Skipped discovery because no Tavily search tool is configured.",
                    level="warning",
                    agent=self.discovery_agent.name if self.discovery_agent else None,
                )
            self._run_planning(
                state,
                time_window=time_window,
                max_branches=max_branches or self.max_planning_branches,
                max_tokens=max_tokens,
                temperature=temperature,
                rollout_logger=rollout_logger,
            )
            target_paper_count = target_papers or self.default_target_papers
            branch_search_enabled = self._should_run_branch_search(enable_branch_search)
            if branch_search_enabled:
                self._run_branch_search_and_profile(
                    state,
                    target_papers=target_paper_count,
                    max_branch_workers=max_branch_workers,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    rollout_logger=rollout_logger,
                )
            else:
                self._run_search(
                    state,
                    target_papers=target_paper_count,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    rollout_logger=rollout_logger,
                )
                self._run_dedupe(state, rollout_logger=rollout_logger)
                self._run_profile(
                    state,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    rollout_logger=rollout_logger,
                )
            if self._should_run_coverage_gate(enable_coverage_gate):
                self._run_coverage_gate(
                    state,
                    target_papers=target_paper_count,
                    rollout_logger=rollout_logger,
                )
            self._run_relation(
                state,
                max_tokens=max_tokens,
                temperature=temperature,
                rollout_logger=rollout_logger,
            )
            self._run_graph_build(
                state,
                max_tokens=max_tokens,
                temperature=temperature,
                rollout_logger=rollout_logger,
            )
            self._run_verify(
                state,
                max_tokens=max_tokens,
                temperature=temperature,
                rollout_logger=rollout_logger,
            )
            if self._should_run_graph_patch(enable_graph_patch):
                self._run_graph_patch(state, rollout_logger=rollout_logger)
            if render_diagram:
                self._run_diagram(
                    state,
                    diagram_format=diagram_format or self.default_diagram_format,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    rollout_logger=rollout_logger,
                )
            self._finalize_status(state)
        except Exception as exc:
            state.mark_error(str(exc))
            if rollout_logger:
                rollout_logger.log_workflow_end(summary=state.summary(), errors=state.errors)
            if print_final_summary:
                state.print_summary()
            if raise_on_error:
                raise
        else:
            if rollout_logger:
                rollout_logger.log_workflow_end(summary=state.summary(), errors=state.errors)
            if print_final_summary:
                state.print_summary()
        return state

    def _should_run_discovery(self, run_override: bool | None) -> bool:
        if run_override is False:
            return False
        if self.discovery_agent is None:
            return False
        if run_override is True:
            return self._has_discovery_tools()
        if self.enable_discovery is False:
            return False
        if self.enable_discovery is True:
            return self._has_discovery_tools()
        return self._has_discovery_tools()

    def _has_discovery_tools(self) -> bool:
        return bool(self.discovery_agent and self.discovery_agent.tools.list())

    def _should_run_branch_search(self, run_override: bool | None) -> bool:
        if run_override is not None:
            return run_override
        return self.enable_branch_search

    def _should_run_coverage_gate(self, run_override: bool | None) -> bool:
        if run_override is not None:
            return run_override
        return self.enable_coverage_gate

    def _should_run_graph_patch(self, run_override: bool | None) -> bool:
        if run_override is not None:
            return run_override
        return self.enable_graph_patch

    def _run_discovery(
        self,
        state: GraphSurveyState,
        *,
        time_window: str,
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        if self.discovery_agent is None:
            raise ValueError("discovery_agent is required to run discovery.")
        data = self._run_json_stage(
            state,
            stage="discovery",
            agent=self.discovery_agent,
            instruction="Refresh external context before planning.",
            payload={
                "topic": state.topic,
                "scope": state.scope,
                "time_window": time_window,
                "preferred_domains": getattr(self.discovery_agent, "preferred_domains", []),
                "exclude_domains": getattr(self.discovery_agent, "exclude_domains", []),
            },
            validator=_validate_discovery,
            max_tokens=max_tokens,
            temperature=temperature,
            rollout_logger=rollout_logger,
        )
        state.discovery = data

    def _run_planning(
        self,
        state: GraphSurveyState,
        *,
        time_window: str,
        max_branches: int,
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        data = self._run_json_stage(
            state,
            stage="planning",
            agent=self.planning_agent,
            instruction="Plan an academic lineage survey.",
            payload={
                "topic": state.topic,
                "scope": state.scope,
                "time_window": time_window,
                "max_branches": max(1, max_branches),
                "discovery_context": state.discovery,
            },
            validator=lambda value: _require_list_keys(
                value,
                ["branches", "search_queries"],
                label="planning output",
            ),
            max_tokens=max_tokens,
            temperature=temperature,
            rollout_logger=rollout_logger,
        )
        original_branch_count = len(data.get("branches") or [])
        data = _limit_plan_branches(data, max_branches)
        if len(data.get("branches") or []) < original_branch_count:
            state.add_event(
                "planning",
                "Trimmed planning branches to max_branches.",
                level="warning",
                agent=self.planning_agent.name,
                data={
                    "original_branch_count": original_branch_count,
                    "kept_branch_count": len(data.get("branches") or []),
                    "max_branches": max_branches,
                },
            )
        state.plan = data

    def _run_search(
        self,
        state: GraphSurveyState,
        *,
        target_papers: int,
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        data = self._run_json_stage(
            state,
            stage="search",
            agent=self.search_agent,
            instruction="Search for candidate papers.",
            payload={
                "plan_or_query": state.plan or {"topic": state.topic, "scope": state.scope},
                "target_papers": target_papers,
            },
            validator=lambda value: _require_list_keys(value, ["papers"], label="search output"),
            max_tokens=max_tokens,
            temperature=temperature,
            rollout_logger=rollout_logger,
        )
        state.search_results.append(data)

    def _run_dedupe(
        self,
        state: GraphSurveyState,
        *,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        papers = []
        for result in state.search_results:
            papers.extend(result.get("papers") or [])
        if rollout_logger:
            rollout_logger.log_stage_input(stage="dedupe", agent=None, payload={"papers": papers})
        deduped_papers = dedupe_papers(papers)
        state.papers, state.survey_papers = split_survey_papers(deduped_papers)
        state.add_event(
            "dedupe",
            "Deduplicated paper candidates and separated surveys from main papers.",
            data={
                "input_count": len(papers),
                "deduped_count": len(deduped_papers),
                "paper_count": len(state.papers),
                "survey_count": len(state.survey_papers),
            },
        )
        if rollout_logger:
            rollout_logger.log_stage_output(
                stage="dedupe",
                agent=None,
                output={
                    "papers": state.papers,
                    "survey_papers": state.survey_papers,
                },
            )

    def _run_profile(
        self,
        state: GraphSurveyState,
        *,
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        data = self._run_json_stage(
            state,
            stage="profile",
            agent=self.profiler_agent,
            instruction="Profile papers as PaperCard objects.",
            payload={"topic": state.topic, "papers": state.papers},
            validator=lambda value: _require_list_keys(value, ["profiles"], label="profile output"),
            max_tokens=max_tokens,
            temperature=temperature,
            rollout_logger=rollout_logger,
        )
        state.profiles = data.get("profiles") or []
        state.papers = merge_paper_records([*state.papers, *state.profiles])
        state.add_event(
            "profile",
            "Merged profile fields back into paper records.",
            agent=self.profiler_agent.name,
            data={"profile_count": len(state.profiles), "paper_count": len(state.papers)},
        )

    def _run_branch_search_and_profile(
        self,
        state: GraphSurveyState,
        *,
        target_papers: int,
        max_branch_workers: int | None,
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        branch_tasks = build_branch_tasks(state.plan, target_papers)
        worker_count = min(max(1, max_branch_workers or self.max_branch_workers), len(branch_tasks))
        state.add_event(
            "search",
            "Starting branch search/profile pipeline.",
            data={
                "branch_count": len(branch_tasks),
                "max_branch_workers": worker_count,
                "target_papers": target_papers,
            },
        )
        if rollout_logger:
            rollout_logger.log_stage_input(
                stage="branch_pipeline",
                agent=None,
                payload={
                    "topic": state.topic,
                    "scope": state.scope,
                    "target_papers": target_papers,
                    "max_branch_workers": worker_count,
                    "branch_tasks": branch_tasks,
                },
            )

        results: list[dict[str, Any]] = []
        if worker_count == 1:
            for task in branch_tasks:
                results.append(
                    self._run_one_branch_search_profile(
                        state,
                        task=task,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        rollout_logger=rollout_logger,
                    ),
                )
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = {
                    executor.submit(
                        self._run_one_branch_search_profile,
                        state,
                        task=task,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        rollout_logger=rollout_logger,
                    ): task
                    for task in branch_tasks
                }
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        results.append(_branch_error_result(task, str(exc)))

        results.sort(key=lambda item: item.get("branch_index", 0))
        state.branch_results = results
        aggregate = aggregate_branch_results(results)
        state.search_results = aggregate["search_results"]
        state.papers = aggregate["papers"]
        state.survey_papers = aggregate["survey_papers"]
        state.profiles = aggregate["profiles"]

        for result in results:
            status = str(result.get("status") or "unknown")
            level = "warning" if status in {"error", "partial", "empty"} else "info"
            state.add_event(
                "search",
                f"Branch {result.get('branch_id')} finished with status={status}.",
                level=level,
                agent=str(result.get("search_agent") or ""),
                data={
                    "branch_name": result.get("branch_name"),
                    "paper_count": result.get("paper_count", 0),
                    "survey_count": result.get("survey_count", 0),
                    "profile_count": result.get("profile_count", 0),
                    "errors": result.get("errors") or [],
                },
            )

        if not state.papers:
            errors = aggregate.get("errors") or []
            raise ValueError(
                "Branch search/profile pipeline did not return any main papers."
                + (f" Errors: {errors}" if errors else "")
            )

        state.add_event(
            "dedupe",
            "Aggregated branch papers, globally deduplicated them, and separated surveys.",
            data={
                "branch_count": len(results),
                "search_result_count": len(state.search_results),
                "paper_count": len(state.papers),
                "survey_count": len(state.survey_papers),
                "profile_count": len(state.profiles),
                "error_count": len(aggregate["errors"]),
            },
        )
        state.add_event(
            "profile",
            "Aggregated branch profile fields back into paper records.",
            data={
                "profile_count": len(state.profiles),
                "paper_count": len(state.papers),
            },
        )
        if rollout_logger:
            rollout_logger.log_stage_output(
                stage="branch_pipeline",
                agent=None,
                output={
                    "branch_results": results,
                    "aggregate": aggregate,
                },
            )

    def _run_one_branch_search_profile(
        self,
        state: GraphSurveyState,
        *,
        task: "BranchTask",
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
    ) -> dict[str, Any]:
        search_agent = self._make_branch_search_agent(task)
        profiler_agent = self._make_branch_profiler_agent(task.branch_id)
        search_payload = {
            "topic": state.topic,
            "scope": state.scope,
            "branch": task.to_dict(),
            "plan_context": _slim_plan_context(state.plan),
            "search_queries": task.search_queries,
            "target_papers": task.target_papers,
            "search_depth": task.search_depth,
            "search_iterations": task.search_iterations,
        }
        try:
            search_data = _run_branch_json_stage(
                stage=f"search:{task.branch_id}",
                agent=search_agent,
                instruction="Search for candidate papers for this branch only.",
                payload=search_payload,
                validator=lambda value: _require_list_keys(value, ["papers"], label="search output"),
                max_parse_retries=self.max_parse_retries,
                max_tokens=max_tokens,
                temperature=temperature,
                rollout_logger=rollout_logger,
            )
        except Exception as exc:
            return _branch_error_result(task, str(exc), search_agent=search_agent.name)

        raw_papers = search_data.get("papers") or []
        branch_papers = dedupe_papers(raw_papers)
        main_papers, survey_papers = split_survey_papers(branch_papers)
        main_papers = [_annotate_branch_paper(paper, task) for paper in main_papers]
        survey_papers = [_annotate_branch_paper(paper, task) for paper in survey_papers]

        profile_data: dict[str, Any] = {"profiles": []}
        profile_errors: list[str] = []
        profiled_papers = main_papers
        if main_papers:
            try:
                profile_data = _run_branch_json_stage(
                    stage=f"profile:{task.branch_id}",
                    agent=profiler_agent,
                    instruction="Profile papers for this branch as PaperCard objects.",
                    payload={
                        "topic": state.topic,
                        "scope": state.scope,
                        "branch": task.to_dict(),
                        "papers": main_papers,
                    },
                    validator=lambda value: _require_list_keys(
                        value,
                        ["profiles"],
                        label="profile output",
                    ),
                    max_parse_retries=self.max_parse_retries,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    rollout_logger=rollout_logger,
                )
                profiles = [
                    _annotate_branch_paper(profile, task)
                    for profile in profile_data.get("profiles") or []
                ]
                profile_data["profiles"] = profiles
                profiled_papers = merge_paper_records([*main_papers, *profiles])
            except Exception as exc:
                profile_errors.append(str(exc))

        if not main_papers:
            status = "empty"
        elif profile_errors:
            status = "partial"
        else:
            status = "success"
        return {
            "branch_index": task.branch_index,
            "branch_id": task.branch_id,
            "branch_name": task.name,
            "branch_description": task.description,
            "importance": task.importance,
            "role": task.role,
            "target_ratio": task.target_ratio,
            "search_depth": task.search_depth,
            "search_iterations": task.search_iterations,
            "status": status,
            "search_agent": search_agent.name,
            "profile_agent": profiler_agent.name,
            "target_papers": task.target_papers,
            "search_queries": task.search_queries,
            "search_result": search_data,
            "profile_result": profile_data,
            "papers": profiled_papers,
            "survey_papers": survey_papers,
            "profiles": profile_data.get("profiles") or [],
            "raw_paper_count": len(raw_papers),
            "paper_count": len(profiled_papers),
            "survey_count": len(survey_papers),
            "profile_count": len(profile_data.get("profiles") or []),
            "errors": profile_errors,
        }

    def _run_branch_tasks_search_and_profile(
        self,
        state: GraphSurveyState,
        *,
        tasks: list["BranchTask"],
        target_papers: int,
        max_branch_workers: int | None,
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
        stage: str,
        replace: bool = False,
        require_papers: bool = False,
    ) -> list[dict[str, Any]]:
        if not tasks:
            return []
        worker_count = min(max(1, max_branch_workers or self.max_branch_workers), len(tasks))
        state.add_event(
            "search",
            f"Starting {stage} branch search/profile tasks.",
            data={
                "branch_count": len(tasks),
                "max_branch_workers": worker_count,
                "target_papers": target_papers,
            },
        )
        if rollout_logger:
            rollout_logger.log_stage_input(
                stage=stage,
                agent=None,
                payload={
                    "topic": state.topic,
                    "scope": state.scope,
                    "target_papers": target_papers,
                    "max_branch_workers": worker_count,
                    "branch_tasks": tasks,
                    "replace": replace,
                },
            )

        results: list[dict[str, Any]] = []
        if worker_count == 1:
            for task in tasks:
                results.append(
                    self._run_one_branch_search_profile(
                        state,
                        task=task,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        rollout_logger=rollout_logger,
                    ),
                )
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = {
                    executor.submit(
                        self._run_one_branch_search_profile,
                        state,
                        task=task,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        rollout_logger=rollout_logger,
                    ): task
                    for task in tasks
                }
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        results.append(future.result())
                    except Exception as exc:
                        results.append(_branch_error_result(task, str(exc)))

        results.sort(key=lambda item: item.get("branch_index", 0))
        state.branch_results = results if replace else [*state.branch_results, *results]
        self._apply_branch_results(state)

        for result in results:
            status = str(result.get("status") or "unknown")
            state.add_event(
                "search",
                f"{stage} branch {result.get('branch_id')} finished with status={status}.",
                level="warning" if status in {"error", "partial", "empty"} else "info",
                agent=str(result.get("search_agent") or ""),
                data={
                    "branch_name": result.get("branch_name"),
                    "paper_count": result.get("paper_count", 0),
                    "survey_count": result.get("survey_count", 0),
                    "profile_count": result.get("profile_count", 0),
                    "errors": result.get("errors") or [],
                },
            )
        if require_papers and not state.papers:
            raise ValueError(f"{stage} did not return any main papers.")
        state.add_event(
            "dedupe",
            f"Aggregated {stage} branch results.",
            data={
                "branch_result_count": len(state.branch_results),
                "paper_count": len(state.papers),
                "survey_count": len(state.survey_papers),
                "profile_count": len(state.profiles),
            },
        )
        if rollout_logger:
            rollout_logger.log_stage_output(
                stage=stage,
                agent=None,
                output={
                    "new_branch_results": results,
                    "branch_results": state.branch_results,
                    "papers": state.papers,
                    "survey_papers": state.survey_papers,
                    "profiles": state.profiles,
                },
            )
        return results

    def _apply_branch_results(self, state: GraphSurveyState) -> dict[str, Any]:
        aggregate = aggregate_branch_results(state.branch_results)
        state.search_results = aggregate["search_results"]
        state.papers = aggregate["papers"]
        state.survey_papers = aggregate["survey_papers"]
        state.profiles = aggregate["profiles"]
        return aggregate

    def _run_coverage_gate(
        self,
        state: GraphSurveyState,
        *,
        target_papers: int,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        report = build_coverage_report(
            plan=state.plan,
            discovery=state.discovery,
            papers=state.papers,
            survey_papers=state.survey_papers,
            branch_results=state.branch_results,
            target_papers=target_papers,
            min_papers_per_branch=self.coverage_min_papers_per_branch,
        )
        if not coverage_passed(report):
            report["notes"].append("Coverage gate is diagnostic only; no supplemental searches were run.")
        state.coverage_report = report
        state.add_event(
            "coverage",
            "Checked paper coverage before relation extraction.",
            level="info" if coverage_passed(report) else "warning",
            data={
                "status": report["status"],
                "issue_count": len(report.get("issues") or []),
                "missing_must_have_count": len(report.get("missing_must_have") or []),
            },
        )
        if rollout_logger:
            rollout_logger.log_stage_output(stage="coverage", agent=None, output=report)

    def _make_branch_search_agent(self, task: "BranchTask") -> LiteratureSearchAgent:
        llm = getattr(self.search_agent, "llm", None) or self.llm
        max_tool_calls = 4 if task.search_depth == "deep" else 2
        return LiteratureSearchAgent(
            llm=_require_llm(llm, f"literature_search:{task.branch_id}"),
            name=f"literature_search:{task.branch_id}",
            tools=self.search_agent.tools.list(),
            max_tool_rounds=task.search_iterations,
            max_tool_calls=max_tool_calls,
        )

    def _make_branch_profiler_agent(self, branch_id: str) -> PaperProfilerAgent:
        llm = getattr(self.profiler_agent, "llm", None) or self.llm
        return PaperProfilerAgent(
            llm=_require_llm(llm, f"paper_profiler:{branch_id}"),
            name=f"paper_profiler:{branch_id}",
        )

    def _run_relation(
        self,
        state: GraphSurveyState,
        *,
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        data = self._run_json_stage(
            state,
            stage="relation",
            agent=self.relation_agent,
            instruction="Extract evidence-grounded relation edges.",
            payload={
                "topic": state.topic,
                "plan_context": _slim_plan_context(state.plan),
                "branch_metadata": build_branch_metadata(state.plan, state.branch_results),
                "relation_inputs": build_relation_inputs(state.papers),
                "existing_edges": state.edges,
            },
            validator=lambda value: _require_list_keys(value, ["edges"], label="relation output"),
            max_tokens=max_tokens,
            temperature=temperature,
            rollout_logger=rollout_logger,
        )
        state.edges = data.get("edges") or []

    def _run_graph_build(
        self,
        state: GraphSurveyState,
        *,
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        data = self._run_json_stage(
            state,
            stage="graph",
            agent=self.graph_builder_agent,
            instruction="Build a clean ResearchGraph.",
            payload={
                "topic": state.topic,
                "scope": state.scope,
                "papers": state.papers,
                "edges": state.edges,
                "survey_papers": state.survey_papers,
            },
            validator=lambda value: _require_list_keys(
                value,
                ["papers", "nodes", "edges"],
                label="graph output",
            ),
            max_tokens=max_tokens,
            temperature=temperature,
            rollout_logger=rollout_logger,
        )
        data = _remove_survey_nodes_from_graph(data, state.survey_papers)
        state.graph = data

    def _run_verify(
        self,
        state: GraphSurveyState,
        *,
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        data = self._run_json_stage(
            state,
            stage="verify",
            agent=self.verifier_agent,
            instruction="Verify a ResearchGraph.",
            payload={
                "topic": state.topic,
                "graph": state.graph,
                "coverage_report": state.coverage_report,
            },
            validator=_validate_verification,
            max_tokens=max_tokens,
            temperature=temperature,
            rollout_logger=rollout_logger,
        )
        state.verification = data
        state.verification_history.append(data)

    def _run_graph_patch(
        self,
        state: GraphSurveyState,
        *,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        suggestions = []
        if isinstance(state.verification, dict):
            suggestions = [
                item
                for item in state.verification.get("patch_suggestions") or []
                if isinstance(item, dict)
            ]
        if rollout_logger:
            rollout_logger.log_stage_input(
                stage="graph_patch",
                agent=None,
                payload={"patch_suggestions": suggestions},
            )
        patched_graph, result = apply_graph_patch(state.graph, suggestions)
        state.graph_patch = result
        state.graph_patch_ops = list(result.get("applied") or [])
        if patched_graph is not None:
            state.graph = patched_graph
            state.edges = [
                edge
                for edge in patched_graph.get("edges") or []
                if isinstance(edge, dict)
            ]
        state.add_event(
            "graph_patch",
            "Applied verifier graph patch suggestions.",
            level="info" if result.get("status") in {"applied", "not_needed"} else "warning",
            data={
                "status": result.get("status"),
                "applied": len(result.get("applied") or []),
                "skipped": len(result.get("skipped") or []),
            },
        )
        if rollout_logger:
            rollout_logger.log_stage_output(stage="graph_patch", agent=None, output=result)

    def _run_diagram(
        self,
        state: GraphSurveyState,
        *,
        diagram_format: str,
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
    ) -> None:
        data = self._run_json_stage(
            state,
            stage="diagram",
            agent=self.diagram_agent,
            instruction="Render a ResearchGraph as a diagram.",
            payload={"format": diagram_format, "graph": state.graph},
            validator=lambda value: _validate_diagram(value, diagram_format),
            max_tokens=max_tokens,
            temperature=temperature,
            rollout_logger=rollout_logger,
        )
        if diagram_format == "mermaid" and isinstance(data.get("mermaid"), str):
            original = data["mermaid"]
            data["mermaid"] = sanitize_mermaid(original)
            if data["mermaid"] != original:
                notes = data.setdefault("notes", [])
                if isinstance(notes, list):
                    notes.append("Mermaid syntax was normalized for safer rendering.")
                state.add_event(
                    "diagram",
                    "Normalized Mermaid syntax.",
                    agent=self.diagram_agent.name,
                )
        state.diagram = data

    def _run_json_stage(
        self,
        state: GraphSurveyState,
        *,
        stage: str,
        agent: Any,
        instruction: str,
        payload: Any,
        validator: Any,
        max_tokens: int | None,
        temperature: float | None,
        rollout_logger: RolloutLogger | None,
    ) -> dict[str, Any]:
        state.add_event(stage, "Starting stage.", agent=agent.name)
        if rollout_logger:
            rollout_logger.log_stage_input(stage=stage, agent=agent.name, payload=payload)
        result = run_agent_json(
            agent,
            _prompt(instruction, payload),
            validator=validator,
            max_parse_retries=self.max_parse_retries,
            max_tokens=max_tokens,
            temperature=temperature,
            rollout_logger=rollout_logger,
            rollout_stage=stage,
        )
        if not isinstance(result.data, dict):
            raise JsonValidationError(f"{stage} output must be a JSON object.")
        state.add_event(
            stage,
            "Finished stage.",
            agent=agent.name,
            data={"attempts": result.attempts, "repaired": result.repaired},
        )
        if rollout_logger:
            rollout_logger.log_stage_output(stage=stage, agent=agent.name, output=result.data)
        return result.data

    def _finalize_status(self, state: GraphSurveyState) -> None:
        verification_status = ""
        if state.verification:
            verification_status = str(state.verification.get("status") or "").lower()
        if verification_status == "success":
            state.mark_success()
        else:
            state.mark_partial(f"Verification status is {verification_status or 'unknown'}.")


def _prompt(instruction: str, payload: Any) -> str:
    return f"{instruction}\n\nInput:\n{_json_text(payload)}"


def _json_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def _limit_plan_branches(plan: dict[str, Any], max_branches: int) -> dict[str, Any]:
    if max_branches < 1:
        max_branches = 1
    branches = [branch for branch in plan.get("branches") or [] if isinstance(branch, dict)]
    if len(branches) <= max_branches:
        return plan
    limited = dict(plan)
    kept_branches = branches[:max_branches]
    kept_ids = {
        str(branch.get("branch_id") or branch.get("id") or "").strip()
        for branch in kept_branches
        if str(branch.get("branch_id") or branch.get("id") or "").strip()
    }
    limited["branches"] = kept_branches
    limited["search_queries"] = [
        query
        for query in plan.get("search_queries") or []
        if isinstance(query, dict)
        and str(query.get("branch_id") or "").strip() in kept_ids
    ]
    return limited



@dataclass(slots=True)
class BranchTask:
    branch_index: int
    branch_id: str
    name: str
    description: str = ""
    importance: float = 0.5
    role: str = "major_branch"
    target_ratio: float | None = None
    search_depth: str = "quick"
    search_iterations: int = 1
    seed_terms: list[str] = field(default_factory=list)
    must_have_papers: list[str] = field(default_factory=list)
    search_queries: list[dict[str, Any]] = field(default_factory=list)
    target_papers: int = 8
    retry_reason: str | None = None
    missing_items: list[str] = field(default_factory=list)
    coverage_attempt: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _branch_tasks_from_mappings(values: list[dict[str, Any]]) -> list[BranchTask]:
    tasks = []
    for index, value in enumerate(values):
        branch_id = str(value.get("branch_id") or value.get("id") or f"supplemental_{index + 1:03d}").strip()
        name = str(value.get("name") or value.get("branch_name") or branch_id).strip()
        target = value.get("target_papers")
        try:
            target_papers = int(target)
        except (TypeError, ValueError):
            target_papers = 6
        importance = _coerce_importance(value.get("importance"), default=0.5)
        search_depth = _coerce_search_depth(
            value.get("search_depth"),
            importance=importance,
            legacy_iterations=value.get("search_iterations") or value.get("iterations"),
        )
        search_iterations = _search_iterations_for_depth(search_depth)
        try:
            branch_index = int(value.get("branch_index") if value.get("branch_index") is not None else index)
        except (TypeError, ValueError):
            branch_index = index
        tasks.append(
            BranchTask(
                branch_index=branch_index,
                branch_id=branch_id,
                name=name or branch_id,
                description=str(value.get("description") or "").strip(),
                importance=importance,
                role=_coerce_branch_role(value.get("role")),
                target_ratio=_coerce_optional_ratio(value.get("target_ratio")),
                search_depth=search_depth,
                search_iterations=search_iterations,
                seed_terms=_coerce_string_list(value.get("seed_terms")),
                must_have_papers=_coerce_anchor_papers(value),
                search_queries=[
                    dict(query)
                    for query in value.get("search_queries") or []
                    if isinstance(query, dict)
                ],
                target_papers=max(1, target_papers),
                retry_reason=str(value.get("retry_reason") or "").strip() or None,
                missing_items=_coerce_string_list(value.get("missing_items")),
                coverage_attempt=value.get("coverage_attempt"),
            ),
        )
    return tasks


def build_branch_tasks(plan: dict[str, Any] | None, target_papers: int) -> list[BranchTask]:
    """Build branch-local search tasks from a planning output."""

    plan = plan if isinstance(plan, dict) else {}
    raw_branches = [
        branch
        for branch in plan.get("branches") or []
        if isinstance(branch, dict)
    ]
    branches = _normalize_plan_branches(raw_branches)
    if not branches:
        branches = [
            {
                "branch_index": 0,
                "branch_id": "main",
                "name": str(plan.get("topic") or "main"),
                "description": str(plan.get("scope") or "General literature branch."),
                "importance": 1.0,
                "role": "backbone",
                "target_ratio": 1.0,
                "search_depth": "deep",
                "search_iterations": 2,
                "seed_terms": _coerce_string_list(plan.get("seed_terms")),
                "anchor_papers": [],
                "must_have_papers": [],
            },
        ]

    queries_by_branch = _assign_queries_to_branches(
        plan.get("search_queries") or [],
        branches,
    )
    targets_by_branch = _allocate_branch_targets(branches, target_papers)
    tasks: list[BranchTask] = []
    for branch in branches:
        branch_id = branch["branch_id"]
        search_depth = branch["search_depth"]
        search_iterations = branch["search_iterations"]
        search_queries = queries_by_branch.get(branch_id) or [
            _fallback_branch_query(branch),
        ]
        search_queries = search_queries[: max(1, search_iterations)]
        tasks.append(
            BranchTask(
                branch_index=branch["branch_index"],
                branch_id=branch_id,
                name=branch["name"],
                description=branch["description"],
                importance=branch["importance"],
                role=branch["role"],
                target_ratio=branch["target_ratio"],
                search_depth=search_depth,
                search_iterations=search_iterations,
                seed_terms=branch["seed_terms"],
                must_have_papers=branch["must_have_papers"],
                search_queries=search_queries,
                target_papers=targets_by_branch.get(branch_id, 3),
            ),
        )
    return tasks


def aggregate_branch_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    search_results: list[dict[str, Any]] = []
    all_papers: list[dict[str, Any]] = []
    all_survey_papers: list[dict[str, Any]] = []
    all_profiles: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for result in results:
        branch_id = result.get("branch_id")
        branch_name = result.get("branch_name")
        search_result = dict(result.get("search_result") or {})
        search_result["branch_id"] = branch_id
        search_result["branch_name"] = branch_name
        search_result["status"] = result.get("status")
        search_result["errors"] = result.get("errors") or []
        search_results.append(search_result)
        all_papers.extend(result.get("papers") or [])
        all_survey_papers.extend(result.get("survey_papers") or [])
        all_profiles.extend(result.get("profiles") or [])
        for error in result.get("errors") or []:
            errors.append(
                {
                    "branch_id": branch_id,
                    "branch_name": branch_name,
                    "error": error,
                },
            )

    deduped_papers = dedupe_papers(all_papers)
    main_papers, survey_from_papers = split_survey_papers(deduped_papers)
    survey_papers = dedupe_papers([*all_survey_papers, *survey_from_papers])
    profiles = dedupe_papers(all_profiles)
    return {
        "search_results": search_results,
        "papers": main_papers,
        "survey_papers": survey_papers,
        "profiles": profiles,
        "errors": errors,
    }


def _run_branch_json_stage(
    *,
    stage: str,
    agent: Any,
    instruction: str,
    payload: Any,
    validator: Any,
    max_parse_retries: int,
    max_tokens: int | None,
    temperature: float | None,
    rollout_logger: RolloutLogger | None,
) -> dict[str, Any]:
    if rollout_logger:
        rollout_logger.log_stage_input(stage=stage, agent=agent.name, payload=payload)
    result = run_agent_json(
        agent,
        _prompt(instruction, payload),
        validator=validator,
        max_parse_retries=max_parse_retries,
        max_tokens=max_tokens,
        temperature=temperature,
        rollout_logger=rollout_logger,
        rollout_stage=stage,
    )
    if not isinstance(result.data, dict):
        raise JsonValidationError(f"{stage} output must be a JSON object.")
    if rollout_logger:
        rollout_logger.log_stage_output(stage=stage, agent=agent.name, output=result.data)
    return result.data


def _normalize_plan_branches(raw_branches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    branches: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for index, raw in enumerate(raw_branches):
        branch_id = _safe_branch_id(raw.get("branch_id") or raw.get("id"), index, used_ids)
        used_ids.add(branch_id)
        name = str(raw.get("name") or branch_id).strip() or branch_id
        importance = _coerce_importance(raw.get("importance"), default=0.5)
        search_depth = _coerce_search_depth(
            raw.get("search_depth"),
            importance=importance,
            legacy_iterations=raw.get("search_iterations") or raw.get("iterations"),
        )
        branches.append(
            {
                "branch_index": index,
                "branch_id": branch_id,
                "name": name,
                "description": str(raw.get("description") or "").strip(),
                "importance": importance,
                "role": _coerce_branch_role(raw.get("role")),
                "target_ratio": _coerce_optional_ratio(raw.get("target_ratio")),
                "search_depth": search_depth,
                "search_iterations": _search_iterations_for_depth(search_depth),
                "seed_terms": _coerce_string_list(raw.get("seed_terms")),
                "anchor_papers": _coerce_anchor_papers(raw),
                "must_have_papers": _coerce_anchor_papers(raw),
            },
        )
    return branches


def _allocate_branch_targets(branches: list[dict[str, Any]], target_papers: int) -> dict[str, int]:
    if not branches:
        return {}
    total_target = max(1, int(target_papers or 1))
    if len(branches) == 1:
        return {branches[0]["branch_id"]: max(3, min(8, total_target))}

    base = 2
    max_per_branch = max(5, min(10, math.ceil(total_target * 0.4)))
    ratios = _branch_target_ratios(branches)
    available = max(0, total_target - base * len(branches))
    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for branch in branches:
        branch_id = branch["branch_id"]
        exact = base + available * ratios.get(branch_id, 0.0)
        allocation = max(base, min(max_per_branch, int(math.floor(exact))))
        allocations[branch_id] = allocation
        remainders.append((exact - allocation, branch_id))

    while sum(allocations.values()) < total_target:
        changed = False
        for _, branch_id in sorted(remainders, reverse=True):
            if allocations[branch_id] >= max_per_branch:
                continue
            allocations[branch_id] += 1
            changed = True
            if sum(allocations.values()) >= total_target:
                break
        if not changed:
            break

    return allocations


def _branch_target_ratios(branches: list[dict[str, Any]]) -> dict[str, float]:
    explicit = {
        branch["branch_id"]: ratio
        for branch in branches
        if (ratio := _coerce_optional_ratio(branch.get("target_ratio"))) is not None
    }
    if explicit and sum(explicit.values()) > 0:
        default_pool = max(0.0, 1.0 - sum(explicit.values()))
        missing = [branch for branch in branches if branch["branch_id"] not in explicit]
        missing_weight = sum(_coerce_importance(branch.get("importance"), default=0.5) for branch in missing)
        ratios = dict(explicit)
        for branch in missing:
            if missing_weight > 0 and default_pool > 0:
                ratios[branch["branch_id"]] = (
                    default_pool
                    * _coerce_importance(branch.get("importance"), default=0.5)
                    / missing_weight
                )
            else:
                ratios[branch["branch_id"]] = 0.0
        total = sum(ratios.values()) or 1.0
        return {branch_id: value / total for branch_id, value in ratios.items()}

    weights = {
        branch["branch_id"]: _coerce_importance(branch.get("importance"), default=0.5)
        for branch in branches
    }
    total_weight = sum(weights.values()) or 1.0
    return {branch_id: value / total_weight for branch_id, value in weights.items()}


def _coerce_importance(value: Any, *, default: float) -> float:
    try:
        importance = float(value)
    except (TypeError, ValueError):
        importance = default
    return max(0.1, min(1.0, importance))


def _coerce_optional_ratio(value: Any) -> float | None:
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        return None
    if ratio <= 0:
        return None
    return min(1.0, ratio)


def _coerce_search_depth(
    value: Any,
    *,
    importance: float,
    legacy_iterations: Any = None,
) -> str:
    text = str(value or "").strip().lower()
    if text in {"quick", "deep"}:
        return text
    if text in {"basic", "shallow", "fast", "light"}:
        return "quick"
    if text in {"advanced", "full", "thorough", "extended"}:
        return "deep"
    try:
        iterations = int(legacy_iterations)
    except (TypeError, ValueError):
        iterations = 0
    if iterations >= 2:
        return "deep"
    if iterations == 1:
        return "quick"
    return "deep" if importance >= 0.8 else "quick"


def _search_iterations_for_depth(search_depth: str) -> int:
    return 3 if search_depth == "deep" else 1


def _coerce_branch_role(value: Any) -> str:
    role = str(value or "").strip() or "major_branch"
    return re.sub(r"[^A-Za-z0-9_.:-]+", "_", role)


def _safe_branch_id(value: Any, index: int, used_ids: set[str]) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^A-Za-z0-9_.:-]+", "", text)
    branch_id = text or f"branch_{index + 1:03d}"
    if branch_id not in used_ids:
        return branch_id
    suffix = 2
    while f"{branch_id}_{suffix}" in used_ids:
        suffix += 1
    return f"{branch_id}_{suffix}"


def _assign_queries_to_branches(
    raw_queries: Any,
    branches: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    branch_ids = {branch["branch_id"] for branch in branches}
    assigned: dict[str, list[dict[str, Any]]] = {branch["branch_id"]: [] for branch in branches}
    queries = [query for query in raw_queries if isinstance(query, dict)]
    for query in queries:
        normalized_query = dict(query)
        branch_id = str(normalized_query.get("branch_id") or "").strip()
        if branch_id in branch_ids:
            assigned[branch_id].append(normalized_query)
            continue
        if len(branches) == 1:
            normalized_query["branch_id"] = branches[0]["branch_id"]
            assigned[branches[0]["branch_id"]].append(normalized_query)
            continue
        matched_branches = [
            branch
            for branch in branches
            if _query_matches_branch(normalized_query, branch)
        ]
        for branch in matched_branches or branches:
            branch_query = dict(normalized_query)
            branch_query["branch_id"] = branch["branch_id"]
            assigned[branch["branch_id"]].append(branch_query)
    return assigned


def _query_matches_branch(query: dict[str, Any], branch: dict[str, Any]) -> bool:
    haystack = " ".join(
        str(value)
        for value in (
            query.get("query"),
            query.get("purpose"),
            query.get("filter"),
            query.get("categories"),
        )
        if value
    ).lower()
    needles = [branch.get("name"), *branch.get("seed_terms", [])]
    return any(
        needle and str(needle).lower() in haystack
        for needle in needles
    )


def _fallback_branch_query(branch: dict[str, Any]) -> dict[str, Any]:
    terms = [branch["name"], *branch.get("seed_terms", [])]
    query = " ".join(term for term in terms if term).strip() or branch["branch_id"]
    return {
        "branch_id": branch["branch_id"],
        "source": "openalex",
        "query": query,
        "categories": [],
        "filter": "type:article",
        "date_from": None,
        "date_to": None,
        "purpose": "Fallback branch query synthesized from branch name and seed terms.",
    }


def _slim_plan_context(plan: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(plan, dict):
        return {}
    return {
        "topic": plan.get("topic"),
        "scope": plan.get("scope"),
        "time_window": plan.get("time_window"),
        "seed_terms": plan.get("seed_terms") or [],
        "expected_graph_focus": plan.get("expected_graph_focus") or [],
        "open_questions": plan.get("open_questions") or [],
    }


def build_branch_metadata(
    plan: dict[str, Any] | None,
    branch_results: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    plan = plan if isinstance(plan, dict) else {}
    branches = _normalize_plan_branches(
        [branch for branch in plan.get("branches") or [] if isinstance(branch, dict)],
    )
    if not branches:
        branches = [
            {
                "branch_index": 0,
                "branch_id": "main",
                "name": str(plan.get("topic") or "main"),
                "description": str(plan.get("scope") or "General literature branch."),
                "importance": 1.0,
                "role": "backbone",
                "target_ratio": 1.0,
                "search_depth": "deep",
                "search_iterations": 2,
                "seed_terms": _coerce_string_list(plan.get("seed_terms")),
                "anchor_papers": [],
                "must_have_papers": [],
            },
        ]
    results_by_branch = {
        str(result.get("branch_id")): result
        for result in branch_results or []
        if isinstance(result, dict) and result.get("branch_id")
    }
    metadata = []
    for branch in branches:
        result = results_by_branch.get(branch["branch_id"], {})
        metadata.append(
            {
                "branch_index": branch["branch_index"],
                "branch_id": branch["branch_id"],
                "name": branch["name"],
                "description": branch["description"],
                "importance": branch["importance"],
                "role": branch["role"],
                "target_ratio": branch["target_ratio"],
                "search_depth": branch["search_depth"],
                "search_iterations": branch["search_iterations"],
                "seed_terms": branch["seed_terms"],
                "anchor_papers": branch["anchor_papers"],
                "target_papers": result.get("target_papers"),
                "paper_count": result.get("paper_count"),
                "status": result.get("status"),
            },
        )
    return metadata


def _annotate_branch_paper(paper: dict[str, Any], task: BranchTask) -> dict[str, Any]:
    annotated = dict(paper)
    annotated["branch_ids"] = _dedupe_text_list(
        [*(_coerce_string_list(annotated.get("branch_ids"))), task.branch_id],
    )
    annotated["branch_names"] = _dedupe_text_list(
        [*(_coerce_string_list(annotated.get("branch_names"))), task.name],
    )
    extra = dict(annotated.get("extra") or {})
    relevance = extra.get("branch_relevance")
    if not isinstance(relevance, dict):
        relevance = {}
    relevance.setdefault(
        task.branch_id,
        {
            "branch_name": task.name,
            "importance": task.importance,
            "role": task.role,
            "search_depth": task.search_depth,
            "reason": "Returned by the branch-local search pipeline.",
        },
    )
    extra["branch_relevance"] = relevance
    annotated["extra"] = extra
    return annotated


def _branch_error_result(
    task: BranchTask,
    error: str,
    *,
    search_agent: str | None = None,
) -> dict[str, Any]:
    return {
        "branch_index": task.branch_index,
        "branch_id": task.branch_id,
        "branch_name": task.name,
        "branch_description": task.description,
        "importance": task.importance,
        "role": task.role,
        "target_ratio": task.target_ratio,
        "search_depth": task.search_depth,
        "search_iterations": task.search_iterations,
        "status": "error",
        "search_agent": search_agent or f"literature_search:{task.branch_id}",
        "profile_agent": f"paper_profiler:{task.branch_id}",
        "target_papers": task.target_papers,
        "search_queries": task.search_queries,
        "search_result": {"papers": [], "search_log": [], "missing_branches": [task.name]},
        "profile_result": {"profiles": []},
        "papers": [],
        "survey_papers": [],
        "profiles": [],
        "raw_paper_count": 0,
        "paper_count": 0,
        "survey_count": 0,
        "profile_count": 0,
        "errors": [error],
    }


def _coerce_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    return [str(item).strip() for item in items if str(item).strip()]


def _coerce_anchor_papers(value: dict[str, Any]) -> list[str]:
    anchors: list[str] = []
    for key in ("anchor_papers", "suggested_anchor_papers", "must_have_papers"):
        anchors.extend(_coerce_string_list(value.get(key)))
    return _dedupe_text_list(anchors)


def _dedupe_text_list(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        key = value.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


SURVEY_TITLE_PATTERN = re.compile(
    r"\b("
    r"survey|review|overview|taxonomy|taxonomic|benchmark|benchmarks|"
    r"systematic\s+review|literature\s+review|state[- ]of[- ]the[- ]art|"
    r"meta[- ]analysis"
    r")\b",
    re.IGNORECASE,
)
SURVEY_TYPE_VALUES = {"review", "survey", "book-chapter"}


def split_survey_papers(papers: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    main_papers: list[dict[str, Any]] = []
    survey_papers: list[dict[str, Any]] = []
    for paper in papers:
        if is_survey_paper(paper):
            survey_papers.append(paper)
        else:
            main_papers.append(paper)
    return main_papers, survey_papers


def is_survey_paper(paper: dict[str, Any]) -> bool:
    title = str(paper.get("title") or "")
    publication_type = str(paper.get("publication_type") or "").strip().lower()
    publication_types = [
        str(value).strip().lower()
        for value in paper.get("publication_types") or []
        if str(value).strip()
    ]
    categories = " ".join(str(value) for value in paper.get("categories") or [])
    keywords = " ".join(str(value) for value in paper.get("keywords") or [])
    if publication_type in SURVEY_TYPE_VALUES or any(value in SURVEY_TYPE_VALUES for value in publication_types):
        return True
    searchable_text = " ".join([title, publication_type, *publication_types, categories, keywords])
    return bool(SURVEY_TITLE_PATTERN.search(searchable_text))


def _remove_survey_nodes_from_graph(
    graph: dict[str, Any],
    survey_papers: list[dict[str, Any]],
) -> dict[str, Any]:
    if not survey_papers:
        return graph
    survey_ids = _survey_identifiers(survey_papers)
    nodes = graph.get("nodes") or []
    kept_nodes = [
        node
        for node in nodes
        if not _node_matches_survey(node, survey_ids)
    ]
    removed_node_ids = {
        str(node.get("node_id") or "")
        for node in nodes
        if isinstance(node, dict) and _node_matches_survey(node, survey_ids)
    }
    graph["nodes"] = kept_nodes
    graph["papers"] = [
        paper
        for paper in graph.get("papers") or []
        if not _paper_matches_survey(paper, survey_ids)
    ]
    graph["edges"] = [
        edge
        for edge in graph.get("edges") or []
        if not isinstance(edge, dict)
        or (
            str(edge.get("source") or "") not in removed_node_ids
            and str(edge.get("target") or "") not in removed_node_ids
            and not _edge_endpoint_matches_survey(edge, survey_ids)
        )
    ]
    extra = graph.setdefault("extra", {})
    if isinstance(extra, dict):
        _remove_node_ids_from_extra(extra, removed_node_ids)
        extra["surveys"] = [
            {
                "paper_id": paper.get("paper_id"),
                "title": paper.get("title"),
                "year": paper.get("year"),
                "url": paper.get("url"),
                "citation_count": paper.get("citation_count"),
            }
            for paper in survey_papers
            if isinstance(paper, dict)
        ]
    return graph


def _remove_node_ids_from_extra(extra: dict[str, Any], removed_node_ids: set[str]) -> None:
    if not removed_node_ids:
        return
    for key in ("branches", "timeline"):
        items = extra.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("node_ids"), list):
                item["node_ids"] = [
                    node_id
                    for node_id in item["node_ids"]
                    if str(node_id) not in removed_node_ids
                ]


def _survey_identifiers(survey_papers: list[dict[str, Any]]) -> set[str]:
    identifiers: set[str] = set()
    for paper in survey_papers:
        if not isinstance(paper, dict):
            value = str(paper or "").strip()
            if value:
                identifiers.add(_identifier_key(value))
                identifiers.add(_identifier_key(f"paper:{value}"))
            continue
        for key in (
            "paper_id",
            "title",
            "doi",
            "arxiv_id",
            "openalex_id",
            "semantic_scholar_id",
        ):
            value = paper.get(key)
            if value:
                identifiers.add(_identifier_key(value))
                if key == "paper_id":
                    identifiers.add(_identifier_key(f"paper:{value}"))
    return identifiers


def _node_matches_survey(node: Any, survey_ids: set[str]) -> bool:
    if not isinstance(node, dict):
        value = str(node or "").strip()
        return bool(value and _identifier_key(value) in survey_ids)
    values = [node.get("node_id"), node.get("paper_id"), node.get("label")]
    values.extend(node.get("aliases") or [])
    return any(_identifier_key(value) in survey_ids for value in values if value)


def _paper_matches_survey(paper: Any, survey_ids: set[str]) -> bool:
    if not isinstance(paper, dict):
        value = str(paper or "").strip()
        return bool(
            value
            and (
                _identifier_key(value) in survey_ids
                or _identifier_key(f"paper:{value}") in survey_ids
            )
        )
    return any(
        _identifier_key(paper.get(key)) in survey_ids
        for key in ("paper_id", "title", "doi", "arxiv_id", "openalex_id", "semantic_scholar_id")
        if paper.get(key)
    )


def _edge_endpoint_matches_survey(edge: Any, survey_ids: set[str]) -> bool:
    if not isinstance(edge, dict):
        return False
    return any(
        _identifier_key(edge.get(key)) in survey_ids
        for key in ("source", "target")
        if edge.get(key)
    )


def _identifier_key(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def build_relation_inputs(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_slim_relation_paper(paper) for paper in papers]


def _slim_relation_paper(paper: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_id": paper.get("paper_id"),
        "title": paper.get("title"),
        "short_name": paper.get("short_name"),
        "year": paper.get("year"),
        "source": paper.get("source"),
        "venue": paper.get("venue"),
        "doi": paper.get("doi"),
        "arxiv_id": paper.get("arxiv_id"),
        "openalex_id": paper.get("openalex_id"),
        "semantic_scholar_id": paper.get("semantic_scholar_id"),
        "citation_count": paper.get("citation_count"),
        "reference_count": paper.get("reference_count"),
        "influential_citation_count": paper.get("influential_citation_count"),
        "branch_ids": _limited_list(paper.get("branch_ids"), 6),
        "branch_names": _limited_list(paper.get("branch_names"), 6),
        "categories": _limited_list(paper.get("categories"), 8),
        "keywords": _limited_list(paper.get("keywords"), 8),
        "problem": paper.get("problem"),
        "method": paper.get("method"),
        "core_contribution": paper.get("core_contribution"),
        "limitations": paper.get("limitations"),
        "abstract_snippet": _truncate_text(
            paper.get("abstract") or paper.get("summary") or "",
            1200,
        ),
        "tldr": _truncate_text(paper.get("tldr") or "", 500),
        "referenced_works": _limited_list(paper.get("referenced_works"), 20),
        "related_works": _limited_list(paper.get("related_works"), 10),
        "citation_contexts": _limited_contexts(paper.get("citation_contexts"), 5),
        "url": paper.get("url"),
        "pdf_url": paper.get("pdf_url"),
    }


def _limited_list(value: Any, limit: int) -> list[Any]:
    if not isinstance(value, list):
        return []
    return value[:limit]


def _limited_contexts(value: Any, limit: int) -> list[Any]:
    if not isinstance(value, list):
        return []
    contexts = []
    for item in value[:limit]:
        if isinstance(item, str):
            contexts.append(_truncate_text(item, 500))
        elif isinstance(item, dict):
            contexts.append(
                {
                    key: _truncate_text(field, 500) if isinstance(field, str) else field
                    for key, field in item.items()
                    if key in {"text", "contexts", "intents", "is_influential", "paper_id", "title"}
                },
            )
    return contexts


def _truncate_text(value: Any, max_chars: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def _require_list_keys(value: Any, keys: list[str], *, label: str) -> None:
    require_keys(value, keys, label=label)
    for key in keys:
        if not isinstance(value[key], list):
            raise JsonValidationError(f"{label}.{key} must be a list.")


def _validate_diagram(value: Any, diagram_format: str) -> None:
    require_keys(value, ["format"], label="diagram output")
    if diagram_format == "mermaid":
        require_keys(value, ["mermaid"], label="diagram output")


def _validate_verification(value: Any) -> None:
    require_keys(value, ["status"], label="verification output")
    _require_list_keys(value, ["findings"], label="verification output")
    if "patch_suggestions" not in value:
        return
    if not isinstance(value["patch_suggestions"], list):
        raise JsonValidationError("verification output.patch_suggestions must be a list.")
    for index, suggestion in enumerate(value["patch_suggestions"]):
        if not isinstance(suggestion, dict):
            raise JsonValidationError(f"verification output.patch_suggestions[{index}] must be an object.")
        op = str(suggestion.get("op") or suggestion.get("operation") or "").strip()
        if op and op not in ALLOWED_PATCH_OPS:
            raise JsonValidationError(
                f"verification output.patch_suggestions[{index}].op is not allowed: {op}",
            )


def _validate_discovery(value: Any) -> None:
    require_keys(value, ["status"], label="discovery output")
    has_new_schema = any(
        key in value
        for key in ("survey_sources", "classic_hints", "frontier_hints", "must_check_leads")
    )
    if has_new_schema:
        _require_list_keys(
            value,
            ["survey_sources", "classic_hints", "frontier_hints", "must_check_leads"],
            label="discovery output",
        )
        if "web_search_queries" in value and not isinstance(value["web_search_queries"], list):
            raise JsonValidationError("discovery output.web_search_queries must be a list.")
        if "notes" in value and not isinstance(value["notes"], list):
            raise JsonValidationError("discovery output.notes must be a list.")
        return
    _require_list_keys(
        value,
        ["fresh_terms", "candidate_branches", "must_check_papers", "source_urls"],
        label="discovery output",
    )


def _skipped_discovery(reason: str) -> dict[str, Any]:
    return {
        "status": "skipped",
        "survey_sources": [],
        "classic_hints": [],
        "frontier_hints": [],
        "must_check_leads": [],
        "fresh_terms": [],
        "candidate_branches": [],
        "must_check_papers": [],
        "web_search_queries": [],
        "source_urls": [],
        "notes": [reason],
    }


def _require_llm(llm: LLMProvider | None, missing_agent: str) -> LLMProvider:
    if llm is None:
        raise ValueError(f"llm is required when {missing_agent} is not provided.")
    return llm
