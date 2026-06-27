import os
import sys
from pathlib import Path


if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from graph_survey_agents import GraphSurveyWorkflow, OpenAIProvider


def main() -> None:
    api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "Set DEEPSEEK_API_KEY or OPENAI_API_KEY before running the workflow.",
        )

    model = (
        os.environ.get("GRAPH_SURVEY_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or "deepseek-v4-pro"
    )
    base_url = (
        os.environ.get("DEEPSEEK_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or ("https://api.deepseek.com" if os.environ.get("DEEPSEEK_API_KEY") else None)
    )

    llm = OpenAIProvider(api_key=api_key, model=model, base_url=base_url)
    workflow = GraphSurveyWorkflow(llm=llm)
    topic = sys.argv[1] if len(sys.argv) > 1 else "large language model agents"
    scope = (
        sys.argv[2]
        if len(sys.argv) > 2
        else "focus on technical lineage and representative methods"
    )

    state = workflow.run(
        topic,
        scope=scope,
        target_papers=30,
        verbose=True,
        print_final_summary=True,
        record_rollout=True,
    )

    if state.diagram:
        print("\nDiagram:")
        print(state.diagram.get("mermaid") or state.diagram)


if __name__ == "__main__":
    main()
