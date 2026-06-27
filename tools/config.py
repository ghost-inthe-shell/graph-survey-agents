import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


_MISSING = object()
_EMPTY_STRING_IS_MISSING = {
    "openalex_api_key",
    "openalex_email",
    "semantic_scholar_api_key",
    "semantic_scholar_api_key_file",
    "tavily_api_key",
    "unpaywall_email",
}
DEFAULT_TAVILY_PREFERRED_DOMAINS = (
    "arxiv.org",
    "openreview.net",
    "paperswithcode.com",
    "github.com",
    "huggingface.co",
    "neurips.cc",
    "icml.cc",
    "iclr.cc",
    "cv-foundation.org",
    "thecvf.com",
    "aclanthology.org",
    "ai.meta.com",
    "research.google",
    "deepmind.google",
    "openai.com",
    "microsoft.com",
    "research.microsoft.com",
    "nvidia.com",
    "developer.nvidia.com",
    "machinelearning.apple.com",
)

DEFAULT_TOOL_CONFIG_PATHS = (
    Path.cwd() / "tool_config.local.json",
    Path.cwd() / "graph_survey_tools.local.json",
    Path(__file__).with_name("tool_config.local.json"),
)


@dataclass(frozen=True)
class ToolConfig:
    """Shared runtime config for literature tools.

    Secrets should live in a local JSON file or environment variables, not in
    source-controlled code.
    """

    user_agent: str = "graph-survey-agents/0.1"

    arxiv_timeout: int = 20
    arxiv_min_request_interval: float = 3.0

    openalex_api_key: str | None = None
    openalex_email: str | None = None
    openalex_timeout: int = 20
    openalex_min_request_interval: float = 0.2

    dblp_timeout: int = 20
    dblp_min_request_interval: float = 2.0

    semantic_scholar_api_key: str | None = None
    semantic_scholar_api_key_file: str | None = None
    semantic_scholar_base_url: str = "https://api.semanticscholar.org/graph/v1"
    semantic_scholar_auth_scheme: str = "x-api-key"
    semantic_scholar_timeout: int = 20
    semantic_scholar_min_request_interval: float = 1.0

    tavily_api_key: str | None = None
    tavily_timeout: int = 30
    tavily_min_request_interval: float = 1.0
    tavily_preferred_domains: tuple[str, ...] = DEFAULT_TAVILY_PREFERRED_DOMAINS
    tavily_exclude_domains: tuple[str, ...] = ()

    unpaywall_email: str | None = None
    paper_fetch_timeout: int = 30
    paper_fetch_min_request_interval: float = 1.0
    paper_fetch_max_bytes: int = 30_000_000
    paper_fetch_output_dir: str = "downloads/papers"

    @classmethod
    def from_env(cls) -> "ToolConfig":
        openalex_email = _first_env("OPENALEX_EMAIL", "OPENALEX_POLITE_EMAIL")
        return cls(
            user_agent=_env_str("GRAPH_SURVEY_USER_AGENT", cls.user_agent),
            arxiv_timeout=_env_int("GRAPH_SURVEY_ARXIV_TIMEOUT", cls.arxiv_timeout),
            arxiv_min_request_interval=_env_float(
                "GRAPH_SURVEY_ARXIV_MIN_INTERVAL",
                cls.arxiv_min_request_interval,
            ),
            openalex_api_key=_first_env("OPENALEX_API_KEY"),
            openalex_email=openalex_email,
            openalex_timeout=_env_int("GRAPH_SURVEY_OPENALEX_TIMEOUT", cls.openalex_timeout),
            openalex_min_request_interval=_env_float(
                "GRAPH_SURVEY_OPENALEX_MIN_INTERVAL",
                cls.openalex_min_request_interval,
            ),
            dblp_timeout=_env_int("GRAPH_SURVEY_DBLP_TIMEOUT", cls.dblp_timeout),
            dblp_min_request_interval=_env_float(
                "GRAPH_SURVEY_DBLP_MIN_INTERVAL",
                cls.dblp_min_request_interval,
            ),
            semantic_scholar_api_key=_first_env(
                "SEMANTIC_SCHOLAR_API_KEY",
                "S2_API_KEY",
                "PAPER_SEARCH_MCP_SEMANTIC_SCHOLAR_API_KEY",
            ),
            semantic_scholar_api_key_file=_first_env(
                "GRAPH_SURVEY_SEMANTIC_SCHOLAR_API_KEY_FILE",
                "S2_API_KEY_FILE",
            ),
            semantic_scholar_base_url=_env_str(
                "GRAPH_SURVEY_SEMANTIC_SCHOLAR_BASE_URL",
                cls.semantic_scholar_base_url,
            ),
            semantic_scholar_auth_scheme=_env_str(
                "GRAPH_SURVEY_SEMANTIC_SCHOLAR_AUTH_SCHEME",
                cls.semantic_scholar_auth_scheme,
            ),
            semantic_scholar_timeout=_env_int(
                "GRAPH_SURVEY_SEMANTIC_SCHOLAR_TIMEOUT",
                cls.semantic_scholar_timeout,
            ),
            semantic_scholar_min_request_interval=_env_float(
                "GRAPH_SURVEY_SEMANTIC_SCHOLAR_MIN_INTERVAL",
                cls.semantic_scholar_min_request_interval,
            ),
            tavily_api_key=_first_env("TAVILY_API_KEY"),
            tavily_timeout=_env_int("GRAPH_SURVEY_TAVILY_TIMEOUT", cls.tavily_timeout),
            tavily_min_request_interval=_env_float(
                "GRAPH_SURVEY_TAVILY_MIN_INTERVAL",
                cls.tavily_min_request_interval,
            ),
            tavily_preferred_domains=_env_list(
                "GRAPH_SURVEY_TAVILY_PREFERRED_DOMAINS",
                cls.tavily_preferred_domains,
            ),
            tavily_exclude_domains=_env_list(
                "GRAPH_SURVEY_TAVILY_EXCLUDE_DOMAINS",
                cls.tavily_exclude_domains,
            ),
            unpaywall_email=_first_env(
                "UNPAYWALL_EMAIL",
                "PAPER_SEARCH_MCP_UNPAYWALL_EMAIL",
                "CROSSREF_MAILTO",
            )
            or openalex_email,
            paper_fetch_timeout=_env_int(
                "GRAPH_SURVEY_PAPER_FETCH_TIMEOUT",
                cls.paper_fetch_timeout,
            ),
            paper_fetch_min_request_interval=_env_float(
                "GRAPH_SURVEY_PAPER_FETCH_MIN_INTERVAL",
                cls.paper_fetch_min_request_interval,
            ),
            paper_fetch_max_bytes=_env_int(
                "GRAPH_SURVEY_PAPER_FETCH_MAX_BYTES",
                cls.paper_fetch_max_bytes,
            ),
            paper_fetch_output_dir=_env_str(
                "GRAPH_SURVEY_PAPER_FETCH_OUTPUT_DIR",
                cls.paper_fetch_output_dir,
            ),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "ToolConfig":
        return cls().with_file(path)

    def with_file(self, path: str | Path) -> "ToolConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Tool config file must contain a JSON object.")
        updates = _updates_from_mapping(data)
        return replace(self, **updates) if updates else self


def load_tool_config(
    path: str | Path | None = None,
    *,
    include_env: bool = True,
) -> ToolConfig:
    """Load shared tool config.

    Priority: explicit JSON file > discovered local JSON file > environment >
    built-in defaults. Missing JSON fields keep the lower-priority value.
    """

    config = ToolConfig.from_env() if include_env else ToolConfig()
    config_path = Path(path) if path else _first_existing(DEFAULT_TOOL_CONFIG_PATHS)
    if config_path and config_path.exists():
        config = config.with_file(config_path)
    return config


def _updates_from_mapping(data: dict[str, Any]) -> dict[str, Any]:
    specs = {
        "user_agent": (("common", "user_agent"), ("user_agent",)),
        "arxiv_timeout": (("arxiv", "timeout"), ("arxiv_timeout",)),
        "arxiv_min_request_interval": (
            ("arxiv", "min_request_interval"),
            ("arxiv_min_request_interval",),
        ),
        "openalex_api_key": (("openalex", "api_key"), ("openalex_api_key",)),
        "openalex_email": (("openalex", "email"), ("openalex_email",)),
        "openalex_timeout": (("openalex", "timeout"), ("openalex_timeout",)),
        "openalex_min_request_interval": (
            ("openalex", "min_request_interval"),
            ("openalex_min_request_interval",),
        ),
        "dblp_timeout": (("dblp", "timeout"), ("dblp_timeout",)),
        "dblp_min_request_interval": (
            ("dblp", "min_request_interval"),
            ("dblp_min_request_interval",),
        ),
        "semantic_scholar_api_key": (
            ("semantic_scholar", "api_key"),
            ("semantic_scholar_api_key",),
        ),
        "semantic_scholar_api_key_file": (
            ("semantic_scholar", "api_key_file"),
            ("semantic_scholar_api_key_file",),
        ),
        "semantic_scholar_base_url": (
            ("semantic_scholar", "base_url"),
            ("semantic_scholar_base_url",),
        ),
        "semantic_scholar_auth_scheme": (
            ("semantic_scholar", "auth_scheme"),
            ("semantic_scholar_auth_scheme",),
        ),
        "semantic_scholar_timeout": (
            ("semantic_scholar", "timeout"),
            ("semantic_scholar_timeout",),
        ),
        "semantic_scholar_min_request_interval": (
            ("semantic_scholar", "min_request_interval"),
            ("semantic_scholar_min_request_interval",),
        ),
        "tavily_api_key": (("tavily", "api_key"), ("tavily_api_key",)),
        "tavily_timeout": (("tavily", "timeout"), ("tavily_timeout",)),
        "tavily_min_request_interval": (
            ("tavily", "min_request_interval"),
            ("tavily_min_request_interval",),
        ),
        "tavily_preferred_domains": (
            ("tavily", "preferred_domains"),
            ("tavily_preferred_domains",),
        ),
        "tavily_exclude_domains": (
            ("tavily", "exclude_domains"),
            ("tavily_exclude_domains",),
        ),
        "unpaywall_email": (("unpaywall", "email"), ("unpaywall_email",)),
        "paper_fetch_timeout": (("paper_fetch", "timeout"), ("paper_fetch_timeout",)),
        "paper_fetch_min_request_interval": (
            ("paper_fetch", "min_request_interval"),
            ("paper_fetch_min_request_interval",),
        ),
        "paper_fetch_max_bytes": (("paper_fetch", "max_bytes"), ("paper_fetch_max_bytes",)),
        "paper_fetch_output_dir": (
            ("paper_fetch", "output_dir"),
            ("paper_fetch_output_dir",),
        ),
    }
    updates = {}
    for field_name, paths in specs.items():
        value = _first_present(data, paths)
        if value is not _MISSING:
            if (
                field_name in _EMPTY_STRING_IS_MISSING
                and isinstance(value, str)
                and not value.strip()
            ):
                continue
            if field_name in {"tavily_preferred_domains", "tavily_exclude_domains"}:
                value = _coerce_string_tuple(value)
            updates[field_name] = value
    return updates


def _first_present(data: dict[str, Any], paths: tuple[tuple[str, ...], ...]) -> Any:
    for path in paths:
        current: Any = data
        found = True
        for part in path:
            if not isinstance(current, dict) or part not in current:
                found = False
                break
            current = current[part]
        if found:
            return current
    return _MISSING


def _first_existing(paths: tuple[Path, ...]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    return None


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    return int(value) if value and value.strip() else default


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    return float(value) if value and value.strip() else default


def _env_list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = os.environ.get(name)
    return _coerce_string_tuple(value) if value and value.strip() else default


def _coerce_string_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(item.strip() for item in value.split(",") if item.strip())
    if isinstance(value, list | tuple):
        return tuple(str(item).strip() for item in value if str(item).strip())
    return (str(value).strip(),) if str(value).strip() else ()
