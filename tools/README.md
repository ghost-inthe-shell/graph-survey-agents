# Literature Tools

这个目录放 agent 可调用的学术工具。所有 tool 都继承 `Tool`，核心约定是：

- `tool.name` 是给 LLM 调用的函数名。
- `tool.parameters` 是 JSON Schema 风格的入参说明。
- `tool.run(**kwargs)` 返回 JSON 字符串。
- 参数错误或网络错误通常会抛异常；`Agent` 基类会把异常文本作为 tool result 返回给 LLM，方便模型修正参数后重试。

## 配置

推荐使用集中配置，而不是在每个 tool 里散落读取环境变量。

代码入口：

```python
from graph_survey_agents.tools import (
    ArxivSearchTool,
    DblpSearchTool,
    OpenAlexSearchTool,
    PaperFetchTool,
    SemanticScholarSearchTool,
    TavilyExtractTool,
    TavilySearchTool,
    load_tool_config,
)

config = load_tool_config("tool_config.local.json")

tools = [
    ArxivSearchTool(config=config),
    DblpSearchTool(config=config),
    OpenAlexSearchTool(config=config),
    SemanticScholarSearchTool(config=config),
    TavilySearchTool(config=config),
    TavilyExtractTool(config=config),
    PaperFetchTool(config=config),
]
```

配置优先级：

1. tool 构造函数显式参数，例如 `OpenAlexSearchTool(api_key="...")`
2. `ToolConfig` / `tool_config.local.json`
3. 环境变量
4. 内置默认值

默认会自动查找这些本地配置文件：

- 当前工作目录下的 `tool_config.local.json`
- 当前工作目录下的 `graph_survey_tools.local.json`
- 当前 `tools` 目录下的 `tool_config.local.json`

不要把真实 API key 提交进源码。可以复制 `tool_config.example.json` 为 `tool_config.local.json` 后填写：

```json
{
  "common": {
    "user_agent": "graph-survey-agents/0.1"
  },
  "openalex": {
    "api_key": "",
    "email": "your-email@example.com"
  },
  "dblp": {
    "timeout": 20,
    "min_request_interval": 2.0
  },
  "semantic_scholar": {
    "api_key": "",
    "api_key_file": "",
    "base_url": "https://api.semanticscholar.org/graph/v1",
    "auth_scheme": "x-api-key"
  },
  "unpaywall": {
    "email": "your-email@example.com"
  },
  "tavily": {
    "api_key": "",
    "timeout": 30,
    "min_request_interval": 1.0,
    "preferred_domains": [
      "arxiv.org",
      "openreview.net",
      "paperswithcode.com",
      "github.com",
      "huggingface.co"
    ],
    "exclude_domains": []
  }
}
```

仍然支持的环境变量：

- `OPENALEX_API_KEY`
- `OPENALEX_EMAIL` / `OPENALEX_POLITE_EMAIL`
- `SEMANTIC_SCHOLAR_API_KEY` / `S2_API_KEY`
- `GRAPH_SURVEY_SEMANTIC_SCHOLAR_API_KEY_FILE` / `S2_API_KEY_FILE`
- `GRAPH_SURVEY_SEMANTIC_SCHOLAR_BASE_URL`
- `GRAPH_SURVEY_SEMANTIC_SCHOLAR_AUTH_SCHEME`
- `TAVILY_API_KEY`
- `UNPAYWALL_EMAIL`
- `CROSSREF_MAILTO`
- `GRAPH_SURVEY_USER_AGENT`
- `GRAPH_SURVEY_ARXIV_TIMEOUT`
- `GRAPH_SURVEY_ARXIV_MIN_INTERVAL`
- `GRAPH_SURVEY_OPENALEX_TIMEOUT`
- `GRAPH_SURVEY_OPENALEX_MIN_INTERVAL`
- `GRAPH_SURVEY_DBLP_TIMEOUT`
- `GRAPH_SURVEY_DBLP_MIN_INTERVAL`
- `GRAPH_SURVEY_SEMANTIC_SCHOLAR_TIMEOUT`
- `GRAPH_SURVEY_SEMANTIC_SCHOLAR_MIN_INTERVAL`
- `GRAPH_SURVEY_TAVILY_TIMEOUT`
- `GRAPH_SURVEY_TAVILY_MIN_INTERVAL`
- `GRAPH_SURVEY_TAVILY_PREFERRED_DOMAINS`
- `GRAPH_SURVEY_TAVILY_EXCLUDE_DOMAINS`
- `GRAPH_SURVEY_PAPER_FETCH_TIMEOUT`
- `GRAPH_SURVEY_PAPER_FETCH_MIN_INTERVAL`
- `GRAPH_SURVEY_PAPER_FETCH_MAX_BYTES`
- `GRAPH_SURVEY_PAPER_FETCH_OUTPUT_DIR`

## arxiv_search

类：`ArxivSearchTool`

用途：通过 arXiv 官方 Atom API 搜索预印本。适合找 arXiv ID、标题、作者、摘要、分类、PDF URL。它主要返回 metadata 和 abstract，不返回正文。

主要参数：

- `query`: arXiv 查询。支持原生语法，如 `all:"program synthesis"`、`ti:"tool use"`、`au:lecun`。
- `id_list`: 精确 arXiv ID 列表，如 `["1706.03762"]`。
- `categories`: arXiv 分类，如 `["cs.CV", "cs.LG"]`。
- `date_from` / `date_to`: `YYYY-MM-DD`。
- `start`: 分页偏移。
- `max_results`: 返回数量，最大 50。
- `sort_by`: `relevance`、`lastUpdatedDate`、`submittedDate`。
- `sort_order`: `ascending`、`descending`。

示例：

```python
from graph_survey_agents.tools import ArxivSearchTool

print(ArxivSearchTool().run(
    query='all:"program synthesis"',
    categories=["cs.AI"],
    max_results=5,
    sort_by="submittedDate",
))
```

返回结构：

```json
{
  "status": "success",
  "source": "arxiv",
  "query": "...",
  "id_list": [],
  "start": 0,
  "max_results": 5,
  "sort_by": "submittedDate",
  "sort_order": "descending",
  "total_results": 123,
  "start_index": 0,
  "items_per_page": 5,
  "results_count": 5,
  "papers": [
    {
      "paper_id": "arxiv:...",
      "arxiv_id": "...",
      "versioned_id": "...",
      "version": 1,
      "title": "...",
      "authors": ["..."],
      "summary": "...",
      "published": "...",
      "updated": "...",
      "year": 2021,
      "categories": ["cs.CV"],
      "primary_category": "cs.CV",
      "comment": null,
      "journal_ref": null,
      "doi": null,
      "abs_url": "https://arxiv.org/abs/...",
      "pdf_url": "https://arxiv.org/pdf/...",
      "links": []
    }
  ]
}
```

注意：arXiv 官方要求 legacy API 单连接且至少 3 秒一次请求，默认配置遵守这个限制。

## openalex_search

类：`OpenAlexSearchTool`

用途：检索跨学科论文 metadata、DOI、开放获取位置、引用数、参考文献 OpenAlex ID、相关作品、主题和 venue。适合判断论文重要性、补充 DOI/OA 链接、做跨领域分支搜索。

主要参数：

- `query`: 文本搜索。
- `search_mode`: `keyword`、`exact`、`semantic`。
- `work_id`: 精确作品查询。支持 `W...`、OpenAlex URL、`doi:10...`、裸 DOI。
- `filter`: 原生 OpenAlex filter，仅用于高级过滤；年份范围优先用 `from_year` / `to_year`，不要手写 `publication_year:>=2020`。
- `from_year` / `to_year`: 年份过滤。
- `from_publication_date` / `to_publication_date`: `YYYY-MM-DD`。
- `work_type`: 如 `article`、`preprint`。
- `open_access_only`: 只要 OA 论文。
- `has_pdf`: 只要有 PDF URL 的论文。
- `has_abstract`: 只要有 abstract 的论文。
- `min_citations`: 最低引用数。
- `sort`: 如 `relevance_score:desc`、`cited_by_count:desc`。
- `page`: 页码，从 1 开始。
- `max_results`: 最大 100；`semantic` 模式最多 50。
- `select`: 自定义 OpenAlex 返回字段。

示例：

```python
from graph_survey_agents.tools import OpenAlexSearchTool

print(OpenAlexSearchTool().run(
    query="tool-using agents benchmark",
    from_year=2019,
    to_year=2024,
    has_abstract=True,
    sort="cited_by_count:desc",
    max_results=10,
))
```

搜索返回结构：

```json
{
  "status": "success",
  "source": "openalex",
  "mode": "search",
  "query": "...",
  "search_mode": "keyword",
  "filter": "...",
  "sort": "cited_by_count:desc",
  "page": 1,
  "max_results": 10,
  "meta": {},
  "results_count": 10,
  "papers": [
    {
      "paper_id": "openalex:W...",
      "openalex_id": "W...",
      "openalex_url": "https://openalex.org/W...",
      "title": "...",
      "source": "openalex",
      "authors": ["..."],
      "author_details": [],
      "year": 2020,
      "published_date": "2020-02-13",
      "publication_type": "article",
      "venue": "...",
      "abstract": "...",
      "doi": "10....",
      "url": "...",
      "pdf_url": "...",
      "categories": ["..."],
      "keywords": ["..."],
      "citation_count": 1000,
      "fwci": 12.3,
      "citation_normalized_percentile": {},
      "counts_by_year": [],
      "referenced_works": ["W..."],
      "referenced_works_count": 42,
      "related_works": ["W..."],
      "topics": [],
      "primary_topic": {},
      "open_access": {},
      "is_retracted": false,
      "ids": {},
      "source_platforms": ["openalex"]
    }
  ]
}
```

精确查询 `work_id` 时，返回：

```json
{
  "status": "success",
  "source": "openalex",
  "mode": "single_work",
  "work_id": "...",
  "paper": {}
}
```

## dblp_search

类：`DblpSearchTool`

用途：通过 dblp Search API 检索计算机科学书目元数据。适合查经典 CS 论文标题、作者、venue、年份、DOI、dblp key，或做 author / venue 标准化。它不是全文搜索、语义搜索或引用图工具，也不返回 abstract、citation context、PDF。

主要参数：

- `query`: dblp 查询字符串。多个 term 近似 AND；`|` 可表达 OR；`word$` 可做词级精确匹配。
- `mode`: `publication`、`author` 或 `venue`，默认 `publication`。
- `start`: 0-based 分页偏移。
- `max_results`: 返回条数，最大 1000；agent 使用时建议 5-10。
- `completions`: completion suggestions 数量，默认 0，建议保持 0 以减少返回体积。

示例：

```python
from graph_survey_agents.tools import DblpSearchTool

print(DblpSearchTool().run(
    query="ImageNet Classification Deep Convolutional Neural Networks",
    mode="publication",
    max_results=5,
))
```

publication 返回结构：

```json
{
  "status": "success",
  "source": "dblp",
  "mode": "publication",
  "query": "...",
  "start": 0,
  "max_results": 5,
  "completions": 0,
  "total_results": 2,
  "computed_results": 2,
  "sent_results": 2,
  "first_result": 0,
  "results_count": 2,
  "papers": [
    {
      "paper_id": "dblp:conf/nips/KrizhevskySH12",
      "dblp_id": "...",
      "dblp_key": "conf/nips/KrizhevskySH12",
      "title": "ImageNet Classification with Deep Convolutional Neural Networks.",
      "source": "dblp",
      "authors": ["Alex Krizhevsky", "Ilya Sutskever", "Geoffrey E. Hinton"],
      "author_details": [],
      "year": 2012,
      "published_date": "2012-01-01",
      "publication_type": "Conference and Workshop Papers",
      "venue": "NIPS",
      "pages": "1106-1114",
      "doi": null,
      "url": "https://dblp.org/rec/conf/nips/KrizhevskySH12",
      "dblp_url": "https://dblp.org/rec/conf/nips/KrizhevskySH12",
      "ee": "https://proceedings.neurips.cc/...",
      "ee_urls": ["..."],
      "abstract": "",
      "citation_count": null,
      "source_platforms": ["dblp"]
    }
  ],
  "authors": [],
  "venues": []
}
```

author / venue 模式分别返回 `authors` / `venues` 列表：

```python
print(DblpSearchTool().run(query="Yoshua Bengio", mode="author", max_results=5))
print(DblpSearchTool().run(query="NeurIPS", mode="venue", max_results=5))
```

注意：

- dblp 覆盖主要偏计算机科学，适合作为 CS metadata fallback 和校验源。
- dblp 不提供摘要、引用数、引用关系、推荐、embedding、OA 状态或 PDF。
- API 没有给出精确固定速率；默认配置按 2 秒一次请求保守限速。
- 对经典 CS anchor paper，推荐先用 `dblp_search(mode="publication")` 校验 title/year/venue，再用 OpenAlex / Semantic Scholar 补 citation 和 abstract。

## semantic_scholar_search

类：`SemanticScholarSearchTool`

用途：搜索 Semantic Scholar，获取 citation/reference 列表、citation contexts、influential citation 标记、TLDR、S2 paperId 和 open access PDF。适合做论文关系抽取和影响判断。

官方 API 与中转站都通过同一个 tool 使用。默认配置等价于官方 API：

```json
{
  "semantic_scholar": {
    "api_key": "",
    "api_key_file": "",
    "base_url": "https://api.semanticscholar.org/graph/v1",
    "auth_scheme": "x-api-key"
  }
}
```

如果使用 `https://s2api.ominiai.cn/s2` 这类中转站，只需要改配置，不需要改 agent 或 workflow：

```json
{
  "semantic_scholar": {
    "api_key_file": "test/s2_api_key.txt",
    "base_url": "https://s2api.ominiai.cn/s2",
    "auth_scheme": "bearer"
  }
}
```

`base_url` 可以写根地址，tool 会自动补 `/graph/v1`；也可以直接写完整的 `.../graph/v1`。

主要参数：

- `query`: 文本搜索；`match_title=true` 时作为标题匹配。
- `paper_id`: 精确论文查询。支持 S2 paperId、`CorpusId:...`、`DOI:...`、`ARXIV:...`、裸 DOI、裸 arXiv ID。
- `relation`: 当提供 `paper_id` 时，可设为 `citations` 或 `references`。
- `match_title`: 使用标题匹配接口找最佳候选。
- `year`: 如 `2020`、`2018-2022`、`2020-`、`-2020`。
- `publication_date_or_year`: Semantic Scholar 日期/年份范围。
- `publication_types`: 如 `Review`、`JournalArticle`、`Conference`。
- `fields_of_study`: 如 `Computer Science`。
- `venue`: venue 过滤。
- `min_citation_count`: 最低引用数。
- `open_access_pdf_only`: 只返回有 OA PDF 的结果。
- `offset`: 分页偏移。
- `max_results`: 最大 100。
- `fields`: 自定义 Semantic Scholar 字段。

示例：

```python
from graph_survey_agents.tools import SemanticScholarSearchTool

print(SemanticScholarSearchTool().run(
    paper_id="ARXIV:1706.03762",
    relation="references",
    max_results=20,
))
```

搜索返回结构：

```json
{
  "status": "success",
  "source": "semantic_scholar",
  "mode": "search",
  "query": "...",
  "total": 1000,
  "offset": 0,
  "next": 10,
  "results_count": 10,
  "papers": [
    {
      "paper_id": "semantic_scholar:...",
      "semantic_scholar_id": "...",
      "corpus_id": 123,
      "title": "...",
      "source": "semantic_scholar",
      "authors": ["..."],
      "author_details": [],
      "year": 2020,
      "published_date": "2020-01-01",
      "publication_type": "Conference",
      "publication_types": [],
      "venue": "...",
      "publication_venue": {},
      "journal": {},
      "abstract": "...",
      "doi": "10....",
      "arxiv_id": "...",
      "pubmed_id": null,
      "url": "...",
      "pdf_url": "...",
      "open_access": {},
      "categories": ["Computer Science"],
      "fields_of_study": [],
      "s2_fields_of_study": [],
      "citation_count": 1000,
      "reference_count": 50,
      "influential_citation_count": 100,
      "external_ids": {},
      "tldr": "...",
      "bibtex": "...",
      "source_platforms": ["semantic_scholar"]
    }
  ]
}
```

精确论文返回：

```json
{
  "status": "success",
  "source": "semantic_scholar",
  "mode": "paper_detail",
  "paper_id": "...",
  "paper": {}
}
```

引用/参考文献关系返回：

```json
{
  "status": "success",
  "source": "semantic_scholar",
  "mode": "references",
  "paper_id": "...",
  "offset": 0,
  "next": 20,
  "results_count": 20,
  "edges": [
    {
      "relation": "references",
      "contexts": ["..."],
      "intents": ["background"],
      "is_influential": false,
      "paper": {}
    }
  ]
}
```

## tavily_search

类：`TavilySearchTool`

用途：通过 Tavily 搜索公开网页。适合补充最新进展、官方项目页、代码发布、博客、新闻、模型发布页，以及 arXiv/OpenAlex/Semantic Scholar 暂时覆盖不到的线索。它是通用 Web discovery 工具，不是论文 metadata 权威来源。

主要参数：

- `query`: Web 搜索 query。
- `search_depth`: `basic` 或 `advanced`，默认 `basic`。
- `topic`: `general` 或 `news`，默认 `general`。
- `max_results`: 最大 20。
- `include_answer`: 是否让 Tavily 返回聚合答案，默认 `false`。
- `include_raw_content`: 是否返回页面原文片段，默认 `false`。打开后注意 token 体积。
- `include_images`: 是否返回图片。
- `include_image_descriptions`: 是否返回图片描述。
- `include_domains` / `exclude_domains`: 域名白名单/黑名单。
- `prefer_config_domains`: 当没有显式传 `include_domains` 时，使用配置里的 `tavily.preferred_domains` 作为搜索白名单。适合针对官方/学术站点补线索，但不要每次都打开。
- `time_range`: 可选时间范围，如 `day`、`week`、`month`、`year`、`d`、`w`、`m`、`y`。
- `days`: news 搜索的天数范围。
- `start_date` / `end_date`: 可选日期范围，`YYYY-MM-DD`。
- `country`: 可选地域提示。
- `chunks_per_source`: advanced 搜索时每个来源返回的 chunk 数。
- `raw_content_max_chars`: 每条结果保留的 `raw_content` 最大字符数，默认 4000。

示例：

```python
from graph_survey_agents.tools import TavilySearchTool

print(TavilySearchTool().run(
    query="tool-using agents benchmark official release",
    search_depth="advanced",
    max_results=5,
    include_domains=["ai.meta.com", "arxiv.org", "github.com"],
))
```

返回结构：

```json
{
  "status": "success",
  "source": "tavily",
  "mode": "search",
  "query": "...",
  "topic": "general",
  "search_depth": "advanced",
  "results_count": 5,
  "include_domains": ["ai.meta.com", "arxiv.org", "github.com"],
  "exclude_domains": [],
  "answer": null,
  "follow_up_questions": [],
  "images": [],
  "response_time": 1.23,
  "results": [
    {
      "title": "...",
      "url": "https://...",
      "content": "...",
      "score": 0.9,
      "published_date": null,
      "favicon": null,
      "raw_content": "",
      "raw_content_char_count": 0,
      "raw_content_truncated": false,
      "source_platforms": ["tavily"]
    }
  ]
}
```

注意：

- Tavily 搜索结果只能作为线索。论文标题、年份、作者、DOI、引用等信息应再用 arXiv/OpenAlex/Semantic Scholar/PaperFetch 验证。
- 不建议默认开启 `include_raw_content`，否则搜索阶段上下文会膨胀很快。
- 如果 Tavily 找到的是官方项目页或博客，而不是论文页，可以再用 `tavily_extract` 抽取正文片段。

## tavily_extract

类：`TavilyExtractTool`

用途：抽取一个或多个公开 URL 的正文。适合官方项目页、博客、文档、发布说明等网页内容。对于论文正文，仍优先使用 `paper_fetch`，因为它会处理 arXiv、PDF、DOI、Unpaywall 等学术场景。

主要参数：

- `url`: 单个 URL。
- `urls`: 单个 URL 或 URL 列表，最多 20 个。
- `extract_depth`: `basic` 或 `advanced`，默认 `basic`。
- `format`: `markdown` 或 `text`，默认 `markdown`。
- `include_images`: 是否返回图片。
- `include_favicon`: 是否返回 favicon。
- `max_chars`: 每个 URL 返回的正文最大字符数，默认 20000，最大 100000。

示例：

```python
from graph_survey_agents.tools import TavilyExtractTool

print(TavilyExtractTool().run(
    url="https://openai.com/index/new-tools-for-building-agents/",
    extract_depth="basic",
    max_chars=5000,
))
```

返回结构：

```json
{
  "status": "success",
  "source": "tavily",
  "mode": "extract",
  "extract_depth": "basic",
  "format": "markdown",
  "requested_urls": ["https://..."],
  "results_count": 1,
  "failed_count": 0,
  "results": [
    {
      "url": "https://...",
      "title": "...",
      "content": "...",
      "char_count": 12000,
      "content_truncated": true,
      "images": [],
      "favicon": null,
      "source_platforms": ["tavily"]
    }
  ],
  "failed_results": []
}
```

配置：

```json
{
  "tavily": {
    "api_key": "tvly-...",
    "timeout": 30,
    "min_request_interval": 1.0,
    "preferred_domains": [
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
      "machinelearning.apple.com"
    ],
    "exclude_domains": []
  }
}
```

如果设置了 `TAVILY_API_KEY` 或配置文件中的 `tavily.api_key`，默认的 `GraphSurveyWorkflow` 会在 `planning` 前运行一个轻量 `DiscoveryAgent`，它只使用 `tavily_search` 来刷新近期术语、官方发布、项目页和必须检查的候选。`LiteratureSearchAgent`、`PaperProfilerAgent` 和 `RelationExtractorAgent` 默认不再自动挂 Tavily；如果确实需要，可以在构造 agent 时把 `TavilySearchTool` 或 `TavilyExtractTool` 作为自定义 tool 传入。

`DiscoveryAgent` 失败不会中断主流程；workflow 会记录 warning，并继续进入 `planning`。可以这样显式关闭：

```python
workflow = GraphSurveyWorkflow(llm=llm, enable_discovery=False)
# 或单次运行关闭
state = workflow.run("large language model agents", enable_discovery=False)
```

偏好网站是 soft preference，不是所有搜索的硬限制。默认建议优先考虑：

- 论文/预印本：`arxiv.org`、`openreview.net`
- 会议/论文集：`neurips.cc`、`icml.cc`、`iclr.cc`、`cv-foundation.org`、`thecvf.com`、`aclanthology.org`
- 代码/模型页：`github.com`、`huggingface.co`、`paperswithcode.com`
- 官方实验室/发布页：`ai.meta.com`、`research.google`、`deepmind.google`、`openai.com`、`microsoft.com`、`research.microsoft.com`、`nvidia.com`、`developer.nvidia.com`、`machinelearning.apple.com`

当 `tavily_search(prefer_config_domains=True)` 时，才会把这些域名作为 `include_domains` 传给 Tavily。广泛召回新术语时不要打开这个开关；确认官方发布、项目页、代码页时再打开。

## paper_fetch

类：`PaperFetchTool`

用途：获取论文正文或开放获取全文位置。它不是搜索工具，而是“内容获取工具”。适合在已经有 DOI、arXiv ID、PDF URL 或 landing page 后，补充 introduction、related work、method、conclusion 等证据片段。

支持来源：

- `arxiv_id`: 优先尝试 `https://arxiv.org/html/{id}`，再按 `prefer` 尝试 PDF 或 abs page。
- `doi`: 通过 Unpaywall 查开放获取位置，需要 email。
- `title`: 当没有 DOI 时，用 Unpaywall title search 作为弱 fallback。
- `url`: 直接抓 HTML/text/landing page。
- `pdf_url`: 直接抓 PDF。

主要参数：

- `doi`: DOI。
- `title`: 论文标题。
- `arxiv_id`: arXiv ID。
- `url`: 直接 URL。
- `pdf_url`: 直接 PDF URL。
- `prefer`: `["html", "pdf", "landing"]` 的子集，默认 `["html", "pdf"]`。
- `download`: 是否保存原始内容，默认 `true`。
- `extract_text`: 是否抽取文本，默认 `true`。
- `max_chars`: JSON 中返回的最大文本长度，默认 20000，最大 100000。
- `return_content`: `sections`、`text`、`both` 或 `none`，默认 `sections`。默认只返回章节片段，避免同时返回全文和章节造成上下文膨胀。
- `output_dir`: 下载目录，默认来自配置。
- `unpaywall_email`: 临时覆盖 Unpaywall email。
- `include_unpaywall_record`: 是否返回精简 Unpaywall 记录。

示例：

```python
from graph_survey_agents.tools import PaperFetchTool

print(PaperFetchTool().run(
    arxiv_id="1706.03762",
    prefer=["html", "pdf"],
    download=False,
    return_content="sections",
    max_chars=3000,
))
```

成功返回结构：

```json
{
  "status": "success",
  "source": "arxiv",
  "content_type": "html",
  "url": "https://arxiv.org/html/1706.03762",
  "note": "arXiv HTML is not available for every paper.",
  "license": null,
  "version": null,
  "host_type": null,
  "local_path": null,
  "text_path": null,
  "byte_count": 123456,
  "char_count": 40000,
  "text_truncated": true,
  "sections": [
    {
      "title": "Abstract",
      "text": "...",
      "char_count": 1000
    }
  ],
  "warnings": [],
  "requested": {
    "doi": null,
    "title": null,
    "arxiv_id": "1706.03762",
    "url": null,
    "pdf_url": null
  }
}
```

如果确实需要全文片段，可以显式设置：

```python
PaperFetchTool().run(arxiv_id="1706.03762", return_content="text", max_chars=5000)
```

失败但可恢复时，`paper_fetch` 尽量返回 JSON 而不是直接抛错：

```json
{
  "status": "error",
  "requested": {},
  "warnings": ["..."],
  "attempts": [
    {
      "url": "...",
      "source": "unpaywall",
      "error": "..."
    }
  ],
  "message": "No fetch candidate produced usable content."
}
```

注意：

- Unpaywall 是 OA 位置解析器，不直接提供全文。
- HTML 抽取是 best-effort，会优先抽 `<article>` / `<main>` 等正文区域。
- PDF 文本抽取依赖可选包 `pypdf`；未安装时仍可下载 PDF，但会在 `warnings` 中说明未抽取文本。
- 不要让关系抽取 agent 对每篇论文都抓全文。优先用 metadata/abstract/citation contexts，只有关键关系证据不足时再调用。

## 推荐组合

一个典型 graph survey 流程：

1. `tavily_search`: 只在前置 DiscoveryAgent 中刷新近期术语、官方发布、项目页和代码线索。
2. `arxiv_search`: 找预印本和 arXiv 分支。
3. `dblp_search`: 对经典 CS anchor paper 做 title/year/venue/DOI/dblp key 校验，Semantic Scholar 失败时可作为低成本 metadata fallback。
4. `openalex_search`: 补 DOI、OA、引用量、参考文献、相关工作和主题。
5. `semantic_scholar_search`: 查 citation contexts、influential citations、references/citations。
6. `paper_fetch`: 只对关键论文抓正文片段，支撑关系边证据。
7. `tavily_extract`: 默认不启用；只在你显式给 profiler/relation agent 配 Web 内容工具时，用于官方网页、博客、文档等非论文 URL。

如果目标是“发展脉络图”，不要把所有工具都当普通搜索引擎用。更好的策略是：先搜候选论文，再用引用/参考文献关系扩展图，最后只为低置信度边抓正文补证据。
