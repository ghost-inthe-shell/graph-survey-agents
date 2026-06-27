# Graph Survey Agents

Graph Survey Agents 是一个面向学术领域调研的 multi-agent 原型项目。它的目标不是只返回论文列表，而是围绕一个研究主题梳理方法、论文和技术路线之间的关系，最终生成适合初学者快速建立领域地图的流程图或知识图谱。

项目当前聚焦于三件事：

- 多源学术检索：arXiv、OpenAlex、Semantic Scholar、DBLP，以及可选的 Tavily discovery。
- 多 Agent 工作流：规划、分支检索、论文画像、关系抽取、图构建、验证和图补丁。
- 可观察运行过程：保存 rollout JSONL 和可读 Markdown 日志，方便分析 LLM 的输出、工具调用和失败原因。

## 当前状态

这是一个正在迭代中的研究/简历项目原型，适合用于学习 agent 系统、学术搜索工具链和 graph survey workflow。接口、schema 和 prompt 还可能继续变化。

## 目录结构

```text
.
├── agents/          # Agent 基类和具体学术调研 Agent
├── prompts/         # 集中管理 workflow prompt
├── providers/       # OpenAI / Anthropic 风格 LLM provider
├── schemas/         # PaperCard、RelationEdge、ResearchGraph 等数据结构
├── tools/           # arXiv、OpenAlex、Semantic Scholar、DBLP、Tavily、paper fetch 工具
├── workflow/        # GraphSurveyWorkflow、coverage、dedupe、rollout、graph patch
├── main.py          # 命令行运行入口
└── chat_types.py    # ChatMessage、ChatResponse、ToolCall 等基础类型
```

## 配置

复制示例配置，并填写自己的 API key 或 email：

```powershell
Copy-Item tools\tool_config.example.json tools\tool_config.local.json
```

`tools/tool_config.local.json` 会被 `.gitignore` 忽略，请不要提交真实 key。

常用环境变量：

```powershell
$env:DEEPSEEK_API_KEY="your-key"
$env:OPENAI_API_KEY="your-key"
$env:GRAPH_SURVEY_MODEL="deepseek-v4-pro"
$env:DEEPSEEK_BASE_URL="https://api.deepseek.com"
```

如果使用 OpenAI 兼容接口，也可以设置：

```powershell
$env:OPENAI_BASE_URL="https://your-openai-compatible-endpoint"
$env:OPENAI_MODEL="your-model"
```

## 运行

在当前开发目录中，推荐从父目录运行：

```powershell
cd D:\nature-skill\graph-survey-agents
python -m graph_survey_agents.main "graph neural networks" "focus on technical lineage and representative methods"
```

如果直接在本目录运行，也可以使用：

```powershell
python main.py "graph neural networks"
```

运行后会在 `runs/rollouts/` 下生成 JSONL rollout 和可读 Markdown 日志。

## 工具说明

工具说明集中在：

```text
tools/README.md
```

其中包括各搜索工具的参数、返回值、配置方式和使用建议。

## 安全提示

- 不要提交 `tools/tool_config.local.json`、`.env` 或任何真实 API key。
- Semantic Scholar、arXiv 等服务有速率限制。并行搜索时建议保守设置请求间隔，避免 429。
- 生成的论文关系图需要人工复核，尤其是边的方向、关系类型和 milestone 判断。

## License

本项目使用 MIT License。
