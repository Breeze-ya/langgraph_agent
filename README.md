# LangGraph 论文综述 Agent

这是一个按阶段实现的论文调研与综述生成项目。当前完成到第 12 步，并已按指定技术栈重写到 Python、LangGraph、LangChain、Streamlit、Pydantic、SQLite、PyMuPDF。

## 技术栈

- Python：项目主语言。
- LangGraph：组织 Agent 工作流。
- LangChain：统一调用 OpenAI-compatible LLM。
- Streamlit：前端交互页面。
- Pydantic：论文、工具结果、结构化输出 schema。
- SQLite：保存每次 workflow 运行状态。
- PyMuPDF：解析本地 PDF 文本。

## 当前已实现功能

- 定义统一的 `AgentState` 状态结构。
- 搭建 LangGraph 主流程：输入主题、Supervisor 生成计划、Query Planner 生成检索式、真实论文检索工具返回论文、确定性节点筛选前 5 篇、Final 节点输出初步论文列表。
- 定义统一的 `Paper` 和 `ToolResult` 数据结构。
- 提供 arXiv、OpenAlex、Unpaywall 工具适配器；真实外部调用失败时返回结构化错误。
- OpenAlex 调用前检查 `OPENALEX_API_KEY`，Unpaywall 调用前检查 `UNPAYWALL_EMAIL`。
- 提供论文去重、确定性排序、证据等级判定、引用格式化、Markdown 报告写入工具。
- Query Planner Agent 会先检查 `LLM_API_KEY`，缺失时暂停到 `human_config_review`。
- Query Planner Agent 在配置完整时通过 LangChain 调用 OpenAI-compatible LLM，要求返回结构化 `search_plan` 和 `search_queries`。
- Tool Router 根据 `AgentState` 确定下一批工具，默认选择 `arxiv_search_tool`，支持按 `search_sources` 增加 `openalex_search_tool`。
- Evidence Grading Node 会为 `selected_papers` 写入 `evidence_levels`，区分 `full_text`、`abstract_only`、`metadata_only`。
- Reading Agent 只处理 `full_text` 和 `abstract_only` 论文，跳过 `metadata_only`；缺少 `LLM_API_KEY` 时暂停到 `human_config_review`。
- Literature Matrix Node 会把结构化阅读笔记转换为文献矩阵，并把 `metadata_only` 论文排除在主体矩阵之外。
- Writer Agent 基于 `literature_matrix` 调用真实 LLM 生成 `draft_outline` 和 `draft_report`，并强制保留证据等级和 `paper_id` 标记。
- Critic Agent 检查草稿中的证据等级误用、无来源强结论、结构缺失和重要文献遗漏，并写入 `reflection_result`。
- SQLite 会在每次 `run_workflow` 完成后保存完整状态，并返回 `run_id`。
- PyMuPDF 工具可以解析本地 PDF 文本，后续上传 PDF 和全文解析会复用该工具。
- Human-in-the-loop 会在核心论文、文献矩阵、综述大纲等节点暂停，等待 approve / reject / expand_search / upload_pdf 等动作。
- Checkpoint 会在每个 LangGraph 节点后保存状态，支持恢复和 fork。
- 时间回溯支持 `restore_from_checkpoint` 和 `fork_from_checkpoint`，前端侧边栏可以查看、恢复和从 checkpoint 重新执行。
- 提供命令行入口 `app/main.py`。
- 提供第一版 Streamlit 页面 `frontend/streamlit_app.py`。
- 提供第 1 步 workflow、第 2 步工具、第 3 步 Query Planner、第 4 步 Tool Router、第 5 步证据分级、第 6 步 Reading Agent、第 7 步文献矩阵、第 8 步 Writer Agent、第 9 步 Critic Agent 测试。

## 项目结构

```text
langgraph-paper-survey-agent/
├── app/
│   ├── main.py
│   ├── agents/
│   ├── llm/
│   ├── storage/
│   ├── checkpoint/
│   ├── hitl/
│   ├── graph/
│   ├── tools/
│   └── utils/
├── frontend/
│   └── streamlit_app.py
├── data/
│   ├── checkpoints/
│   ├── metadata/
│   ├── papers/
│   └── reports/
├── tests/
│   ├── test_evidence.py
│   ├── test_query_planner.py
│   ├── test_reading_agent.py
│   ├── test_literature_matrix.py
│   ├── test_writer_agent.py
│   ├── test_critic_agent.py
│   ├── test_storage_and_pdf.py
│   ├── test_human_review.py
│   ├── test_checkpoint.py
│   ├── test_time_travel.py
│   ├── test_tool_router.py
│   ├── test_tools.py
│   └── test_workflow.py
├── requirements.txt
└── README.md
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行方式

命令行运行：

```bash
python -m app.main
```

Streamlit 页面运行：

```bash
streamlit run frontend/streamlit_app.py
```

运行测试：

```bash
pytest tests/test_workflow.py
pytest tests/test_tools.py
pytest tests/test_evidence.py
pytest tests/test_query_planner.py
pytest tests/test_tool_router.py
pytest tests/test_reading_agent.py
pytest tests/test_literature_matrix.py
pytest tests/test_writer_agent.py
pytest tests/test_critic_agent.py
pytest tests/test_storage_and_pdf.py
pytest tests/test_human_review.py
pytest tests/test_checkpoint.py
pytest tests/test_time_travel.py
```

## 外部配置

当前 Query Planner 需要 LLM 配置：

- `LLM_API_KEY`：必填。缺失时 workflow 会暂停到 `human_config_review`。
- `LLM_BASE_URL`：可选，默认 `https://api.deepseek.com/v1`。
- `LLM_MODEL`：可选，默认 `deepseek-chat`。

可以在项目根目录创建 `.env` 文件保存这些配置，格式如下：

```text
LLM_API_KEY=你的真实key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

项目会自动读取当前目录或父目录中的 `.env` 文件；如果系统环境变量和 `.env` 同时存在，系统环境变量优先生效。`.env` 已加入 `.gitignore`，不要提交真实 Key。可以参考 `.env.example` 填写。

工具层外部配置：

- arXiv：公开接口，不需要 API Key，但需要处理网络异常。
- OpenAlex：需要配置 `OPENALEX_API_KEY`，请求时会以 `api_key` 参数传给 OpenAlex API。
- Unpaywall：需要配置 `UNPAYWALL_EMAIL`。

如果缺少必要配置，工具会返回 `status=failed`，并在 `metadata.error_type` 中标记 `config_required`。生产主流程后续接到这种结果时必须暂停等待用户配置，不能用离线数据继续生成下游结果。

## 说明

当前主流程使用真实 API：Query Planner、Reading Agent 和 Writer Agent 通过 LangChain 调用 `.env` 中配置的 LLM 服务，论文检索调用 arXiv；如果 `search_sources` 指定 OpenAlex，则调用 OpenAlex API。缺少必要配置时流程会暂停等待配置，不会用离线数据替代。

从第 10 步开始，命令行运行会在第一个人工审核点暂停：

```bash
python -m app.main
```

页面运行后可在审核区点击按钮继续：

```bash
streamlit run frontend/streamlit_app.py
```
