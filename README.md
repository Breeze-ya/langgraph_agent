# LangGraph 论文综述 Agent

本项目基于 LangGraph 构建一个面向学术论文调研场景的**可控、可恢复、可追踪的多智能体 Agent 工作流系统**。系统采用 **Supervisor 主控 Agent + 少量核心专业 Agent + 确定性工具模块** 的分层式架构，支持任务规划、多源论文检索、论文去重排序、开放全文判断、PDF 解析、文献证据分级、Human-in-the-loop、Checkpoint、时间回溯、短期记忆、长期记忆、消息裁剪、对话总结和 MCP 工具接入。

## 技术栈

- Python：项目主语言。
- LangGraph：组织 Agent 工作流。
- LangChain：统一调用 OpenAI-compatible LLM。
- Streamlit：前端交互页面。
- Pydantic：论文、工具结果、结构化输出 schema。
- SQLite：保存每次 workflow 运行状态。
- PyMuPDF：解析本地 PDF 文本。
- HTTPX：通过共享 `AsyncClient` 执行原生异步文献检索请求。
- MCP：通过 `langchain-mcp-adapters` 连接本机 Zotero MCP Server。

## 当前已实现功能

- 定义统一的 `AgentState` 状态结构。
- 搭建 LangGraph 主流程：输入主题、Supervisor 生成计划、Query Planner 生成检索式、真实论文检索工具返回论文、确定性节点筛选前 5 篇、Final 节点输出初步论文列表。
- 定义统一的 `Paper` 和 `ToolResult` 数据结构。
- 提供 Zotero MCP、arXiv、OpenAlex、Unpaywall 工具适配器。Zotero 开关关闭时，候选论文只从 arXiv 检索；开关开启时，先检索本机 Zotero 文献库，再使用 arXiv 补充。OpenAlex 只补齐已有 arXiv 论文的元数据，Unpaywall 只判断 DOI 对应资源的开放获取权限。
- OpenAlex 调用前检查 `OPENALEX_API_KEY`，Unpaywall 调用前检查 `UNPAYWALL_EMAIL`。
- 提供论文去重、确定性排序、证据等级判定、引用格式化、Markdown 报告写入工具。
- Query Planner Agent 会先检查 `LLM_API_KEY`，缺失时暂停到 `human_config_review`。
- Query Planner Agent 在配置完整时通过 LangChain 调用 OpenAI-compatible LLM，要求返回结构化 `search_plan` 和 `search_queries`。
- Tool Router 根据 `use_zotero_mcp` 选择检索链：关闭时为 arXiv，开启时为 Zotero MCP → arXiv；旧 checkpoint 中的 `search_sources` 仅为兼容保留，不能重新启用 OpenAlex 候选检索。
- Evidence Grading Node 会为 `selected_papers` 写入 `evidence_levels`，区分 `full_text`、`abstract_only`、`metadata_only`；OpenAlex 元数据不会覆盖 arXiv 的论文来源和下载地址，只有 PDF 下载并解析成功后才标记为 `full_text`。
- Reading Agent 只处理 `full_text` 和 `abstract_only` 论文，跳过 `metadata_only`；已选中的 Zotero 文献会先通过只读 MCP 工具获取本地全文，再复用现有证据卡和写作链路。
- Literature Matrix Node 会把结构化阅读笔记转换为文献矩阵，并把 `metadata_only` 论文排除在主体矩阵之外。
- PDF 解析会同时保存完整文本和逐页文本，不再丢失原文页码。
- Evidence Synthesis Node 会在文献矩阵审核通过后，从全文或摘要中构造带 `paper_id`、页码、原文片段和章节用途的证据卡。
- 系统会按“研究背景、方向分类、代表性论文、方法对比、研究不足、发展趋势”生成分章节证据包；文献矩阵只负责组织，原文证据负责支撑具体写作。
- Writer Agent 基于 `section_evidence`、原文证据卡和 `literature_matrix` 调用真实 LLM 生成 `draft_outline` 和 `draft_report`，并强制保留证据等级和 `paper_id` 标记。
- Critic Agent 先检查结构、证据等级、引用论文 ID 和重要文献遗漏；存在原文证据卡时，再调用 LLM 检查引用是否真正支持观点、是否凭空扩写实验细节、是否缺少跨论文综合。
- Critic 退回修改时，Writer 会同时收到旧稿、问题原因和修改建议，不再无反馈地重复生成同一份报告。
- Final Report 后自动进入统一的 Evaluation Node，综合确定性指标与证据约束 LLM Judge，从检索、证据、综述和系统四个维度评估结果；候选来源模式以及 OpenAlex、Unpaywall 的职责边界属于不可被总分抵消的硬门禁。
- 单次评估完整结果写入 `data/evaluation/evaluation.db`，前端展示总分、分项分数、硬门禁和具体扣分依据。
- Evaluation 中的 LLM Judge 独立于 Critic，评分输入只包含最终报告、文献矩阵和原文证据卡，不参与报告生成或改写。
- 统一 LLM 客户端会按节点记录输入/输出 Token；费用根据环境变量中的当前单价估算，不在代码中硬编码供应商价格。
- 支持完整系统、移除长期记忆、移除 OpenAlex 元数据、仅摘要、移除 Critic 五种真实工作流变体，并对已保存的同主题运行执行配对消融比较。
- SQLite 会在每次 `run_workflow` 完成后保存完整状态，并返回 `run_id`。
- PyMuPDF 工具可以解析本地 PDF 文本，后续上传 PDF 和全文解析会复用该工具。
- Human-in-the-loop 会在核心论文、文献矩阵、综述大纲等节点暂停，等待 approve / reject / expand_search / upload_pdf 等动作。
- Checkpoint 会在每个 LangGraph 节点后保存状态，并关联本次工作流唯一的 `run_id`。
- 每个节点都会记录开始时间、结束时间、耗时毫秒、执行序号和下一节点；首次运行、人工审核后的继续执行、Checkpoint 恢复后的执行使用同一套统计逻辑。
- 节点耗时会随 `AgentState` 和 Checkpoint 持久化，同时写入 `data/logs/workflow.log`；日志文件按 5MB 轮转并保留 3 份历史文件。
- Streamlit 的“节点耗时统计”区域会展示节点累计耗时、最慢节点、逐次执行明细，以及按节点聚合后的调用次数、平均耗时和最大耗时。
- 前端侧边栏只展示当前 `run_id` 的全部 checkpoint，不再混入其他运行记录，也不再截断为最近 10 条；节点按实际执行顺序排列。
- 工作流进入人工审核点时，进度区会保留最后实际执行的业务 Agent，并将下一步显示为“等待你的审核操作”，不会再被内部 `human_review / end` 暂停标记覆盖。
- 时间回溯支持 `restore_from_checkpoint` 和 `fork_from_checkpoint`：恢复后继续使用原 `run_id`，从历史节点新建分支时生成新的 `run_id`，原运行及原 checkpoint 不会被覆盖。
- 短期记忆统一保存在 `AgentState` 中，覆盖消息、研究主题、检索计划、论文候选、核心论文、证据等级、文献矩阵和用户反馈等当前任务上下文。
- 每个工作流节点结束后都会刷新 `conversation_summary`，记录当前阶段、执行 Agent 和论文处理数量。
- `conversation_summary` 已改为结构化字典，包含研究主题、检索式、核心论文概览、证据等级、用户反馈、已完成步骤、未完成任务和约束条件。
- Reading Agent 后自动压缩超过 20000 字符的论文全文，保留结构化摘要、关键原文片段、页码和核心论文元数据。
- Writer Agent 前自动保留最近 8 条消息；工具结果超过 30 条时压缩为关键结果和最近 10 条，并将行为记录到 `context_compression_log`。
- Supervisor、Query Planner、Reading、Writer、Critic 和 Memory Write 均通过 `context_builders.py` 获取最小上下文，不再接收完整 `AgentState`。
- Zotero MCP 开启时先返回本地候选，随后仍执行 arXiv 检索，并发查询 OpenAlex 元数据和 Unpaywall 权限；本地与在线候选最后统一按 DOI、arXiv ID、标题去重，本地候选在排序中优先。
- `data/cache/cache.db` 统一缓存检索、Unpaywall、PDF 下载、PDF 解析、Embedding、排序和论文结构化摘要结果。
- 多轮执行使用统一状态合并策略：普通节点不能无意替换已有 `selected_papers`，只有编辑、扩展检索、剔除、批准修改或 PDF 上传等明确操作可以改变核心论文集。
- 提供 `build_short_memory_view()` 供前端读取短期记忆，Streamlit 的“当前任务短期记忆”区域会展示摘要和关键数量。
- 长期记忆采用 SQLite + Chroma 混合存储：`data/memory/memory.db` 保存用户批准后的结构化原始记忆，是唯一权威数据源；`data/memory/chroma/` 只保存可重建的语义向量索引。
- 新任务会先经过 Memory Read Node，合并 SQLite 主题文本匹配与 Chroma Top-K 语义检索，再根据向量结果中的稳定记录引用回读 SQLite，最终写入 `memory_context`。
- 当新主题与历史主题相同或语义相近时，Memory Read Node 会在检索前暂停，展示上次使用的核心论文和完整综述报告；只有用户确认或明确忽略历史记录后，才继续 Query Planner 和 arXiv 检索。
- 任务完成后由 Memory Write Node 生成候选记忆并进入人工审核；只有用户点击“确认写入长期记忆”才会先写 SQLite、再同步 Chroma，拒绝时不会保存。
- Chroma 不可用或 Embedding 调用失败时不会丢失已批准记忆，系统会保留 SQLite 结果、回退文本匹配并在页面显示告警。
- 长期记忆 Schema 不包含 API Key 和本地 PDF 路径，写入前还会过滤常见本地文件路径。
- 提供命令行入口 `app/main.py`。
- 提供第一版 Streamlit 页面 `frontend/streamlit_app.py`。
- 提供第 1 步 workflow、第 2 步工具、第 3 步 Query Planner、第 4 步 Tool Router、第 5 步证据分级、第 6 步 Reading Agent、第 7 步文献矩阵、第 8 步 Writer Agent、第 9 步 Critic Agent 测试。

## 当前主流程

```text
输入主题
  -> 读取长期记忆
  -> Supervisor / Query Planner
  -> [可选] Zotero MCP 本地检索
  -> arXiv 候选检索 -> OpenAlex 元数据补齐 -> Unpaywall 权限判断
  -> 去重、排序和证据分级
  -> 人工确认核心论文
  -> 自动获取全文或人工上传 PDF
  -> Reading Agent 阅读笔记
  -> 自动压缩超长论文上下文
  -> Literature Matrix
  -> 人工确认文献矩阵
  -> Evidence Synthesis 原文证据卡与分章节证据规划
  -> 自动裁剪旧消息和过多工具结果
  -> Writer Agent 生成大纲和正文
  -> 人工确认大纲
  -> Critic 规则检查与原文证据审核
  -> 最终报告
  -> Evaluation 统一质量评估
  -> 人工确认长期记忆
```

报告生成不再只依赖文献矩阵。`literature_matrix` 用于论文分类和比较；涉及方法、实验、结果、局限性等具体内容时，Writer 必须使用 `section_evidence` 中的原文片段。全文证据卡会保留 PDF 页码，摘要级证据卡不会伪造页码。

节点耗时统计只累计程序实际执行节点的时间，不包含等待用户审核、配置 API Key 或上传 PDF 的停留时间。恢复 Checkpoint 后会保留恢复点之前的耗时记录，并继续追加新的记录；从 Checkpoint 创建分支时，前端会同时展示继承的历史耗时和新分支后续耗时。

## 统一质量评估

Evaluation Node 位于 `final_report` 与 `memory_write` 之间，综合确定性指标和独立的 LLM Judge，对本次任务进行统一评估。评估不修改报告，失败也不会阻断报告展示和长期记忆审核。

评估结果包含总分、分项指标、硬门禁和告警，主要覆盖：

- 检索质量：来源合规、去重效果、核心论文数量；
- 证据质量：全文解析、证据卡覆盖和页码可追溯性；
- 综述质量：章节完整性、引用合法性、证据支持度和幻觉风险；
- 系统表现：工具成功率、节点耗时、Token 与估算费用。

候选论文只能来自 arXiv 或已启用的 Zotero；OpenAlex 只能补充元数据，Unpaywall 只能判断开放获取权限。违反这些职责边界时，即使总分较高，评估状态仍为 `failed`。

批量评估读取本地已完成的运行，不会重新发起完整检索：

```bash
python -m app.evaluation.cli
python -m app.evaluation.cli --llm-judge
```

评估结果保存到 `data/evaluation/evaluation.db`，批量报告输出到 `data/evaluation/reports/`。如需比较完整系统、关闭长期记忆、仅摘要等真实工作流变体，可运行：

```bash
python -m app.evaluation.ablation_cli
```

## 运行效率优化

### 自动上下文压缩

- Reading Agent 完成后，如果单篇全文超过 `20000` 字符，会生成 `text_summary` 和 `key_passages`，并将保存到运行状态中的长文本缩短到最多 `4000` 字符。
- Writer Agent 运行前只保留最近 `8` 条消息；旧消息进入结构化 `conversation_summary.archived_messages`。
- `tool_results/tool_outputs` 超过 `30` 条时，只保留关键成功结果、必要错误和最近结果。
- 压缩不会进入人工审核，也不会删除核心论文、证据等级、阅读笔记、文献矩阵、草稿、用户反馈、长期记忆上下文、`run_id` 或 Checkpoint。
- 每次实际压缩都会向 `context_compression_log` 追加数量变化，不记录完整论文、消息或工具原始内容。

### Agent 最小上下文

`app/graph/context_builders.py` 为以下节点分别构造输入：

- Supervisor：研究主题、长期记忆和必要消息；
- Query Planner：主题、关键词、年份、用户反馈和结构化摘要；
- Literature Search：主题、检索式、数据源和最大论文数；
- Reading：核心论文、证据等级和待阅读文本；
- Writer：文献矩阵、阅读笔记、证据卡、章节证据和修改意见；
- Critic：草稿、文献矩阵和原文证据；
- Memory Write：结构化研究成果，不依赖完整消息历史。

### 异步检索与 SQLite 缓存

- arXiv、OpenAlex 和 Unpaywall 的生产请求使用原生 `httpx.AsyncClient`，一次任务共享连接池，避免为每个 HTTP 请求额外占用工作线程。
- arXiv 检索完成后，OpenAlex 仅对 arXiv 候选逐篇并发补齐元数据；Unpaywall 再按 DOI 并发判断开放获取权限。
- 旧的同步工具函数仍然保留，供已有测试桩和第三方扩展兼容；只有传入同步扩展时才会使用 `asyncio.to_thread`，默认生产检索不会进入线程池。
- OpenAlex 或 Unpaywall 缺少配置时会记录结构化错误，但不会移除已经由 arXiv 返回的候选论文。
- SQLite 通用缓存位于 `data/cache/cache.db`，覆盖：arXiv、OpenAlex、Unpaywall、PDF 下载、PDF 解析、Embedding、确定性排序和论文结构化摘要。
- arXiv 原有的 24 小时文件缓存继续保留，SQLite 缓存作为统一的跨工具缓存层。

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
│   ├── memory/
│   ├── literature/
│   ├── cache/
│   ├── observability/
│   ├── evaluation/
│   ├── integrations/
│   ├── graph/
│   ├── tools/
│   └── utils/
├── frontend/
│   └── streamlit_app.py
├── data/
│   ├── checkpoints/
│   ├── cache/
│   ├── logs/
│   ├── memory/
│   ├── evaluation/
│   ├── metadata/
│   ├── papers/
│   └── reports/
├── tests/
│   ├── test_evidence.py
│   ├── test_query_planner.py
│   ├── test_reading_agent.py
│   ├── test_literature_matrix.py
│   ├── test_evidence_cards.py
│   ├── test_node_timing.py
│   ├── test_context_compression.py
│   ├── test_context_builders.py
│   ├── test_async_search.py
│   ├── test_sqlite_cache.py
│   ├── test_writer_agent.py
│   ├── test_critic_agent.py
│   ├── test_storage_and_pdf.py
│   ├── test_human_review.py
│   ├── test_checkpoint.py
│   ├── test_time_travel.py
│   ├── test_short_term_memory.py
│   ├── test_long_term_memory.py
│   ├── test_hybrid_memory.py
│   ├── test_evaluation.py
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

### Zotero MCP 配置

项目依赖会同时安装 `zotero-mcp-server` 和 MCP 客户端。使用前需要：

1. 启动 Zotero Desktop；
2. 在 Zotero 的高级设置中开启“允许本机其他应用与 Zotero 通信”；
3. 确认 `.env` 中保留以下只读本地配置：

```env
ZOTERO_LOCAL=true
ZOTERO_MCP_COMMAND=zotero-mcp
ZOTERO_MCP_ARGS=serve --transport stdio
```

启动页面后使用“启用 Zotero MCP”开关：

- 关闭：只通过 arXiv 检索；
- 开启：先通过 `zotero_search_items` 检索本地库，再通过 arXiv 补充；
- Zotero 未运行或 MCP 启动失败：页面显示告警，并自动降级为 arXiv 检索；
- 对选中的本地论文，只调用 `zotero_get_attachment_path`、`zotero_get_item_fulltext` 等只读工具，不修改 Zotero 文献库。

性能实现说明：

- 页面打开 Zotero 开关后会在后台预热一个进程级 MCP stdio 会话，后续搜索和全文阶段复用同一会话，不再反复启动 MCP Server；
- Zotero 与 arXiv 同时检索，合并后仍按本地文献优先排序，因此“本地优先”不再等于串行等待；
- Zotero 查询采用渐进策略，首个查询命中后立即停止，最多尝试主题和一条补充检索式；本地结果缓存 5 分钟；
- 对已下载的 Zotero PDF，先通过 `zotero_get_attachment_path` 获取本地文件路径，再交给项目现有 PyMuPDF 分页解析；解析结果继续使用 `data/cache/cache.db`，不再让整篇全文经过 MCP 传输；
- 只有找不到本地 PDF 路径时，才回退到 `zotero_get_item_fulltext`。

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
pytest tests/test_evidence_cards.py
pytest tests/test_node_timing.py
pytest tests/test_context_compression.py
pytest tests/test_context_builders.py
pytest tests/test_async_search.py
pytest tests/test_sqlite_cache.py
pytest tests/test_writer_agent.py
pytest tests/test_critic_agent.py
pytest tests/test_storage_and_pdf.py
pytest tests/test_human_review.py
pytest tests/test_checkpoint.py
pytest tests/test_time_travel.py
pytest tests/test_short_term_memory.py
pytest tests/test_long_term_memory.py
pytest tests/test_hybrid_memory.py
pytest tests/test_evaluation.py
pytest tests/test_llm_usage.py
pytest tests/test_ablation.py
```

## 外部配置

当前 Query Planner 需要 LLM 配置：

- `LLM_API_KEY`：必填。缺失时 workflow 会暂停到 `human_config_review`。
- `LLM_BASE_URL`：可选，默认 `https://api.deepseek.com/v1`。
- `LLM_MODEL`：可选，默认 `deepseek-chat`。

Writer 生成正文后，Critic 在检测到原文证据卡时会额外调用一次同一 LLM，核对正文观点是否得到原文片段支持；如果调用失败，会保留原有确定性规则检查，不会丢失当前草稿。

可以在项目根目录创建 `.env` 文件保存这些配置，格式如下：

```text
LLM_API_KEY=你的真实key
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL=deepseek-chat
```

项目会自动读取当前目录或父目录中的 `.env` 文件；如果系统环境变量和 `.env` 同时存在，系统环境变量优先生效。`.env` 已加入 `.gitignore`，不要提交真实 Key。可以参考 `.env.example` 填写。

工具层外部配置：

- arXiv：公开接口，不需要 API Key，但需要处理网络异常。
- OpenAlex：需要配置 `OPENALEX_API_KEY`，仅用于补齐已有 arXiv 论文的 DOI、引用量等元数据，不参与候选论文检索。
- Unpaywall：需要配置 `UNPAYWALL_EMAIL`。

长期记忆 Embedding 配置：

- 长期记忆只使用 DashScope Embedding，不再提供 `auto`、本地模型或 OpenAI provider 选项。
- 必须配置 `DASHSCOPE_API_KEY`；默认模型为支持中英文语义检索的 `text-embedding-v4`，可通过 `CHROMA_EMBEDDING_MODEL` 修改。
- `CHROMA_MEMORY_TOP_K`：语义检索候选数，默认 `8`。
- `CHROMA_MEMORY_MAX_DISTANCE`：最大余弦距离，默认 `0.75`，数值越小匹配越严格。

评估配置：

- `EVALUATION_LLM_JUDGE_ENABLED`：是否在主流程评估节点启用 LLM Judge，默认 `true`；
- `EVALUATION_LLM_MODEL`：可单独指定 Judge 模型，默认复用 `LLM_MODEL`；
- `LLM_INPUT_PRICE_PER_1M` / `LLM_OUTPUT_PRICE_PER_1M`：每一百万 Token 的输入/输出单价；
- `LLM_COST_CURRENCY`：费用展示币种，默认 `CNY`。

如果缺少 LLM 配置，Query Planner、Reading 或 Writer 会暂停到配置审核节点。OpenAlex/Unpaywall 配置缺失会记录为结构化错误，但不会阻断已经成功返回的 arXiv 候选。

## 说明

当前主流程使用真实 API：Query Planner、Reading Agent 和 Writer Agent 通过 LangChain 调用 `.env` 中配置的 LLM 服务。论文候选只调用 arXiv；OpenAlex 只补齐严格匹配的元数据，Unpaywall 只判断开放获取权限。arXiv 会合并多条检索式，并继续使用 24 小时文件缓存。所有工具都不会用离线伪造数据替代真实结果。

从第 10 步开始，命令行运行会在第一个人工审核点暂停：

```bash
python -m app.main
```

页面运行后可在审核区点击按钮继续：

```bash
streamlit run frontend/streamlit_app.py
```

页面的“当前进度”下方提供“当前任务短期记忆”折叠区，可查看当前阶段、执行 Agent、检索式数量、核心论文数量、文献矩阵数量和最近一次用户反馈。恢复 checkpoint 或从 checkpoint 分叉后，该区域会随恢复后的 `AgentState` 同步更新。

左侧“本次运行 Checkpoint”区域会显示当前 `run_id`、checkpoint 总数以及本次运行的全部节点存档。点击“恢复到该节点”会回到原运行的历史状态；点击“从此处新建运行分支”会创建新的 `run_id`，之后侧边栏自动切换到新分支的 checkpoint 列表。

任务生成最终报告后，页面会进入长期记忆人工审核。候选内容未批准前只存在于当前 `AgentState`；点击“确认写入长期记忆”后才写入 SQLite 并同步 Chroma。以后发起文字不同但语义相近的主题时，Memory Read Node 会通过 Chroma 找到候选，再从 SQLite 回读完整记忆；页面会显示“本次任务已加载的长期记忆”。
