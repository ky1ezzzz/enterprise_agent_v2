# 企业 AI Agent（FastAPI + LangChain + Qdrant + Redis + Nginx）

基于 **FastAPI + LangChain** 构建的生产级企业 AI Agent，内置语义识别路由、自然语言查数与 ECharts 可视化、基于本地 Ollama + Qdrant 的混合检索企业知识库（含 5 层相似项目防串台机制）、可插拔联网/内网搜索（默认 Tavily + 脱敏，可配置零代码切换内网 API）、离线 Docling 文档入库与 RAGAS 评测，并配备 **Nginx 网关 + Redis + FastAPI 三大纯 ASGI 中间件**。

---

## 核心特性

1. **语义识别路由（5 类意图）**：
   - `sql_chart`：MySQL 只读 Text-to-SQL（`sqlglot` AST 只读校验 + 最多 2 次报错自修正）→ LLM `ChartSpec` + Python 确定性构建 7 类 ECharts v5 `option`（杜绝篡改数据）。
   - `knowledge_rag`：基于 `data/projects.yaml` 项目名单定位范围 → Qdrant 双向量混合检索（本地 Ollama `bge-m3` 稠密向量 + 中文 `jieba` BM25 稀疏向量 + `Prefetch/RRF`）→ 本地 Ollama Rerank（默认 `Qwen3-Reranker-0.6B:Q8_0`，预留内网 `/v1/rerank`）→ 带 `[K n]` 引用回答。
   - `web_search`：默认 Tavily 联网检索（发往外部前自动按项目名单脱敏），内置配置化 `IntranetSearchProvider` 支持零改代码切换内网检索 API → Ollama Rerank → 带 `[W n]` URL 引用回答。
   - `hybrid`：`asyncio.gather` 并行多路执行与单路故障隔离，统一汇总 `[S]` / `[K n]` / `[W n]` 来源。
   - `general_chat`：通用对话与歧义引导。
2. **严格离线入库（零 HTTP 上传/入库接口）**：
   - 仅通过离线 CLI `scripts/ingest_docs.py` 运行，`app/api/` 与 `app/main.py` 绝不导入 `app/ingestion/`。
   - 文件魔数/OOXML ZIP 真实类型识别 → **Docling**（主依赖）统一转 Markdown（支持 SHA256 缓存）→ `ProjectRegistry` 多级识别项目（**文件名别名 → 文件路径父目录由深到浅 → 模糊匹配 → 正文关键词 → 可选 LLM**）→ Markdown 标题切块 + 上下文身份头 → 幂等入库 + 生成 `reports/ingest/project_match_report.csv`。
3. **企业级中间件防护**：
   - **Nginx 网关 (`deploy/nginx/nginx.conf`)**：SSE 流式通道零缓冲（`proxy_buffering off`）、`X-Request-ID` 生成与透传、请求体大小限制与 IP 边缘兜底限流。
   - **FastAPI 纯 ASGI 中间件（SSE 零缓冲）**：
     1. **审计日志 + Request-ID (`app/middleware/audit.py`)**：按天轮转写入 `logs/audit.jsonl`，完整记录 `request_id`、`user_id`、`raw_query`、`intent`、`generated_sql`、`hit_documents`、`ttft_ms`、`latency_ms`（429/500/504 同样留痕）。
     2. **全局超时与异常脱敏兜底 (`app/middleware/exception_timeout.py`)**：同步 `60s` / SSE `180s` 超时控制；拦截一切异常并清洗表名、内网 IP、DSN 凭据与堆栈，统一返回脱敏 JSON + `request_id`。
     3. **单用户限流与并发控制 (`app/middleware/rate_limit.py`)**：基于 Redis 单次原子 Lua 脚本，默认限制单人 **15 次/分钟**（滑动窗口）+ **最多 2 个进行中并发对话**（带 210s 租约防进程崩溃死锁，SSE 结束后精准释放）。
4. **RAGAS 离线评测 (`scripts/run_ragas_eval.py`)**：
   - 4 项 RAGAS 指标 + 确定性 `project_isolation_rate`（项目防串台率），支持 `--compare-modes` 一键对比 `dense` / `hybrid` / `hybrid+rerank` 并导出 `.json` 与 `.md` 报告。

---

## 快速开始

### 1. 环境准备（Python 3.12 + `uv`）

```bash
uv venv --python 3.12
uv sync --dev
# 如需运行 RAGAS 评测：
uv sync --dev --extra eval
```

复制配置文件并按需修改 OpenAI 兼容 Key、Tavily Key、Ollama 地址等：

```bash
cp .env.example .env
```

### 2. 启动基础设施（MySQL 8 + Qdrant + Redis 7 + Nginx）

```bash
docker compose up -d
```

拉取本地 Ollama 模型（内部文档向量化与重排全程运行在本地）：

```bash
ollama pull bge-m3
ollama pull dengcao/Qwen3-Reranker-0.6B:Q8_0
```

### 3. 离线知识库入库（CLI）

```bash
uv run python scripts/ingest_docs.py \
  --input-dir ./data/knowledge_docs \
  --export-md-dir ./data/parsed_md
```

运行后查看 `reports/ingest/project_match_report.csv`，可核对每份文档的项目归属与命中层级（`filename` / `path` / `fuzzy_*` / `body` / `unmatched`）。

### 4. 启动 FastAPI 服务并访问测试台

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- 通过 **Nginx 网关** 访问测试台：`http://localhost:8080`
- 直接访问 FastAPI 测试台：`http://localhost:8000`
- OpenAPI 文档：`http://localhost:8000/docs`
- 审计日志落盘路径：`./logs/audit.jsonl`

### 5. 运行离线自动化测试（零外部依赖）

```bash
uv run pytest -v
```

### 6. 运行 RAGAS 离线评测与模式消融对比

```bash
uv run --extra eval python scripts/run_ragas_eval.py --compare-modes
```

评测报告自动保存至 `reports/ragas/ragas_report_*.{json,md}`。

---

## 切换为内网检索 API（零改代码）

修改 `.env` 即可从 Tavily 无缝切换至企业内网检索接口（同时不再剥离内部项目名）：

```ini
WEB_SEARCH_PROVIDER=intranet
INTRANET_SEARCH_URL=http://search.corp.local/api/v1/search
INTRANET_SEARCH_METHOD=POST
INTRANET_SEARCH_AUTH_HEADER=Authorization: Bearer <token>
INTRANET_SEARCH_BODY_TEMPLATE={"keyword": "{query}", "size": {max_results}}
INTRANET_SEARCH_RESULTS_PATH=data.items
INTRANET_SEARCH_FIELD_MAP={"title":"title","url":"link","content":"summary","published_at":"publishTime"}
```
