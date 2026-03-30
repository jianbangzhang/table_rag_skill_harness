# Table RAG — 三方式对比 + 完整链路追踪

对同一个 Excel/CSV 数据集，用三种架构实现 RAG + 统计 + 复杂推理，
通过 Harness 自动评估效果，通过链路追踪系统可视化每一步执行细节。

---

## 项目结构

```
table_rag/
├── core/                           # 三种方式共用底座
│   ├── config.py                   全局配置（env-driven）
│   ├── parser.py                   xlsx/csv 解析 + 列名标准化
│   ├── store.py                    内存表注册中心（单例）
│   ├── rag.py                      ChromaDB + sentence-transformers（含追踪）
│   ├── llm.py                      LLM 路由 DeepSeek/Ollama/compat（含追踪）
│   ├── query.py                    pandas 精确查询引擎（含追踪）
│   └── tracing/
│       ├── model.py                Span / Trace / SpanKind 数据模型
│       └── context.py              async contextvars 传播 + TracerManager
│
├── approaches/
│   ├── mcp/server.py               方式一: 8 MCP 工具（含 get_trace 工具）
│   ├── skills/
│   │   ├── skills.yaml             3 类 Skill 定义（stat/search/reasoning）
│   │   ├── classifier.py           关键词 + LLM fallback 分类器
│   │   └── agent.py                Skills Agent（含追踪）
│   └── harness/
│       ├── pipeline.py             4 种策略 RAGOnly/QueryOnly/混合/CoT（含追踪）
│       └── evaluator.py            LLM 自动评分（含追踪）
│
├── benchmark/runner.py             9 题基准测试，每 case 独立 Trace
│
├── web/
│   ├── app.py                      FastAPI 统一入口（每接口自动开 Trace）
│   ├── trace_api.py                /api/traces REST + SSE 接口
│   ├── index.html                  三方式对比看板（含 trace 跳转链接）
│   └── trace_viewer.html           瀑布图链路可视化
│
├── tests/
│   ├── test_core.py                40+ 个 Core 层单元测试（无 API）
│   ├── test_harness.py             30+ 个 Pipeline/Skills 测试（mock LLM）
│   └── test_tracing.py             50+ 个追踪系统专项测试
│
├── data/sample_sales.csv           48 行销售测试数据
├── requirements.txt
├── .env.example
└── README.md
```

---

## 快速开始

```bash
# 1. 安装
pip install -r requirements.txt

# 2. 配置
cp .env.example .env
# 填入 LLM_API_KEY

# 3. 启动
python -m web.app
# 对比看板: http://localhost:8000
# 链路追踪: http://localhost:8000/traces

# 4. 测试
pytest tests/ -v

# 5. MCP 集成（Claude Desktop）
# 在 claude_desktop_config.json 中添加：
# {
#   "mcpServers": {
#     "table-rag": {
#       "command": "python",
#       "args": ["-m", "approaches.mcp.server"],
#       "cwd": "/path/to/table_rag"
#     }
#   }
# }
```

---

## 三种方式对比

| 维度         | MCP                 | Skills Agent          | Harness Pipeline        |
|-------------|---------------------|-----------------------|-------------------------|
| 控制权      | AI 自主决定链路      | 规则路由到专用 Skill    | 代码固定策略             |
| 追踪深度    | 每工具独立 Trace     | 嵌套 Span 树            | 每策略独立 Trace          |
| 适用场景    | Claude/Cursor 集成   | 生产服务端              | 方案选型 / A/B 测试       |
| MCP 工具    | 8 个（含 get_trace） | —                      | —                        |

---

## 链路追踪系统

### Span 种类 & 颜色

| Kind     | 颜色    | 覆盖的操作                     |
|----------|---------|-------------------------------|
| PIPELINE | 紫色    | 顶层 approach、harness 策略   |
| RAG      | 蓝色    | 向量检索、索引构建              |
| LLM      | 粉色    | 所有 LLM 调用                  |
| QUERY    | 琥珀    | pandas 查询、quick_stats       |
| CLASSIFY | 青色    | Skill 分类                     |
| PARSE    | 绿色    | 文件解析                       |
| EVAL     | 珊瑚    | 评分调用                       |

### API

```
GET  /api/traces           # 最近 50 条 trace 摘要
GET  /api/traces/{id}      # 完整 trace（含 span 树 + flat_spans）
GET  /api/traces/stream    # SSE 实时推送（EventSource）
DELETE /api/traces         # 清空历史
```

### MCP get_trace 工具

在 Claude Desktop 中，AI 调用工具后可立即查询链路：
```
用户：查看刚才 ask_table 调用的执行链路
Claude：调用 get_trace 工具...（展示完整 span 树）
```

---

## Harness 4 种策略

| 策略               | 数据层             | LLM 次数 | 适合            |
|--------------------|--------------------|---------|-----------------|
| rag_only           | 纯向量检索          | 1       | 模糊查找         |
| query_only         | LLM→pandas→LLM     | 2       | 统计计算         |
| rag_plus_query     | RAG + quick_stats   | 1       | 综合分析         |
| chain_of_thought   | 分解→多步→综合      | 3+      | 复杂推理         |

---

## 支持的 LLM

| 后端         | provider        | 示例 model                         |
|------------|-----------------|-------------------------------------|
| DeepSeek   | deepseek        | deepseek-chat / deepseek-reasoner   |
| Ollama     | ollama          | llama3 / qwen2.5 / mistral          |
| 阿里云     | openai_compat   | qwen-plus                           |
| Kimi       | openai_compat   | moonshot-v1-8k                      |
