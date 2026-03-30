"""
方式一: MCP Server（含完整链路追踪）
特点: AI 自主决定调用哪个工具、调用顺序和参数
      每次工具调用自动开启 Trace，记录完整 Span 树
      适合 Claude Desktop / Cursor 集成
"""
import asyncio, json, logging, sys
import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from core.parser import parse_file, df_schema, df_num_stats
from core.store import store
from core.rag import rag_engine
from core.query import run_query, quick_stats
import core.llm as llm
from core.tracing.context import tracer, span, start_trace, end_trace
from core.tracing.model import SpanKind

logger = logging.getLogger("mcp_server")
logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

app = Server("table-rag-mcp")


# ── 工具清单 ─────────────────────────────────────────────────────────

@app.list_tools()
async def list_tools():
    return [
        types.Tool(
            name="load_table",
            description="加载 Excel/CSV 文件，自动建立 RAG 向量索引。返回 table_id。",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path":  {"type": "string"},
                    "sheet_name": {"type": "string"},
                    "auto_index": {"type": "boolean", "default": True},
                },
                "required": ["file_path"],
            },
        ),
        types.Tool(
            name="list_tables",
            description="列出所有已加载的表格及基本信息。",
            inputSchema={"type": "object", "properties": {}},
        ),
        types.Tool(
            name="describe_table",
            description="获取表格的列结构、统计信息、前5行预览。",
            inputSchema={
                "type": "object",
                "properties": {"table_id": {"type": "string"}},
                "required": ["table_id"],
            },
        ),
        types.Tool(
            name="search_rows",
            description="语义 RAG 检索，返回与查询最相关的数据行（不调用 LLM）。",
            inputSchema={
                "type": "object",
                "properties": {
                    "query":    {"type": "string"},
                    "table_id": {"type": "string"},
                    "top_k":    {"type": "integer", "default": 8},
                },
                "required": ["query"],
            },
        ),
        types.Tool(
            name="query_table",
            description="pandas 精确查询：过滤、聚合（sum/mean/count/max/min）、排序。",
            inputSchema={
                "type": "object",
                "properties": {
                    "table_id":    {"type": "string"},
                    "filter_expr": {"type": "string"},
                    "columns":     {"type": "array", "items": {"type": "string"}},
                    "sort_by":     {"type": "string"},
                    "sort_asc":    {"type": "boolean", "default": True},
                    "limit":       {"type": "integer", "default": 50},
                    "aggregate":   {"type": "string"},
                    "group_by":    {"type": "string"},
                },
                "required": ["table_id"],
            },
        ),
        types.Tool(
            name="ask_table",
            description="自然语言问答：RAG 检索上下文 → LLM 推理生成答案。",
            inputSchema={
                "type": "object",
                "properties": {
                    "question":        {"type": "string"},
                    "table_id":        {"type": "string"},
                    "top_k":           {"type": "integer", "default": 8},
                    "include_context": {"type": "boolean", "default": False},
                },
                "required": ["question"],
            },
        ),
        types.Tool(
            name="set_llm",
            description="切换 LLM 后端（deepseek/ollama/openai_compat）。",
            inputSchema={
                "type": "object",
                "properties": {
                    "provider": {"type": "string"},
                    "model":    {"type": "string"},
                    "api_key":  {"type": "string"},
                    "base_url": {"type": "string"},
                },
                "required": ["provider", "model"],
            },
        ),
        types.Tool(
            name="get_trace",
            description="获取最近一次工具调用的链路追踪详情（Span 树 + 耗时分布）。",
            inputSchema={
                "type": "object",
                "properties": {
                    "trace_id": {"type": "string",
                                 "description": "不填则返回最近一条 trace"},
                },
            },
        ),
    ]


# ── 工具调用分发 ──────────────────────────────────────────────────────

@app.call_tool()
async def call_tool(name: str, args: dict):
    # 每次工具调用开启独立 Trace
    question = args.get("question") or args.get("query") or name
    trace = start_trace("mcp", question=question,
                        table_id=args.get("table_id"))
    try:
        with span(f"mcp_tool:{name}", SpanKind.PIPELINE,
                  inputs={k: str(v)[:100] for k, v in args.items()}):
            result = await _dispatch(name, args)
            cs = tracer.current_span()
            if cs: cs.add_output("status", result.get("status", "ok"))
    except Exception as e:
        result = {"status": "error", "message": str(e)}
    finally:
        t = end_trace()
        if t and name != "get_trace":
            # 在结果中附上 trace_id，方便 AI 查询链路
            result["_trace_id"] = t.trace_id

    return [types.TextContent(type="text",
                              text=json.dumps(result, ensure_ascii=False, indent=2))]


async def _dispatch(name: str, args: dict) -> dict:

    # ── load_table ────────────────────────────────────────────────────
    if name == "load_table":
        path   = args["file_path"]
        with span("parse_file", SpanKind.PARSE, inputs={"path": path}):
            sheets = parse_file(path, args.get("sheet_name"))
            cs = tracer.current_span()
            if cs: cs.add_output("sheets", len(sheets))

        out = []
        for sname, df in sheets.items():
            tid  = store.register(path, sname, df)
            idxn = 0
            if args.get("auto_index", True) and rag_engine.is_ready:
                with span("index_table", SpanKind.RAG,
                          inputs={"table_id": tid, "rows": len(df)}):
                    idxn = rag_engine.index(tid, df)
                    store.mark_indexed(tid)
                    cs = tracer.current_span()
                    if cs: cs.add_output("indexed_rows", idxn)
            out.append({"table_id": tid, "sheet": sname,
                        "rows": len(df), "cols": len(df.columns),
                        "columns": list(df.columns), "indexed_rows": idxn})
        return {"status": "ok", "tables": out}

    # ── list_tables ───────────────────────────────────────────────────
    elif name == "list_tables":
        tables = store.list_tables()
        cs = tracer.current_span()
        if cs: cs.add_output("table_count", len(tables))
        return {"status": "ok", "tables": tables,
                "rag_docs": rag_engine.total_docs()}

    # ── describe_table ────────────────────────────────────────────────
    elif name == "describe_table":
        tid = args["table_id"]
        with span("describe", SpanKind.QUERY, inputs={"table_id": tid}):
            df  = store.get(tid)
            cs  = tracer.current_span()
            if cs: cs.add_output("rows", len(df))
        return {"status": "ok", "table_id": tid,
                "schema": df_schema(df), "num_stats": df_num_stats(df),
                "preview": df.head(5).fillna("").astype(str).to_dict(orient="records")}

    # ── search_rows ───────────────────────────────────────────────────
    elif name == "search_rows":
        # rag_engine.search 内部已有 rag_vector_search span
        hits = rag_engine.search(args["query"], args.get("table_id"),
                                 args.get("top_k", 8))
        enriched = []
        for h in hits:
            try:
                df  = store.get(h["table_id"])
                row = df.iloc[h["row_index"]].fillna("").astype(str).to_dict()
            except Exception:
                row = {}
            enriched.append({**h, "row_data": row})

        cs = tracer.current_span()
        if cs: cs.add_output("hits", len(enriched))
        return {"status": "ok", "query": args["query"],
                "total": len(enriched), "results": enriched}

    # ── query_table ───────────────────────────────────────────────────
    elif name == "query_table":
        # run_query 内部已有 pandas_query span
        result = run_query(
            args["table_id"],
            filter_expr=args.get("filter_expr", ""),
            columns=args.get("columns"),
            sort_by=args.get("sort_by", ""),
            asc=args.get("sort_asc", True),
            limit=args.get("limit", 50),
            aggregate=args.get("aggregate", ""),
            group_by=args.get("group_by", ""),
        )
        return {"status": "ok", **result}

    # ── ask_table ─────────────────────────────────────────────────────
    elif name == "ask_table":
        q = args["question"]
        with span("rag_retrieve", SpanKind.RAG,
                  inputs={"question": q, "top_k": args.get("top_k", 8)}):
            hits = rag_engine.search(q, args.get("table_id"), args.get("top_k", 8))
            ctx  = rag_engine.format_context(hits)
            cs   = tracer.current_span()
            if cs:
                cs.add_output("hits", len(hits))
                cs.add_output("context_len", len(ctx))

        meta_hint = "\n".join(
            f"- {store.meta(h['table_id']).table_id}: "
            f"{store.meta(h['table_id']).columns}"
            for h in hits if store.exists(h["table_id"])
        )
        system = ("你是专业数据分析助手。根据【数据上下文】精确回答问题，"
                  "不要编造数据中没有的信息。用中文回答。")
        user   = f"## 表格结构\n{meta_hint}\n\n## 数据上下文\n{ctx}\n\n## 问题\n{q}"

        # llm.chat 内部已有 llm span
        answer = await llm.chat([{"role": "user", "content": user}], system,
                                span_name="llm_ask_table")

        out = {"status": "ok", "question": q, "answer": answer,
               "hits": len(hits), "llm": llm.current()["model"]}
        if args.get("include_context"):
            out["context"] = ctx
        return out

    # ── set_llm ───────────────────────────────────────────────────────
    elif name == "set_llm":
        llm.configure(args["provider"], args["model"],
                      args.get("api_key", ""), args.get("base_url", ""))
        return {"status": "ok", "config": llm.current()}

    # ── get_trace ─────────────────────────────────────────────────────
    elif name == "get_trace":
        tid = args.get("trace_id")
        if tid:
            d = tracer.get_trace_dict(tid)
            if not d:
                return {"status": "error", "message": f"Trace '{tid}' 不存在"}
        else:
            # 返回最近一条（排除当前这次 get_trace 调用）
            recent = tracer.list_traces(10)
            mcp_traces = [t for t in recent if t.get("approach") == "mcp"]
            if not mcp_traces:
                return {"status": "empty", "message": "暂无追踪记录，请先调用其他工具"}
            d = tracer.get_trace_dict(mcp_traces[0]["trace_id"])
        return {"status": "ok", "trace": d}

    return {"status": "error", "message": f"Unknown tool: {name}"}


async def _main():
    async with stdio_server() as (r, w):
        await app.run(r, w, app.create_initialization_options())


def main():
    asyncio.run(_main())


if __name__ == "__main__":
    main()
