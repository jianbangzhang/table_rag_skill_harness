"""
Table RAG 执行链路追踪系统
─────────────────────────────────────────────────────────────────────
核心概念：
  Trace   — 一次完整查询的全链路树，包含所有子 Span
  Span    — 单个操作单元（RAG检索 / LLM调用 / pandas查询 / 分类 ...）
  SpanKind— span 颜色/归类（rag / llm / query / classify / pipeline）

使用方式（在任意 async 函数内）：
    from core.tracing import tracer, span

    async def my_func():
        with span("rag_search", SpanKind.RAG, inputs={"query": q}):
            hits = rag_engine.search(q)
            tracer.current_span().add_output("hits", len(hits))
"""
from core.tracing.model   import Span, Trace, SpanKind, SpanStatus
from core.tracing.context import tracer, span, start_trace, end_trace

__all__ = [
    "Span", "Trace", "SpanKind", "SpanStatus",
    "tracer", "span", "start_trace", "end_trace",
]
