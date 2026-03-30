"""
异步上下文追踪器
─────────────────────────────────────────────────────────────────────
使用 contextvars.ContextVar 跨 async 函数传播当前 Trace 和 Span，
无需显式传参。

用法：
    # 在请求入口开始一个 trace
    trace = start_trace("skills", question="各地区销售额")

    # 在任意子函数里用 span() context manager
    async with span("rag_search", SpanKind.RAG, inputs={"query": q}):
        hits = rag_engine.search(q)
        tracer.current_span().add_output("hits", len(hits))

    # 请求结束时收尾
    end_trace()
"""
from __future__ import annotations
import time, logging, collections
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import AsyncGenerator, Generator

from core.tracing.model import Span, Trace, SpanKind, SpanStatus

logger = logging.getLogger(__name__)

# ── Context vars（async-safe，每个 task 独立一份） ───────────────────
_current_trace: ContextVar[Trace | None]  = ContextVar("current_trace", default=None)
_current_span:  ContextVar[Span  | None]  = ContextVar("current_span",  default=None)


class TracerManager:
    """
    全局 Tracer 单例
    - 管理当前 Trace / Span（通过 contextvars）
    - 存储最近 N 条 Trace（内存环形队列）
    - 提供 SSE 订阅（新 trace 完成时推送）
    """

    MAX_TRACES = 200   # 最多保留的历史 trace 数

    def __init__(self):
        self._traces: collections.OrderedDict[str, Trace] = collections.OrderedDict()
        self._subscribers: list  = []   # SSE 回调列表

    # ── 当前 Trace / Span 访问 ────────────────────────────────────────

    def current_trace(self) -> Trace | None:
        return _current_trace.get()

    def current_span(self) -> Span | None:
        return _current_span.get()

    # ── Trace 生命周期 ────────────────────────────────────────────────

    def new_trace(self, approach: str, question: str = "",
                  table_id: str | None = None) -> Trace:
        """创建新 Trace，绑定到当前 async context"""
        trace = Trace(approach=approach, question=question, table_id=table_id)
        _current_trace.set(trace)
        _current_span.set(None)
        logger.debug(f"Trace started: {trace.trace_id} [{approach}]")
        return trace

    def finish_trace(self) -> Trace | None:
        """收尾当前 Trace，存入历史"""
        trace = _current_trace.get()
        if trace:
            self._store(trace)
            _current_trace.set(None)
            _current_span.set(None)
            self._notify(trace)
        return trace

    def _store(self, trace: Trace):
        self._traces[trace.trace_id] = trace
        # 超出上限则删最旧的
        while len(self._traces) > self.MAX_TRACES:
            self._traces.popitem(last=False)

    # ── Span 操作 ─────────────────────────────────────────────────────

    def begin_span(self, name: str, kind: SpanKind = SpanKind.OTHER,
                   inputs: dict | None = None,
                   metadata: dict | None = None) -> Span:
        """开始一个 Span，自动挂到当前 Span 作为子节点"""
        trace    = _current_trace.get()
        parent   = _current_span.get()

        new_span = Span(
            name=name, kind=kind,
            parent_id=parent.span_id if parent else None,
            inputs=inputs or {},
            metadata=metadata or {},
        )

        if trace:
            trace.add_span(new_span)
            if parent is None and trace.root_span is None:
                trace.root_span = new_span
            if parent:
                parent.children.append(new_span)

        _current_span.set(new_span)
        logger.debug(f"  Span begin: {name} [{kind.value}]")
        return new_span

    def end_span(self, span: Span, status: SpanStatus = SpanStatus.OK,
                 error: str = ""):
        """结束 Span，恢复父 Span 为当前"""
        span.finish(status, error)
        # 恢复父 span
        trace = _current_trace.get()
        if trace and span.parent_id:
            parent = trace.get_span(span.parent_id)
            _current_span.set(parent)
        else:
            _current_span.set(None)
        logger.debug(
            f"  Span end: {span.name} [{span.status.value}] {span.duration_ms:.1f}ms"
        )

    # ── 历史查询 ──────────────────────────────────────────────────────

    def list_traces(self, limit: int = 50) -> list[dict]:
        traces = list(self._traces.values())
        return [t.summary() for t in reversed(traces[-limit:])]

    def get_trace(self, trace_id: str) -> Trace | None:
        return self._traces.get(trace_id)

    def get_trace_dict(self, trace_id: str) -> dict | None:
        t = self.get_trace(trace_id)
        return t.to_dict() if t else None

    def clear(self):
        self._traces.clear()

    # ── SSE 订阅 ─────────────────────────────────────────────────────

    def subscribe(self, callback):
        self._subscribers.append(callback)

    def unsubscribe(self, callback):
        self._subscribers = [c for c in self._subscribers if c != callback]

    def _notify(self, trace: Trace):
        for cb in list(self._subscribers):
            try:
                cb(trace.summary())
            except Exception as e:
                logger.warning(f"SSE notify error: {e}")


# ── 全局单例 ─────────────────────────────────────────────────────────
tracer = TracerManager()


# ── 便捷 context managers ─────────────────────────────────────────────

@contextmanager
def span(name: str, kind: SpanKind = SpanKind.OTHER,
         inputs: dict | None = None,
         metadata: dict | None = None) -> Generator[Span, None, None]:
    """
    同步 context manager，自动开始/结束 span。

    用法：
        with span("pandas_query", SpanKind.QUERY, inputs={"filter": expr}):
            result = run_query(...)
            tracer.current_span().add_output("rows", result["returned"])
    """
    s = tracer.begin_span(name, kind, inputs, metadata)
    try:
        yield s
        tracer.end_span(s, SpanStatus.OK)
    except Exception as e:
        tracer.end_span(s, SpanStatus.ERROR, str(e))
        raise


@asynccontextmanager
async def aspan(name: str, kind: SpanKind = SpanKind.OTHER,
                inputs: dict | None = None,
                metadata: dict | None = None) -> AsyncGenerator[Span, None]:
    """
    异步 context manager，用于 async 函数内。

    用法：
        async with aspan("llm_chat", SpanKind.LLM, inputs={"model": model}):
            answer = await llm.chat(messages)
            tracer.current_span().add_output("len", len(answer))
    """
    s = tracer.begin_span(name, kind, inputs, metadata)
    try:
        yield s
        tracer.end_span(s, SpanStatus.OK)
    except Exception as e:
        tracer.end_span(s, SpanStatus.ERROR, str(e))
        raise


def start_trace(approach: str, question: str = "",
                table_id: str | None = None) -> Trace:
    return tracer.new_trace(approach, question, table_id)


def end_trace() -> Trace | None:
    return tracer.finish_trace()
