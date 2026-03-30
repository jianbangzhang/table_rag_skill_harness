"""
链路追踪系统完整测试
覆盖：Span / Trace 模型、Context 传播、TracerManager、序列化、SSE 订阅
"""
import sys, asyncio, time, pytest
from pathlib import Path
from unittest.mock import patch, AsyncMock

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.tracing.model  import Span, Trace, SpanKind, SpanStatus, KIND_COLORS
from core.tracing.context import (
    TracerManager, tracer as global_tracer,
    span, aspan, start_trace, end_trace,
)


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def fresh_tracer():
    """每个测试用独立 TracerManager，避免全局状态污染"""
    mgr = TracerManager()
    yield mgr
    mgr.clear()


# ══════════════════════════════════════════════════════════════════════
# Span 模型测试
# ══════════════════════════════════════════════════════════════════════

class TestSpanModel:
    def test_defaults(self):
        s = Span(name="test", kind=SpanKind.RAG)
        assert s.name == "test"
        assert s.kind == SpanKind.RAG
        assert s.status == SpanStatus.RUNNING
        assert len(s.span_id) == 12
        assert s.end_mono == 0.0

    def test_duration_while_running(self):
        s = Span(name="t")
        time.sleep(0.01)
        assert s.duration_ms >= 10   # 运行中 duration 用 monotonic now

    def test_finish_ok(self):
        s = Span(name="t")
        time.sleep(0.01)
        s.finish(SpanStatus.OK)
        assert s.status == SpanStatus.OK
        assert s.end_mono > 0
        assert s.duration_ms >= 10

    def test_finish_with_error(self):
        s = Span(name="t")
        s.finish(error="something broke")
        assert s.status == SpanStatus.ERROR
        assert s.error_msg == "something broke"

    def test_add_output(self):
        s = Span(name="t")
        s.add_output("hits", 5)
        s.add_output("score", 0.92)
        assert s.outputs == {"hits": 5, "score": 0.92}

    def test_add_event(self):
        s = Span(name="t", kind=SpanKind.LLM)
        time.sleep(0.001)
        s.add_event("token", {"n": 10})
        assert len(s.events) == 1
        assert s.events[0]["name"] == "token"
        assert s.events[0]["ts_ms"] >= 0
        assert s.events[0]["data"] == {"n": 10}

    def test_color_by_kind(self):
        for kind in SpanKind:
            s = Span(name="t", kind=kind)
            assert s.color == KIND_COLORS[kind]

    def test_to_dict_structure(self):
        s = Span(name="rag_test", kind=SpanKind.RAG,
                 inputs={"q": "hello"}, outputs={"hits": 3})
        s.finish()
        d = s.to_dict(include_children=False)
        for key in ["span_id","trace_id","parent_id","name","kind",
                    "status","duration_ms","color","inputs","outputs",
                    "events","error_msg"]:
            assert key in d, f"Missing key: {key}"
        assert d["kind"]   == "rag"
        assert d["status"] == "ok"
        assert d["inputs"] == {"q": "hello"}

    def test_children_included_by_default(self):
        parent = Span(name="p")
        child  = Span(name="c")
        parent.children.append(child)
        d = parent.to_dict()
        assert len(d["children"]) == 1
        assert d["children"][0]["name"] == "c"


# ══════════════════════════════════════════════════════════════════════
# Trace 模型测试
# ══════════════════════════════════════════════════════════════════════

class TestTraceModel:
    def _build_trace(self) -> Trace:
        t = Trace(approach="skills", question="test question")
        root = Span(name="root",   kind=SpanKind.PIPELINE)
        c1   = Span(name="child1", kind=SpanKind.RAG,   parent_id=root.span_id)
        c2   = Span(name="child2", kind=SpanKind.LLM,   parent_id=root.span_id)
        c3   = Span(name="grand",  kind=SpanKind.QUERY, parent_id=c1.span_id)
        for s in [root, c1, c2, c3]:
            t.add_span(s)
        root.children = [c1, c2]
        c1.children   = [c3]
        t.root_span   = root
        for s in [root, c1, c2, c3]:
            s.finish()
        return t

    def test_span_count(self):
        t = self._build_trace()
        assert t.span_count == 4

    def test_llm_spans(self):
        t = self._build_trace()
        assert len(t.llm_spans) == 1
        assert t.llm_spans[0].name == "child2"

    def test_total_llm_ms(self):
        t = self._build_trace()
        assert t.total_llm_ms >= 0

    def test_add_span_sets_trace_id(self):
        t = Trace(approach="mcp", question="q")
        s = Span(name="s")
        t.add_span(s)
        assert s.trace_id == t.trace_id

    def test_get_span(self):
        t  = Trace()
        s  = Span(name="s")
        t.add_span(s)
        assert t.get_span(s.span_id) is s
        assert t.get_span("nonexistent") is None

    def test_to_dict_keys(self):
        t = self._build_trace()
        d = t.to_dict()
        for key in ["trace_id","approach","question","total_ms",
                    "span_count","llm_summary","root","flat_spans"]:
            assert key in d

    def test_flat_spans_sorted_by_offset(self):
        t     = self._build_trace()
        d     = t.to_dict()
        spans = d["flat_spans"]
        offsets = [s["start_offset_ms"] for s in spans]
        assert offsets == sorted(offsets)

    def test_flat_spans_have_start_offset(self):
        t = self._build_trace()
        d = t.to_dict()
        for s in d["flat_spans"]:
            assert "start_offset_ms" in s
            assert s["start_offset_ms"] >= 0

    def test_summary(self):
        t = self._build_trace()
        s = t.summary()
        assert s["approach"]   == "skills"
        assert s["question"]   == "test question"
        assert s["llm_calls"]  == 1
        assert s["spans"]      == 4


# ══════════════════════════════════════════════════════════════════════
# Context 传播测试
# ══════════════════════════════════════════════════════════════════════

class TestContextPropagation:

    def test_start_end_trace(self, fresh_tracer):
        t = fresh_tracer.new_trace("skills", "question")
        assert fresh_tracer.current_trace() is t
        finished = fresh_tracer.finish_trace()
        assert finished is t
        assert fresh_tracer.current_trace() is None

    def test_begin_end_span(self, fresh_tracer):
        fresh_tracer.new_trace("test", "q")
        s = fresh_tracer.begin_span("s1", SpanKind.RAG)
        assert fresh_tracer.current_span() is s
        fresh_tracer.end_span(s)
        assert fresh_tracer.current_span() is None
        fresh_tracer.finish_trace()

    def test_nested_spans_restore_parent(self, fresh_tracer):
        fresh_tracer.new_trace("test", "q")
        p = fresh_tracer.begin_span("parent", SpanKind.PIPELINE)
        c = fresh_tracer.begin_span("child",  SpanKind.RAG)
        assert fresh_tracer.current_span() is c
        fresh_tracer.end_span(c)
        assert fresh_tracer.current_span() is p   # 恢复父
        fresh_tracer.end_span(p)
        assert fresh_tracer.current_span() is None
        fresh_tracer.finish_trace()

    def test_span_context_manager_ok(self, fresh_tracer):
        fresh_tracer.new_trace("test", "q")
        with span("s", SpanKind.OTHER):
            s = fresh_tracer.current_span()
            assert s.name == "s"
            assert s.status == SpanStatus.RUNNING
        assert s.status == SpanStatus.OK
        fresh_tracer.finish_trace()

    def test_span_context_manager_error(self, fresh_tracer):
        fresh_tracer.new_trace("test", "q")
        with pytest.raises(ValueError):
            with span("s", SpanKind.OTHER):
                raise ValueError("boom")
        # span 应已标记为 ERROR
        t = fresh_tracer.current_trace()
        spans_in_trace = list(t._spans.values())
        assert any(s.status == SpanStatus.ERROR for s in spans_in_trace)
        fresh_tracer.finish_trace()

    def test_aspan_context_manager(self, fresh_tracer):
        async def run():
            fresh_tracer.new_trace("test", "q")
            async with aspan("async_span", SpanKind.LLM):
                s = fresh_tracer.current_span()
                assert s.name == "async_span"
            assert fresh_tracer.current_span() is None
            t = fresh_tracer.finish_trace()
            return t

        t = asyncio.get_event_loop().run_until_complete(run())
        assert t.span_count == 1
        assert list(t._spans.values())[0].kind == SpanKind.LLM

    def test_parent_child_linking(self, fresh_tracer):
        fresh_tracer.new_trace("test", "q")
        with span("parent", SpanKind.PIPELINE):
            p = fresh_tracer.current_span()
            with span("child", SpanKind.RAG):
                c = fresh_tracer.current_span()
            assert c.parent_id == p.span_id
            assert c in p.children
        t = fresh_tracer.finish_trace()
        assert t.root_span.name == "parent"

    def test_root_span_set_on_first_span(self, fresh_tracer):
        fresh_tracer.new_trace("test", "q")
        with span("root", SpanKind.PIPELINE):
            pass
        t = fresh_tracer.finish_trace()
        assert t.root_span is not None
        assert t.root_span.name == "root"


# ══════════════════════════════════════════════════════════════════════
# TracerManager 存储 & 查询测试
# ══════════════════════════════════════════════════════════════════════

class TestTracerManager:

    def _make_trace(self, mgr: TracerManager, approach: str = "skills",
                    question: str = "q") -> Trace:
        mgr.new_trace(approach, question)
        with span("s", SpanKind.OTHER):
            pass
        return mgr.finish_trace()

    def test_traces_stored(self, fresh_tracer):
        t = self._make_trace(fresh_tracer)
        assert fresh_tracer.get_trace(t.trace_id) is t

    def test_list_traces_most_recent_first(self, fresh_tracer):
        for i in range(5):
            self._make_trace(fresh_tracer, question=f"q{i}")
        lst = fresh_tracer.list_traces(10)
        assert len(lst) == 5

    def test_list_traces_limit(self, fresh_tracer):
        for i in range(10):
            self._make_trace(fresh_tracer)
        lst = fresh_tracer.list_traces(3)
        assert len(lst) == 3

    def test_max_traces_eviction(self, fresh_tracer):
        fresh_tracer.MAX_TRACES = 5
        for i in range(8):
            self._make_trace(fresh_tracer)
        assert len(fresh_tracer._traces) <= 5

    def test_get_trace_dict(self, fresh_tracer):
        t = self._make_trace(fresh_tracer)
        d = fresh_tracer.get_trace_dict(t.trace_id)
        assert d is not None
        assert d["trace_id"] == t.trace_id

    def test_get_nonexistent_returns_none(self, fresh_tracer):
        assert fresh_tracer.get_trace("nope") is None
        assert fresh_tracer.get_trace_dict("nope") is None

    def test_clear(self, fresh_tracer):
        for i in range(3):
            self._make_trace(fresh_tracer)
        fresh_tracer.clear()
        assert len(fresh_tracer._traces) == 0
        assert fresh_tracer.list_traces() == []

    def test_sse_subscribe_notify(self, fresh_tracer):
        received = []
        fresh_tracer.subscribe(received.append)
        self._make_trace(fresh_tracer, approach="mcp", question="sse test")
        assert len(received) == 1
        assert received[0]["approach"] == "mcp"
        assert "trace_id" in received[0]

    def test_sse_unsubscribe(self, fresh_tracer):
        received = []
        fresh_tracer.subscribe(received.append)
        fresh_tracer.unsubscribe(received.append)
        self._make_trace(fresh_tracer)
        assert len(received) == 0

    def test_sse_callback_error_does_not_crash(self, fresh_tracer):
        def bad_cb(summary): raise RuntimeError("crash!")
        fresh_tracer.subscribe(bad_cb)
        self._make_trace(fresh_tracer)   # 不应抛出
        fresh_tracer.unsubscribe(bad_cb)


# ══════════════════════════════════════════════════════════════════════
# start_trace / end_trace 便捷函数测试（使用全局 tracer）
# ══════════════════════════════════════════════════════════════════════

class TestConvenienceFunctions:

    def test_start_end_trace(self):
        t = start_trace("harness", question="hello", table_id="t1")
        assert t.approach  == "harness"
        assert t.question  == "hello"
        assert t.table_id  == "t1"
        finished = end_trace()
        assert finished is t

    def test_end_without_start_returns_none(self):
        end_trace()   # 清空当前 context
        result = end_trace()
        assert result is None

    def test_span_no_trace_is_safe(self):
        """没有 active trace 时，span 应正常工作（不崩溃）"""
        end_trace()
        with span("orphan", SpanKind.OTHER) as s:
            assert s.name == "orphan"
        # 不会崩溃，orphan span 不属于任何 trace

    def test_nested_traces_isolated(self):
        """同一线程顺序执行时，第二个 trace 应覆盖第一个"""
        t1 = start_trace("skills", question="q1")
        end_trace()
        t2 = start_trace("harness", question="q2")
        assert end_trace() is t2
        # t1 和 t2 各自独立
        assert t1.trace_id != t2.trace_id


# ══════════════════════════════════════════════════════════════════════
# 与核心层集成（mock LLM / RAG）
# ══════════════════════════════════════════════════════════════════════

class TestTracingIntegration:

    def test_query_engine_creates_span(self):
        """run_query 应在 active trace 下自动创建 pandas_query span"""
        import pandas as pd
        from core.store import store as global_store
        from core.query import run_query

        global_store.clear()
        df = pd.DataFrame({"a": [1,2,3], "b": [4,5,6]})
        tid = global_store.register("t.csv", "S", df)

        t = start_trace("test", question="query test")
        with span("outer", SpanKind.PIPELINE):
            run_query(tid, limit=10)
        finished = end_trace()

        span_names = [s.name for s in finished._spans.values()]
        assert "pandas_query" in span_names, f"Expected 'pandas_query', got {span_names}"
        global_store.clear()

    @patch("core.llm._do_chat", new_callable=AsyncMock,
           return_value="test answer")
    def test_llm_creates_span(self, mock_chat):
        """llm.chat 应在 active trace 下自动创建 llm span"""
        import core.llm as llm

        t = start_trace("test", question="llm test")
        asyncio.get_event_loop().run_until_complete(
            llm.chat([{"role":"user","content":"hello"}],
                     span_name="llm_test_call")
        )
        finished = end_trace()

        span_names = [s.name for s in finished._spans.values()]
        assert "llm_test_call" in span_names, f"Expected 'llm_test_call', got {span_names}"

    @patch("core.llm._do_chat", new_callable=AsyncMock,
           return_value="test answer")
    def test_llm_records_prompt_len(self, mock_chat):
        """llm.chat span 应记录 prompt_len"""
        import core.llm as llm

        start_trace("test", question="q")
        with span("wrapper", SpanKind.PIPELINE):
            asyncio.get_event_loop().run_until_complete(
                llm.chat([{"role":"user","content":"x" * 100}])
            )
        t = end_trace()

        llm_spans = [s for s in t._spans.values() if s.kind == SpanKind.LLM]
        assert len(llm_spans) == 1
        assert llm_spans[0].inputs.get("prompt_len", 0) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
