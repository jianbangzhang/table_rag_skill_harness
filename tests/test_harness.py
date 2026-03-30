"""
Harness Pipeline + Skills Agent 测试（mock LLM + RAG）
"""
import sys, asyncio, pytest
from pathlib import Path
from unittest.mock import patch, AsyncMock

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from core.store import store
from core.tracing.context import end_trace
from approaches.harness.pipeline import (
    HarnessPipeline, Strategy, PipelineResult,
    RagOnlyStrategy, QueryOnlyStrategy,
    RagPlusQueryStrategy, ChainOfThoughtStrategy,
)

MOCK_ANSWER = "这是一个测试回答，包含了数据分析结果，华东地区销售额最高为 856000 元。"


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def setup_store():
    store.clear()
    df = pd.DataFrame({
        "地区":   ["华东","华南","华北","华西"],
        "产品":   ["笔记本","手机","平板","笔记本"],
        "销售额": [856000.0, 432000.0, 620000.0, 410000.0],
        "利润":   [236000.0, 152000.0, 170000.0, 110000.0],
    })
    store.register("test.csv","Sheet1",df)
    yield
    store.clear()
    end_trace()   # 清理残留 trace context


# ── RagOnly ───────────────────────────────────────────────────────────

class TestRagOnlyStrategy:
    @patch("core.rag.rag_engine.search", return_value=[
        {"text":"地区: 华东 | 销售额: 856000","table_id":"test__Sheet1",
         "row_index":0,"score":0.92}
    ])
    @patch("core.llm._do_chat", new_callable=AsyncMock, return_value=MOCK_ANSWER)
    def test_basic_run(self, mock_llm, mock_rag):
        r = asyncio.get_event_loop().run_until_complete(
            RagOnlyStrategy().execute("华东销售额？", None, 4))
        assert isinstance(r, PipelineResult)
        assert r.answer   == MOCK_ANSWER
        assert r.rag_hits == 1
        assert r.latency_ms > 0
        assert not r.error

    @patch("core.rag.rag_engine.search", return_value=[])
    @patch("core.llm._do_chat", new_callable=AsyncMock, return_value=MOCK_ANSWER)
    def test_empty_rag_still_calls_llm(self, mock_llm, mock_rag):
        r = asyncio.get_event_loop().run_until_complete(
            RagOnlyStrategy().execute("test", None, 4))
        assert mock_llm.called
        assert r.rag_hits == 0

    @patch("core.rag.rag_engine.search", return_value=[
        {"text":"t","table_id":"test__Sheet1","row_index":0,"score":0.8}
    ])
    @patch("core.llm._do_chat", new_callable=AsyncMock,
           side_effect=RuntimeError("API Key 未设置"))
    def test_llm_error_captured(self, mock_llm, mock_rag):
        r = asyncio.get_event_loop().run_until_complete(
            RagOnlyStrategy().execute("test", None, 4))
        assert r.error != ""
        assert r.answer == ""


# ── QueryOnly ────────────────────────────────────────────────────────

class TestQueryOnlyStrategy:
    @patch("core.llm._do_chat", new_callable=AsyncMock, side_effect=[
        '{"filter_expr":"","aggregate":"sum","group_by":"地区","sort_by":"销售额","sort_asc":false}',
        MOCK_ANSWER,
    ])
    def test_extracts_and_queries(self, mock_llm):
        r = asyncio.get_event_loop().run_until_complete(
            QueryOnlyStrategy().execute("各地区销售总额", None, 4))
        assert r.answer == MOCK_ANSWER
        assert r.query_rows >= 0

    @patch("core.llm._do_chat", new_callable=AsyncMock, side_effect=[
        "not valid json {{{",
        MOCK_ANSWER,
    ])
    def test_json_parse_failure_falls_back(self, mock_llm):
        r = asyncio.get_event_loop().run_until_complete(
            QueryOnlyStrategy().execute("统计问题", None, 4))
        # 不崩溃，应降级到 quick_stats
        assert not r.error or r.answer

    @patch("core.llm._do_chat", new_callable=AsyncMock, side_effect=[
        '{"filter_expr":"","aggregate":"","group_by":"","sort_by":"","sort_asc":true}',
        MOCK_ANSWER,
    ])
    def test_steps_recorded(self, mock_llm):
        r = asyncio.get_event_loop().run_until_complete(
            QueryOnlyStrategy().execute("test", None, 4))
        assert len(r.steps) >= 1


# ── RagPlusQuery ─────────────────────────────────────────────────────

class TestRagPlusQueryStrategy:
    @patch("core.rag.rag_engine.search", return_value=[
        {"text":"华东","table_id":"test__Sheet1","row_index":0,"score":0.88}
    ])
    @patch("core.llm._do_chat", new_callable=AsyncMock, return_value=MOCK_ANSWER)
    def test_uses_both(self, mock_llm, mock_rag):
        r = asyncio.get_event_loop().run_until_complete(
            RagPlusQueryStrategy().execute("综合分析", None, 4))
        assert r.rag_hits   == 1
        assert r.query_rows >= 0
        assert r.answer     == MOCK_ANSWER

    @patch("core.rag.rag_engine.search", return_value=[
        {"text":"x","table_id":"test__Sheet1","row_index":0,"score":0.5}
    ])
    @patch("core.llm._do_chat", new_callable=AsyncMock, return_value=MOCK_ANSWER)
    def test_steps_recorded(self, mock_llm, mock_rag):
        r = asyncio.get_event_loop().run_until_complete(
            RagPlusQueryStrategy().execute("test", None, 4))
        step_names = [s.step for s in r.steps]
        assert any("rag"  in n for n in step_names)
        assert any("stat" in n or "quick" in n for n in step_names)


# ── ChainOfThought ────────────────────────────────────────────────────

class TestChainOfThoughtStrategy:
    @patch("core.rag.rag_engine.search", return_value=[
        {"text":"x","table_id":"test__Sheet1","row_index":0,"score":0.7}
    ])
    @patch("core.llm._do_chat", new_callable=AsyncMock, side_effect=[
        '[{"step":"计算","type":"stat","focus":"销售额"},{"step":"分析","type":"rag","focus":"原因"}]',
        MOCK_ANSWER,
    ])
    def test_decompose_and_synthesize(self, mock_llm, mock_rag):
        r = asyncio.get_event_loop().run_until_complete(
            ChainOfThoughtStrategy().execute("为什么华西销售差？", None, 4))
        assert r.answer == MOCK_ANSWER
        assert len(r.steps) >= 2

    @patch("core.rag.rag_engine.search", return_value=[])
    @patch("core.llm._do_chat", new_callable=AsyncMock, side_effect=[
        "broken json {{",
        MOCK_ANSWER,
    ])
    def test_decompose_failure_falls_back(self, mock_llm, mock_rag):
        r = asyncio.get_event_loop().run_until_complete(
            ChainOfThoughtStrategy().execute("complex", None, 4))
        assert mock_llm.called   # 至少调用了 synthesis

    @patch("core.rag.rag_engine.search", return_value=[
        {"text":"x","table_id":"test__Sheet1","row_index":0,"score":0.7}
    ])
    @patch("core.llm._do_chat", new_callable=AsyncMock, side_effect=[
        '[{"step":"s1","type":"rag","focus":"f1"}]',
        MOCK_ANSWER,
    ])
    def test_step_count(self, mock_llm, mock_rag):
        r = asyncio.get_event_loop().run_until_complete(
            ChainOfThoughtStrategy().execute("test", None, 4))
        # decompose + at least 1 sub_step
        step_names = [s.step for s in r.steps]
        assert "decompose" in step_names


# ── HarnessPipeline ───────────────────────────────────────────────────

class TestHarnessPipeline:
    @patch("core.rag.rag_engine.search", return_value=[
        {"text":"x","table_id":"test__Sheet1","row_index":0,"score":0.8}
    ])
    @patch("core.llm._do_chat", new_callable=AsyncMock, return_value=MOCK_ANSWER)
    def test_run_one(self, mock_llm, mock_rag):
        h = HarnessPipeline()
        r = asyncio.get_event_loop().run_until_complete(
            h.run_one(Strategy.RAG_ONLY, "test", None, 4))
        assert isinstance(r, PipelineResult)
        assert r.strategy == Strategy.RAG_ONLY

    @patch("core.rag.rag_engine.search", return_value=[
        {"text":"x","table_id":"test__Sheet1","row_index":0,"score":0.8}
    ])
    @patch("core.llm._do_chat", new_callable=AsyncMock, return_value=MOCK_ANSWER)
    def test_run_all_returns_all_strategies(self, mock_llm, mock_rag):
        h       = HarnessPipeline()
        results = asyncio.get_event_loop().run_until_complete(
            h.run_all("test", None, 4))
        assert len(results) == len(Strategy)
        for s in Strategy:
            assert s.value in results

    @patch("core.rag.rag_engine.search", return_value=[])
    @patch("core.llm._do_chat", new_callable=AsyncMock,
           side_effect=RuntimeError("network error"))
    def test_run_all_errors_gracefully(self, mock_llm, mock_rag):
        h       = HarnessPipeline()
        results = asyncio.get_event_loop().run_until_complete(
            h.run_all("test", None, 4))
        assert all(isinstance(r, PipelineResult) for r in results.values())

    def test_pipeline_result_defaults(self):
        r = PipelineResult(strategy="test", answer="hello", latency_ms=123.4)
        assert r.answer     == "hello"
        assert r.latency_ms == 123.4
        assert r.rag_hits   == 0
        assert r.error      == ""
        assert r.steps      == []


# ── Skills Agent 路由测试 ─────────────────────────────────────────────

class TestSkillsAgentRouting:
    @patch("core.llm._do_chat", new_callable=AsyncMock, side_effect=[
        '{"filter_expr":"","aggregate":"sum","group_by":"地区","sort_by":"","sort_asc":true}',
        MOCK_ANSWER,
    ])
    @patch("core.rag.rag_engine.search", return_value=[])
    def test_stat_skill_uses_query_strategy(self, mock_rag, mock_llm):
        from approaches.skills.agent import SkillsAgent
        r = asyncio.get_event_loop().run_until_complete(
            SkillsAgent().run("各地区销售总额", force_skill="stat_analysis"))
        assert r.skill_name == "stat_analysis"
        assert r.strategy   == "query_then_llm"

    @patch("core.llm._do_chat", new_callable=AsyncMock, return_value=MOCK_ANSWER)
    @patch("core.rag.rag_engine.search", return_value=[
        {"text":"x","table_id":"test__Sheet1","row_index":0,"score":0.8}
    ])
    def test_search_skill_uses_rag_strategy(self, mock_rag, mock_llm):
        from approaches.skills.agent import SkillsAgent
        r = asyncio.get_event_loop().run_until_complete(
            SkillsAgent().run("查找华东记录", force_skill="semantic_search"))
        assert r.skill_name == "semantic_search"
        assert r.strategy   == "rag_then_llm"

    @patch("core.llm._do_chat", new_callable=AsyncMock, return_value=MOCK_ANSWER)
    @patch("core.rag.rag_engine.search", return_value=[
        {"text":"x","table_id":"test__Sheet1","row_index":0,"score":0.75}
    ])
    def test_reasoning_skill_uses_combined(self, mock_rag, mock_llm):
        from approaches.skills.agent import SkillsAgent
        r = asyncio.get_event_loop().run_until_complete(
            SkillsAgent().run("为什么华西销售差？", force_skill="complex_reasoning"))
        assert r.skill_name == "complex_reasoning"
        assert r.strategy   == "rag_and_query"

    @patch("core.llm._do_chat", new_callable=AsyncMock, return_value=MOCK_ANSWER)
    @patch("core.rag.rag_engine.search", return_value=[])
    def test_result_has_latency_and_model(self, mock_rag, mock_llm):
        from approaches.skills.agent import SkillsAgent
        r = asyncio.get_event_loop().run_until_complete(
            SkillsAgent().run("test", force_skill="semantic_search"))
        assert r.latency_ms >= 0
        assert isinstance(r.llm_model, str)

    @patch("core.llm._do_chat", new_callable=AsyncMock, return_value=MOCK_ANSWER)
    @patch("core.rag.rag_engine.search", return_value=[
        {"text":"x","table_id":"test__Sheet1","row_index":0,"score":0.8}
    ])
    def test_auto_classify_stat(self, mock_rag, mock_llm):
        """不强制 skill，自动分类统计问题"""
        from approaches.skills.agent import SkillsAgent
        r = asyncio.get_event_loop().run_until_complete(
            SkillsAgent().run("各地区销售总额是多少？各季度汇总"))
        assert r.skill_name == "stat_analysis"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
