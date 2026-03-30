"""
方式三: Harness Pipeline（含完整链路追踪）
"""
from __future__ import annotations
import json, asyncio, logging, time
from dataclasses import dataclass, field
from enum import Enum

from core.store import store
from core.rag import rag_engine
from core.query import run_query, quick_stats
import core.llm as llm

logger = logging.getLogger(__name__)


class Strategy(str, Enum):
    RAG_ONLY         = "rag_only"
    QUERY_ONLY       = "query_only"
    RAG_PLUS_QUERY   = "rag_plus_query"
    CHAIN_OF_THOUGHT = "chain_of_thought"


@dataclass
class StepTrace:
    step:     str
    duration: float
    output:   str


@dataclass
class PipelineResult:
    strategy:     str
    answer:       str
    latency_ms:   float
    steps:        list[StepTrace] = field(default_factory=list)
    rag_hits:     int  = 0
    query_rows:   int  = 0
    input_tokens: int  = 0
    llm_model:    str  = ""
    error:        str  = ""


def _tracing():
    try:
        from core.tracing.context import tracer, span, aspan
        from core.tracing.model import SpanKind
        return tracer, span, aspan, SpanKind
    except Exception:
        return None, None, None, None


class _BaseStrategy:
    SYSTEM = "你是专业数据分析助手，只基于提供的数据回答问题，不编造信息，用中文回答。"
    NAME   = "base"

    async def execute(self, question: str, table_id: str | None,
                      top_k: int) -> PipelineResult:
        raise NotImplementedError


class RagOnlyStrategy(_BaseStrategy):
    NAME = "rag_only"

    async def execute(self, question, table_id, top_k):
        _tracer, _span, _aspan, SpanKind = _tracing()
        steps, t0 = [], time.monotonic()

        pipe_inputs = {"question": question, "table_id": table_id, "top_k": top_k}

        async def _run():
            # Step 1: RAG 检索（core/rag.py 内部已有 rag_vector_search span）
            ts   = time.monotonic()
            hits = rag_engine.search(question, table_id, top_k)
            steps.append(StepTrace("rag_search", time.monotonic()-ts,
                                   f"{len(hits)} hits, top={hits[0]['score'] if hits else 0}"))
            # Step 2: 格式化
            ctx  = rag_engine.format_context(hits)
            # Step 3: LLM
            ts   = time.monotonic()
            user = f"## 数据上下文\n{ctx}\n\n## 问题\n{question}"
            try:
                answer = await llm.chat([{"role":"user","content":user}],
                                        self.SYSTEM, span_name="llm_rag_answer")
                steps.append(StepTrace("llm_generate", time.monotonic()-ts,
                                       f"len={len(answer)}"))
            except Exception as e:
                return PipelineResult(Strategy.RAG_ONLY, "", (time.monotonic()-t0)*1000,
                                      steps, len(hits), 0, error=str(e))

            if _tracer:
                cs = _tracer.current_span()
                if cs:
                    cs.add_output("rag_hits", len(hits))
                    cs.add_output("answer_len", len(answer))

            return PipelineResult(Strategy.RAG_ONLY, answer,
                                  (time.monotonic()-t0)*1000, steps,
                                  len(hits), 0, llm_model=llm.current()["model"])

        if _span and SpanKind:
            with _span("harness_rag_only", SpanKind.PIPELINE, inputs=pipe_inputs):
                return await _run()
        return await _run()


class QueryOnlyStrategy(_BaseStrategy):
    NAME = "query_only"

    async def execute(self, question, table_id, top_k):
        _tracer, _span, _aspan, SpanKind = _tracing()
        steps, t0 = [], time.monotonic()
        tids       = [table_id] if table_id else store.all_ids()[:3]
        all_qdata  = {}

        async def _run():
            for tid in tids:
                if not store.exists(tid): continue
                meta = store.meta(tid)
                # LLM 提取参数
                ts      = time.monotonic()
                extract = f"""从问题提取查询参数，只输出 JSON：
列：{meta.columns}
问题：{question}
格式：{{"filter_expr":"","aggregate":"","group_by":"","sort_by":"","sort_asc":true}}"""
                try:
                    raw    = await llm.chat([{"role":"user","content":extract}],
                                            span_name="llm_extract_params")
                    raw    = raw.strip().replace("```json","").replace("```","").strip()
                    params = json.loads(raw)
                    steps.append(StepTrace(f"extract_{tid}", time.monotonic()-ts,
                                           json.dumps(params, ensure_ascii=False)))
                except Exception as e:
                    params = {}
                    steps.append(StepTrace(f"extract_{tid}", time.monotonic()-ts, f"err:{e}"))

                # pandas 查询（query.py 内部已有 pandas_query span）
                ts = time.monotonic()
                try:
                    qr = run_query(tid,
                        filter_expr=params.get("filter_expr",""),
                        aggregate=params.get("aggregate",""),
                        group_by=params.get("group_by",""),
                        sort_by=params.get("sort_by",""),
                        asc=params.get("sort_asc",True), limit=50)
                    all_qdata[tid] = qr
                    steps.append(StepTrace(f"query_{tid}", time.monotonic()-ts,
                                           f"rows={qr.get('returned',0)}"))
                except Exception as e:
                    all_qdata[tid] = quick_stats(tid)
                    steps.append(StepTrace(f"query_{tid}", time.monotonic()-ts, f"fallback:{e}"))

            # LLM 解读
            ts       = time.monotonic()
            data_str = json.dumps(all_qdata, ensure_ascii=False, indent=2)
            user     = f"## pandas 查询结果\n{data_str}\n\n## 问题\n{question}"
            total_r  = sum(v.get("returned",0) for v in all_qdata.values() if isinstance(v,dict))
            try:
                answer = await llm.chat([{"role":"user","content":user}],
                                        self.SYSTEM, span_name="llm_interpret")
                steps.append(StepTrace("llm_interpret", time.monotonic()-ts, f"len={len(answer)}"))
            except Exception as e:
                return PipelineResult(Strategy.QUERY_ONLY,"",
                                      (time.monotonic()-t0)*1000, steps, 0, total_r, error=str(e))

            if _tracer:
                cs = _tracer.current_span()
                if cs: cs.add_output("query_rows", total_r)

            return PipelineResult(Strategy.QUERY_ONLY, answer,
                                  (time.monotonic()-t0)*1000, steps,
                                  0, total_r, llm_model=llm.current()["model"])

        if _span and SpanKind:
            with _span("harness_query_only", SpanKind.PIPELINE,
                       inputs={"question": question, "table_id": table_id}):
                return await _run()
        return await _run()


class RagPlusQueryStrategy(_BaseStrategy):
    NAME = "rag_plus_query"

    async def execute(self, question, table_id, top_k):
        _tracer, _span, _aspan, SpanKind = _tracing()
        steps, t0 = [], time.monotonic()

        async def _run():
            # RAG
            ts   = time.monotonic()
            hits = rag_engine.search(question, table_id, top_k)
            steps.append(StepTrace("rag_search", time.monotonic()-ts, f"{len(hits)} hits"))
            # Stats
            ts   = time.monotonic()
            tids = [table_id] if table_id else list({h["table_id"] for h in hits})
            stat_data = {tid: quick_stats(tid) for tid in tids if store.exists(tid)}
            steps.append(StepTrace("quick_stats", time.monotonic()-ts,
                                   f"{len(stat_data)} tables"))
            # LLM
            ctx      = rag_engine.format_context(hits)
            stat_str = json.dumps(stat_data, ensure_ascii=False, indent=2)
            user     = (f"## 统计数据\n{stat_str}\n\n"
                        f"## 语义上下文\n{ctx}\n\n"
                        f"## 问题\n{question}")
            ts = time.monotonic()
            try:
                answer = await llm.chat([{"role":"user","content":user}],
                                        self.SYSTEM, span_name="llm_synthesis")
                steps.append(StepTrace("llm_synthesis", time.monotonic()-ts, f"len={len(answer)}"))
            except Exception as e:
                return PipelineResult(Strategy.RAG_PLUS_QUERY,"",
                                      (time.monotonic()-t0)*1000, steps, len(hits), 0, error=str(e))

            total_r = sum(v.get("rows",0) for v in stat_data.values())
            if _tracer:
                cs = _tracer.current_span()
                if cs:
                    cs.add_output("rag_hits", len(hits))
                    cs.add_output("stat_tables", len(stat_data))

            return PipelineResult(Strategy.RAG_PLUS_QUERY, answer,
                                  (time.monotonic()-t0)*1000, steps,
                                  len(hits), total_r, llm_model=llm.current()["model"])

        if _span and SpanKind:
            with _span("harness_rag_plus_query", SpanKind.PIPELINE,
                       inputs={"question": question, "table_id": table_id}):
                return await _run()
        return await _run()


class ChainOfThoughtStrategy(_BaseStrategy):
    NAME = "chain_of_thought"

    async def execute(self, question, table_id, top_k):
        _tracer, _span, _aspan, SpanKind = _tracing()
        steps, t0 = [], time.monotonic()
        tids       = [table_id] if table_id else store.all_ids()[:2]

        async def _run():
            # Step 1: 分解问题
            ts      = time.monotonic()
            schema  = "\n".join(f"- {t}: {store.meta(t).columns}"
                                for t in tids if store.exists(t))
            decomp  = f"""把以下复杂问题分解为2-3个子步骤，只输出JSON列表：
[{{"step":"描述","type":"rag|stat","focus":"关键词"}}]
可用表格：{schema}
问题：{question}"""
            try:
                raw       = await llm.chat([{"role":"user","content":decomp}],
                                           span_name="llm_decompose")
                raw       = raw.strip().replace("```json","").replace("```","").strip()
                sub_steps = json.loads(raw)
            except Exception:
                sub_steps = [{"step": question, "type": "rag", "focus": question}]
            steps.append(StepTrace("decompose", time.monotonic()-ts,
                                   f"{len(sub_steps)} sub-steps"))
            if _tracer:
                cs = _tracer.current_span()
                if cs: cs.add_output("sub_steps", len(sub_steps))

            # Step 2: 逐步执行
            evidence = []
            for i, ss in enumerate(sub_steps[:3]):
                ts = time.monotonic()
                if ss.get("type") == "stat" and tids and store.exists(tids[0]):
                    qr  = run_query(tids[0], aggregate="mean", limit=20)
                    evidence.append(f"子步骤{i+1}（{ss['step']}）:\n"
                                    + json.dumps(qr.get("data",[])[:5], ensure_ascii=False))
                else:
                    hits = rag_engine.search(ss.get("focus", question), table_id, max(2, top_k//2))
                    evidence.append(f"子步骤{i+1}（{ss['step']}）:\n"
                                    + rag_engine.format_context(hits[:3]))
                steps.append(StepTrace(f"sub_step_{i+1}", time.monotonic()-ts,
                                       ss.get("step","")))

            # Step 3: 综合推理
            ts           = time.monotonic()
            evidence_str = "\n\n".join(evidence)
            cot_sys      = self.SYSTEM + "\n\n请展示推理过程（Chain of Thought），分步骤给出分析，最后给出结论。"
            user         = (f"## 收集到的证据\n{evidence_str}\n\n"
                            f"## 原始问题\n{question}\n\n请综合证据，逐步推理并给出答案。")
            try:
                answer = await llm.chat([{"role":"user","content":user}],
                                        cot_sys, span_name="llm_cot_synthesis")
                steps.append(StepTrace("cot_synthesis", time.monotonic()-ts, f"len={len(answer)}"))
            except Exception as e:
                return PipelineResult(Strategy.CHAIN_OF_THOUGHT,"",
                                      (time.monotonic()-t0)*1000, steps, 0, 0, error=str(e))

            return PipelineResult(Strategy.CHAIN_OF_THOUGHT, answer,
                                  (time.monotonic()-t0)*1000, steps,
                                  0, 0, llm_model=llm.current()["model"])

        if _span and SpanKind:
            with _span("harness_chain_of_thought", SpanKind.PIPELINE,
                       inputs={"question": question}):
                return await _run()
        return await _run()


class HarnessPipeline:
    STRATEGIES = {
        Strategy.RAG_ONLY:         RagOnlyStrategy(),
        Strategy.QUERY_ONLY:       QueryOnlyStrategy(),
        Strategy.RAG_PLUS_QUERY:   RagPlusQueryStrategy(),
        Strategy.CHAIN_OF_THOUGHT: ChainOfThoughtStrategy(),
    }

    async def run_one(self, strategy: Strategy, question: str,
                      table_id: str | None = None, top_k: int = 8) -> PipelineResult:
        impl = self.STRATEGIES[strategy]
        try:
            return await impl.execute(question, table_id, top_k)
        except Exception as e:
            logger.error(f"Strategy {strategy} failed: {e}", exc_info=True)
            return PipelineResult(strategy, "", 0, error=str(e))

    async def run_all(self, question: str, table_id: str | None = None,
                      top_k: int = 8,
                      strategies: list[Strategy] | None = None) -> dict[str, PipelineResult]:
        targets = strategies or list(Strategy)
        tasks   = {s: asyncio.create_task(self.run_one(s, question, table_id, top_k))
                   for s in targets}
        results = {}
        for s, task in tasks.items():
            try:    results[s.value] = await task
            except Exception as e:
                results[s.value] = PipelineResult(s, "", 0, error=str(e))
        return results


harness = HarnessPipeline()
