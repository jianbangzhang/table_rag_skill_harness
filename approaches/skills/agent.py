"""
方式二: Skills Agent（含完整链路追踪）
"""
from __future__ import annotations
import json, logging, time
from pathlib import Path
from dataclasses import dataclass
import yaml

from core.store import store
from core.rag import rag_engine
from core.query import run_query, quick_stats
import core.llm as llm
from approaches.skills.classifier import classify

logger = logging.getLogger(__name__)


def _tracing():
    try:
        from core.tracing.context import tracer, span, aspan
        from core.tracing.model import SpanKind
        return tracer, span, aspan, SpanKind
    except Exception:
        return None, None, None, None


@dataclass
class Skill:
    name:          str
    description:   str
    keywords:      list[str]
    model_hint:    str
    strategy:      str
    system_prompt: str


@dataclass
class SkillResult:
    skill_name:    str
    strategy:      str
    answer:        str
    context_used:  str
    query_data:    dict
    latency_ms:    float
    llm_model:     str
    metadata:      dict


class SkillsAgent:
    SKILLS_FILE = Path(__file__).parent / "skills.yaml"

    def __init__(self):
        self._skills: dict[str, Skill] = {}
        self._load_skills()

    def _load_skills(self):
        with open(self.SKILLS_FILE, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        for item in data.get("skills", []):
            s = Skill(**item)
            self._skills[s.name] = s
        logger.info(f"Loaded {len(self._skills)} skills")

    def get_skill(self, name: str) -> Skill:
        return self._skills[name]

    def list_skills(self) -> list[str]:
        return list(self._skills.keys())

    async def run(self, question: str, table_id: str | None = None,
                  top_k: int = 8, force_skill: str | None = None) -> SkillResult:
        _tracer, _span, _aspan, SpanKind = _tracing()
        t0 = time.monotonic()

        # ── 顶层 pipeline span ────────────────────────────────────────
        pipe_ctx = _span("skills_pipeline", SpanKind.PIPELINE,
                         inputs={"question": question, "table_id": table_id,
                                 "force_skill": force_skill}) if _span else None

        if pipe_ctx:
            with pipe_ctx as ps:
                result = await self._run_inner(question, table_id, top_k,
                                               force_skill, t0, _span, _aspan, SpanKind)
                if _tracer:
                    cs = _tracer.current_span()
                    if cs:
                        cs.add_output("skill", result.skill_name)
                        cs.add_output("strategy", result.strategy)
                        cs.add_output("answer_len", len(result.answer))
        else:
            result = await self._run_inner(question, table_id, top_k,
                                           force_skill, t0, None, None, None)
        return result

    async def _run_inner(self, question, table_id, top_k,
                         force_skill, t0, _span, _aspan, SpanKind):
        # 1. 分类
        if _span and SpanKind:
            with _span("skill_classify", SpanKind.CLASSIFY,
                       inputs={"question": question, "force": force_skill}):
                skill_name = force_skill or await classify(question)
                from core.tracing.context import tracer as _t
                cs = _t.current_span()
                if cs: cs.add_output("skill", skill_name)
        else:
            skill_name = force_skill or await classify(question)

        skill = self._skills.get(skill_name, self._skills["complex_reasoning"])
        logger.info(f"Routing → skill={skill_name}, strategy={skill.strategy}")

        context    = ""
        query_data = {}

        # 2. 执行策略
        if skill.strategy == "query_then_llm":
            query_data = await self._run_stat(question, table_id, _span, SpanKind)

        elif skill.strategy == "rag_then_llm":
            if _span and SpanKind:
                with _span("rag_retrieve", SpanKind.RAG,
                           inputs={"query": question, "top_k": top_k}):
                    hits    = rag_engine.search(question, table_id, top_k)
                    context = rag_engine.format_context(hits)
                    from core.tracing.context import tracer as _t
                    cs = _t.current_span()
                    if cs:
                        cs.add_output("hits", len(hits))
                        cs.add_output("context_len", len(context))
            else:
                hits    = rag_engine.search(question, table_id, top_k)
                context = rag_engine.format_context(hits)

        elif skill.strategy == "rag_and_query":
            if _span and SpanKind:
                with _span("rag_retrieve", SpanKind.RAG,
                           inputs={"query": question, "top_k": top_k}):
                    hits    = rag_engine.search(question, table_id, top_k)
                    context = rag_engine.format_context(hits)
                    from core.tracing.context import tracer as _t
                    cs = _t.current_span()
                    if cs: cs.add_output("hits", len(hits))
            else:
                hits    = rag_engine.search(question, table_id, top_k)
                context = rag_engine.format_context(hits)

            tids = [table_id] if table_id else list({h["table_id"] for h in hits})
            for tid in tids:
                if store.exists(tid):
                    query_data[tid] = quick_stats(tid)

        # 3. 构造 prompt & LLM
        user_content = self._build_prompt(question, skill, context, query_data, table_id)
        answer = await llm.chat(
            [{"role": "user", "content": user_content}],
            system=skill.system_prompt,
            span_name=f"llm_{skill_name}",
        )

        latency = (time.monotonic() - t0) * 1000
        return SkillResult(
            skill_name=skill_name, strategy=skill.strategy,
            answer=answer, context_used=context, query_data=query_data,
            latency_ms=round(latency, 1), llm_model=llm.current()["model"],
            metadata={"question": question, "table_id": table_id, "top_k": top_k},
        )

    async def _run_stat(self, question, table_id, _span, SpanKind) -> dict:
        if not store.all_ids(): return {}
        tids = [table_id] if table_id else store.all_ids()[:2]
        results = {}
        for tid in tids:
            if not store.exists(tid): continue
            meta = store.meta(tid)
            extract_prompt = f"""从以下问题中提取 pandas 查询参数，输出 JSON（只输出 JSON）：
表格 {tid} 的列：{meta.columns}
问题：{question}
格式：{{"filter_expr":"","aggregate":"","group_by":"","sort_by":"","sort_asc":true}}"""
            try:
                raw    = await llm.chat([{"role":"user","content":extract_prompt}],
                                        span_name="llm_extract_params")
                raw    = raw.strip().replace("```json","").replace("```","").strip()
                params = json.loads(raw)
                qr = run_query(tid,
                    filter_expr=params.get("filter_expr",""),
                    aggregate=params.get("aggregate",""),
                    group_by=params.get("group_by",""),
                    sort_by=params.get("sort_by",""),
                    asc=params.get("sort_asc",True), limit=50)
                results[tid] = qr
            except Exception as e:
                logger.warning(f"Stat extract failed for {tid}: {e}")
                results[tid] = quick_stats(tid)
        return results

    def _build_prompt(self, question, skill, context, query_data, table_id) -> str:
        parts = []
        tids  = [table_id] if table_id else store.all_ids()
        lines = []
        for tid in tids:
            if store.exists(tid):
                m = store.meta(tid)
                lines.append(f"- {tid}（{m.rows}行）列：{m.columns}")
        if lines: parts.append("## 表格结构\n" + "\n".join(lines))
        if query_data: parts.append("## 统计数据\n" + json.dumps(query_data, ensure_ascii=False, indent=2))
        if context:    parts.append(f"## 语义上下文\n{context}")
        parts.append(f"## 问题\n{question}")
        return "\n\n---\n\n".join(parts)


skills_agent = SkillsAgent()
