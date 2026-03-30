"""
基准测试运行器（含链路追踪）
对同一问题集分别运行 Skills Agent、Harness 全策略
每个 case 自动记录 Trace，输出 JSON 报告 + trace_ids
"""
from __future__ import annotations
import asyncio, json, time, logging, datetime
from dataclasses import dataclass, field, asdict
from pathlib import Path

from core.store import store
from core.rag import rag_engine
from core.parser import parse_file
from core.tracing.context import tracer, span, start_trace, end_trace
from core.tracing.model import SpanKind
from approaches.skills.agent import skills_agent
from approaches.harness.pipeline import harness, Strategy, PipelineResult
from approaches.harness.evaluator import evaluate_all

logger = logging.getLogger(__name__)


DEFAULT_QUESTIONS = [
    # 统计类
    {"question": "各地区的销售总额是多少？哪个地区最高？",  "type": "stat"},
    {"question": "各产品类别的平均利润率分别是多少？",       "type": "stat"},
    {"question": "按季度统计销售额，找出最好和最差的季度",   "type": "stat"},
    # 检索类
    {"question": "找出销售额超过 80 万的所有记录",           "type": "search"},
    {"question": "哪些产品属于电子类别？列出详情",           "type": "search"},
    {"question": "查找华东地区所有季度的销售记录",           "type": "search"},
    # 推理类
    {"question": "为什么华西地区销售额偏低？有什么改进建议？","type": "reasoning"},
    {"question": "分析各季度销售趋势，哪个季度增长最明显？", "type": "reasoning"},
    {"question": "哪类产品的利润率最高，电子还是服装？原因是什么？","type": "reasoning"},
]


@dataclass
class BenchmarkCase:
    question:       str
    qtype:          str
    skills_result:  dict  = field(default_factory=dict)
    harness_results: dict = field(default_factory=dict)
    eval_report:    dict  = field(default_factory=dict)
    total_time_ms:  float = 0.0
    trace_ids:      dict  = field(default_factory=dict)  # approach → trace_id


@dataclass
class BenchmarkReport:
    timestamp:   str
    table_ids:   list[str]
    total_cases: int
    cases:       list[dict]
    summary:     dict
    trace_count: int = 0


class BenchmarkRunner:

    def __init__(self, output_dir: Path = Path("data/benchmark")):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── 数据加载 ─────────────────────────────────────────────────────

    async def load_data(self, file_path: str) -> list[str]:
        trace = start_trace("benchmark_load", question=f"load:{Path(file_path).name}")
        table_ids = []
        with span("parse_and_index", SpanKind.PARSE,
                  inputs={"file": Path(file_path).name}):
            sheets = parse_file(file_path)
            cs = tracer.current_span()
            if cs: cs.add_output("sheets", len(sheets))
            for sname, df in sheets.items():
                tid = store.register(file_path, sname, df)
                if rag_engine.is_ready:
                    rag_engine.index(tid, df)
                    store.mark_indexed(tid)
                table_ids.append(tid)
        end_trace()
        return table_ids

    # ── 单个 Case ────────────────────────────────────────────────────

    async def run_case(self, q: str, qtype: str,
                       table_id: str | None) -> BenchmarkCase:
        case = BenchmarkCase(question=q, qtype=qtype)
        t0   = time.monotonic()

        # ── Skills Agent（独立 Trace）──────────────────────────────────
        skills_trace = start_trace("skills", question=q, table_id=table_id)
        try:
            sr = await skills_agent.run(q, table_id)
            case.skills_result = {
                "answer":     sr.answer,
                "skill":      sr.skill_name,
                "strategy":   sr.strategy,
                "latency_ms": sr.latency_ms,
            }
        except Exception as e:
            case.skills_result = {"error": str(e)}
        finally:
            st = end_trace()
            case.trace_ids["skills"] = st.trace_id if st else None

        # ── Harness 全策略（独立 Trace）───────────────────────────────
        harness_trace = start_trace("harness_all", question=q, table_id=table_id)
        try:
            harness_outputs = await harness.run_all(q, table_id, top_k=6)
            case.harness_results = {
                name: {
                    "answer":     r.answer[:600],
                    "latency_ms": r.latency_ms,
                    "rag_hits":   r.rag_hits,
                    "query_rows": r.query_rows,
                    "error":      r.error,
                    "steps":      len(r.steps),
                }
                for name, r in harness_outputs.items()
            }
        except Exception as e:
            harness_outputs = {}
            case.harness_results = {"error": str(e)}
        finally:
            ht = end_trace()
            case.trace_ids["harness"] = ht.trace_id if ht else None

        # ── 评估（独立 Trace）─────────────────────────────────────────
        eval_trace = start_trace("eval", question=q)
        try:
            all_results = dict(harness_outputs)
            all_results["skills_agent"] = PipelineResult(
                strategy="skills_agent",
                answer=case.skills_result.get("answer", ""),
                latency_ms=case.skills_result.get("latency_ms", 0),
            )
            eval_report = await evaluate_all(q, all_results)
            case.eval_report = eval_report
        except Exception as e:
            case.eval_report = {"error": str(e)}
        finally:
            et = end_trace()
            case.trace_ids["eval"] = et.trace_id if et else None

        case.total_time_ms = (time.monotonic() - t0) * 1000
        logger.info(
            f"Case done: '{q[:40]}' "
            f"winner={case.eval_report.get('winner')} "
            f"time={case.total_time_ms:.0f}ms"
        )
        return case

    # ── 完整基准测试 ──────────────────────────────────────────────────

    async def run(
        self,
        file_path: str,
        questions: list[dict] | None = None,
        table_id:  str | None = None,
    ) -> BenchmarkReport:
        questions = questions or DEFAULT_QUESTIONS
        tids      = await self.load_data(file_path)
        tid       = table_id or (tids[0] if tids else None)

        logger.info(f"Benchmark start: {len(questions)} cases, table_id={tid}")
        cases = []
        for i, q_item in enumerate(questions, 1):
            logger.info(f"  Case {i}/{len(questions)}: {q_item['question'][:50]}")
            case = await self.run_case(
                q_item["question"], q_item.get("type", "unknown"), tid)
            cases.append(asdict(case))

        summary = self._summarize(cases)

        report = BenchmarkReport(
            timestamp=datetime.datetime.now().isoformat(),
            table_ids=tids,
            total_cases=len(cases),
            cases=cases,
            summary=summary,
            trace_count=len(tracer._traces),
        )

        out_path = self.output_dir / "benchmark_report.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(asdict(report), f, ensure_ascii=False, indent=2)
        logger.info(f"Report saved: {out_path} | total traces: {report.trace_count}")
        return report

    # ── 汇总统计 ─────────────────────────────────────────────────────

    def _summarize(self, cases: list[dict]) -> dict:
        all_strategies = [
            "rag_only", "query_only", "rag_plus_query",
            "chain_of_thought", "skills_agent",
        ]
        win_counts  = {s: 0 for s in all_strategies}
        avg_latency = {s: [] for s in all_strategies}
        avg_scores  = {s: [] for s in all_strategies}
        by_type: dict[str, dict] = {}

        for case in cases:
            qtype = case.get("qtype", "unknown")
            ev    = case.get("eval_report", {})
            winner = ev.get("winner")
            if winner in win_counts:
                win_counts[winner] += 1

            # 按问题类型统计
            if qtype not in by_type:
                by_type[qtype] = {s: [] for s in all_strategies}

            for s, sc in ev.get("scores", {}).items():
                if s in avg_latency:
                    avg_latency[s].append(sc.get("latency_ms", 0))
                    avg_scores[s].append(sc.get("overall_adj", sc.get("overall", 0)))
                if s in by_type.get(qtype, {}):
                    by_type[qtype][s].append(sc.get("overall_adj", sc.get("overall", 0)))

        # 按类型平均分
        type_avg = {
            qtype: {
                s: round(sum(v)/len(v), 2) if v else 0
                for s, v in sdict.items()
            }
            for qtype, sdict in by_type.items()
        }

        # 推荐策略：综合分最高
        avg_sc = {
            s: round(sum(v)/len(v), 2) if v else 0
            for s, v in avg_scores.items()
        }
        recommendation = max(avg_sc, key=avg_sc.get) if avg_sc else "N/A"

        return {
            "win_counts":    win_counts,
            "avg_latency_ms": {
                s: round(sum(v)/len(v), 1) if v else 0
                for s, v in avg_latency.items()
            },
            "avg_overall_score": avg_sc,
            "by_question_type":  type_avg,
            "recommendation":    recommendation,
            "insight": _generate_insight(win_counts, avg_sc, avg_latency),
        }


def _generate_insight(win_counts: dict, avg_scores: dict, avg_latency: dict) -> str:
    """生成文字洞察（不调用 LLM，纯规则）"""
    if not any(win_counts.values()):
        return "暂无足够数据生成洞察"
    winner   = max(win_counts, key=win_counts.get)
    fastest  = min(avg_latency, key=lambda s: avg_latency[s][0]
                   if avg_latency[s] else float("inf"))
    slowest  = max(avg_latency, key=lambda s: sum(avg_latency[s])/len(avg_latency[s])
                   if avg_latency[s] else 0)
    best_sc  = max(avg_scores, key=avg_scores.get)
    lines = [
        f"胜率最高: {winner}（{win_counts[winner]} 次）",
        f"平均分最高: {best_sc}（{avg_scores[best_sc]:.1f}/10）",
        f"平均分最低: {min(avg_scores, key=avg_scores.get)}",
    ]
    return " | ".join(lines)


runner = BenchmarkRunner()
