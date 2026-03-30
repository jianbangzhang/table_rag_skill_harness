"""
Harness 评估器（含链路追踪）
对多策略输出进行自动评分，输出对比报告
指标：完整性 / 准确性 / 推理深度 / 延迟 / 综合分
"""
from __future__ import annotations
import json, logging
import core.llm as llm
from approaches.harness.pipeline import PipelineResult

logger = logging.getLogger(__name__)


def _tracing():
    try:
        from core.tracing.context import tracer, span
        from core.tracing.model import SpanKind
        return tracer, span, SpanKind
    except Exception:
        return None, None, None


EVAL_SYSTEM = """你是严格的数据分析质量评估员。
评估数据分析回答的质量，给出客观评分（0-10）和简短理由。
只输出 JSON，不要其他内容。"""


async def score_answer(question: str, answer: str,
                       strategy_name: str = "",
                       ref_data: str = "") -> dict:
    """
    用 LLM 对单个回答打分
    返回 {completeness, accuracy, reasoning_depth, overall, comment}
    """
    if not answer.strip():
        return {"completeness": 0, "accuracy": 0, "reasoning_depth": 0,
                "overall": 0, "comment": "回答为空"}

    ref_section = f"\n## 参考数据\n{ref_data}" if ref_data else ""
    prompt = f"""评估以下数据分析回答的质量，输出 JSON（只输出 JSON，无其他内容）：
{{
  "completeness": 0到10的数字,
  "accuracy": 0到10的数字,
  "reasoning_depth": 0到10的数字,
  "overall": 0到10的数字,
  "comment": "50字以内评价"
}}

## 问题
{question}{ref_section}

## 策略
{strategy_name or "未知"}

## 回答
{answer[:1500]}"""

    _tracer, _span, SpanKind = _tracing()
    try:
        raw = await llm.chat([{"role": "user", "content": prompt}],
                             EVAL_SYSTEM,
                             span_name=f"llm_score_{strategy_name or 'answer'}")
        raw = raw.strip().replace("```json","").replace("```","").strip()
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"Eval LLM failed for {strategy_name}: {e}")
        score = min(10, len(answer) // 100)
        return {"completeness": score, "accuracy": 5, "reasoning_depth": score,
                "overall": score, "comment": "LLM 评分失败，使用启发式评分"}


async def evaluate_all(
    question: str,
    results:  dict[str, PipelineResult],
) -> dict:
    """
    对所有策略的结果进行评估，生成对比报告
    每个评分调用都记录在当前 Trace 的 eval span 下
    """
    _tracer, _span, SpanKind = _tracing()

    async def _run():
        scores   = {}
        rankings = []

        for strategy_name, result in results.items():
            if result.error:
                scores[strategy_name] = {
                    "completeness": 0, "accuracy": 0, "reasoning_depth": 0,
                    "overall": 0, "overall_adj": 0,
                    "comment": f"执行出错: {result.error}",
                    "latency_ms": result.latency_ms,
                    "rag_hits":   result.rag_hits,
                    "query_rows": result.query_rows,
                }
                rankings.append((strategy_name, 0))
                continue

            if _span and SpanKind:
                with _span(f"score_{strategy_name}", SpanKind.EVAL,
                           inputs={"strategy": strategy_name,
                                   "answer_len": len(result.answer)}):
                    eval_score = await score_answer(question, result.answer,
                                                   strategy_name)
                    cs = _tracer.current_span() if _tracer else None
                    if cs:
                        cs.add_output("overall", eval_score.get("overall", 0))
                        cs.add_output("comment",  eval_score.get("comment", ""))
            else:
                eval_score = await score_answer(question, result.answer, strategy_name)

            # 延迟惩罚：超过 10s 每额外 5s 扣 0.5 分
            latency_penalty = max(0, (result.latency_ms - 10000) / 5000)
            overall_adj     = max(0, eval_score.get("overall", 5) - latency_penalty * 0.5)

            scores[strategy_name] = {
                **eval_score,
                "overall_adj": round(overall_adj, 2),
                "latency_ms":  result.latency_ms,
                "rag_hits":    result.rag_hits,
                "query_rows":  result.query_rows,
            }
            rankings.append((strategy_name, overall_adj))

        rankings.sort(key=lambda x: x[1], reverse=True)

        report = {
            "question": question,
            "scores":   scores,
            "ranking":  [r[0] for r in rankings],
            "winner":   rankings[0][0] if rankings else None,
            "summary":  _build_summary(scores, rankings),
        }

        if _tracer:
            cs = _tracer.current_span()
            if cs:
                cs.add_output("winner", report["winner"])
                cs.add_output("strategies_scored", len(scores))

        return report

    if _span and SpanKind:
        with _span("evaluate_all", SpanKind.EVAL,
                   inputs={"question": question[:80],
                           "strategies": list(results.keys())}):
            return await _run()
    return await _run()


def _build_summary(scores: dict, rankings: list[tuple]) -> str:
    lines = ["## 策略对比摘要\n"]
    for rank, (name, score) in enumerate(rankings, 1):
        s = scores[name]
        lines.append(
            f"{rank}. **{name}** — 综合分 {score:.1f} | "
            f"完整性 {s.get('completeness',0)} | "
            f"准确性 {s.get('accuracy',0)} | "
            f"推理深度 {s.get('reasoning_depth',0)} | "
            f"延迟 {s.get('latency_ms',0):.0f}ms"
        )
        if s.get("comment"):
            lines.append(f"   > {s['comment']}")
    return "\n".join(lines)
