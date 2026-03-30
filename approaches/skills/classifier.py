"""技能分类器 — 将查询路由到正确的 Skill"""
from __future__ import annotations
import re, logging
import core.llm as llm

logger = logging.getLogger(__name__)

# 分类规则（关键词快速匹配，LLM 作为 fallback）
KEYWORD_MAP = {
    "stat_analysis":    ["统计","总计","合计","平均","最大","最小","分组","汇总",
                         "比例","排名","sum","mean","max","min","count","avg",
                         "多少","总共","一共","均值","中位数","方差",
                         "总额","各地区","各类别","各季度","求和","计算"],
    "semantic_search":  ["找","查找","搜索","哪些","包含","相关","类似",
                         "有没有","筛选","search","find","like","similar",
                         "哪个","显示","列出","给我看"],
    "complex_reasoning":["为什么","原因","趋势","预测","分析","关联","影响",
                         "对比","建议","推断","why","trend","predict",
                         "recommend","怎么","如何","应该","能否"],
}


async def classify(question: str) -> str:
    """返回技能名称: stat_analysis | semantic_search | complex_reasoning"""
    q_lower = question.lower()

    # 快速关键词匹配
    scores = {skill: 0 for skill in KEYWORD_MAP}
    for skill, kws in KEYWORD_MAP.items():
        for kw in kws:
            if kw in q_lower:
                scores[skill] += 1

    best_score = max(scores.values())
    if best_score > 0:
        best = max(scores, key=scores.get)
        logger.debug(f"Keyword classify '{question[:30]}' → {best} (score={best_score})")
        return best

    # LLM fallback 分类
    prompt = f"""将以下数据查询分类到三个类别之一，只输出类别名，不要其他内容：
- stat_analysis  （统计、计算、求和、均值）
- semantic_search （查找、搜索、筛选）
- complex_reasoning （推理、分析、预测、原因）

查询：{question}

类别："""
    try:
        result = await llm.chat([{"role": "user", "content": prompt}])
        for skill in KEYWORD_MAP:
            if skill in result.lower():
                logger.debug(f"LLM classify '{question[:30]}' → {skill}")
                return skill
    except Exception as e:
        logger.warning(f"LLM classify failed: {e}")

    return "complex_reasoning"   # 默认兜底
