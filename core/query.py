"""Pandas 精确查询引擎（含链路追踪）"""
from __future__ import annotations
import logging
import pandas as pd
from core.store import store

logger = logging.getLogger(__name__)

SAFE_AGG = {"count","sum","mean","avg","max","min","std","var","median","nunique","first","last"}


def _tracing():
    try:
        from core.tracing.context import tracer, span
        from core.tracing.model import SpanKind
        return tracer, span, SpanKind
    except Exception:
        return None, None, None


def run_query(
    table_id:    str,
    filter_expr: str  = "",
    columns:     list[str] | None = None,
    sort_by:     str  = "",
    asc:         bool = True,
    limit:       int  = 100,
    aggregate:   str  = "",
    group_by:    str  = "",
) -> dict:
    _tracer, _span, SpanKind = _tracing()
    inputs = {
        "table_id": table_id, "filter_expr": filter_expr or None,
        "aggregate": aggregate or None, "group_by": group_by or None,
        "sort_by": sort_by or None, "limit": limit,
    }
    if _span and SpanKind:
        with _span("pandas_query", SpanKind.QUERY, inputs=inputs) as s:
            result = _do_query(table_id, filter_expr, columns, sort_by, asc, limit, aggregate, group_by)
            if _tracer:
                cs = _tracer.current_span()
                if cs:
                    cs.add_output("returned", result.get("returned", 0))
                    cs.add_output("total_rows", result.get("total_rows", 0))
                    cs.add_output("has_error", "error" in result)
            return result
    return _do_query(table_id, filter_expr, columns, sort_by, asc, limit, aggregate, group_by)


def _do_query(table_id, filter_expr, columns, sort_by, asc, limit, aggregate, group_by) -> dict:
    df = store.get(table_id).copy()
    if columns:
        valid = [c for c in columns if c in df.columns]
        if valid: df = df[valid]
    if filter_expr:
        try: df = df.query(filter_expr, engine="python")
        except Exception as e:
            return {"error": f"filter_expr 解析失败: {e}",
                    "columns": list(store.get(table_id).columns)}
    if aggregate:
        fn = aggregate.lower().replace("avg", "mean")
        if fn not in SAFE_AGG:
            return {"error": f"不支持的聚合: {aggregate}"}
        num_df = df.select_dtypes(include="number")
        if num_df.empty: return {"error": "没有数值列可聚合"}
        if group_by and group_by in df.columns:
            try:   df = getattr(df.groupby(group_by)[num_df.columns], fn)().reset_index()
            except: df = df.groupby(group_by)[num_df.columns].agg(fn).reset_index()
        else:
            df = pd.DataFrame([getattr(num_df, fn)()])
    if sort_by and sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=asc)
    total = len(df)
    df    = df.head(limit)
    return {
        "table_id": table_id, "filter": filter_expr or None,
        "aggregate": aggregate or None, "group_by": group_by or None,
        "sort_by": sort_by or None, "total_rows": total,
        "returned": len(df), "columns": list(df.columns),
        "data": df.fillna("").astype(str).to_dict(orient="records"),
    }


def quick_stats(table_id: str) -> dict:
    _tracer, _span, SpanKind = _tracing()
    if _span and SpanKind:
        with _span("quick_stats", SpanKind.QUERY, inputs={"table_id": table_id}):
            result = _do_quick_stats(table_id)
            cs = _tracer.current_span() if _tracer else None
            if cs: cs.add_output("numeric_cols", result.get("numeric_cols", []))
            return result
    return _do_quick_stats(table_id)


def _do_quick_stats(table_id: str) -> dict:
    df  = store.get(table_id)
    num = df.select_dtypes(include="number")
    return {
        "rows": len(df), "cols": len(df.columns),
        "numeric_cols": list(num.columns),
        "stats": {
            col: {"min": round(float(num[col].min()),4),
                  "max": round(float(num[col].max()),4),
                  "mean": round(float(num[col].mean()),4),
                  "sum":  round(float(num[col].sum()),4)}
            for col in num.columns if num[col].notna().any()
        }
    }
