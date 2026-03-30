"""
Core 层单元测试 — 不依赖 LLM API 和 ChromaDB
覆盖：parser / store / query / rag serialization / skill classifier
"""
import sys, pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from core.parser import parse_file, df_schema, df_num_stats
from core.store  import TableStore
from core.query  import run_query, quick_stats


# ── Fixtures ─────────────────────────────────────────────────────────

@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "地区":   ["华东","华南","华北","华西","华东"],
        "产品":   ["笔记本","手机","平板","笔记本","手机"],
        "季度":   ["Q1","Q1","Q1","Q2","Q2"],
        "销售额": [856000.0, 432000.0, 620000.0, 410000.0, 580000.0],
        "成本":   [620000.0, 280000.0, 450000.0, 300000.0, 377000.0],
    })


@pytest.fixture
def csv_path(tmp_path, sample_df) -> Path:
    p = tmp_path / "test.csv"
    sample_df.to_csv(p, index=False, encoding="utf-8")
    return p


@pytest.fixture(autouse=True)
def reset_global_store():
    from core.store import store
    store.clear()
    yield
    store.clear()


# ── Parser ────────────────────────────────────────────────────────────

class TestParser:
    def test_parse_csv(self, csv_path):
        sheets = parse_file(csv_path)
        assert len(sheets) == 1
        df = list(sheets.values())[0]
        assert len(df) == 5
        assert "销售额" in df.columns

    def test_numeric_inference(self, csv_path):
        sheets = parse_file(csv_path)
        df = list(sheets.values())[0]
        assert pd.api.types.is_numeric_dtype(df["销售额"])
        assert pd.api.types.is_numeric_dtype(df["成本"])

    def test_column_normalization(self, tmp_path):
        df = pd.DataFrame({"销售 金额": [1,2], "产品-名称": ["A","B"]})
        p  = tmp_path / "t.csv"
        df.to_csv(p, index=False, encoding="utf-8")
        sheets = parse_file(p)
        cols = list(list(sheets.values())[0].columns)
        assert all(" " not in c and "-" not in c for c in cols)

    def test_df_schema(self, sample_df):
        schema = df_schema(sample_df)
        assert len(schema) == 5
        assert all("column" in s and "dtype" in s and "non_null" in s for s in schema)

    def test_df_num_stats(self, sample_df):
        stats = df_num_stats(sample_df)
        assert "销售额" in stats
        assert stats["销售额"]["max"] == 856000.0
        assert stats["销售额"]["min"] == 410000.0

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            parse_file("/nonexistent/path.csv")

    def test_unsupported_format(self, tmp_path):
        p = tmp_path / "test.json"
        p.write_text("{}")
        with pytest.raises(ValueError):
            parse_file(p)

    def test_empty_rows_dropped(self, tmp_path):
        import pandas as pd
        df = pd.DataFrame({"a": [1, None, 3, None]})
        p  = tmp_path / "e.csv"
        df.to_csv(p, index=False)
        sheets = parse_file(p)
        result = list(sheets.values())[0]
        assert len(result) == 2   # None 行应被删除


# ── Store ─────────────────────────────────────────────────────────────

class TestStore:
    def test_register_and_get(self, sample_df):
        s   = TableStore()
        tid = s.register("f.csv", "Sheet1", sample_df)
        assert s.exists(tid)
        df  = s.get(tid)
        assert len(df) == 5

    def test_table_id_format(self, sample_df):
        s   = TableStore()
        tid = s.register("my_file.csv", "Sheet1", sample_df)
        assert "my_file" in tid
        assert "Sheet1"  in tid

    def test_duplicate_gets_suffix(self, sample_df):
        s  = TableStore()
        t1 = s.register("f.csv", "S", sample_df)
        t2 = s.register("f.csv", "S", sample_df)
        assert t1 != t2
        assert t2.endswith("_2")

    def test_triple_duplicate(self, sample_df):
        s  = TableStore()
        t1 = s.register("f.csv", "S", sample_df)
        t2 = s.register("f.csv", "S", sample_df)
        t3 = s.register("f.csv", "S", sample_df)
        assert len({t1, t2, t3}) == 3

    def test_meta_fields(self, sample_df):
        s   = TableStore()
        tid = s.register("my_file.xlsx", "Data", sample_df)
        m   = s.meta(tid)
        assert m.rows    == 5
        assert m.cols    == 5
        assert m.indexed is False
        assert m.file_path == "my_file.xlsx"

    def test_mark_indexed(self, sample_df):
        s   = TableStore()
        tid = s.register("f.csv", "S", sample_df)
        s.mark_indexed(tid)
        assert s.meta(tid).indexed is True

    def test_list_tables(self, sample_df):
        s = TableStore()
        s.register("a.csv", "S1", sample_df)
        s.register("b.csv", "S2", sample_df)
        tables = s.list_tables()
        assert len(tables) == 2
        assert all("table_id" in t and "rows" in t for t in tables)

    def test_get_nonexistent_raises(self):
        s = TableStore()
        with pytest.raises(KeyError):
            s.get("nonexistent")

    def test_all_ids(self, sample_df):
        s = TableStore()
        s.register("a.csv", "S", sample_df)
        s.register("b.csv", "S", sample_df)
        assert len(s.all_ids()) == 2

    def test_clear(self, sample_df):
        s   = TableStore()
        s.register("f.csv", "S", sample_df)
        s.clear()
        assert len(s) == 0


# ── Query Engine ──────────────────────────────────────────────────────

class TestQueryEngine:
    @pytest.fixture(autouse=True)
    def inject_store(self, sample_df):
        from core.store import store
        self.tid = store.register("test.csv", "Sheet1", sample_df)

    def test_no_filter_returns_all(self):
        r = run_query(self.tid)
        assert r["total_rows"] == 5

    def test_filter_expr(self):
        r = run_query(self.tid, filter_expr="销售额 > 500000")
        assert r["returned"] > 0
        for row in r["data"]:
            assert float(row["销售额"]) > 500000

    def test_filter_string(self):
        r = run_query(self.tid, filter_expr="地区 == '华东'")
        assert r["returned"] == 2

    def test_aggregate_sum(self):
        r = run_query(self.tid, aggregate="sum")
        assert r["returned"] == 1
        assert "销售额" in r["columns"]

    def test_aggregate_mean(self):
        r = run_query(self.tid, aggregate="mean")
        assert r["returned"] == 1

    def test_aggregate_count(self):
        r = run_query(self.tid, aggregate="count")
        assert r["returned"] == 1

    def test_group_by_sum(self):
        from core.store import store
        df = store.get(self.tid)
        unique_regions = df["地区"].nunique()
        r = run_query(self.tid, aggregate="sum", group_by="地区")
        assert r["returned"] == unique_regions

    def test_sort_desc(self):
        r = run_query(self.tid, sort_by="销售额", asc=False)
        values = [float(row["销售额"]) for row in r["data"]]
        assert values == sorted(values, reverse=True)

    def test_sort_asc(self):
        r = run_query(self.tid, sort_by="销售额", asc=True)
        values = [float(row["销售额"]) for row in r["data"]]
        assert values == sorted(values)

    def test_column_filter(self):
        r = run_query(self.tid, columns=["地区","销售额"])
        assert set(r["columns"]).issubset({"地区","销售额"})

    def test_limit(self):
        r = run_query(self.tid, limit=2)
        assert r["returned"] == 2
        assert r["total_rows"] == 5

    def test_invalid_filter_returns_error(self):
        r = run_query(self.tid, filter_expr="INVALID >>> EXPR")
        assert "error" in r

    def test_invalid_aggregate_returns_error(self):
        r = run_query(self.tid, aggregate="invalid_fn")
        assert "error" in r

    def test_nonexistent_table_raises(self):
        with pytest.raises(KeyError):
            run_query("nonexistent__table")

    def test_quick_stats_structure(self):
        stats = quick_stats(self.tid)
        assert "rows"         in stats
        assert "numeric_cols" in stats
        assert "stats"        in stats
        assert stats["rows"]  == 5

    def test_quick_stats_values(self):
        stats = quick_stats(self.tid)
        s = stats["stats"]["销售额"]
        assert s["max"]  == 856000.0
        assert s["min"]  == 410000.0
        assert s["sum"]  == 856000+432000+620000+410000+580000

    def test_combine_filter_and_sort(self):
        r = run_query(self.tid, filter_expr="销售额 > 400000",
                      sort_by="销售额", asc=False, limit=3)
        assert r["returned"] <= 3
        if r["returned"] > 1:
            vals = [float(row["销售额"]) for row in r["data"]]
            assert vals == sorted(vals, reverse=True)


# ── Skills Classifier ─────────────────────────────────────────────────

class TestSkillsClassifier:
    def _kw_classify(self, question: str) -> str:
        from approaches.skills.classifier import KEYWORD_MAP
        q = question.lower()
        scores = {s: sum(1 for kw in kws if kw in q)
                  for s, kws in KEYWORD_MAP.items()}
        best = max(scores.values())
        return max(scores, key=scores.get) if best > 0 else "complex_reasoning"

    def test_stat_keywords(self):
        assert self._kw_classify("各地区销售总额是多少") == "stat_analysis"
        assert self._kw_classify("平均利润率 sum mean") == "stat_analysis"
        assert self._kw_classify("按季度汇总统计")      == "stat_analysis"
        assert self._kw_classify("各类别合计")          == "stat_analysis"

    def test_search_keywords(self):
        assert self._kw_classify("查找销售额超过50万的记录") == "semantic_search"
        assert self._kw_classify("哪些产品包含电子类别")     == "semantic_search"
        assert self._kw_classify("搜索华东地区订单")         == "semantic_search"

    def test_reasoning_keywords(self):
        assert self._kw_classify("为什么华西地区销售差") == "complex_reasoning"
        assert self._kw_classify("分析销售趋势建议")     == "complex_reasoning"
        assert self._kw_classify("预测下季度表现")       == "complex_reasoning"

    def test_default_fallback(self):
        assert self._kw_classify("xyzxyz unknown")       == "complex_reasoning"
        assert self._kw_classify("")                      == "complex_reasoning"

    def test_mixed_keywords_highest_wins(self):
        # 同时包含 stat 和 search 关键词，stat 词更多
        result = self._kw_classify("统计并找出各地区总额均值")
        assert result in ("stat_analysis", "semantic_search")   # 取分数高的


# ── RAG 序列化 ────────────────────────────────────────────────────────

class TestRAGSerialization:
    def test_row_to_text_normal(self, sample_df):
        from core.rag import _row_to_text
        row  = sample_df.iloc[0]
        text = _row_to_text(row)
        assert "华东"   in text
        assert "856000" in text
        assert "|"      in text

    def test_empty_cells_excluded(self):
        import numpy as np
        from core.rag import _row_to_text
        row  = pd.Series({"a": np.nan, "b": "", "c": None, "d": "ok"})
        text = _row_to_text(row)
        assert "ok" in text
        assert "nan" not in text.lower()
        assert text.count("| ") <= 0   # 只有一个字段

    def test_long_cell_truncated(self):
        from core.rag import _row_to_text
        from core.config import rag_cfg
        df   = pd.DataFrame({"col": ["x" * 500]})
        row  = df.iloc[0]
        text = _row_to_text(row)
        # col 值应被截断到 MAX_CELL_LEN
        assert len(text) <= rag_cfg.MAX_CELL_LEN + len("col: ") + 5

    def test_multiple_fields(self, sample_df):
        from core.rag import _row_to_text
        row  = sample_df.iloc[0]
        text = _row_to_text(row)
        # 应包含所有非空字段
        parts = [p.strip() for p in text.split("|")]
        assert len(parts) >= 3   # 至少 地区、产品、销售额

    def test_all_empty_returns_empty_string(self):
        import numpy as np
        from core.rag import _row_to_text
        row = pd.Series({"a": np.nan, "b": np.nan})
        assert _row_to_text(row) == ""


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
