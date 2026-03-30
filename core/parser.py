"""Excel / CSV 解析器 — 三种方式共用"""
from __future__ import annotations
import re, logging
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)

EXCEL_EXTS = {".xlsx", ".xls", ".xlsm"}
CSV_EXTS   = {".csv", ".tsv"}


def _norm_col(name: str) -> str:
    name = str(name).strip()
    name = re.sub(r"[\s\-\/\\]+", "_", name)
    name = re.sub(r"[^\w\u4e00-\u9fff]", "", name)
    return name or "col"


def parse_file(path: str | Path, sheet: str | None = None) -> dict[str, pd.DataFrame]:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    ext = path.suffix.lower()

    if ext in EXCEL_EXTS:
        raw = pd.read_excel(path, sheet_name=sheet, dtype=str,
                            na_values=["", "N/A", "NA", "null"], keep_default_na=True)
        sheets = raw if isinstance(raw, dict) else {str(sheet or "Sheet1"): raw}
    elif ext in CSV_EXTS:
        sep = "\t" if ext == ".tsv" else ","
        for enc in ["utf-8", "utf-8-sig", "gbk", "latin1"]:
            try:
                df = pd.read_csv(path, sep=sep, dtype=str, encoding=enc,
                                 na_values=["", "N/A", "null"], keep_default_na=True)
                sheets = {path.stem: df}
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError(f"无法解码 {path.name}")
    else:
        raise ValueError(f"不支持的格式: {ext}")

    result = {}
    for k, df in sheets.items():
        df = df.dropna(how="all").reset_index(drop=True)
        df.columns = [_norm_col(c) for c in df.columns]
        # 数值推断
        for col in df.columns:
            try:
                converted = pd.to_numeric(df[col], errors="coerce")
                if converted.notna().sum() > len(df) * 0.5:
                    df[col] = converted
            except Exception:
                pass
        if not df.empty:
            result[str(k)] = df
    return result


def df_schema(df: pd.DataFrame) -> list[dict]:
    return [
        {
            "column":   col,
            "dtype":    str(df[col].dtype),
            "non_null": int(df[col].notna().sum()),
            "unique":   int(df[col].nunique()),
            "sample":   str(df[col].dropna().iloc[0]) if df[col].notna().any() else "",
        }
        for col in df.columns
    ]


def df_num_stats(df: pd.DataFrame) -> dict:
    stats = {}
    for col in df.select_dtypes(include="number").columns:
        s = df[col].dropna()
        if len(s):
            stats[col] = {
                "min": round(float(s.min()), 4), "max": round(float(s.max()), 4),
                "mean": round(float(s.mean()), 4), "sum": round(float(s.sum()), 4),
            }
    return stats
