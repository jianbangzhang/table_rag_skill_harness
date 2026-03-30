"""内存表注册中心 — 三种方式共用单例"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from pathlib import Path
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class TableMeta:
    table_id:  str
    file_path: str
    sheet:     str
    rows:      int
    cols:      int
    columns:   list[str]
    indexed:   bool = False


class TableStore:
    def __init__(self):
        self._dfs:   dict[str, pd.DataFrame] = {}
        self._meta:  dict[str, TableMeta]    = {}

    def register(self, file_path: str, sheet: str, df: pd.DataFrame) -> str:
        stem     = Path(file_path).stem
        base_id  = f"{stem}__{sheet}"
        table_id = base_id
        n = 2
        while table_id in self._dfs:
            table_id = f"{base_id}_{n}"; n += 1
        self._dfs[table_id]  = df
        self._meta[table_id] = TableMeta(table_id, file_path, sheet,
                                          len(df), len(df.columns), list(df.columns))
        logger.info(f"Registered {table_id} ({len(df)} rows)")
        return table_id

    def get(self, tid: str) -> pd.DataFrame:
        if tid not in self._dfs:
            raise KeyError(f"Table '{tid}' 不存在，请先 load")
        return self._dfs[tid]

    def meta(self, tid: str) -> TableMeta:
        return self._meta[tid]

    def list_tables(self) -> list[dict]:
        return [
            dict(table_id=m.table_id, file=Path(m.file_path).name,
                 sheet=m.sheet, rows=m.rows, cols=m.cols, indexed=m.indexed)
            for m in self._meta.values()
        ]

    def mark_indexed(self, tid: str):
        if tid in self._meta: self._meta[tid].indexed = True

    def exists(self, tid: str) -> bool: return tid in self._dfs
    def all_ids(self) -> list[str]: return list(self._dfs.keys())
    def clear(self): self._dfs.clear(); self._meta.clear()
    def __len__(self): return len(self._dfs)


store = TableStore()   # 全局单例
