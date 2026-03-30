"""
Span / Trace 数据模型
─────────────────────────────────────────────────────────────────────
设计原则：
  - Span 是树形结构（parent_id → children）
  - 时间用 monotonic clock（精度 μs），对外转 ms
  - inputs / outputs / metadata 存任意 JSON-able 数据
  - 序列化为 dict 供 API 和 UI 使用
"""
from __future__ import annotations
import time, uuid
from enum import Enum
from dataclasses import dataclass, field
from typing import Any


class SpanKind(str, Enum):
    PIPELINE = "pipeline"   # 顶层 approach 节点
    RAG      = "rag"        # 向量检索
    LLM      = "llm"        # LLM 调用
    QUERY    = "query"      # pandas 查询
    CLASSIFY = "classify"   # skill 分类
    PARSE    = "parse"      # 文件解析
    EVAL     = "eval"       # 评估打分
    OTHER    = "other"


class SpanStatus(str, Enum):
    RUNNING = "running"
    OK      = "ok"
    ERROR   = "error"


# 每种 kind 的颜色（与 UI 保持一致）
KIND_COLORS: dict[SpanKind, str] = {
    SpanKind.PIPELINE: "#534AB7",   # purple
    SpanKind.RAG:      "#185FA5",   # blue
    SpanKind.LLM:      "#993556",   # pink
    SpanKind.QUERY:    "#BA7517",   # amber
    SpanKind.CLASSIFY: "#0F6E56",   # teal
    SpanKind.PARSE:    "#3B6D11",   # green
    SpanKind.EVAL:     "#993C1D",   # coral
    SpanKind.OTHER:    "#5F5E5A",   # gray
}


@dataclass
class Span:
    span_id:   str        = field(default_factory=lambda: uuid.uuid4().hex[:12])
    trace_id:  str        = ""
    parent_id: str | None = None
    name:      str        = ""
    kind:      SpanKind   = SpanKind.OTHER
    status:    SpanStatus = SpanStatus.RUNNING

    # 时间
    start_mono: float = field(default_factory=time.monotonic)
    end_mono:   float = 0.0

    # 数据
    inputs:   dict[str, Any] = field(default_factory=dict)
    outputs:  dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    events:   list[dict]     = field(default_factory=list)   # 时序事件（流式token等）
    error_msg: str           = ""

    # 子 span（仅在构建树时填充，不做直接追踪）
    children: list["Span"] = field(default_factory=list)

    # ── 操作 ──────────────────────────────────────────────────────────

    def finish(self, status: SpanStatus = SpanStatus.OK, error: str = ""):
        self.end_mono   = time.monotonic()
        self.status     = status if not error else SpanStatus.ERROR
        self.error_msg  = error

    def add_output(self, key: str, value: Any):
        self.outputs[key] = value

    def add_event(self, name: str, data: dict | None = None):
        self.events.append({
            "name": name,
            "ts_ms": round((time.monotonic() - self.start_mono) * 1000, 2),
            "data": data or {},
        })

    # ── 计算属性 ─────────────────────────────────────────────────────

    @property
    def duration_ms(self) -> float:
        end = self.end_mono if self.end_mono else time.monotonic()
        return round((end - self.start_mono) * 1000, 2)

    @property
    def color(self) -> str:
        return KIND_COLORS.get(self.kind, "#888")

    # ── 序列化 ───────────────────────────────────────────────────────

    def to_dict(self, include_children: bool = True) -> dict:
        d = {
            "span_id":    self.span_id,
            "trace_id":   self.trace_id,
            "parent_id":  self.parent_id,
            "name":       self.name,
            "kind":       self.kind.value,
            "status":     self.status.value,
            "duration_ms": self.duration_ms,
            "start_offset_ms": 0.0,   # 由 Trace 填充（相对 trace 开始）
            "color":      self.color,
            "inputs":     self.inputs,
            "outputs":    self.outputs,
            "metadata":   self.metadata,
            "events":     self.events,
            "error_msg":  self.error_msg,
        }
        if include_children:
            d["children"] = [c.to_dict() for c in self.children]
        return d


@dataclass
class Trace:
    trace_id:  str          = field(default_factory=lambda: uuid.uuid4().hex[:16])
    approach:  str          = ""                 # mcp / skills / harness
    question:  str          = ""
    table_id:  str | None   = None
    root_span: Span | None  = None

    # 扁平 span 索引（span_id → Span），用于快速 lookup
    _spans: dict[str, Span] = field(default_factory=dict)

    start_wall: float = field(default_factory=time.time)   # wall clock，用于显示

    # ── 构建 ─────────────────────────────────────────────────────────

    def add_span(self, span: Span) -> Span:
        span.trace_id = self.trace_id
        self._spans[span.span_id] = span
        return span

    def get_span(self, span_id: str) -> Span | None:
        return self._spans.get(span_id)

    # ── 计算属性 ─────────────────────────────────────────────────────

    @property
    def total_ms(self) -> float:
        return self.root_span.duration_ms if self.root_span else 0.0

    @property
    def span_count(self) -> int:
        return len(self._spans)

    @property
    def llm_spans(self) -> list[Span]:
        return [s for s in self._spans.values() if s.kind == SpanKind.LLM]

    @property
    def total_llm_ms(self) -> float:
        return sum(s.duration_ms for s in self.llm_spans)

    # ── 序列化 ───────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        """返回含完整 span 树的 dict，start_offset 相对 root 开始时间"""
        root_mono = self.root_span.start_mono if self.root_span else 0.0
        # 给每个 span 计算 start_offset（相对 root）
        for s in self._spans.values():
            s.to_dict   # 触发属性初始化
        root_dict = self._build_tree_dict(self.root_span, root_mono) if self.root_span else {}

        llm_calls = [
            {"name": s.name, "duration_ms": s.duration_ms,
             "prompt_len": s.inputs.get("prompt_len", 0),
             "output_len": s.outputs.get("output_len", 0),
             "model": s.metadata.get("model", "")}
            for s in self.llm_spans
        ]

        return {
            "trace_id":    self.trace_id,
            "approach":    self.approach,
            "question":    self.question,
            "table_id":    self.table_id,
            "total_ms":    self.total_ms,
            "span_count":  self.span_count,
            "start_wall":  self.start_wall,
            "llm_summary": {
                "count":    len(llm_calls),
                "total_ms": round(self.total_llm_ms, 2),
                "calls":    llm_calls,
            },
            "root":        root_dict,
            "flat_spans":  self._flat_list(root_mono),
        }

    def _build_tree_dict(self, span: Span, root_mono: float) -> dict:
        if span is None:
            return {}
        d = span.to_dict(include_children=False)
        d["start_offset_ms"] = round((span.start_mono - root_mono) * 1000, 2)
        d["children"] = [self._build_tree_dict(c, root_mono) for c in span.children]
        return d

    def _flat_list(self, root_mono: float) -> list[dict]:
        """按开始时间排序的扁平 span 列表，供瀑布图使用"""
        result = []
        for s in self._spans.values():
            d = s.to_dict(include_children=False)
            d["start_offset_ms"] = round((s.start_mono - root_mono) * 1000, 2)
            result.append(d)
        result.sort(key=lambda x: x["start_offset_ms"])
        return result

    def summary(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "approach": self.approach,
            "question": self.question[:80],
            "total_ms": self.total_ms,
            "spans":    self.span_count,
            "llm_calls": len(self.llm_spans),
        }
