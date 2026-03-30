"""ChromaDB RAG 引擎（含链路追踪）"""
from __future__ import annotations
import logging
import pandas as pd
from core.config import rag_cfg

logger = logging.getLogger(__name__)


def _row_to_text(row: pd.Series) -> str:
    parts = [f"{k}: {str(v).strip()[:rag_cfg.MAX_CELL_LEN]}"
             for k, v in row.items() if pd.notna(v) and str(v).strip()]
    return " | ".join(parts)


def _tracing():
    try:
        from core.tracing.context import tracer, span
        from core.tracing.model import SpanKind
        return tracer, span, SpanKind
    except Exception:
        return None, None, None


class RAGEngine:
    def __init__(self):
        self._col   = None
        self._ready = False
        self._init()

    def _init(self):
        try:
            import chromadb
            import os
            from pathlib import Path
            from chromadb.utils import embedding_functions
            rag_cfg.PERSIST_DIR.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(rag_cfg.PERSIST_DIR))
            embed_model_path = os.path.join(Path(__file__).parent.parent, rag_cfg.EMBED_MODEL)
            ef = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=embed_model_path)
            self._col   = client.get_or_create_collection(
                              rag_cfg.COLLECTION, embedding_function=ef,
                              metadata={"hnsw:space": "cosine"})
            self._ready = True
            logger.info(f"RAG ready, docs={self._col.count()}")
        except Exception as e:
            logger.error(f"RAG init failed: {e}")

    def index(self, table_id: str, df: pd.DataFrame) -> int:
        if not self._ready: raise RuntimeError("RAG 未就绪")
        _tracer, _span, SpanKind = _tracing()
        try:
            old = self._col.get(where={"table_id": table_id}, include=[])
            if old["ids"]: self._col.delete(ids=old["ids"])
        except Exception: pass
        docs, ids, metas = [], [], []
        for i, row in df.iterrows():
            txt = _row_to_text(row)
            if txt:
                docs.append(txt); ids.append(f"{table_id}__r{i}")
                metas.append({"table_id": table_id, "row_index": int(i)})
        for s in range(0, len(docs), rag_cfg.BATCH_SIZE):
            self._col.add(documents=docs[s:s+rag_cfg.BATCH_SIZE],
                          ids=ids[s:s+rag_cfg.BATCH_SIZE],
                          metadatas=metas[s:s+rag_cfg.BATCH_SIZE])
        if _span and SpanKind:
            _tracer and _tracer.current_span() and \
                _tracer.current_span().add_event("index_complete",
                    {"table_id": table_id, "rows": len(docs)})
        logger.info(f"Indexed {len(docs)} rows for {table_id}")
        return len(docs)

    def search(self, query: str, table_id: str | None = None,
               top_k: int | None = None) -> list[dict]:
        if not self._ready or self._col.count() == 0: return []
        k     = min(top_k or rag_cfg.TOP_K, self._col.count())
        where = {"table_id": table_id} if table_id else None

        _tracer, _span, SpanKind = _tracing()

        # RAG search span
        if _span and SpanKind:
            with _span("rag_vector_search", SpanKind.RAG,
                       inputs={"query": query[:100], "top_k": k,
                               "table_id": table_id or "global",
                               "total_docs": self._col.count()}):
                hits = self._do_search(query, k, where)
                cs = _tracer.current_span() if _tracer else None
                if cs:
                    cs.add_output("hits", len(hits))
                    cs.add_output("top_score", hits[0]["score"] if hits else 0)
                    cs.add_output("scores", [h["score"] for h in hits[:5]])
                return hits
        return self._do_search(query, k, where)

    def _do_search(self, query, k, where) -> list[dict]:
        try:
            r = self._col.query(query_texts=[query], n_results=k,
                                where=where,
                                include=["documents","metadatas","distances"])
        except Exception as e:
            logger.error(f"RAG search error: {e}"); return []
        hits = [
            {"text": doc, "table_id": m["table_id"],
             "row_index": m["row_index"], "score": round(max(0, 1-d), 4)}
            for doc, m, d in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])
        ]
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits

    def format_context(self, hits: list[dict], max_chars: int = 3000) -> str:
        lines, total = [], 0
        for i, h in enumerate(hits, 1):
            line = f"[{i}] table={h['table_id']} row={h['row_index']} rel={h['score']:.3f}\n{h['text']}"
            total += len(line)
            if total > max_chars: break
            lines.append(line)
        return "\n\n".join(lines)

    @property
    def is_ready(self) -> bool: return self._ready
    def total_docs(self) -> int: return self._col.count() if self._ready else 0


rag_engine = RAGEngine()
