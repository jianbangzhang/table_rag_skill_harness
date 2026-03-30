"""
链路追踪 API
GET  /api/traces              — 最近 N 条 trace 摘要列表
GET  /api/traces/{trace_id}   — 完整 trace（含 span 树 + flat list）
GET  /api/traces/stream       — SSE 实时推送新 trace
DELETE /api/traces            — 清空历史
"""
from __future__ import annotations
import asyncio, json, logging
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from core.tracing.context import tracer

logger  = logging.getLogger(__name__)
router  = APIRouter(prefix="/api/traces", tags=["traces"])


@router.get("")
async def list_traces(limit: int = 50):
    return {"traces": tracer.list_traces(limit), "total": len(tracer._traces)}


@router.get("/stream")
async def stream_traces():
    """
    Server-Sent Events — 每当一个 trace 完成就推送摘要
    前端用 EventSource('/api/traces/stream') 订阅
    """
    queue: asyncio.Queue = asyncio.Queue()

    def on_new_trace(summary: dict):
        queue.put_nowait(summary)

    tracer.subscribe(on_new_trace)

    async def event_generator():
        try:
            # 先推送最近 5 条历史
            for t in tracer.list_traces(5):
                yield f"data: {json.dumps(t, ensure_ascii=False)}\n\n"
            # 持续等待新 trace
            while True:
                try:
                    summary = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield f"data: {json.dumps(summary, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"   # 保持连接
        except asyncio.CancelledError:
            pass
        finally:
            tracer.unsubscribe(on_new_trace)

    return StreamingResponse(event_generator(),
                             media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


@router.get("/{trace_id}")
async def get_trace(trace_id: str):
    d = tracer.get_trace_dict(trace_id)
    if not d:
        raise HTTPException(404, f"Trace '{trace_id}' 不存在")
    return d


@router.delete("")
async def clear_traces():
    tracer.clear()
    return {"status": "ok", "message": "所有追踪数据已清空"}
