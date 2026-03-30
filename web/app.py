"""Web 服务（含链路追踪集成）"""
import json, logging
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn, aiofiles

from core.config import server_cfg
from core.parser import parse_file
from core.store import store
from core.rag import rag_engine
import core.llm as llm
from core.tracing.context import tracer, start_trace, end_trace
from core.tracing.model import SpanKind

from approaches.skills.agent import skills_agent
from approaches.harness.pipeline import harness, Strategy
from approaches.harness.evaluator import evaluate_all
from benchmark.runner import runner as bench_runner
from web.trace_api import router as trace_router

logging.basicConfig(level=getattr(logging, server_cfg.LOG_LEVEL),
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("web")

app = FastAPI(title="Table RAG — 三方式对比 + 链路追踪", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(trace_router)

UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND   = Path(__file__).parent / "index.html"
TRACE_UI   = Path(__file__).parent / "trace_viewer.html"


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    if FRONTEND.exists():
        return HTMLResponse(FRONTEND.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Table RAG</h1>")


@app.get("/traces", response_class=HTMLResponse)
async def serve_trace_ui():
    if TRACE_UI.exists():
        return HTMLResponse(TRACE_UI.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Trace Viewer</h1><p>trace_viewer.html not found</p>")


@app.post("/api/load")
async def load_file(file: UploadFile = File(...)):
    fname = file.filename or "upload.xlsx"
    dest  = UPLOAD_DIR / fname
    async with aiofiles.open(dest, "wb") as f:
        await f.write(await file.read())

    # 加载时也记录 trace
    trace = start_trace("load", question=f"load:{fname}")
    from core.tracing.context import span as _span
    results = []
    with _span("parse_file", SpanKind.PARSE, inputs={"file": fname}):
        sheets = parse_file(str(dest))
        cs = tracer.current_span()
        if cs: cs.add_output("sheets", len(sheets))

    for sname, df in sheets.items():
        tid  = store.register(str(dest), sname, df)
        idxn = 0
        if rag_engine.is_ready:
            with _span("index_table", SpanKind.RAG,
                       inputs={"table_id": tid, "rows": len(df)}):
                idxn = rag_engine.index(tid, df)
                store.mark_indexed(tid)
                cs = tracer.current_span()
                if cs: cs.add_output("indexed_rows", idxn)
        results.append({"table_id": tid, "sheet": sname,
                        "rows": len(df), "columns": list(df.columns),
                        "indexed_rows": idxn})
    end_trace()
    return JSONResponse({"status": "ok", "file": fname, "tables": results,
                         "rag_docs": rag_engine.total_docs()})


@app.post("/api/skills")
async def skills_query(body: dict):
    question = body.get("question", "").strip()
    if not question: raise HTTPException(400, "question 不能为空")
    table_id    = body.get("table_id")
    force_skill = body.get("force_skill")

    trace = start_trace("skills", question=question, table_id=table_id)
    try:
        result = await skills_agent.run(question, table_id, force_skill=force_skill)
    finally:
        t = end_trace()

    return {
        "approach":   "skills",
        "skill":      result.skill_name,
        "strategy":   result.strategy,
        "answer":     result.answer,
        "latency_ms": result.latency_ms,
        "llm":        result.llm_model,
        "trace_id":   t.trace_id if t else None,
    }


@app.post("/api/harness")
async def harness_query(body: dict):
    question      = body.get("question", "").strip()
    if not question: raise HTTPException(400, "question 不能为空")
    strategy_name = body.get("strategy")
    table_id      = body.get("table_id")
    top_k         = body.get("top_k", 8)

    strategy_label = strategy_name or "all"
    trace = start_trace(f"harness_{strategy_label}", question=question, table_id=table_id)

    if strategy_name:
        try:    s = Strategy(strategy_name)
        except: raise HTTPException(400, f"Unknown strategy: {strategy_name}")
        result = await harness.run_one(s, question, table_id, top_k)
        t = end_trace()
        return {
            "approach":   "harness",
            "strategy":   strategy_name,
            "answer":     result.answer,
            "latency_ms": result.latency_ms,
            "steps":      [{"step":st.step,"ms":round(st.duration*1000,1),"out":st.output[:100]}
                           for st in result.steps],
            "error":      result.error,
            "trace_id":   t.trace_id if t else None,
        }
    else:
        results = await harness.run_all(question, table_id, top_k)
        t = end_trace()
        return {
            "approach":  "harness_all",
            "results":   {k: {"answer": v.answer[:500], "latency_ms": v.latency_ms, "error": v.error}
                          for k, v in results.items()},
            "trace_id":  t.trace_id if t else None,
        }


@app.post("/api/compare")
async def compare_all(body: dict):
    question = body.get("question", "").strip()
    if not question: raise HTTPException(400, "question 不能为空")
    table_id = body.get("table_id")
    top_k    = body.get("top_k", 8)

    import asyncio

    # Skills 有自己的 trace
    skills_trace = start_trace("skills", question=question, table_id=table_id)
    sr           = await skills_agent.run(question, table_id)
    skills_t     = end_trace()

    # Harness all 有自己的 trace
    harness_trace = start_trace("harness_all", question=question, table_id=table_id)
    hrs           = await harness.run_all(question, table_id, top_k)
    harness_t     = end_trace()

    from approaches.harness.pipeline import PipelineResult
    all_results = {**hrs, "skills_agent": PipelineResult(
        strategy="skills_agent", answer=sr.answer, latency_ms=sr.latency_ms)}

    eval_trace = start_trace("eval", question=question)
    eval_report = await evaluate_all(question, all_results)
    eval_t = end_trace()

    return {
        "question":   question,
        "skills":     {"skill": sr.skill_name, "strategy": sr.strategy,
                       "answer": sr.answer, "latency_ms": sr.latency_ms,
                       "trace_id": skills_t.trace_id if skills_t else None},
        "harness":    {k: {"answer": v.answer, "latency_ms": v.latency_ms,
                           "rag_hits": v.rag_hits, "error": v.error}
                       for k, v in hrs.items()},
        "evaluation": eval_report,
        "trace_ids":  {
            "skills":  skills_t.trace_id  if skills_t  else None,
            "harness": harness_t.trace_id if harness_t else None,
            "eval":    eval_t.trace_id    if eval_t    else None,
        },
    }


@app.post("/api/benchmark")
async def run_benchmark(body: dict):
    file_path = body.get("file_path", "")
    if not file_path or not Path(file_path).exists():
        raise HTTPException(400, f"文件不存在: {file_path}")
    report = await bench_runner.run(file_path, body.get("questions"))
    return {"status": "ok", "summary": report.summary,
            "total_cases": report.total_cases}


@app.get("/api/status")
async def status():
    return {
        "tables":     store.list_tables(),
        "rag_docs":   rag_engine.total_docs(),
        "rag_ready":  rag_engine.is_ready,
        "llm":        llm.current(),
        "skills":     skills_agent.list_skills(),
        "strategies": [s.value for s in Strategy],
        "traces":     tracer.list_traces(10),
    }


@app.post("/api/set_llm")
async def set_llm(body: dict):
    llm.configure(body.get("provider","deepseek"), body.get("model","deepseek-chat"),
                  body.get("api_key",""), body.get("base_url",""))
    return {"status": "ok", "config": llm.current()}


if __name__ == "__main__":
    uvicorn.run("web.app:app", host=server_cfg.HOST, port=server_cfg.PORT,
                reload=server_cfg.DEBUG, log_level="info")
