"""LLM 路由 — 支持 DeepSeek、Ollama、任意 OpenAI-compat（含链路追踪）"""
from __future__ import annotations
import logging, httpx
from core.config import llm_cfg

logger = logging.getLogger(__name__)

_cfg = {
    "provider":    llm_cfg.PROVIDER,
    "model":       llm_cfg.MODEL,
    "api_key":     llm_cfg.API_KEY,
    "base_url":    llm_cfg.BASE_URL,
    "max_tokens":  llm_cfg.MAX_TOKENS,
    "temperature": llm_cfg.TEMPERATURE,
}

def _tracing():
    try:
        from core.tracing.context import tracer, aspan
        from core.tracing.model import SpanKind
        return tracer, aspan, SpanKind
    except Exception:
        return None, None, None


def configure(provider: str, model: str, api_key: str = "", base_url: str = ""):
    _cfg["provider"] = provider.lower()
    _cfg["model"]    = model
    if api_key:   _cfg["api_key"]  = api_key
    if base_url:  _cfg["base_url"] = base_url
    elif provider == "deepseek": _cfg["base_url"] = "https://api.deepseek.com/v1"
    elif provider == "ollama":   _cfg["base_url"] = llm_cfg.OLLAMA_URL
    logger.info(f"LLM → {_cfg['provider']}/{_cfg['model']}")


def current() -> dict:
    return {k: (v if k != "api_key" else bool(v)) for k, v in _cfg.items()}


async def chat(messages: list[dict], system: str = "",
               max_tokens: int | None = None,
               span_name: str = "llm_chat") -> str:
    """带链路追踪的统一 chat 接口"""
    _, _aspan, SpanKind = _tracing()

    prompt_len  = sum(len(m.get("content","")) for m in messages) + len(system)
    span_inputs = {
        "model":      _cfg["model"],
        "provider":   _cfg["provider"],
        "prompt_len": prompt_len,
        "msg_count":  len(messages),
    }

    if _aspan and SpanKind:
        async with _aspan(span_name, SpanKind.LLM, inputs=span_inputs,
                          metadata={"model": _cfg["model"]}):
            result = await _do_chat(messages, system, max_tokens)
            from core.tracing.context import tracer
            cs = tracer.current_span()
            if cs:
                cs.add_output("output_len", len(result))
                cs.add_output("output_preview", result[:120])
            return result
    else:
        return await _do_chat(messages, system, max_tokens)


async def _do_chat(messages, system, max_tokens) -> str:
    if _cfg["provider"] == "ollama":
        return await _ollama(messages, system, max_tokens)
    return await _openai_compat(messages, system, max_tokens)


async def _openai_compat(messages, system, max_tokens) -> str:
    if not _cfg["api_key"]:
        raise RuntimeError("LLM API Key 未设置，请配置 .env 或调用 set_llm")
    all_msgs = ([{"role": "system", "content": system}] if system else []) + messages
    payload  = {"model": _cfg["model"], "messages": all_msgs,
                "max_tokens": max_tokens or _cfg["max_tokens"],
                "temperature": _cfg["temperature"], "stream": False}
    headers  = {"Authorization": f"Bearer {_cfg['api_key']}",
                "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(f"{_cfg['base_url'].rstrip('/')}/chat/completions",
                         json=payload, headers=headers)
        r.raise_for_status()
    data  = r.json()
    usage = data.get("usage", {})
    logger.debug(f"LLM tokens: in={usage.get('prompt_tokens','?')} out={usage.get('completion_tokens','?')}")
    return data["choices"][0]["message"]["content"].strip()


async def _ollama(messages, system, max_tokens) -> str:
    print(f"DEBUG - _ollama called:")
    print(f"  system: {system}")
    print(f"  messages type: {type(messages)}")
    print(f"  messages: {messages}")
    print(f"  max_tokens: {max_tokens}")

    # 检查 messages 的内容
    if isinstance(messages, list):
        for i, msg in enumerate(messages):
            print(f"  messages[{i}]: type={type(msg)}, value={msg}")

    all_msgs = []
    if system:
        all_msgs.append({"role": "system", "content": system})

    # 关键：检查 messages 是否已经是正确的格式
    # 可能 messages 已经是 [{"role": "user", "content": "..."}] 格式
    if messages:
        if isinstance(messages, list):
            for msg in messages:
                if isinstance(msg, dict) and "role" in msg and "content" in msg:
                    # 已经是正确格式
                    all_msgs.append(msg)
                elif isinstance(msg, dict):
                    # 可能是 {"user": "..."} 格式
                    # print(f"  Converting dict format: {msg}")
                    for role, content in msg.items():
                        all_msgs.append({"role": role, "content": content})
                elif isinstance(msg, str):
                    # 字符串格式
                    all_msgs.append({"role": "user", "content": msg})
                else:
                    print(f"  Warning: Unknown message format: {msg}")
        elif isinstance(messages, dict):
            # 单个字典
            if "role" in messages and "content" in messages:
                all_msgs.append(messages)
            else:
                for role, content in messages.items():
                    all_msgs.append({"role": role, "content": content})
        elif isinstance(messages, str):
            # 单个字符串
            all_msgs.append({"role": "user", "content": messages})

    # 构建 payload
    payload = {
        "model": _cfg["model"],
        "messages": all_msgs,
        "stream": False,
        "options": {
            "temperature": _cfg.get("temperature", 0.7),
            "num_predict": max_tokens or _cfg.get("max_tokens", 2048)
        }
    }

    # 打印最终发送的 payload
    print(f"DEBUG - Final payload:")
    print(f"  model: {payload['model']}")
    print(f"  messages count: {len(payload['messages'])}")
    # for i, msg in enumerate(payload['messages']):
        # print(f"    msg[{i}]: role={msg['role']}, content={msg['content'][:100]}...")

    try:
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.post(f"{_cfg['base_url'].rstrip('/')}/api/chat", json=payload)

            if r.status_code != 200:
                print(f"ERROR - Status: {r.status_code}")
                print(f"ERROR - Response: {r.text}")
                r.raise_for_status()

            result = r.json()
            return result["message"]["content"].strip()

    except Exception as e:
        print(f"Exception: {e}")
        raise
