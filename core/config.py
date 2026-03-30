"""全局配置 — 三种方式共用"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
BASE_DIR = Path(__file__).parent.parent


class LLMCfg:
    PROVIDER:     str   = os.getenv("LLM_PROVIDER", "deepseek")
    MODEL:        str   = os.getenv("LLM_MODEL", "deepseek-chat")
    API_KEY:      str   = os.getenv("LLM_API_KEY", os.getenv("DEEPSEEK_API_KEY", ""))
    BASE_URL:     str   = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    OLLAMA_URL:   str   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str   = os.getenv("OLLAMA_MODEL", "llama3")
    MAX_TOKENS:   int   = int(os.getenv("LLM_MAX_TOKENS", "2048"))
    TEMPERATURE:  float = float(os.getenv("LLM_TEMPERATURE", "0.0"))


class RAGCfg:
    PERSIST_DIR:  Path  = BASE_DIR / os.getenv("CHROMA_DIR", "data/chroma_db")
    COLLECTION:   str   = "table_rag"
    TOP_K:        int   = int(os.getenv("RAG_TOP_K", "8"))
    EMBED_MODEL:  str   = os.getenv("EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
    MAX_CELL_LEN: int   = int(os.getenv("MAX_CELL_LEN", "200"))
    BATCH_SIZE:   int   = int(os.getenv("BATCH_SIZE", "128"))


class ServerCfg:
    HOST:    str = os.getenv("HOST", "0.0.0.0")
    PORT:    int = int(os.getenv("PORT", "8000"))
    DEBUG:   bool = os.getenv("DEBUG", "true").lower() == "true"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")


llm_cfg    = LLMCfg()
rag_cfg    = RAGCfg()
server_cfg = ServerCfg()
