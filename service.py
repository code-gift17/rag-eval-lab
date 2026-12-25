"""The question-answering pipeline shared by the UI and the API: retrieve, guard, stream, cache, log."""
import hashlib
import json
import os
import sqlite3
import threading
import time
from functools import lru_cache
from pathlib import Path

import evaluate
import guards
import llm
from rag import Retriever, load_docs, make_chunks

ROOT = Path(__file__).parent
CACHE_DB = ROOT / "cache.db"
LOG_FILE = ROOT / "logs" / "requests.jsonl"
_lock = threading.Lock()  # embedded Qdrant and the models are used by one request at a time


@lru_cache(maxsize=5)
def build(docs_items, strategy, size, overlap):
    return Retriever(make_chunks(dict(docs_items), strategy, size, overlap))


def _db():
    db = sqlite3.connect(CACHE_DB, timeout=10)
    db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
    return db


def cache_get(key):
    db = _db()
    try:
        row = db.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None
    finally:
        db.close()


def cache_put(key, value):
    db = _db()
    try:
        with db:
            db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(value)))
    finally:
        db.close()


def clear_cache():
    CACHE_DB.unlink(missing_ok=True)


def log(record):
    LOG_FILE.parent.mkdir(exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **record}, ensure_ascii=False) + "\n")


def ask_events(question, method="hybrid+rerank", k=4, strategy="section", size=80, overlap=20,
               decompose=False, history=(), docs=None, use_cache=True):
    """Yield events: one 'meta', several 'token', then 'done' (or 'error')."""
    start = time.perf_counter()
    record = {"question": question, "method": method, "cached": False}
    try:
        docs = docs or load_docs(evaluate.DATASET / "docs")
        key = hashlib.sha256(json.dumps(
            [question.strip().lower(), method, k, strategy, size, overlap, decompose,
             list(history) if decompose else [], sorted(docs.items()), llm.has_key(),
             os.getenv("LLM_MODEL"), llm.SYSTEM]).encode()).hexdigest()
        saved = cache_get(key) if use_cache else None
        if saved:
            record["cached"] = True
            yield {"type": "meta", "hits": saved["hits"], "queries": saved["queries"], "cached": True}
            yield {"type": "token", "text": saved["answer"]}
            warnings = saved["warnings"]
        else:
            queries = llm.plan_queries(question, history) if decompose and llm.has_key() else [question]
            with _lock:
                hits = build(tuple(sorted(docs.items())), strategy, size, overlap).multi_search(queries, method, k)
            hits, blocked = guards.filter_hits(hits)
            warnings = [f"{blocked} suspicious chunk hata diye gaye."] if blocked else []
            yield {"type": "meta", "hits": hits, "queries": queries, "cached": False}
            if llm.has_key() and hits:
                parts = []
                for text in llm.stream_answer(question, hits):
                    parts.append(text)
                    yield {"type": "token", "text": text}
                answer = "".join(parts)
                problem = guards.check_citations(answer, len(hits))
                warnings += [problem] if problem else []
                if use_cache and answer:
                    cache_put(key, {"hits": hits, "queries": queries, "answer": answer, "warnings": warnings})
            else:
                yield {"type": "token", "text": "Sabse relevant passages neeche Sources me hain."}
        record["latency_ms"] = round((time.perf_counter() - start) * 1000)
        log(record)
        yield {"type": "done", "warnings": warnings, "latency_ms": record["latency_ms"]}
    except Exception as e:
        record.update(error=f"{type(e).__name__}: {e}"[:300],
                      latency_ms=round((time.perf_counter() - start) * 1000))
        log(record)
        yield {"type": "error", "message": record["error"]}
