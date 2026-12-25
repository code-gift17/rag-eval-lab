"""Run with: python -m uvicorn api:app   (docs at http://127.0.0.1:8000/docs)

No authentication: keep it on localhost.
"""
import json
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import service

app = FastAPI(title="RAG Eval Lab API")


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    method: Literal["bm25", "dense", "hybrid", "hybrid+rerank"] = "hybrid+rerank"
    k: int = Field(4, ge=1, le=8)
    strategy: Literal["section", "fixed"] = "section"
    size: int = Field(80, ge=30, le=300)
    overlap: int = Field(20, ge=0, le=25)
    decompose: bool = False
    history: list[str] = []
    docs: dict[str, str] | None = None
    use_cache: bool = True


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Ask):
    result = {"answer": ""}
    for event in service.ask_events(**body.model_dump()):
        if event["type"] == "error":
            raise HTTPException(502, event["message"])
        if event["type"] == "token":
            result["answer"] += event["text"]
        else:
            result.update({key: value for key, value in event.items() if key != "type"})
    return result


@app.post("/ask/stream")
def ask_stream(body: Ask):
    lines = (json.dumps(e) + "\n" for e in service.ask_events(**body.model_dump()))
    return StreamingResponse(lines, media_type="application/x-ndjson")
