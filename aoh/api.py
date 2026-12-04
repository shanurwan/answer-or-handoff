"""HTTP service: POST /ask {"library": "<host>", "question": "..."}.

Plain JSON over HTTP so any backend (PHP included) can call it.
"""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .answer import ask
from .parse import load
from .retrieve import indexes

app = FastAPI(title="answer-or-handoff")
_IDX = indexes(load())
RETRIEVER = os.environ.get("AOH_RETRIEVER", "dense")


class Ask(BaseModel):
    library: str
    question: str = Field(min_length=3, max_length=500)


@app.get("/healthz")
def healthz():
    return {"ok": True, "libraries": {lib: len(i.faqs) for lib, i in _IDX.items()}}


@app.post("/ask")
def post_ask(body: Ask):
    idx = _IDX.get(body.library)
    if idx is None:
        raise HTTPException(404, "unknown library")
    r = ask(body.question, body.library, idx, RETRIEVER)
    return {"decision": r.decision, "answer": r.answer, "citations": r.citations, "reason": r.reason}
