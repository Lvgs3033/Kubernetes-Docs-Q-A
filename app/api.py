"""FastAPI service.  Run:  uvicorn app.api:app --reload"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .config import get_settings
from .embeddings import Embedder
from .errors import AppError
from .llm import LLMClient
from .qa import DocsQA
from .retrieval import Retriever
from .store import get_collection

log = logging.getLogger("app.api")


@lru_cache(maxsize=1)
def get_qa() -> DocsQA:
    s = get_settings()
    retriever = Retriever(get_collection(s), Embedder(s.embed_model), s)
    return DocsQA(retriever, LLMClient(s), s)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:  # warm up the embedding model + corpus; never block startup on failure
        qa = get_qa()
        qa.retriever.embedder.embed_query("warm up")
        log.info("ready: %d chunks indexed", qa.retriever.count())
    except Exception as e:  # noqa: BLE001
        log.warning("warm-up skipped: %s", e)
    yield


app = FastAPI(
    title="Kubernetes Docs Q&A",
    description="Answers questions using only a fixed set of Kubernetes documentation pages.",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., max_length=1000, examples=["What is a headless Service?"])

    @field_validator("question")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if len(v) < 3:
            raise ValueError("question must contain at least 3 characters")
        return v


class SourceModel(BaseModel):
    title: str
    url: str
    section: str
    link: str = Field(description="URL including the #anchor of the section")


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool = Field(description="True when the docs do not cover the question")
    refusal_reason: str | None = None
    sources: list[SourceModel]


def _error(status: int, code: str, message: str, details=None) -> JSONResponse:
    body = {"error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    return JSONResponse(status_code=status, content=body)


@app.exception_handler(AppError)
async def app_error_handler(_: Request, exc: AppError):
    log.error("%s: %s", exc.code, exc.message)
    return _error(exc.status_code, exc.code, exc.message)


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    details = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]
    return _error(422, "invalid_request", "The request body is invalid.", details)


@app.exception_handler(Exception)
async def unhandled_handler(_: Request, exc: Exception):
    log.exception("unhandled error")
    return _error(500, "internal_error", "Unexpected server error.")


@app.get("/health")
def health(qa: DocsQA = Depends(get_qa)):
    return {"status": "ok", "chunks_indexed": qa.retriever.count()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, qa: DocsQA = Depends(get_qa)):
    result = qa.ask(req.question)
    return AskResponse(
        question=req.question,
        answer=result.answer,
        refused=result.refused,
        refusal_reason=result.refusal_reason,
        sources=[SourceModel(**vars(s)) for s in result.sources],
    )
