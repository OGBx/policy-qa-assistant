"""FastAPI service exposing GET /health and POST /ask (see API_CONTRACT.md)."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import settings
from .qa import LLMError, PolicyQA

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("policy_qa")

MAX_QUESTION_CHARS = 1000


class AskRequest(BaseModel):
    question: str


def create_app(qa: PolicyQA | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.qa = qa or PolicyQA(settings)
        log.info("index ready: %d chunks, model=%s", len(app.state.qa.chunks), settings.llm_model)
        yield

    app = FastAPI(title="Kestrel Nova Policy Q&A", lifespan=lifespan)

    def error(status: int, message: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"error": message})

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError):
        return error(422, "request body must be JSON with a 'question' string")

    @app.exception_handler(StarletteHTTPException)
    async def on_http_error(request: Request, exc: StarletteHTTPException):
        return error(exc.status_code, str(exc.detail))

    @app.exception_handler(Exception)
    async def on_unhandled(request: Request, exc: Exception):
        log.exception("unhandled error")
        return error(500, "internal error")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/ask")
    async def ask(body: AskRequest, request: Request):
        question = body.question
        if not question.strip():
            return error(422, "question must not be empty")
        if len(question) > MAX_QUESTION_CHARS:
            return error(422, f"question must be at most {MAX_QUESTION_CHARS} characters")
        try:
            return await run_in_threadpool(request.app.state.qa.ask, question)
        except LLMError as e:
            log.error("LLM failure: %s", e)
            return error(500, str(e))

    return app


app = create_app()


def run():
    import uvicorn

    uvicorn.run("app.main:app", host=settings.host, port=settings.port)


if __name__ == "__main__":
    run()
