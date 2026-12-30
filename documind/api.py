"""The REST API. Start it with: uvicorn --factory documind.api:create_app"""

import hashlib
import logging
from pathlib import Path
from typing import Annotated

import openai
from fastapi import Depends, FastAPI, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import auth
from .answer import checked
from .config import Settings
from .models import Models
from .reading import Unreadable, read
from .store import Store

log = logging.getLogger("documind")
MAX_BYTES = 20 * 1024 * 1024
Text = Annotated[str, Field(min_length=1, max_length=1000)]


class Login(BaseModel):
    name: str = Field(min_length=3, max_length=50, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=10, max_length=200)


class Question(BaseModel):
    question: Text


def create_app(settings: Settings | None = None, models: Models | None = None) -> FastAPI:
    s = settings or Settings.from_env()
    ai, store = models or Models(s), Store(s.db_path, s.embed_model)
    app = FastAPI(title="DocuMind")

    def current_user(got: Annotated[HTTPAuthorizationCredentials | None, Depends(HTTPBearer(auto_error=False))]) -> int:
        user = auth.read_token(got.credentials, s.jwt_secret) if got else None
        if user is None:
            raise HTTPException(401, "please log in", {"WWW-Authenticate": "Bearer"})
        return user

    User = Annotated[int, Depends(current_user)]

    @app.exception_handler(openai.OpenAIError)
    def model_down(_, e: openai.OpenAIError):
        log.error("model server: %s", e)
        return JSONResponse({"detail": "The AI model is not available right now. Is Ollama running?"}, 503)

    # These are plain functions, not async, so FastAPI runs them in threads and a slow
    # model call does not hold up other requests.
    @app.post("/api/signup", status_code=201)
    def signup(body: Login):
        if not s.allow_signup:
            raise HTTPException(403, "sign-up is closed")
        user = store.add_user(body.name.lower(), auth.hash_password(body.password))
        if user is None:
            raise HTTPException(409, "that name is taken")
        return {"token": auth.make_token(user, s.jwt_secret)}

    @app.post("/api/login")
    def login(body: Login):
        row = store.user(body.name.lower())
        ok = auth.password_ok(body.password, row["password"] if row else auth.NOBODY)
        if not row or not ok:
            raise HTTPException(401, "wrong name or password")
        return {"token": auth.make_token(row["id"], s.jwt_secret)}

    @app.get("/api/documents")
    def documents(user: User):
        return store.documents(user)

    @app.post("/api/documents", status_code=201)
    def upload(user: User, file: UploadFile):
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "files can be at most 20 MB")
        name, sha = Path(file.filename or "file").name[:200], hashlib.sha256(data).hexdigest()
        if store.has(user, sha):  # before the slow part
            raise HTTPException(409, "you already uploaded this file")
        try:
            chunks = read(name, data)
        except Unreadable as e:
            raise HTTPException(422, str(e)) from e
        document = store.add_document(user, name, sha, chunks, ai.embed_texts([t for _, t in chunks]))
        if document is None:
            raise HTTPException(409, "you already uploaded this file")
        return {"id": document, "name": name, "chunks": len(chunks)}

    @app.delete("/api/documents/{document}", status_code=204)
    def delete(user: User, document: int):
        if not store.delete_document(user, document):
            raise HTTPException(404, "no such document")

    @app.get("/api/search")
    def search(user: User, q: Annotated[str, Query(min_length=1, max_length=1000)],
               k: Annotated[int, Query(ge=1, le=20)] = 5):
        return store.search(user, ai.embed_query(q), k)

    @app.post("/api/ask")
    def ask(user: User, body: Question):
        return checked(ai, body.question, store.search(user, ai.embed_query(body.question), 5))

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    page = Path(__file__).parent.parent / "web" / "dist"
    if page.is_dir():
        app.mount("/", StaticFiles(directory=page, html=True))
    return app
