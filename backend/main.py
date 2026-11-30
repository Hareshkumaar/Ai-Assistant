"""FastAPI application serving frontend pages, auth, guest mode, per-user Google OAuth, and LangGraph streaming."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Optional
from urllib.parse import quote
import uuid

from fastapi import FastAPI, File, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.agent import checkpointer, run_agent, stream_agent
from backend.auth_service import (
    SESSION_COOKIE_NAME,
    authenticate_user,
    build_google_auth_url,
    build_google_integration_url,
    create_guest_session_token,
    create_session_token,
    create_user,
    disconnect_user_google,
    exchange_google_code,
    exchange_google_integration_code,
    get_user_integration_status,
    request_password_reset,
    reset_password,
    verify_session_token,
)
from backend.firebase_service import db
from backend.rag_service import (
    delete_user_document,
    index_user_documents,
    list_user_documents,
    warmup_embedder,
)
from backend.voice_service import speech_to_text, text_to_speech_bytes

_BASE_DIR = Path(__file__).resolve().parent.parent
_FRONTEND_DIR = _BASE_DIR / "frontend"

GUEST_MAX_MESSAGES = 6
MAX_CHAT_CHARS = 4000
MAX_TTS_CHARS = 1500
MAX_STT_BYTES = 8 * 1024 * 1024
MAX_DOC_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_FILES = 10
_VALID_THREAD_RE = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")
_GUEST_COUNTS: dict[str, int] = {}
_THREAD_TITLES_CACHE: dict[tuple[int, str], str] = {}

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if not os.getenv("VERCEL"):
        threading.Thread(target=warmup_embedder, daemon=True).start()
    yield


app = FastAPI(title="AI Assistant", version="2.2.0", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=str(_FRONTEND_DIR)), name="static")


@app.middleware("http")
async def _no_cache_frontend(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path in ("/", "/signup", "/login", "/chat") or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


class SignupPayload(BaseModel):
    name: str
    email: str
    password: str
    preferred_mode: Optional[str] = "voice_chat"


class LoginPayload(BaseModel):
    email: str
    password: str


class ForgotPasswordPayload(BaseModel):
    email: str


class ResetPasswordPayload(BaseModel):
    email: str
    code: str
    new_password: str


class ChatPayload(BaseModel):
    message: str
    thread_id: Optional[str] = None
    attachments: Optional[list[str]] = None


class TTSPayload(BaseModel):
    text: str


def _current_user(request: Request) -> Optional[dict[str, Any]]:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    user = verify_session_token(token)
    if user and user.get("role") == "guest":
        server_used = _GUEST_COUNTS.get(user["id"], 0)
        user["used"] = max(int(user.get("used", 0)), server_used)
    return user


def _validate_thread_id(raw_thread_id: Optional[str]) -> tuple[str, bool]:
    if not raw_thread_id:
        return str(uuid.uuid4()), True
    cleaned = raw_thread_id.strip()
    if not _VALID_THREAD_RE.match(cleaned):
        raise ValueError("Invalid thread ID.")
    return cleaned, False


def _resolve_thread_title(scoped_id: str, fallback_title: str, is_new_thread: bool) -> str:
    cache_key = (id(db), scoped_id)
    if is_new_thread:
        _THREAD_TITLES_CACHE[cache_key] = fallback_title
        return fallback_title
    cached = _THREAD_TITLES_CACHE.get(cache_key)
    if cached:
        return cached
    existing = db.collection("user_threads").document(scoped_id).get()
    existing_title = (existing.to_dict() or {}).get("title") if existing.exists else None
    resolved = existing_title or fallback_title
    _THREAD_TITLES_CACHE[cache_key] = resolved
    return resolved


def _set_session_cookie(response: Response, token: str, request: Request, max_age: int = 60 * 60 * 24 * 7) -> None:
    forwarded_proto = request.headers.get("x-forwarded-proto", "").lower()
    is_https = request.url.scheme == "https" or forwarded_proto == "https" or bool(os.getenv("VERCEL"))
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=max_age,
        path="/",
    )


def _extract_messages_from_checkpoint(scoped_thread_id: str) -> list[dict[str, Any]]:
    tup = checkpointer.get_tuple({"configurable": {"thread_id": scoped_thread_id}})
    if not tup:
        return []
    raw_messages = tup.checkpoint.get("channel_values", {}).get("messages", [])
    formatted: list[dict[str, Any]] = []
    for msg in raw_messages:
        if isinstance(msg, dict):
            msg_type = msg.get("type") or msg.get("role", "")
            content = msg.get("content", "")
            if msg_type in ("human", "user") and isinstance(content, str) and content:
                attachments = (msg.get("additional_kwargs") or {}).get("attachments") or []
                item: dict[str, Any] = {"role": "user", "content": content}
                if attachments:
                    item["attachments"] = attachments
                formatted.append(item)
            elif msg_type in ("ai", "assistant") and isinstance(content, str) and content:
                formatted.append({"role": "assistant", "content": content})
    return formatted


# -------------------
# Page Routes
# -------------------
@app.get("/")
def serve_landing():
    return FileResponse(_FRONTEND_DIR / "index.html")


@app.get("/signup")
def serve_signup():
    return FileResponse(_FRONTEND_DIR / "signup.html")


@app.get("/login")
def serve_login():
    return FileResponse(_FRONTEND_DIR / "login.html")


@app.get("/chat")
def serve_chat(request: Request):
    if not _current_user(request):
        return RedirectResponse(url="/login", status_code=302)
    return FileResponse(_FRONTEND_DIR / "chat.html")


# -------------------
# Auth Routes
# -------------------
@app.post("/api/auth/signup")
def api_signup(payload: SignupPayload):
    try:
        user = create_user(
            payload.name,
            payload.email,
            payload.password,
            preferred_mode=payload.preferred_mode or "voice_chat",
        )
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    return {
        "ok": True,
        "message": "Account created. Please sign in to continue.",
        "email": user["email"],
        "redirect": f"/login?registered=1&email={quote(user['email'])}",
    }


@app.post("/api/auth/login")
def api_login(payload: LoginPayload, request: Request):
    try:
        user = authenticate_user(payload.email, payload.password)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=401)

    token = create_session_token(user)
    resp = JSONResponse({"ok": True, "user": user, "redirect": "/chat"})
    _set_session_cookie(resp, token, request)
    return resp


@app.get("/api/auth/guest")
def api_guest_redirect(request: Request):
    guest_id = f"guest_{uuid.uuid4().hex[:16]}"
    _GUEST_COUNTS[guest_id] = 0
    token = create_guest_session_token(guest_id=guest_id, used=0)
    resp = RedirectResponse(url="/chat", status_code=302)
    _set_session_cookie(resp, token, request, max_age=60 * 60 * 12)
    return resp


@app.post("/api/auth/guest")
def api_guest(request: Request):
    guest_id = f"guest_{uuid.uuid4().hex[:16]}"
    _GUEST_COUNTS[guest_id] = 0
    token = create_guest_session_token(guest_id=guest_id, used=0)
    resp = JSONResponse({"ok": True, "redirect": "/chat", "limit": GUEST_MAX_MESSAGES})
    _set_session_cookie(resp, token, request, max_age=60 * 60 * 12)
    return resp


@app.post("/api/auth/forgot-password")
def api_forgot_password(payload: ForgotPasswordPayload):
    try:
        msg = request_password_reset(payload.email)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    return {"ok": True, "message": msg}


@app.post("/api/auth/reset-password")
def api_reset_password(payload: ResetPasswordPayload):
    try:
        email = reset_password(payload.email, payload.code, payload.new_password)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

    return {"ok": True, "message": "Password updated! You can sign in now.", "email": email}


@app.post("/api/auth/logout")
def api_logout():
    resp = JSONResponse({"ok": True, "redirect": "/"})
    resp.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return resp


@app.get("/api/auth/me")
def api_me(request: Request):
    user = _current_user(request)
    if not user:
        return JSONResponse({"ok": False, "error": "Unauthorized"}, status_code=401)
    if user.get("role") == "guest":
        return {
            "ok": True,
            "user": {
                **user,
                "guest_used": user.get("used", 0),
                "guest_limit": GUEST_MAX_MESSAGES,
            },
        }
    return {"ok": True, "user": user}


@app.get("/api/auth/google/login")
def api_google_login(request: Request, mode: str = "login"):
    callback_url = str(request.url_for("api_google_callback"))
    if os.getenv("VERCEL") and callback_url.startswith("http://"):
        callback_url = callback_url.replace("http://", "https://", 1)
    try:
        url = build_google_auth_url(redirect_uri=callback_url, mode=mode)
        return RedirectResponse(url=url, status_code=302)
    except Exception as exc:
        target = "/signup" if mode == "signup" else "/login"
        return RedirectResponse(url=f"{target}?error={quote(str(exc))}", status_code=302)


@app.get("/api/auth/google/callback", name="api_google_callback")
def api_google_callback(request: Request, code: Optional[str] = None, state: Optional[str] = None, error: Optional[str] = None):
    if error or not code or not state:
        return RedirectResponse(
            url=f"/login?error={quote(error or 'Google authentication was cancelled.')}",
            status_code=302,
        )

    callback_url = str(request.url_for("api_google_callback"))
    if os.getenv("VERCEL") and callback_url.startswith("http://"):
        callback_url = callback_url.replace("http://", "https://", 1)
    try:
        user, _ = exchange_google_code(code=code, state=state, redirect_uri=callback_url)
    except Exception as exc:
        return RedirectResponse(url=f"/login?error={quote(str(exc))}", status_code=302)

    token = create_session_token(user)
    resp = RedirectResponse(url="/chat", status_code=302)
    _set_session_cookie(resp, token, request)
    return resp


# -------------------
# Per-User Google Calendar & Gmail OAuth Integration Routes
# -------------------
@app.get("/api/integrations/status")
def api_integrations_status(request: Request):
    user = _current_user(request)
    if not user or user.get("role") == "guest":
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    return get_user_integration_status(user["id"])


@app.get("/api/integrations/google/connect")
def api_integrations_google_connect(request: Request):
    user = _current_user(request)
    if not user or user.get("role") == "guest":
        return RedirectResponse(url="/login", status_code=302)

    callback_url = str(request.url_for("api_integrations_google_callback"))
    if os.getenv("VERCEL") and callback_url.startswith("http://"):
        callback_url = callback_url.replace("http://", "https://", 1)
    try:
        url = build_google_integration_url(redirect_uri=callback_url, user_id=user["id"])
        return RedirectResponse(url=url, status_code=302)
    except Exception as exc:
        return RedirectResponse(url=f"/chat?integration_error={quote(str(exc))}", status_code=302)


@app.get("/api/integrations/google/callback", name="api_integrations_google_callback")
def api_integrations_google_callback(
    request: Request,
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
):
    user = _current_user(request)
    if not user or user.get("role") == "guest":
        return RedirectResponse(url="/login", status_code=302)
    if error or not code or not state:
        return RedirectResponse(
            url=f"/chat?integration_error={quote(error or 'Google connection was cancelled.')}",
            status_code=302,
        )

    callback_url = str(request.url_for("api_integrations_google_callback"))
    if os.getenv("VERCEL") and callback_url.startswith("http://"):
        callback_url = callback_url.replace("http://", "https://", 1)
    try:
        exchange_google_integration_code(
            code=code,
            state=state,
            redirect_uri=callback_url,
            expected_user_id=user["id"],
        )
        return RedirectResponse(url="/chat?google_connected=1", status_code=302)
    except Exception as exc:
        return RedirectResponse(url=f"/chat?integration_error={quote(str(exc))}", status_code=302)


@app.post("/api/integrations/google/disconnect")
def api_integrations_google_disconnect(request: Request):
    user = _current_user(request)
    if not user or user.get("role") == "guest":
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    disconnect_user_google(user["id"])
    return {"ok": True}


# -------------------
# Per-User RAG Document Routes
# -------------------
@app.get("/api/rag/docs")
def api_list_rag_docs(request: Request):
    user = _current_user(request)
    if not user or user.get("role") == "guest":
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    return {"docs": list_user_documents(user["id"])}


@app.post("/api/rag/upload")
async def api_upload_rag_docs(request: Request, files: list[UploadFile] = File(...)):
    user = _current_user(request)
    if not user:
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    if user.get("role") == "guest":
        return JSONResponse({"error": "Sign in to upload and search documents."}, status_code=403)
    if len(files) > MAX_UPLOAD_FILES:
        return JSONResponse({"ok": False, "error": f"Maximum {MAX_UPLOAD_FILES} files per upload."}, status_code=400)

    valid_items: list[tuple[str, bytes]] = []
    errors: list[str] = []
    for f in files:
        raw_bytes = await f.read()
        if not raw_bytes:
            errors.append(f"{f.filename}: empty file")
            continue
        if len(raw_bytes) > MAX_DOC_BYTES:
            errors.append(f"{f.filename}: exceeds 10 MB limit")
            continue
        valid_items.append((f.filename or "document.txt", raw_bytes))

    uploaded = []
    if valid_items:
        try:
            uploaded = await asyncio.to_thread(index_user_documents, user["id"], valid_items)
        except Exception as exc:
            errors.append(str(exc))

    if not uploaded and errors:
        return JSONResponse({"ok": False, "error": "; ".join(errors)}, status_code=400)

    return {"ok": True, "uploaded": uploaded, "errors": errors}


@app.delete("/api/rag/docs/{doc_id}")
def api_delete_rag_doc(doc_id: str, request: Request):
    user = _current_user(request)
    if not user or user.get("role") == "guest":
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    removed = delete_user_document(user["id"], doc_id)
    if not removed:
        return JSONResponse({"ok": False, "error": "Document not found."}, status_code=404)
    return {"ok": True, "docs": list_user_documents(user["id"])}


# -------------------
# Chat & Voice Routes
# -------------------
@app.get("/api/threads")
def api_list_threads(request: Request):
    user = _current_user(request)
    if not user:
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    if user.get("role") == "guest":
        return {"threads": []}

    docs = db.collection("user_threads").where("user_id", "==", user["id"]).stream()
    items = []
    for doc in docs:
        data = doc.to_dict() or {}
        items.append(
            {
                "id": data.get("thread_id", doc.id),
                "title": data.get("title", "New chat"),
                "updated_at": data.get("updated_at", 0),
            }
        )
    items.sort(key=lambda x: x.get("updated_at", 0), reverse=True)
    return {"threads": items}


@app.get("/api/threads/{thread_id}")
def api_get_thread(thread_id: str, request: Request):
    user = _current_user(request)
    if not user:
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    if user.get("role") == "guest":
        return {"thread_id": thread_id, "messages": []}

    try:
        valid_tid, _ = _validate_thread_id(thread_id)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    scoped_id = f"{user['id']}:{valid_tid}"
    messages = _extract_messages_from_checkpoint(scoped_id)
    return {"thread_id": valid_tid, "messages": messages}


@app.post("/api/chat")
def api_chat(payload: ChatPayload, request: Request):
    user = _current_user(request)
    if not user:
        return JSONResponse({"error": "Unauthorized"}, status_code=401)

    text = payload.message.strip()
    if not text:
        return JSONResponse({"error": "Message cannot be empty."}, status_code=400)
    if len(text) > MAX_CHAT_CHARS:
        return JSONResponse({"error": f"Message exceeds {MAX_CHAT_CHARS} characters."}, status_code=400)

    try:
        thread_id, is_new_thread = _validate_thread_id(payload.thread_id)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    is_guest = user.get("role") == "guest"
    scoped_id = f"{user['id']}:{thread_id}"

    new_guest_used = None
    if is_guest:
        used = user.get("used", 0)
        if used >= GUEST_MAX_MESSAGES:
            return JSONResponse(
                {"error": "guest_limit_reached", "limit": GUEST_MAX_MESSAGES},
                status_code=403,
            )
        new_guest_used = used + 1
        _GUEST_COUNTS[user["id"]] = new_guest_used

    clean_attachments = [
        Path(a).name[:120] for a in (payload.attachments or [])[:10] if isinstance(a, str) and a.strip()
    ]

    try:
        reply = run_agent(
            text,
            thread_id=scoped_id,
            guest=is_guest,
            user_id=None if is_guest else user["id"],
            attachments=None if is_guest else clean_attachments,
        )
    except Exception as exc:
        reply = f"Agent error: {exc}"

    fallback_title = text[:42] + ("…" if len(text) > 42 else "")
    if not is_guest:
        title = _resolve_thread_title(scoped_id, fallback_title, is_new_thread)
        db.collection("user_threads").document(scoped_id).set(
            {
                "user_id": user["id"],
                "thread_id": thread_id,
                "title": title,
                "updated_at": time.time(),
            }
        )
        return {"reply": reply, "thread_id": thread_id, "title": title}

    title = fallback_title

    resp = JSONResponse(
        {
            "reply": reply,
            "thread_id": thread_id,
            "title": title,
            "guest_used": new_guest_used,
            "guest_limit": GUEST_MAX_MESSAGES,
        }
    )
    _set_session_cookie(
        resp,
        create_guest_session_token(guest_id=user["id"], used=new_guest_used),
        request,
        max_age=60 * 60 * 12,
    )
    return resp


@app.post("/api/chat/stream")
def api_chat_stream(payload: ChatPayload, request: Request):
    user = _current_user(request)
    if not user:
        return JSONResponse({"error": "Unauthorized"}, status_code=401)

    text = payload.message.strip()
    if not text:
        return JSONResponse({"error": "Message cannot be empty."}, status_code=400)
    if len(text) > MAX_CHAT_CHARS:
        return JSONResponse({"error": f"Message exceeds {MAX_CHAT_CHARS} characters."}, status_code=400)

    try:
        thread_id, is_new_thread = _validate_thread_id(payload.thread_id)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    is_guest = user.get("role") == "guest"
    scoped_id = f"{user['id']}:{thread_id}"

    new_guest_used = None
    if is_guest:
        used = user.get("used", 0)
        if used >= GUEST_MAX_MESSAGES:
            return JSONResponse(
                {"error": "guest_limit_reached", "limit": GUEST_MAX_MESSAGES},
                status_code=403,
            )
        new_guest_used = used + 1
        _GUEST_COUNTS[user["id"]] = new_guest_used

    fallback_title = text[:42] + ("…" if len(text) > 42 else "")
    title = _resolve_thread_title(scoped_id, fallback_title, is_new_thread) if not is_guest else fallback_title
    meta_ref = db.collection("user_threads").document(scoped_id) if not is_guest else None

    clean_attachments = [
        Path(a).name[:120] for a in (payload.attachments or [])[:10] if isinstance(a, str) and a.strip()
    ]

    def event_generator():
        chunks: list[str] = []
        try:
            for event in stream_agent(
                text,
                thread_id=scoped_id,
                guest=is_guest,
                user_id=None if is_guest else user["id"],
                attachments=None if is_guest else clean_attachments,
            ):
                if event["type"] == "token":
                    chunks.append(event["content"])
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:
            err_text = f"Agent error: {exc}"
            chunks.append(err_text)
            yield f"data: {json.dumps({'type': 'token', 'content': err_text})}\n\n"

        full_reply = "".join(chunks)
        if not is_guest and meta_ref is not None:
            meta_ref.set(
                {
                    "user_id": user["id"],
                    "thread_id": thread_id,
                    "title": title,
                    "updated_at": time.time(),
                }
            )

        done_payload: dict[str, Any] = {
            "type": "done",
            "thread_id": thread_id,
            "title": title,
            "reply": full_reply,
        }
        if is_guest:
            done_payload["guest_used"] = new_guest_used
            done_payload["guest_limit"] = GUEST_MAX_MESSAGES
        yield f"data: {json.dumps(done_payload)}\n\n"

    resp = StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    if is_guest and new_guest_used is not None:
        _set_session_cookie(
            resp,
            create_guest_session_token(guest_id=user["id"], used=new_guest_used),
            request,
            max_age=60 * 60 * 12,
        )
    return resp


@app.post("/api/stt")
async def api_stt(request: Request, audio: UploadFile = File(...)):
    user = _current_user(request)
    if not user:
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    if user.get("role") == "guest" and user.get("used", 0) >= GUEST_MAX_MESSAGES:
        return JSONResponse({"error": "guest_limit_reached", "limit": GUEST_MAX_MESSAGES}, status_code=403)

    raw_bytes = await audio.read()
    if not raw_bytes:
        return JSONResponse({"error": "Empty audio recording."}, status_code=400)
    if len(raw_bytes) > MAX_STT_BYTES:
        return JSONResponse({"error": "Audio file is too large."}, status_code=413)

    try:
        transcript = speech_to_text(raw_bytes, filename=audio.filename or "recording.webm")
        return {"text": transcript}
    except Exception as exc:
        return JSONResponse({"error": f"Transcription failed: {exc}"}, status_code=500)


@app.post("/api/tts")
def api_tts(payload: TTSPayload, request: Request):
    user = _current_user(request)
    if not user:
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    if len(payload.text) > MAX_TTS_CHARS:
        return JSONResponse({"error": f"Text exceeds {MAX_TTS_CHARS} characters."}, status_code=400)

    try:
        mp3_bytes = text_to_speech_bytes(payload.text)
        return Response(content=mp3_bytes, media_type="audio/mpeg")
    except Exception as exc:
        return JSONResponse({"error": f"TTS failed: {exc}"}, status_code=500)


@app.get("/api/health")
def api_health():
    return {"status": "ok"}
