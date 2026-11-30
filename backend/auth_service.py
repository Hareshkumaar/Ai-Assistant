"""Authentication, OTP password reset, guest sessions, and per-user Google OAuth."""

from __future__ import annotations

import base64
from email.message import EmailMessage
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import smtplib
import time
from typing import Any, Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import uuid

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from dotenv import load_dotenv

from backend.firebase_service import db

load_dotenv(override=True)

_BASE_DIR = Path(__file__).resolve().parent.parent
_AUTH_DIR = _BASE_DIR / "auth"
SESSION_COOKIE_NAME = "voice_ai_session"
_SESSION_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days
_RESET_TTL_SECONDS = 60 * 10  # 10 minutes
_SECRET_CACHE: Optional[str] = None

GOOGLE_INTEGRATION_SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/gmail.modify",
]


def _get_session_secret() -> bytes:
    global _SECRET_CACHE
    env_secret = os.getenv("SESSION_SECRET", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    if os.getenv("VERCEL"):
        raise RuntimeError("SESSION_SECRET environment variable must be set on Vercel.")
    if _SECRET_CACHE:
        return _SECRET_CACHE.encode("utf-8")

    secret_file = _BASE_DIR / ".data" / "session_secret"
    if secret_file.is_file():
        _SECRET_CACHE = secret_file.read_text(encoding="utf-8").strip()
    else:
        _SECRET_CACHE = secrets.token_hex(32)
        secret_file.parent.mkdir(parents=True, exist_ok=True)
        secret_file.write_text(_SECRET_CACHE, encoding="utf-8")
    return _SECRET_CACHE.encode("utf-8")


def _aes_key() -> bytes:
    return hashlib.sha256(_get_session_secret() + b":google-oauth-v1").digest()


def _encrypt_json(payload: dict[str, Any]) -> str:
    aes = AESGCM(_aes_key())
    nonce = os.urandom(12)
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ciphertext = aes.encrypt(nonce, raw, None)
    return base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii")


def _decrypt_json(token_str: str) -> Optional[dict[str, Any]]:
    try:
        raw = base64.urlsafe_b64decode(token_str.encode("ascii"))
        nonce, ciphertext = raw[:12], raw[12:]
        plaintext = AESGCM(_aes_key()).decrypt(nonce, ciphertext, None)
        data = json.loads(plaintext.decode("utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    salt_val = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_val.encode("utf-8"),
        200_000,
    ).hex()
    return f"{salt_val}${digest}"


def _verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt_val, expected_digest = stored_hash.split("$", 1)
    actual = _hash_password(password, salt=salt_val)
    _, actual_digest = actual.split("$", 1)
    return hmac.compare_digest(actual_digest, expected_digest)


def _user_doc_id(email: str) -> str:
    return hashlib.sha256(email.strip().lower().encode("utf-8")).hexdigest()[:24]


def create_user(
    name: str,
    email: str,
    password: str,
    preferred_mode: str = "voice_chat",
) -> dict[str, Any]:
    clean_name = name.strip()
    clean_email = email.strip().lower()
    if not clean_name:
        raise ValueError("Full name is required.")
    if "@" not in clean_email or "." not in clean_email.split("@")[-1]:
        raise ValueError("Please enter a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")

    doc_id = _user_doc_id(clean_email)
    doc_ref = db.collection("users").document(doc_id)
    if doc_ref.get().exists:
        raise ValueError("An account with this email already exists. Please sign in.")

    user_record = {
        "id": doc_id,
        "name": clean_name,
        "email": clean_email,
        "password_hash": _hash_password(password),
        "preferred_mode": preferred_mode or "voice_chat",
        "provider": "manual",
        "created_at": time.time(),
    }
    doc_ref.set(user_record)
    return {
        "id": doc_id,
        "name": clean_name,
        "email": clean_email,
        "provider": "manual",
        "role": "user",
    }


def authenticate_user(email: str, password: str) -> dict[str, Any]:
    clean_email = email.strip().lower()
    doc_id = _user_doc_id(clean_email)
    snap = db.collection("users").document(doc_id).get()
    if not snap.exists:
        raise ValueError("Invalid email or password.")

    data = snap.to_dict() or {}
    if data.get("provider") == "google" and not data.get("password_hash"):
        raise ValueError("This account uses Google Sign-In. Please click Continue with Google.")

    if not _verify_password(password, data.get("password_hash", "")):
        raise ValueError("Invalid email or password.")

    return {
        "id": data["id"],
        "name": data.get("name", clean_email.split("@")[0]),
        "email": data["email"],
        "provider": data.get("provider", "manual"),
        "role": "user",
    }


def _send_reset_email(to_email: str, code: str) -> bool:
    host = os.getenv("SMTP_HOST", "").strip()
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASS", "").replace(" ", "").strip()
    port = int(os.getenv("SMTP_PORT", "587"))
    from_addr = os.getenv("SMTP_FROM", user).strip() or user

    if not (host and user and password):
        return False

    msg = EmailMessage()
    msg["Subject"] = "AI Assistant — Password Reset Code"
    msg["From"] = from_addr
    msg["To"] = to_email
    msg.set_content(
        f"Your password reset verification code is: {code}\n\n"
        "This code expires in 10 minutes. If you did not request this, ignore this email."
    )

    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=15) as server:
            server.login(user, password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=15) as server:
            server.starttls()
            server.login(user, password)
            server.send_message(msg)
    return True


def request_password_reset(email: str) -> str:
    """Issue a 6-digit OTP stored hashed in Firestore and deliver via SMTP (or dev server log)."""
    clean_email = email.strip().lower()
    if "@" not in clean_email:
        raise ValueError("Please enter a valid email address.")

    doc_id = _user_doc_id(clean_email)
    doc_ref = db.collection("users").document(doc_id)
    snap = doc_ref.get()

    if not snap.exists:
        # Generic response prevents email enumeration
        return "If an account exists for this email, a verification code has been sent."

    data = snap.to_dict() or {}
    if data.get("provider") == "google" and not data.get("password_hash"):
        raise ValueError("This account uses Google Sign-In. Click Continue with Google instead.")

    last_sent = float(data.get("reset_otp_sent_at", 0) or 0)
    if last_sent and (time.time() - last_sent) < 60:
        raise ValueError("Please wait a minute before requesting another reset code.")

    code = f"{secrets.randbelow(1_000_000):06d}"
    sent = _send_reset_email(clean_email, code)
    if not sent and os.getenv("VERCEL"):
        raise ValueError(
            "Password reset email is not configured on this deployment. Sign in with Google or contact support."
        )

    doc_ref.set(
        {
            "reset_otp_hash": _hash_password(code),
            "reset_otp_exp": time.time() + _RESET_TTL_SECONDS,
            "reset_otp_sent_at": time.time(),
            "reset_otp_attempts": 0,
        },
        merge=True,
    )
    if not sent:
        print(f"[DEV PASSWORD RESET OTP] {clean_email}: {code}")
        return "Verification code generated (check server logs in local dev mode)."
    return "If an account exists for this email, a 6-digit verification code has been sent."


def reset_password(email: str, code: str, new_password: str) -> str:
    clean_email = email.strip().lower()
    clean_code = code.strip()
    if len(new_password) < 6:
        raise ValueError("New password must be at least 6 characters.")
    if not clean_code:
        raise ValueError("Verification code is required.")

    doc_id = _user_doc_id(clean_email)
    doc_ref = db.collection("users").document(doc_id)
    snap = doc_ref.get()
    if not snap.exists:
        raise ValueError("Invalid or expired verification code.")

    data = snap.to_dict() or {}
    attempts = int(data.get("reset_otp_attempts", 0))
    if attempts >= 5:
        raise ValueError("Too many incorrect attempts. Request a new code.")

    exp = float(data.get("reset_otp_exp", 0))
    otp_hash = data.get("reset_otp_hash", "")
    if not otp_hash or exp < time.time():
        raise ValueError("Verification code is invalid or expired.")

    if not _verify_password(clean_code, otp_hash):
        doc_ref.set({"reset_otp_attempts": attempts + 1}, merge=True)
        raise ValueError("Incorrect verification code.")

    doc_ref.set(
        {
            "password_hash": _hash_password(new_password),
            "reset_otp_hash": "",
            "reset_otp_exp": 0,
            "reset_otp_attempts": 0,
            "updated_at": time.time(),
        },
        merge=True,
    )
    return clean_email


def upsert_google_user(name: str, email: str) -> dict[str, Any]:
    clean_email = email.strip().lower()
    clean_name = name.strip() or clean_email.split("@")[0]
    doc_id = _user_doc_id(clean_email)
    doc_ref = db.collection("users").document(doc_id)
    existing = doc_ref.get()
    if existing.exists:
        data = existing.to_dict() or {}
        doc_ref.set({"name": clean_name, "last_login_at": time.time()}, merge=True)
        return {
            "id": doc_id,
            "name": data.get("name") or clean_name,
            "email": clean_email,
            "provider": data.get("provider", "google"),
            "role": "user",
        }

    user_record = {
        "id": doc_id,
        "name": clean_name,
        "email": clean_email,
        "provider": "google",
        "created_at": time.time(),
    }
    doc_ref.set(user_record)
    return {"id": doc_id, "name": clean_name, "email": clean_email, "provider": "google", "role": "user"}


def _sign_payload(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_get_session_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def _verify_payload(token: str) -> Optional[dict[str, Any]]:
    if not token or "." not in token:
        return None
    b64, sig = token.rsplit(".", 1)
    expected = hmac.new(_get_session_secret(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    padded = b64 + "=" * (-len(b64) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        if data.get("exp", 0) < time.time():
            return None
        return data
    except Exception:
        return None


def create_session_token(user: dict[str, Any]) -> str:
    return _sign_payload(
        {
            "role": "user",
            "id": user["id"],
            "name": user["name"],
            "email": user["email"],
            "exp": int(time.time()) + _SESSION_TTL_SECONDS,
        }
    )


def create_guest_session_token(guest_id: Optional[str] = None, used: int = 0) -> str:
    gid = guest_id or f"guest_{uuid.uuid4().hex[:16]}"
    return _sign_payload(
        {
            "role": "guest",
            "id": gid,
            "name": "Guest",
            "email": "",
            "used": int(used),
            "exp": int(time.time()) + 60 * 60 * 12,
        }
    )


def verify_session_token(token: Optional[str]) -> Optional[dict[str, Any]]:
    if not token:
        return None
    data = _verify_payload(token)
    if not data or "id" not in data:
        return None
    role = data.get("role", "user")
    if role == "guest":
        return {
            "role": "guest",
            "id": data["id"],
            "name": "Guest",
            "email": "",
            "used": int(data.get("used", 0)),
        }
    if "email" not in data:
        return None
    return {
        "role": "user",
        "id": data["id"],
        "name": data.get("name", "User"),
        "email": data["email"],
    }


def _get_google_oauth_client() -> Optional[tuple[str, str]]:
    cid = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    csec = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()
    if cid and csec and not cid.lower().startswith("your_"):
        return cid, csec

    # Local dev fallback only when not running on Vercel
    if not os.getenv("VERCEL"):
        for fname in ("email_credentials.json", "calendar_credentials.json"):
            cred_path = _AUTH_DIR / fname
            if cred_path.is_file():
                try:
                    raw = json.loads(cred_path.read_text(encoding="utf-8"))
                    block = raw.get("web") or raw.get("installed")
                    if block and block.get("client_id") and block.get("client_secret"):
                        return block["client_id"], block["client_secret"]
                except Exception:
                    continue
    return None


def build_google_auth_url(redirect_uri: str, mode: str = "login") -> str:
    client = _get_google_oauth_client()
    if not client:
        raise RuntimeError(
            "Google OAuth is not configured. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET."
        )
    client_id, _ = client
    state = _sign_payload({"purpose": "auth", "mode": mode, "exp": int(time.time()) + 600})
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "access_type": "online",
        "prompt": "select_account",
        "state": state,
    }
    return f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"


def exchange_google_code(code: str, state: str, redirect_uri: str) -> tuple[dict[str, Any], str]:
    state_data = _verify_payload(state)
    if not state_data or state_data.get("purpose") not in (None, "auth"):
        raise RuntimeError("Invalid or expired OAuth state.")
    mode = state_data.get("mode", "login")

    client = _get_google_oauth_client()
    if not client:
        raise RuntimeError("Google OAuth client credentials missing.")
    client_id, client_secret = client

    token_body = urlencode(
        {
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }
    ).encode("utf-8")

    token_req = Request(
        "https://oauth2.googleapis.com/token",
        data=token_body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urlopen(token_req, timeout=15) as resp:
        token_json = json.loads(resp.read().decode("utf-8"))

    access_token = token_json.get("access_token")
    if not access_token:
        raise RuntimeError("Failed to obtain Google access token.")

    info_req = Request(
        "https://www.googleapis.com/oauth2/v2/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    with urlopen(info_req, timeout=15) as resp:
        profile = json.loads(resp.read().decode("utf-8"))

    email = profile.get("email")
    name = profile.get("name") or (email.split("@")[0] if email else "User")
    if not email:
        raise RuntimeError("Google account did not return an email address.")
    if profile.get("verified_email") is False:
        raise RuntimeError("Google account email is not verified.")

    user = upsert_google_user(name=name, email=email)
    return user, mode


# -------------------
# Per-User Google Calendar & Gmail Integrations (Encrypted in Firestore)
# -------------------
def build_google_integration_url(redirect_uri: str, user_id: str) -> str:
    client = _get_google_oauth_client()
    if not client:
        raise RuntimeError(
            "Google OAuth is not configured. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET."
        )
    client_id, _ = client
    state = _sign_payload(
        {
            "purpose": "google_integration",
            "user_id": user_id,
            "exp": int(time.time()) + 600,
        }
    )
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(GOOGLE_INTEGRATION_SCOPES),
        "access_type": "offline",
        "include_granted_scopes": "true",
        "prompt": "consent",
        "state": state,
    }
    return f"https://accounts.google.com/o/oauth2/v2/auth?{urlencode(params)}"


def exchange_google_integration_code(
    code: str,
    state: str,
    redirect_uri: str,
    expected_user_id: str,
) -> None:
    state_data = _verify_payload(state)
    if (
        not state_data
        or state_data.get("purpose") != "google_integration"
        or state_data.get("user_id") != expected_user_id
    ):
        raise RuntimeError("Invalid or mismatched integration state.")

    client = _get_google_oauth_client()
    if not client:
        raise RuntimeError("Google OAuth client credentials missing.")
    client_id, client_secret = client

    token_body = urlencode(
        {
            "code": code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }
    ).encode("utf-8")

    token_req = Request(
        "https://oauth2.googleapis.com/token",
        data=token_body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urlopen(token_req, timeout=15) as resp:
        token_json = json.loads(resp.read().decode("utf-8"))

    access_token = token_json.get("access_token")
    if not access_token:
        raise RuntimeError("Failed to obtain Google access token.")

    doc_ref = db.collection("users").document(expected_user_id)
    snap = doc_ref.get()
    existing_data = (snap.to_dict() or {}) if snap.exists else {}
    prev_enc = existing_data.get("google_integration_enc")
    prev_token = _decrypt_json(prev_enc) if prev_enc else {}

    refresh_token = token_json.get("refresh_token") or (prev_token or {}).get("refresh_token")
    expires_in = int(token_json.get("expires_in", 3600))
    granted_scopes = (token_json.get("scope") or "").split() or GOOGLE_INTEGRATION_SCOPES

    secret_payload = {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_uri": "https://oauth2.googleapis.com/token",
        "scopes": granted_scopes,
        "expires_at": int(time.time()) + expires_in,
    }
    doc_ref.set(
        {
            "google_integration_enc": _encrypt_json(secret_payload),
            "google_connected_at": time.time(),
        },
        merge=True,
    )


def get_user_google_credentials(user_id: Optional[str]):
    """Load, decrypt, and refresh Google OAuth credentials strictly for `user_id`."""
    if not user_id:
        raise RuntimeError("Sign in to use Google Calendar or Gmail.")

    from google.auth.transport.requests import Request as GoogleAuthRequest
    from google.oauth2.credentials import Credentials

    doc_ref = db.collection("users").document(user_id)
    snap = doc_ref.get()
    if not snap.exists:
        raise RuntimeError("User account not found.")

    data = snap.to_dict() or {}
    enc = data.get("google_integration_enc")
    if not enc:
        raise RuntimeError(
            "Your Google account is not connected yet. Click 'Connect Google' in the sidebar first."
        )

    token_data = _decrypt_json(enc)
    if not token_data or not token_data.get("access_token"):
        raise RuntimeError(
            "Stored Google connection could not be read. Please reconnect Google in the sidebar."
        )

    client = _get_google_oauth_client()
    if not client:
        raise RuntimeError("Google OAuth client credentials are not configured on the server.")
    client_id, client_secret = client

    creds = Credentials(
        token=token_data["access_token"],
        refresh_token=token_data.get("refresh_token"),
        token_uri=token_data.get("token_uri", "https://oauth2.googleapis.com/token"),
        client_id=client_id,
        client_secret=client_secret,
        scopes=token_data.get("scopes") or GOOGLE_INTEGRATION_SCOPES,
    )

    is_expired = time.time() >= float(token_data.get("expires_at", 0)) - 60
    if (not creds.valid or is_expired) and creds.refresh_token:
        try:
            creds.refresh(GoogleAuthRequest())
            token_data["access_token"] = creds.token
            token_data["expires_at"] = int(time.time()) + 3500
            doc_ref.set({"google_integration_enc": _encrypt_json(token_data)}, merge=True)
        except Exception as exc:
            raise RuntimeError(
                f"Your Google connection expired ({exc}). Click 'Connect Google' in the sidebar to reconnect."
            ) from exc

    if not creds.token:
        raise RuntimeError("Google connection is invalid. Please reconnect Google in the sidebar.")
    return creds


def get_user_integration_status(user_id: Optional[str]) -> dict[str, bool]:
    if not user_id:
        return {"connected": False, "calendar": False, "email": False}
    try:
        creds = get_user_google_credentials(user_id)
        scopes = set(creds.scopes or [])
        has_cal = "https://www.googleapis.com/auth/calendar" in scopes or bool(creds.token)
        has_mail = "https://www.googleapis.com/auth/gmail.modify" in scopes or bool(creds.token)
        return {"connected": bool(creds.token), "calendar": has_cal, "email": has_mail}
    except Exception:
        return {"connected": False, "calendar": False, "email": False}


def disconnect_user_google(user_id: str) -> None:
    doc_ref = db.collection("users").document(user_id)
    if doc_ref.get().exists:
        doc_ref.set({"google_integration_enc": "", "google_connected_at": 0}, merge=True)
