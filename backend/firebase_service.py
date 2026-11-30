"""Firebase Cloud Firestore client initialization."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import firebase_admin
from firebase_admin import credentials, firestore

_BASE_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_CREDENTIALS_PATH = _BASE_DIR / "firebase" / "serviceAccountKey.json"


def _init_db() -> Any:
    """Initialize and return the Firestore client from env JSON or serviceAccountKey.json."""
    json_env = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
    creds_path = os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH", "").strip()
    candidate = Path(creds_path) if creds_path else _DEFAULT_CREDENTIALS_PATH

    if not json_env and not candidate.is_file():
        raise RuntimeError(
            "Firebase credentials not found. Add firebase/serviceAccountKey.json "
            "or set FIREBASE_SERVICE_ACCOUNT_JSON."
        )

    if not firebase_admin._apps:
        cred = (
            credentials.Certificate(json.loads(json_env))
            if json_env
            else credentials.Certificate(str(candidate))
        )
        firebase_admin.initialize_app(cred)
    return firestore.client()


db = _init_db()
