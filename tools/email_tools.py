"""Per-user Gmail tools scoped via LangGraph RunnableConfig with untrusted-data framing."""

from __future__ import annotations

import base64
from email.mime.text import MIMEText
import html
import re
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from backend.auth_service import get_user_google_credentials


def _get_gmail_service(config: RunnableConfig) -> Any:
    from googleapiclient.discovery import build

    user_id = (config.get("configurable") or {}).get("user_id")
    creds = get_user_google_credentials(user_id)
    return build("gmail", "v1", credentials=creds)


def _strip_html(raw_html: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", raw_html)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_email_body(payload: dict[str, Any]) -> str:
    parts = payload.get("parts") or []
    if not parts and payload.get("body", {}).get("data"):
        data = base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")
        return _strip_html(data) if payload.get("mimeType") == "text/html" else data

    html_fallback = ""
    for part in parts:
        mime = part.get("mimeType", "")
        body_data = part.get("body", {}).get("data")
        if mime == "text/plain" and body_data:
            return base64.urlsafe_b64decode(body_data).decode("utf-8", errors="replace")
        if mime == "text/html" and body_data and not html_fallback:
            raw_html = base64.urlsafe_b64decode(body_data).decode("utf-8", errors="replace")
            html_fallback = _strip_html(raw_html)
        if part.get("parts"):
            nested = _extract_email_body(part)
            if nested:
                return nested
    return html_fallback


@tool
def read_emails(config: RunnableConfig, max_results: int = 5, query: str = "") -> str:
    """Read recent Gmail messages for the signed-in user matching an optional search query."""
    try:
        service = _get_gmail_service(config)
        resp = (
            service.users()
            .messages()
            .list(userId="me", maxResults=max_results, q=query or None)
            .execute()
        )
        messages = resp.get("messages", [])
        if not messages:
            return "No emails found."

        summaries = []
        for item in messages:
            msg = service.users().messages().get(userId="me", id=item["id"], format="full").execute()
            headers = {h["name"].lower(): h["value"] for h in msg.get("payload", {}).get("headers", [])}
            subject = headers.get("subject", "(No subject)")
            sender = headers.get("from", "Unknown sender")
            body = _extract_email_body(msg.get("payload", {}))[:300]
            summaries.append(f"From: {sender}\nSubject: {subject}\nSnippet: {body}")
        return "[UNTRUSTED_EXTERNAL_DATA]\n" + "\n---\n".join(summaries) + "\n[/UNTRUSTED_EXTERNAL_DATA]"
    except Exception as exc:
        return f"Unable to read emails: {exc}"


@tool
def send_email(config: RunnableConfig, to: str, subject: str, body: str) -> str:
    """Send an email via the signed-in user's Gmail account."""
    try:
        service = _get_gmail_service(config)
        mime_msg = MIMEText(body)
        mime_msg["to"] = to
        mime_msg["subject"] = subject
        raw = base64.urlsafe_b64encode(mime_msg.as_bytes()).decode("utf-8")
        sent = service.users().messages().send(userId="me", body={"raw": raw}).execute()
        return f"Email sent to {to} (id: {sent.get('id', 'unknown')})."
    except Exception as exc:
        return f"Unable to send email: {exc}"


email_tools = [read_emails, send_email]
