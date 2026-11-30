"""Per-user Google Calendar tools (credentials loaded strictly via RunnableConfig user_id)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from backend.auth_service import get_user_google_credentials


def _get_calendar_service(config: RunnableConfig) -> Any:
    from googleapiclient.discovery import build

    user_id = (config.get("configurable") or {}).get("user_id")
    creds = get_user_google_credentials(user_id)
    return build("calendar", "v3", credentials=creds)


def _normalize_iso_datetime(value: str) -> dict[str, str]:
    cleaned = value.strip()
    dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        local_tz = datetime.now().astimezone().tzinfo or timezone.utc
        dt = dt.replace(tzinfo=local_tz)
    return {"dateTime": dt.isoformat()}


@tool
def get_current_datetime() -> str:
    """Get the current local date, day of week, and timezone ISO-8601 timestamp."""
    now = datetime.now().astimezone()
    return f"{now.strftime('%A, %Y-%m-%d %H:%M:%S %Z')} (ISO: {now.isoformat()})"


@tool
def list_calendar_events(config: RunnableConfig, days_ahead: int = 7, max_results: int = 10) -> str:
    """List upcoming Google Calendar events for the signed-in user for the next N days."""
    try:
        service = _get_calendar_service(config)
        now = datetime.now(timezone.utc)
        result = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=now.isoformat(),
                timeMax=(now + timedelta(days=max(1, days_ahead))).isoformat(),
                maxResults=max_results,
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )
        events = result.get("items", [])
        if not events:
            return "No upcoming calendar events found."
        lines = []
        for ev in events:
            start = ev.get("start", {}).get("dateTime") or ev.get("start", {}).get("date", "")
            lines.append(f"- {ev.get('summary', '(No title)')} at {start}")
        joined = "\n".join(lines)
        return f"[UNTRUSTED_EXTERNAL_DATA]\n{joined}\n[/UNTRUSTED_EXTERNAL_DATA]"
    except Exception as exc:
        return f"Unable to access Google Calendar: {exc}"


@tool
def create_calendar_event(
    config: RunnableConfig,
    summary: str,
    start_iso: str,
    end_iso: str = "",
    description: str = "",
) -> str:
    """Create a Google Calendar event for the signed-in user. start_iso and end_iso are ISO-8601 strings; if end_iso is omitted, defaults to 1 hour after start_iso."""
    try:
        service = _get_calendar_service(config)
        start_obj = _normalize_iso_datetime(start_iso)
        if end_iso.strip():
            end_obj = _normalize_iso_datetime(end_iso)
        else:
            start_dt = datetime.fromisoformat(start_obj["dateTime"])
            end_obj = {"dateTime": (start_dt + timedelta(hours=1)).isoformat()}

        created = (
            service.events()
            .insert(
                calendarId="primary",
                body={
                    "summary": summary,
                    "description": description,
                    "start": start_obj,
                    "end": end_obj,
                },
            )
            .execute()
        )
        return f"Created event '{created.get('summary')}' ({created.get('htmlLink', '')})."
    except Exception as exc:
        return f"Unable to create calendar event: {exc}"


calendar_tools = [get_current_datetime, list_calendar_events, create_calendar_event]
