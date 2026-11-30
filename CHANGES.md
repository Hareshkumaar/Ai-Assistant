# Proposed Changes — Voice AI Agent

## Phase 1: Cleanup & Bug Fixes

### 1.1 Rename `requiremnts.txt` → `requirements.txt`
- Fix the typo in the filename
- Add missing `groq` dependency

### 1.2 Add `.gitignore`
Exclude from version control:
- `backend/.env` — API keys
- `firebase/serviceAccountKey.json` — Firebase private key
- `backend/*credentials.json` — Google OAuth client secrets
- `backend/*token.pickle` — OAuth tokens
- `__pycache__/`, `venv/`, `*.pyc`

### 1.3 Simplify Sidebar
Remove:
- **Voice Settings dropdown** — `list_available_voices()` returns 401 (no `voices_read` permission). Hardcode the fallback voice.
- **Recent Sessions thread list** — calls `retrieve_all_threads()` which iterates ALL Firestore checkpoints. Expensive and noisy for a voice-first app.
- **Load History button** — rarely used; user can just speak naturally.

Keep:
- **New Conversation button** (reset thread)
- **Thread ID display** (useful for debugging)

### 1.4 Fix Deprecation Warnings
- Replace `datetime.utcnow()` → `datetime.now(timezone.utc)` in:
  - `backend/tools/alarm_tools.py`
  - `backend/tools/calendar_tools.py`

### 1.5 Fix `read_emails` HTML Fallback
- `backend/tools/email_tools.py` line 78-81: only extracts `text/plain` parts.
- Add fallback: if no `text/plain` part, extract text from `text/html` using a simple HTML tag stripper.

---

## Phase 2: Error Resilience

### 2.1 STT/TTS Error Recovery
- If Groq Whisper fails → show a text input fallback so the conversation isn't blocked
- If ElevenLabs TTS fails → still display the text response, skip audio

### 2.2 Idle / Silence Timeout
- Auto-stop recording after N seconds of silence (prevents long empty recordings)
- Configurable via `streamlit-mic-recorder` settings if supported

---

## Phase 3: Multi-Step Workflows with HITL

### 3.1 Agent Graph Restructure
Current: single `agent_node` → `tools` → loop

Change to support `interrupt()` for human confirmation:
- Add `confirm_node` that calls `interrupt()` with a question + options
- Wire it into the graph so the agent can pause at decision points

### 3.2 Streamlit HITL Handler
- Check `graph.get_state(config).next` after each agent invoke
- If paused, display the interrupt question + Yes/No buttons
- Resume with `Command(resume="yes"/"no")`

### 3.3 Example: Flight Booking Workflow
New tool chain:
1. `extract_flight_query(text)` → origin, destination, dates
2. `search_flights(params)` → returns available flights
3. `confirm_booking(flight_details)` → `interrupt()` asks user
4. `book_flight(flight_id)` → executes booking

### 3.4 Tool Confirmation for Destructive Actions
Before executing:
- `delete_event(event_id)` → ask "Delete this event?"
- `cancel_alarm(alarm_id)` → ask "Cancel this alarm?"
- `send_email(to, subject, body)` → ask "Send this email?"

Can be implemented either via `interrupt()` or by having tools return a confirmation prompt.

---

## Phase 4: Production Readiness

### 4.1 Streaming TTS
- Replace `text_to_speech()` blocking file write with streaming audio playback
- Stream ElevenLabs audio chunks directly to `st.audio()` as they arrive

### 4.2 Conversation Memory Pruning
- Long conversations bloat Firestore
- Archive or trim turns after N messages (configurable, e.g. 50 turns)
- Option: only save last N messages in `get_conversation_history()`

### 4.3 Authentication (Optional)
- Add Firebase Auth login
- Replace hardcoded `user_id = "user_001"` with authenticated user
- Each user gets their own threads, alarms, and calendar

### 4.4 Firestore Indexes
- Some queries (order_by + where) may need composite indexes in production
- Document required indexes and provide `firestore.indexes.json`

---

## Phase 5: Deployment

### 5.1 OAuth for Headless Servers
- Calendar/email tools use `run_local_server(port=0)` → requires desktop browser
- Replace with service account access or pre-refreshed token flow for server deployment

### 5.2 Firebase Alarm Recovery
- APScheduler alarms are in-process → lost on restart
- Add a startup job that reads Firebase alarms and re-schedules active ones

---

## File Change Summary

| File | Change |
|------|--------|
| `requiremnts.txt` | Rename to `requirements.txt`, add `groq` |
| `.gitignore` | New file — API keys, tokens, cache |
| `frontend/app.py` | Simplify sidebar, add HITL handler, error fallbacks |
| `backend/agent.py` | Add interrupt support, confirmation nodes |
| `backend/tools/alarm_tools.py` | Fix `utcnow` deprecation |
| `backend/tools/calendar_tools.py` | Fix `utcnow` deprecation |
| `backend/tools/email_tools.py` | Fix HTML email body fallback |
| `backend/voice.py` | No changes planned yet |
| `backend/firebase_service.py` | Add memory pruning |
| `.env.example` | Already created |

Total: ~10 files touched across 5 phases.
