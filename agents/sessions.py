from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Optional
import uuid

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "copilot_sessions.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_preview TEXT NOT NULL DEFAULT '',
                message_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                provider TEXT,
                model TEXT,
                tool_traces_json TEXT,
                chart_payload_json TEXT,
                proposals_json TEXT,
                ui_actions_json TEXT,
                followups_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session_seq
                ON messages(session_id, seq);
            """
        )


init_db()


def _make_title(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return "New conversation"
    return cleaned if len(cleaned) <= 64 else f"{cleaned[:61].rstrip()}..."


def create_session(title: str = "New conversation", session_id: Optional[str] = None) -> dict[str, Any]:
    sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
    now = _utc_now()
    clean_title = _make_title(title)
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO sessions (session_id, title, created_at, updated_at, last_preview, message_count)
            VALUES (?, ?, ?, ?, '', 0)
            """,
            (sid, clean_title, now, now),
        )
        row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (sid,)).fetchone()
    return dict(row) if row else {
        "session_id": sid,
        "title": clean_title,
        "created_at": now,
        "updated_at": now,
        "last_preview": "",
        "message_count": 0,
    }


def save_exchange(
    session_id: Optional[str],
    user_text: str,
    assistant_payload: dict[str, Any],
) -> dict[str, Any]:
    """Atomically persist a completed user + assistant exchange and return updated session summary."""
    sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
    now = _utc_now()
    auto_title = _make_title(user_text)
    answer_text = str(assistant_payload.get("answer") or "")
    preview = " ".join(answer_text.split())[:120] or auto_title

    with _connect() as conn:
        existing = conn.execute("SELECT title, message_count FROM sessions WHERE session_id = ?", (sid,)).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO sessions (session_id, title, created_at, updated_at, last_preview, message_count)
                VALUES (?, ?, ?, ?, ?, 0)
                """,
                (sid, auto_title, now, now, preview),
            )
            next_seq = 1
        else:
            row_max = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS m FROM messages WHERE session_id = ?", (sid,)
            ).fetchone()
            next_seq = int(row_max["m"]) + 1
            if existing["title"] == "New conversation":
                conn.execute("UPDATE sessions SET title = ? WHERE session_id = ?", (auto_title, sid))

        user_msg_id = f"u_{uuid.uuid4().hex[:10]}"
        asst_msg_id = f"a_{uuid.uuid4().hex[:10]}"

        conn.execute(
            """
            INSERT INTO messages (id, session_id, seq, role, content, created_at)
            VALUES (?, ?, ?, 'user', ?, ?)
            """,
            (user_msg_id, sid, next_seq, user_text, now),
        )
        conn.execute(
            """
            INSERT INTO messages (
                id, session_id, seq, role, content, provider, model,
                tool_traces_json, chart_payload_json, proposals_json,
                ui_actions_json, followups_json, created_at
            )
            VALUES (?, ?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                asst_msg_id,
                sid,
                next_seq + 1,
                answer_text,
                assistant_payload.get("provider"),
                assistant_payload.get("model"),
                json.dumps(assistant_payload.get("tool_traces") or []),
                json.dumps(assistant_payload["chart_payload"]) if assistant_payload.get("chart_payload") else None,
                json.dumps(assistant_payload.get("proposals") or []),
                json.dumps(assistant_payload.get("ui_actions") or []),
                json.dumps(assistant_payload.get("followups") or []),
                now,
            ),
        )
        conn.execute(
            """
            UPDATE sessions
            SET updated_at = ?, last_preview = ?, message_count = message_count + 2
            WHERE session_id = ?
            """,
            (now, preview, sid),
        )
        row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (sid,)).fetchone()
    return dict(row)


def list_sessions(limit: int = 50) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT session_id, title, created_at, updated_at, last_preview, message_count
            FROM sessions
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_session(session_id: str) -> Optional[dict[str, Any]]:
    with _connect() as conn:
        srow = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if srow is None:
            return None
        mrows = conn.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY seq ASC",
            (session_id,),
        ).fetchall()

    messages: list[dict[str, Any]] = []
    for r in mrows:
        msg: dict[str, Any] = {
            "id": r["id"],
            "role": r["role"],
            "content": r["content"],
            "created_at": r["created_at"],
        }
        if r["role"] == "assistant":
            msg["provider"] = r["provider"]
            msg["model"] = r["model"]
            msg["tool_traces"] = json.loads(r["tool_traces_json"]) if r["tool_traces_json"] else []
            msg["chart_payload"] = json.loads(r["chart_payload_json"]) if r["chart_payload_json"] else None
            msg["proposals"] = json.loads(r["proposals_json"]) if r["proposals_json"] else []
            msg["ui_actions"] = json.loads(r["ui_actions_json"]) if r["ui_actions_json"] else []
            msg["followups"] = json.loads(r["followups_json"]) if r["followups_json"] else []
        messages.append(msg)

    return {**dict(srow), "messages": messages}


def get_session_llm_history(session_id: Optional[str], max_messages: int = 24) -> list[dict[str, str]]:
    """Return prior {role, content} turns for continuing an existing conversation."""
    if not session_id:
        return []
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT role, content FROM (
                SELECT role, content, seq
                FROM messages
                WHERE session_id = ?
                ORDER BY seq DESC
                LIMIT ?
            ) sub
            ORDER BY seq ASC
            """,
            (session_id, max_messages),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def update_proposal_in_sessions(updated_proposal: dict[str, Any]) -> None:
    """Keep persisted HITL proposal cards in sync when an operator clicks Approve or Dismiss."""
    pid = updated_proposal.get("proposal_id")
    if not pid:
        return
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, proposals_json FROM messages WHERE proposals_json IS NOT NULL AND proposals_json LIKE ?",
            (f"%{pid}%",),
        ).fetchall()
        for r in rows:
            proposals = json.loads(r["proposals_json"])
            changed = False
            for idx, item in enumerate(proposals):
                if item.get("proposal_id") == pid:
                    proposals[idx] = updated_proposal
                    changed = True
            if changed:
                conn.execute(
                    "UPDATE messages SET proposals_json = ? WHERE id = ?",
                    (json.dumps(proposals), r["id"]),
                )


def delete_session(session_id: str) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        return cur.rowcount > 0


def save_session_snapshot(
    messages: list[dict[str, Any]],
    session_id: Optional[str] = None,
    title: Optional[str] = None,
) -> dict[str, Any]:
    """Persist an in-memory conversation snapshot before starting a new chat."""
    if not messages:
        return create_session(title=title or "New conversation", session_id=session_id)

    sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
    now = _utc_now()
    first_user = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
    resolved_title = _make_title(title if title and title != "New conversation" else first_user)
    last_text = str(messages[-1].get("content") or "")
    preview = " ".join(last_text.split())[:120] or resolved_title

    with _connect() as conn:
        existing = conn.execute("SELECT session_id FROM sessions WHERE session_id = ?", (sid,)).fetchone()
        if existing is None:
            conn.execute(
                """
                INSERT INTO sessions (session_id, title, created_at, updated_at, last_preview, message_count)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, resolved_title, now, now, preview, len(messages)),
            )
        else:
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, updated_at = ?, last_preview = ?, message_count = ?
                WHERE session_id = ?
                """,
                (resolved_title, now, preview, len(messages), sid),
            )
            conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))

        for idx, m in enumerate(messages, start=1):
            mid = f"{sid}_{idx}_{uuid.uuid4().hex[:6]}"
            role = "assistant" if m.get("role") == "assistant" else "user"
            content = str(m.get("content") or "")
            if role == "assistant":
                chart_payload = m.get("chart_payload")
                conn.execute(
                    """
                    INSERT INTO messages (
                        id, session_id, seq, role, content, provider, model,
                        tool_traces_json, chart_payload_json, proposals_json,
                        ui_actions_json, followups_json, created_at
                    )
                    VALUES (?, ?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mid,
                        sid,
                        idx,
                        content,
                        m.get("provider"),
                        m.get("model"),
                        json.dumps(m.get("tool_traces") or [], default=str),
                        json.dumps(chart_payload, default=str) if chart_payload else None,
                        json.dumps(m.get("proposals") or [], default=str),
                        json.dumps(m.get("ui_actions") or [], default=str),
                        json.dumps(m.get("followups") or [], default=str),
                        now,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO messages (id, session_id, seq, role, content, created_at)
                    VALUES (?, ?, ?, 'user', ?, ?)
                    """,
                    (mid, sid, idx, content, now),
                )

        row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (sid,)).fetchone()
    return dict(row)