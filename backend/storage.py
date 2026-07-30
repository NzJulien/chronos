"""
CHRONOS storage — lightweight SQLite persistence.

Still single-user (one row of "state" keyed by user_id="default") per the
MVP scope — schema is shaped so multi-user support later is just "add a
real user_id and an auth dependency," not a rewrite.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

DB_PATH = "chronos.db"
DEFAULT_USER = "default"


def init_db(db_path: str = DB_PATH) -> None:
    with _connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS profile (
                user_id TEXT PRIMARY KEY,
                data TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS plan (
                user_id TEXT PRIMARY KEY,
                data TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS session_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT,
                time_slot TEXT,
                ts TEXT NOT NULL
            )
        """)
        # Migration for DBs created before time_slot existed.
        cols = [r[1] for r in conn.execute("PRAGMA table_info(session_log)").fetchall()]
        if "time_slot" not in cols:
            conn.execute("ALTER TABLE session_log ADD COLUMN time_slot TEXT")
        # Migration: track which method/source a logged session used, so
        # "preferred study methods" (Learning DNA) can be derived from what
        # actually got completed vs. skipped, not guessed.
        if "source" not in cols:
            conn.execute("ALTER TABLE session_log ADD COLUMN source TEXT")

        conn.execute("""
            CREATE TABLE IF NOT EXISTS confidence_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                rating INTEGER NOT NULL,
                ts TEXT NOT NULL
            )
        """)
        # --- new: multi-week / backward-planned schedule per subject ---
        conn.execute("""
            CREATE TABLE IF NOT EXISTS semester_plan (
                user_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                exam_date TEXT NOT NULL,
                data TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, subject)
            )
        """)
        # --- new: the "if X then Y" pre-commitment rule ---
        conn.execute("""
            CREATE TABLE IF NOT EXISTS commitment_rule (
                user_id TEXT PRIMARY KEY,
                trigger_type TEXT NOT NULL,
                threshold INTEGER NOT NULL,
                action TEXT NOT NULL,
                raw_text TEXT,
                updated_at TEXT NOT NULL
            )
        """)
        # --- new: notifications fired by pattern detection / commitment rule ---
        conn.execute("""
            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                message TEXT NOT NULL,
                kind TEXT NOT NULL,
                seen INTEGER NOT NULL DEFAULT 0,
                ts TEXT NOT NULL
            )
        """)
        # --- new: account (the "create account" page needs somewhere to
        # land). Still single-user under the hood — see NOTE at bottom of
        # main.py — but this makes the onboarding gate real instead of
        # cosmetic: a name/email/password actually persists across restarts.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS account (
                user_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        # --- new: AI Timeline — a plain log of notable events ("Plan
        # created", "Missed Physics", "Switched to Pomodoro", "Confidence
        # improved", "Weekly retrospective generated") that the Retro
        # screen renders day-by-day instead of just raw stats.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS timeline_event (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                message TEXT NOT NULL,
                ts TEXT NOT NULL
            )
        """)
        # --- Learning DNA (redesign): the single evolving profile that
        # drives plan_engine/method_kb/prediction_engine/dashboard_engine.
        # Stored as a JSON blob (see learning_dna.LearningDNA.to_dict/
        # from_dict) — the row itself is just versioned state, not a
        # normalized schema, since the shape is still evolving fast.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS learning_dna (
                user_id TEXT PRIMARY KEY,
                data TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        # --- adaptive onboarding conversation state (see onboarding_engine) ---
        conn.execute("""
            CREATE TABLE IF NOT EXISTS onboarding_state (
                user_id TEXT PRIMARY KEY,
                data TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        # --- coach chat history (see chat_engine / chat_api). Persisted so
        # the conversation survives a page refresh — same single-user
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                ts TEXT NOT NULL
            )
        """)
        # --- sessions (persist session tokens across server restarts) ---
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_token TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                account_data TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


@contextmanager
def _connect(db_path: str = DB_PATH):
    conn = sqlite3.connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


def save_profile(profile: Dict[str, Any], user_id: str = DEFAULT_USER) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO profile (user_id, data) VALUES (?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET data=excluded.data",
            (user_id, json.dumps(profile)),
        )
        conn.commit()


def get_profile(user_id: str = DEFAULT_USER) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT data FROM profile WHERE user_id=?", (user_id,)).fetchone()
        return json.loads(row[0]) if row else None


def save_plan(blocks: List[Dict[str, Any]], user_id: str = DEFAULT_USER) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO plan (user_id, data, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at",
            (user_id, json.dumps(blocks), datetime.utcnow().isoformat()),
        )
        conn.commit()


def get_plan(user_id: str = DEFAULT_USER) -> List[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT data FROM plan WHERE user_id=?", (user_id,)).fetchone()
        return json.loads(row[0]) if row else []


def append_session_log(
    subject: str,
    status: str,
    reason: Optional[str],
    time_slot: Optional[str] = None,
    source: Optional[str] = None,
    user_id: str = DEFAULT_USER,
) -> Dict[str, Any]:
    ts = datetime.utcnow().isoformat()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO session_log (user_id, subject, status, reason, time_slot, source, ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (user_id, subject, status, reason, time_slot, source, ts),
        )
        conn.commit()
    return {"subject": subject, "status": status, "reason": reason, "time_slot": time_slot, "source": source, "ts": ts}


def get_session_log(user_id: str = DEFAULT_USER) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT subject, status, reason, time_slot, source, ts FROM session_log WHERE user_id=? ORDER BY id",
            (user_id,),
        ).fetchall()
    return [{"subject": r[0], "status": r[1], "reason": r[2], "time_slot": r[3], "source": r[4], "ts": r[5]} for r in rows]


def get_recent_skip_streak(user_id: str = DEFAULT_USER) -> int:
    """Count trailing consecutive 'skipped' entries (most recent first) until
    the first 'completed' entry or the log runs out. Powers the commitment
    rule ('if I skip N in a row...')."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT status FROM session_log WHERE user_id=? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    streak = 0
    for (status,) in rows:
        if status == "skipped":
            streak += 1
        else:
            break
    return streak


def append_confidence_log(subject: str, rating: int, user_id: str = DEFAULT_USER) -> Dict[str, Any]:
    ts = datetime.utcnow().isoformat()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO confidence_log (user_id, subject, rating, ts) VALUES (?, ?, ?, ?)",
            (user_id, subject, rating, ts),
        )
        conn.commit()
    return {"subject": subject, "rating": rating, "ts": ts}


def get_confidence_log(user_id: str = DEFAULT_USER) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT subject, rating, ts FROM confidence_log WHERE user_id=? ORDER BY id",
            (user_id,),
        ).fetchall()
    return [{"subject": r[0], "rating": r[1], "ts": r[2]} for r in rows]


# --------------------------------------------------------------------------
# Semester / backward-planning
# --------------------------------------------------------------------------
def save_semester_plan(subject: str, exam_date: str, chunks: List[Dict[str, Any]], user_id: str = DEFAULT_USER) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO semester_plan (user_id, subject, exam_date, data, updated_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(user_id, subject) DO UPDATE SET exam_date=excluded.exam_date, "
            "data=excluded.data, updated_at=excluded.updated_at",
            (user_id, subject, exam_date, json.dumps(chunks), datetime.utcnow().isoformat()),
        )
        conn.commit()


def get_semester_plan(subject: str, user_id: str = DEFAULT_USER) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT subject, exam_date, data FROM semester_plan WHERE user_id=? AND subject=?",
            (user_id, subject),
        ).fetchone()
    if not row:
        return None
    return {"subject": row[0], "exam_date": row[1], "chunks": json.loads(row[2])}


def get_all_semester_plans(user_id: str = DEFAULT_USER) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT subject, exam_date, data FROM semester_plan WHERE user_id=? ORDER BY exam_date",
            (user_id,),
        ).fetchall()
    return [{"subject": r[0], "exam_date": r[1], "chunks": json.loads(r[2])} for r in rows]


# --------------------------------------------------------------------------
# Pre-commitment rule
# --------------------------------------------------------------------------
def save_commitment_rule(trigger_type: str, threshold: int, action: str, raw_text: Optional[str], user_id: str = DEFAULT_USER) -> Dict[str, Any]:
    ts = datetime.utcnow().isoformat()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO commitment_rule (user_id, trigger_type, threshold, action, raw_text, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET trigger_type=excluded.trigger_type, "
            "threshold=excluded.threshold, action=excluded.action, raw_text=excluded.raw_text, "
            "updated_at=excluded.updated_at",
            (user_id, trigger_type, threshold, action, raw_text, ts),
        )
        conn.commit()
    return {"trigger_type": trigger_type, "threshold": threshold, "action": action, "raw_text": raw_text}


def get_commitment_rule(user_id: str = DEFAULT_USER) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT trigger_type, threshold, action, raw_text FROM commitment_rule WHERE user_id=?",
            (user_id,),
        ).fetchone()
    if not row:
        return None
    return {"trigger_type": row[0], "threshold": row[1], "action": row[2], "raw_text": row[3]}


# --------------------------------------------------------------------------
# Notifications
# --------------------------------------------------------------------------
def add_notification(message: str, kind: str = "info", user_id: str = DEFAULT_USER) -> Dict[str, Any]:
    ts = datetime.utcnow().isoformat()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO notifications (user_id, message, kind, seen, ts) VALUES (?, ?, ?, 0, ?)",
            (user_id, message, kind, ts),
        )
        conn.commit()
    return {"message": message, "kind": kind, "seen": False, "ts": ts}


def get_notifications(user_id: str = DEFAULT_USER, unseen_only: bool = False) -> List[Dict[str, Any]]:
    with _connect() as conn:
        query = "SELECT id, message, kind, seen, ts FROM notifications WHERE user_id=?"
        if unseen_only:
            query += " AND seen=0"
        query += " ORDER BY id DESC"
        rows = conn.execute(query, (user_id,)).fetchall()
    return [{"id": r[0], "message": r[1], "kind": r[2], "seen": bool(r[3]), "ts": r[4]} for r in rows]


def mark_notifications_seen(user_id: str = DEFAULT_USER) -> None:
    with _connect() as conn:
        conn.execute("UPDATE notifications SET seen=1 WHERE user_id=?", (user_id,))
        conn.commit()


# --------------------------------------------------------------------------
# Account
# --------------------------------------------------------------------------
def save_account(name: str, email: str, password_hash: str, user_id: str = DEFAULT_USER) -> Dict[str, Any]:
    ts = datetime.utcnow().isoformat()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO account (user_id, name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET name=excluded.name, email=excluded.email, "
            "password_hash=excluded.password_hash",
            (user_id, name, email, password_hash, ts),
        )
        conn.commit()
    return {"name": name, "email": email}


def get_account(user_id: str = DEFAULT_USER) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT name, email, password_hash FROM account WHERE user_id=?", (user_id,)
        ).fetchone()
    if not row:
        return None
    return {"name": row[0], "email": row[1], "password_hash": row[2]}


def get_account_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Single-user MVP, so this just checks the one account row — but the
    signature is shaped so a real multi-account lookup later (WHERE email=?
    across all users) is a query change, not a rewrite."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT user_id, name, email, password_hash FROM account WHERE email=?", (email,)
        ).fetchone()
    if not row:
        return None
    return {"user_id": row[0], "name": row[1], "email": row[2], "password_hash": row[3]}


# --------------------------------------------------------------------------
# AI Timeline
# --------------------------------------------------------------------------
def add_timeline_event(event_type: str, message: str, user_id: str = DEFAULT_USER) -> Dict[str, Any]:
    ts = datetime.utcnow().isoformat()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO timeline_event (user_id, event_type, message, ts) VALUES (?, ?, ?, ?)",
            (user_id, event_type, message, ts),
        )
        conn.commit()
    return {"event_type": event_type, "message": message, "ts": ts}


def get_timeline_events(user_id: str = DEFAULT_USER) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT event_type, message, ts FROM timeline_event WHERE user_id=? ORDER BY id",
            (user_id,),
        ).fetchall()
    return [{"event_type": r[0], "message": r[1], "ts": r[2]} for r in rows]


def has_timeline_event_today(event_type: str, message: Optional[str] = None, user_id: str = DEFAULT_USER) -> bool:
    """Dedupe guard so events like 'Plan created' or 'Weekly retrospective
    generated' log once per day instead of once per click/reload."""
    today = datetime.utcnow().date().isoformat()
    query = "SELECT 1 FROM timeline_event WHERE user_id=? AND event_type=? AND ts LIKE ?"
    params: List[Any] = [user_id, event_type, today + "%"]
    if message is not None:
        query += " AND message=?"
        params.append(message)
    query += " LIMIT 1"
    with _connect() as conn:
        row = conn.execute(query, params).fetchone()
    return row is not None


# --------------------------------------------------------------------------
# Learning DNA
# --------------------------------------------------------------------------
def save_learning_dna(data: Dict[str, Any], user_id: str = DEFAULT_USER) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO learning_dna (user_id, data, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at",
            (user_id, json.dumps(data), datetime.utcnow().isoformat()),
        )
        conn.commit()


def get_learning_dna(user_id: str = DEFAULT_USER) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT data FROM learning_dna WHERE user_id=?", (user_id,)).fetchone()
    return json.loads(row[0]) if row else None


# --------------------------------------------------------------------------
# Adaptive onboarding conversation state
# --------------------------------------------------------------------------
def save_onboarding_state(data: Dict[str, Any], user_id: str = DEFAULT_USER) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO onboarding_state (user_id, data, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at",
            (user_id, json.dumps(data), datetime.utcnow().isoformat()),
        )
        conn.commit()


def get_onboarding_state(user_id: str = DEFAULT_USER) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT data FROM onboarding_state WHERE user_id=?", (user_id,)).fetchone()
    return json.loads(row[0]) if row else None


# --------------------------------------------------------------------------
# Coach chat history
# --------------------------------------------------------------------------
def add_chat_message(user_id: str, role: str, content: str) -> Dict[str, Any]:
    ts = datetime.utcnow().isoformat()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO chat_history (user_id, role, content, ts) VALUES (?, ?, ?, ?)",
            (user_id, role, content, ts),
        )
        conn.commit()
    return {"role": role, "content": content, "ts": ts}


def get_chat_history(user_id: str = DEFAULT_USER, limit: int = 100) -> List[Dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT role, content, ts FROM chat_history WHERE user_id=? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    # rows come back newest-first (for the LIMIT to bound the right end of
    # a long history) — flip back to chronological order for display.
    return [{"role": r[0], "content": r[1], "ts": r[2]} for r in reversed(rows)]


# --------------------------------------------------------------------------
# Session persistence (persist session tokens across server restarts)
# --------------------------------------------------------------------------
def save_session(session_token: str, user_id: str, account_data: Dict[str, Any]) -> None:
    ts = datetime.utcnow().isoformat()
    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO sessions (session_token, user_id, account_data, created_at) VALUES (?, ?, ?, ?)",
            (session_token, user_id, json.dumps(account_data), ts),
        )
        conn.commit()


def get_session(session_token: str) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute("SELECT user_id, account_data, created_at FROM sessions WHERE session_token=?", (session_token,)).fetchone()
    if row:
        return {
            "user_id": row[0],
            "account": json.loads(row[1]),
            "created_at": row[2],
        }
    return None


def delete_session(session_token: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM sessions WHERE session_token=?", (session_token,))
        conn.commit()