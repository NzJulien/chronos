"""
CHRONOS backend — adaptive study-science engine.

Real, runnable FastAPI service backing the CHRONOS UI:
- Stores a student profile (SQLite, single-user — see NOTE at bottom)
- Generates a daily timetable via an LLM, matched against a knowledge base
  of study methods, retrieved dynamically per-student (lightweight RAG)
- Reflows the plan when a session is missed, using the stated reason
- Proactively detects missed-session patterns and self-corrects
  (/check-patterns) instead of waiting for the user to ask
- Backward-plans a subject from today to its exam date using Ebbinghaus
  spaced-review touchpoints (/backward-plan)
- Stores and enforces a student's own pre-commitment rule
  (/commitment-rule), firing notifications when it's triggered
- Logs session outcomes and confidence ratings so a weekly retro can be
  produced
- Falls back to deterministic, rule-based generation if no OPENAI_API_KEY
  is configured (or if the LLM call fails) so the demo never goes down
  because of a flaky network or a missing key.
"""

import os
import re
import json
import math
import random
import hashlib
import binascii
import uuid
from datetime import datetime, date, timedelta
from collections import Counter
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

import storage
import failure_engine

load_dotenv()
storage.init_db()

# --------------------------------------------------------------------------
# Session management for multi-user support
# --------------------------------------------------------------------------
# Session storage now persists across server restarts via storage layer

def create_session(user_id: str, account_data: Dict[str, Any]) -> str:
    """Create a new session and return session token"""
    session_token = str(uuid.uuid4())
    storage.save_session(session_token, user_id, account_data)
    return session_token

def get_session_from_token(session_token: str) -> Optional[Dict[str, Any]]:
    """Validate session token and return session data"""
    return storage.get_session(session_token)

def invalidate_session(session_token: str) -> None:
    """Remove session token"""
    storage.delete_session(session_token)

async def get_current_user(session_token: str = Header(..., alias="X-Session-Token")) -> Dict[str, Any]:
    """Dependency to get current user from session token"""
    session = get_session_from_token(session_token)
    if not session:
        raise HTTPException(status_code=401, detail="Invalid or expired session")
    return session

async def get_current_user_id(session_token: str = Header(..., alias="X-Session-Token")) -> str:
    """Dependency to get current user_id from session token"""
    session = get_session_from_token(session_token)
    if not session:
        raise HTTPException(status_code=401, detail="Invalid or expired session")
    return session["user_id"]

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Legacy Gemini client for old profile-based endpoints (/generate-plan, /reflow, /check-patterns)
# Note: New Learning DNA endpoints use ai_client.py instead
client = None
if GEMINI_API_KEY:
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_API_KEY)
        client = genai.GenerativeModel('gemini-flash-latest')
    except Exception as e:
        print(f"Could not initialize Gemini client: {e}")
        client = None

app = FastAPI(title="CHRONOS API", description="Adaptive study-science engine")

ALLOWED_ORIGINS = [o.strip() for o in os.getenv("CHRONOS_ALLOWED_ORIGINS", "*").split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,  # set CHRONOS_ALLOWED_ORIGINS to lock this to your frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------------------------------
# REDESIGN (v2): everything under intelligence_api.py is the new Learning
# DNA architecture — adaptive onboarding, DNA-driven plan generation,
# the adaptive engine, failure diagnosis, predictions, and personalized
# dashboard insights. It's mounted as a router instead of merged line-by-
# -line into this file so the old profile-based endpoints below
# (/profile, /generate-plan, /reflow) keep working unmodified for anyone
# who onboarded before the redesign shipped — once a student completes
# POST /onboarding/start -> /onboarding/answer*, a learning_dna row exists
# for them and the frontend should switch to the /onboarding/*, /plan/*,
# /session/log-v2, /confidence-v2, /dashboard/insights and /predictions
# endpoints instead. See intelligence_api.py's module docstring for the
# full new endpoint list.
# --------------------------------------------------------------------------
import intelligence_api
app.include_router(intelligence_api.router)

# --------------------------------------------------------------------------
# Conversational coach chat (see chat_api.py / chat_engine.py). Also its
# own router for the same reason intelligence_api is: it reads/writes the
# Learning DNA and plan, but doesn't touch any endpoint already below.
# --------------------------------------------------------------------------
import chat_api
app.include_router(chat_api.router)

# --------------------------------------------------------------------------
# Password hashing — PBKDF2-SHA256 with a per-account random salt.
# Good enough for the hackathon's single-user account; swap for a real
# auth provider (or at least bcrypt/argon2) before this ever handles
# more than one demo laptop's worth of users.
# --------------------------------------------------------------------------
def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    if salt is None:
        salt = os.urandom(16)
    derived = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000)
    return binascii.hexlify(salt).decode() + ":" + binascii.hexlify(derived).decode()


def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, _ = stored.split(":", 1)
        salt = binascii.unhexlify(salt_hex)
    except (ValueError, binascii.Error):
        return False
    return hash_password(password, salt) == stored


# --------------------------------------------------------------------------
# Knowledge base — swap for Chroma/Pinecone later without touching any
# endpoint signature; retrieve_methods() below is the seam that would move.
# --------------------------------------------------------------------------
METHODS_DB = [
    {
        "name": "Spaced repetition",
        "suits": "Anything you need to retain long-term, especially facts/vocab",
        "solves": "Forgetting material you technically already studied",
    },
    {
        "name": "Active recall / retrieval practice",
        "suits": "Exam prep, especially recall-heavy subjects",
        "solves": "Passive re-reading that feels like studying but isn't",
    },
    {
        "name": "Interleaving",
        "suits": "Subjects with several problem types (e.g. math, chemistry)",
        "solves": "Overfitting to one problem type in a single block",
    },
    {
        "name": "Pomodoro / timeboxing",
        "suits": "Students who get distracted or lose track of time",
        "solves": "Sessions that drift, or starting friction",
    },
    {
        "name": "Cornell note-taking",
        "suits": "Reading-heavy or lecture-heavy subjects",
        "solves": "Notes that are unusable for later review",
    },
    {
        "name": "Deep work / single-tasking blocks",
        "suits": "Hard, unfamiliar material that needs full attention",
        "solves": "Shallow engagement with genuinely difficult topics",
    },
    {
        "name": "Feynman technique",
        "suits": "Concepts you think you understand but can't yet explain",
        "solves": "False confidence in understanding",
    },
    {
        "name": "Cognitive load management (chunking, worked examples)",
        "suits": "Dense or overwhelming material",
        "solves": "Working-memory overload that stalls progress entirely",
    },
    {
        "name": "Chronotype-aligned scheduling",
        "suits": "Everyone — placement of the hardest work",
        "solves": "Hard subjects landing in low-energy hours",
    },
    {
        "name": "Habit-loop / dopamine-driven consistency design",
        "suits": "Students who fall off after a few days",
        "solves": "Motivation collapse after an initial burst",
    },
    {
        "name": "SQ3R",
        "suits": "Textbook chapters and dense reading assignments",
        "solves": "Reading passively without extracting what's actually testable",
    },
    {
        "name": "Leitner system",
        "suits": "Vocabulary, formulas, and other flashcard-friendly facts",
        "solves": "Reviewing everything equally instead of focusing time on what you keep missing",
    },
    {
        "name": "Blurting method",
        "suits": "Quickly checking retention right after a study block",
        "solves": "Mistaking recognition of your own notes for actually knowing the material",
    },
    {
        "name": "Dual coding",
        "suits": "Visual/spatial subjects — diagrams, structures, processes",
        "solves": "Text-only notes that don't stick for visually-driven material",
    },
    {
        "name": "Deliberate practice",
        "suits": "Skill-based subjects like programming, math problem sets, or music",
        "solves": "Repeating what you're already good at instead of targeting weak spots",
    },
    {
        "name": "Elaboration",
        "suits": "Concept-heavy material that needs to connect to what you already know",
        "solves": "Isolated facts that don't transfer to novel exam questions",
    },
    {
        "name": "Retrieval grid",
        "suits": "Comparing similar concepts across a unit (formulas, dates, reactions)",
        "solves": "Confusing similar-looking concepts under exam pressure",
    },
    {
        "name": "Memory palace",
        "suits": "Ordered lists, sequences, or named facts you must recall exactly",
        "solves": "Forgetting the order or details of a long list",
    },
    {
        "name": "Exam wrappers",
        "suits": "Right after getting a graded test or quiz back",
        "solves": "Repeating the same mistakes on the next exam without knowing why",
    },
    {
        "name": "Self-explanation",
        "suits": "Worked examples and step-by-step procedures",
        "solves": "Following a solution without understanding why each step happens",
    },
]
METHOD_NAMES = [m["name"] for m in METHODS_DB]

# --------------------------------------------------------------------------
# Subject-specific method recommendations — a lightweight rule layer on top
# of the knowledge base: given a subject name, which 2-3 methods the
# study-science literature favors for that *kind* of material. Matched by
# keyword against the subject string so it works for whatever the student
# actually typed (e.g. "AP Calculus" still matches "calculus").
# --------------------------------------------------------------------------
SUBJECT_METHOD_MAP: List[tuple] = [
    (["math", "calc", "algebra", "geometry", "statistics", "trig"],
     ["Deliberate practice", "Interleaving", "Retrieval grid"]),
    (["bio"], ["Active recall / retrieval practice", "Spaced repetition", "Dual coding"]),
    (["chem"], ["Dual coding", "Spaced repetition", "Retrieval grid"]),
    (["physics"], ["Deliberate practice", "Dual coding", "Interleaving"]),
    (["program", "code", "coding", "computer science", "software", "cs "],
     ["Deliberate practice", "Self-explanation", "Elaboration"]),
    (["history", "civics", "geography", "social studies"],
     ["SQ3R", "Elaboration", "Memory palace"]),
    (["language", "vocab", "spanish", "french", "german", "mandarin"],
     ["Leitner system", "Spaced repetition", "Blurting method"]),
    (["reading", "literature", "english"],
     ["SQ3R", "Cornell note-taking", "Self-explanation"]),
]
DEFAULT_SUBJECT_METHODS = ["Active recall / retrieval practice", "Spaced repetition", "Elaboration"]


def recommend_methods_for_subject(subject: str, k: int = 3) -> List[str]:
    """Best-guess method shortlist for a given subject name, e.g.
    'Calculus' -> Deliberate practice + Interleaving. Falls back to the
    generally-strongest all-purpose methods when no keyword matches."""
    s = subject.lower()
    for keywords, methods in SUBJECT_METHOD_MAP:
        if any(kw in s for kw in keywords):
            return methods[:k]
    return DEFAULT_SUBJECT_METHODS[:k]

REASON_LABELS = {
    "distracted": "distracted by phone",
    "tired": "too tired",
    "boring": "topic felt boring",
    "time": "ran out of time",
    "overwhelmed": "felt overwhelmed",
}

# Short "what changed" labels for the AI Timeline (e.g. "Switched to
# Pomodoro"), keyed the same way as REASON_LABELS above.
REASON_TO_TIMELINE = {
    "distracted": "Switched to Pomodoro",
    "tired": "Moved demanding subjects earlier",
    "boring": "Switched to Active Recall",
    "time": "Shortened remaining blocks",
    "overwhelmed": "Chunked the remaining material",
}

# --------------------------------------------------------------------------
# Coach voice — several phrasings per skip reason (instead of one fixed
# line) so the note actually references the subject that was missed and
# doesn't read identically every time the same reason gets logged. A
# repeat-aware variant kicks in once a reason has recurred, so the coach
# sounds like it's noticing a pattern rather than repeating itself.
# --------------------------------------------------------------------------
COACH_MESSAGE_TEMPLATES: Dict[str, List[str]] = {
    "distracted": [
        "I noticed you got pulled onto your phone during {subject}. I've shortened your remaining blocks and switched to tightly timeboxed Pomodoro sprints so there's less room to drift.",
        "Phone pulled you away from {subject} — I've cut the remaining blocks down to sharper, timed sprints to make drifting harder.",
        "That {subject} block lost you to your phone. Shorter, timeboxed sprints are in for what's left of today.",
    ],
    "tired": [
        "I noticed you're running low on energy for {subject}. I've moved your harder subjects to when you're normally sharper and lightened what's left of today.",
        "Energy's dipping and {subject} took the hit — I've pushed the demanding material to a sharper window and eased up on the rest of today.",
        "Low energy during {subject} — I've lightened today's remaining load and resequenced around your better hours.",
    ],
    "boring": [
        "I noticed you were losing focus on {subject}. I've replaced passive reading with Active Recall — testing yourself tends to hold attention that re-reading doesn't.",
        "{subject} wasn't holding your attention, so I swapped in Active Recall for the rest of it — self-testing usually beats re-reading for staying engaged.",
        "Focus slipped on {subject} — passive review is out, retrieval practice is in for what's left.",
    ],
    "time": [
        "I noticed you ran out of time on {subject}. I've trimmed and shortened what's left today so the rest of the day is actually realistic.",
        "Time ran short on {subject} — I've cut the remaining blocks down to something that actually fits in the day you have left.",
        "{subject} ate more time than planned, so I've trimmed the rest of today to keep it realistic.",
    ],
    "overwhelmed": [
        "I noticed {subject} felt like a lot at once. I've broken what's left into smaller chunks so no single block asks too much of you.",
        "{subject} felt overwhelming, so I've split the remaining material into smaller, more manageable chunks.",
        "That was a lot to take in during {subject} — smaller chunks are in for the rest of today.",
    ],
}

COACH_MESSAGE_REPEAT_SUFFIXES = [
    " This is the {count} time this has come up — worth locking in the new approach rather than treating it as one-off.",
    " That's the {count} time this has happened now, so I'm keeping this adjustment in place rather than reverting.",
]


_CAUSE_TO_LEGACY_REASON = {
    "attention_leak": "distracted",
    "low_energy_mistiming": "tired",
    "passive_engagement": "boring",
    "unrealistic_session_length": "time",
    "cognitive_overload": "overwhelmed",
}


def generate_coach_message(reason: str, subject: Optional[str] = None, repeat_count: int = 0) -> str:
    """Pick a personalized, non-repetitive coach note for a given skip
    reason (now free text, not a picked key) filling in the actual
    subject that was missed. Free text is classified via failure_engine
    into one of the underlying causes and mapped to the matching legacy
    template set when one exists; anything that doesn't map (or is
    unclassified) gets a general acknowledgment rather than silence.
    `repeat_count` is how many times this same underlying cause has been
    logged before (including this one) — 2+ appends a line acknowledging
    the pattern."""
    legacy_key = reason if reason in COACH_MESSAGE_TEMPLATES else _CAUSE_TO_LEGACY_REASON.get(failure_engine.classify(reason))
    templates = COACH_MESSAGE_TEMPLATES.get(legacy_key)
    if not templates:
        return "I adjusted the rest of today based on what you just told me."
    message = random.choice(templates).format(subject=subject or "that block")
    if repeat_count >= 2:
        ordinal = f"{repeat_count}rd" if repeat_count == 3 else f"{repeat_count}th" if repeat_count > 3 else f"{repeat_count}nd"
        message += random.choice(COACH_MESSAGE_REPEAT_SUFFIXES).format(count=ordinal)
    return message


DEFAULT_SUBJECTS = ["Calculus", "Physics", "Reading", "History", "Chemistry", "Review"]

LEARNING_STYLES = ["Visual", "Reading/Writing", "Practice-based", "Discussion-based"]

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class StudentProfile(BaseModel):
    chronotype: str = Field(..., description="e.g. 'Morning-oriented'")
    attention: str = Field(..., description="e.g. '~25 minutes'")
    goal: str = Field(..., description="e.g. 'Exam in 6 days'")
    failure: str = Field(..., description="e.g. 'Disengages when bored'")
    # Each item: {"name": "Calculus", "exam_date": "2026-07-20"} — exam_date
    # optional. Kept as List[Dict] (not a strict sub-model) so older clients
    # sending plain strings, or no subjects at all, don't break.
    subjects: Optional[List[Dict[str, Any]]] = None
    learning_style: Optional[str] = Field(None, description="e.g. 'Visual', 'Practice-based'")


def subject_names(profile: StudentProfile) -> List[str]:
    """Defensive extraction: handles dicts, plain strings, or missing data.
    Returns empty list if no subjects provided - no default fallback."""
    if not profile.subjects:
        return []
    names = []
    for s in profile.subjects:
        if isinstance(s, dict):
            n = s.get("name")
        else:
            n = str(s)
        if n:
            names.append(n)
    return names


def subject_exam_dates(profile: StudentProfile) -> Dict[str, str]:
    out = {}
    if not profile.subjects:
        return out
    for s in profile.subjects:
        if isinstance(s, dict) and s.get("name") and s.get("exam_date"):
            out[s["name"]] = s["exam_date"]
    return out


# --------------------------------------------------------------------------
# Confidence-driven planning — low self-rated confidence in a subject earns
# it an extra block this session (more review/practice); high confidence
# gives one up, so the day's repetition budget shifts toward what the
# student says is actually shaky instead of splitting evenly regardless.
# --------------------------------------------------------------------------
LOW_CONFIDENCE_METHODS = [
    "Active recall / retrieval practice",
    "Feynman technique",
    "Spaced repetition",
]
HIGH_CONFIDENCE_METHOD = "Spaced repetition"


def latest_confidence_by_subject(user_id: str = storage.DEFAULT_USER) -> Dict[str, int]:
    """Most recent 1-5 self-rating per subject (later log entries overwrite
    earlier ones, so this reflects the current state, not the average)."""
    out: Dict[str, int] = {}
    for e in storage.get_confidence_log(user_id):
        out[e["subject"]] = e["rating"]
    return out


def weighted_subjects(subjects: List[str], confidence: Dict[str, int], slots: int = 6) -> List[str]:
    """Reshapes which subjects occupy today's `slots` blocks based on
    confidence: subjects rated <=2 get an extra pass; subjects rated >=4
    give one up to make room, instead of every subject getting exactly one
    block regardless of how the student says they're doing."""
    if not subjects:
        return subjects
    unique = list(dict.fromkeys(subjects))  # de-dupe, preserve order

    # More subjects than slots: keep the least-confident ones first.
    if len(unique) > slots:
        by_confidence_desc = sorted(unique, key=lambda s: confidence.get(s, 3), reverse=True)
        keep = set(by_confidence_desc[len(by_confidence_desc) - slots:])
        unique = [s for s in unique if s in keep]

    result = list(unique)
    low = sorted([s for s in unique if confidence.get(s, 3) <= 2], key=lambda s: confidence.get(s, 3))
    high = set(s for s in unique if confidence.get(s, 3) >= 4)

    i = 0
    while len(result) < slots and low:
        result.append(low[i % len(low)])
        i += 1

    # If low-confidence padding overflowed the day, trim from the most
    # confident subjects first so their repetition drops, not the shaky ones'.
    while len(result) > slots:
        drop_idx = next((idx for idx in range(len(result) - 1, -1, -1) if result[idx] in high), None)
        result.pop(drop_idx if drop_idx is not None else len(result) - 1)

    while len(result) < slots:
        result.append(result[len(result) % len(unique)])

    return result[:slots]


def nearest_exam(profile: StudentProfile) -> Optional[Dict[str, Any]]:
    """Soonest upcoming exam across the student's subjects, or None."""
    exam_dates = subject_exam_dates(profile)
    today = date.today()
    best = None
    for name, ed in exam_dates.items():
        try:
            d = date.fromisoformat(ed)
        except (TypeError, ValueError):
            continue
        days_left = (d - today).days
        if days_left < 0:
            continue
        if best is None or days_left < best["days_left"]:
            best = {"subject": name, "exam_date": ed, "days_left": days_left}
    return best


class PlanBlock(BaseModel):
    time: str
    subject: str
    method: str
    energy: str  # "high" | "med" | "low"
    why: str
    signal: str
    tag: str
    source: str  # must match a METHODS_DB name


class GeneratePlanRequest(BaseModel):
    profile: StudentProfile


class ReflowRequest(BaseModel):
    profile: StudentProfile
    missed_reason: str  # free text — what the student actually typed about why they skipped
    current_plan: Optional[List[PlanBlock]] = None
    missed_index: Optional[int] = None  # which block in current_plan was missed


class SessionLogRequest(BaseModel):
    subject: str
    status: str  # "completed" | "skipped"
    reason: Optional[str] = None  # free text, if skipped
    block_index: Optional[int] = None  # optional: which of today's blocks, for time_slot inference
    total_blocks: Optional[int] = None
    source: Optional[str] = None  # method/knowledge-base name used for this block, if known


class ConfidenceRequest(BaseModel):
    subject: str
    rating: int = Field(..., ge=1, le=5)


class BackwardPlanRequest(BaseModel):
    subject: str
    exam_date: str  # ISO date, "YYYY-MM-DD"
    topics: List[str]


class CommitmentRuleRequest(BaseModel):
    trigger_type: str = "consecutive_skips"  # extensible for future trigger kinds
    threshold: int = Field(2, ge=1)
    action: str = "notify"
    raw_text: Optional[str] = None


class AccountCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    email: str = Field(..., min_length=3, max_length=120)
    password: str = Field(..., min_length=6, max_length=200)


class LoginRequest(BaseModel):
    email: str
    password: str


# --------------------------------------------------------------------------
# RAG — dynamic retrieval over the method knowledge base.
# Uses OpenAI embeddings + cosine similarity when an API key is configured;
# falls back to keyword-overlap scoring otherwise, so retrieval still works
# offline. Either path replaces "dump all 10 methods into every prompt."
# --------------------------------------------------------------------------
_METHOD_EMBEDDINGS: Optional[Dict[str, List[float]]] = None


def _method_text(m: dict) -> str:
    return f"{m['name']}. Suits: {m['suits']}. Solves: {m['solves']}"


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _get_method_embeddings() -> Optional[Dict[str, List[float]]]:
    global _METHOD_EMBEDDINGS
    if _METHOD_EMBEDDINGS is not None:
        return _METHOD_EMBEDDINGS
    # Gemini doesn't support embeddings API in the same way as OpenAI, so we skip this and use keyword fallback
    return None


def _keyword_score(query: str, text: str) -> float:
    q = set(re.findall(r"[a-z]+", query.lower()))
    t = set(re.findall(r"[a-z]+", text.lower()))
    if not q or not t:
        return 0.0
    return len(q & t) / len(q | t)


def retrieve_methods(query: str, k: int = 6) -> List[dict]:
    """Return the top-k METHODS_DB entries most relevant to `query`
    (typically built from the student's failure pattern, goal, and
    learning style). Uses keyword-overlap scoring for method retrieval
    since Gemini doesn't support embeddings in the same way as OpenAI."""
    scored = [(m, _keyword_score(query, _method_text(m))) for m in METHODS_DB]
    scored.sort(key=lambda x: x[1], reverse=True)
    top = [m for m, s in scored if s > 0][:k]
    if len(top) < k:
        remaining = [m for m in METHODS_DB if m not in top]
        top += remaining[: k - len(top)]
    return top


def _retrieval_query(profile: StudentProfile, user_id: str = storage.DEFAULT_USER, extra_context: str = "") -> str:
    q = f"Failure pattern: {profile.failure}. Goal: {profile.goal}."
    if profile.learning_style:
        q += f" Learning style: {profile.learning_style}."
    conf = latest_confidence_by_subject(user_id)
    low_conf_subjects = [s for s, c in conf.items() if c <= 2]
    if low_conf_subjects:
        q += f" Low self-rated confidence in {', '.join(low_conf_subjects)} — needs more review, active recall, and practice."
    if extra_context:
        q += f" {extra_context}"
    return q


# --------------------------------------------------------------------------
# Plan generation — LLM path
# --------------------------------------------------------------------------
def build_prompt(profile: StudentProfile, user_id: str = storage.DEFAULT_USER, extra_context: str = "") -> str:
    conf = latest_confidence_by_subject(user_id)
    subjects = weighted_subjects(subject_names(profile), conf, slots=6)
    retrieved = retrieve_methods(_retrieval_query(profile, user_id, extra_context), k=6)
    retrieved_block = "\n".join(f"- {m['name']}: suits {m['suits']}; solves {m['solves']}" for m in retrieved)
    learning_line = f"- Learning preference: {profile.learning_style}\n" if profile.learning_style else ""
    subject_hint_lines = "\n".join(
        f"- {s}: prefer {', '.join(recommend_methods_for_subject(s))} when a block covers this subject"
        for s in dict.fromkeys(subjects)
    )
    subject_hints_block = f"\nSubject-specific method preferences (study-science defaults for this kind of material):\n{subject_hint_lines}\n" if subject_hint_lines else ""
    if conf:
        conf_lines = "\n".join(f"- {s}: {c}/5" for s, c in conf.items())
        confidence_block = f"""
Self-rated confidence per subject (1-5, student-reported):
{conf_lines}
If a subject is rated 2 or lower, schedule MORE review for it this session — prefer Active recall / retrieval practice, Feynman technique, or Spaced repetition, and treat it like it needs extra practice questions. If a subject is rated 4 or higher, do the opposite — reduce repetition, keep it to a single lighter/shorter touch rather than an intensive block."""
    else:
        confidence_block = ""

    return f"""You are CHRONOS, an adaptive study coach that builds a single day's timetable.
{extra_context}
{confidence_block}

Student profile:
- Chronotype: {profile.chronotype}
- Realistic attention span: {profile.attention}
- Current goal: {profile.goal}
- Stated failure pattern: {profile.failure}
{learning_line}- Subjects in rotation today (already reshaped by confidence — a subject may repeat if it needs more review): {', '.join(subjects)}

Retrieved as most relevant to this student (prefer these when they fit; you may still draw from the full allowed list below for any block where a retrieved method doesn't fit the subject):
{retrieved_block}
{subject_hints_block}
Rules:
- Produce exactly 6 study blocks spanning roughly 8:00 to 20:00.
- Pick a method for each block ONLY from this list (use the exact string as "source"): {', '.join(METHOD_NAMES)}.
- If chronotype is morning-oriented, place the hardest subjects earliest. If night-oriented, place them latest. If afternoon-oriented, place them mid-day.
- If attention span is ~15 minutes, keep blocks 15-20 minutes. If ~25 minutes, keep blocks ~25 minutes. If 45+ minutes, make blocks 45-60 minutes.
- If a learning preference is given, let it influence method choice where plausible (e.g. Visual → diagrams/Cornell layout framing, Discussion-based → Feynman technique framed as explaining to someone).
- Every block's "why" field must name the specific profile signal that drove the choice (attention span, chronotype, goal, or failure pattern) — this is the product's core differentiator, do not write generic filler.
- "signal" should be a short machine-readable-looking string, e.g. "Attention span: ~25 min · Goal: Exam in 6 days".
- "tag" is a 2-3 word label for the block (e.g. "Retrieval practice").
- "energy" must be "high", "med", or "low" and should roughly track the student's real energy curve for their chronotype.

Return ONLY a raw JSON object (no markdown fences, no commentary) of this exact shape:
{{"blocks": [
  {{"time": "8:00 - 8:25", "subject": "...", "method": "...", "energy": "high", "why": "...", "signal": "...", "tag": "...", "source": "..."}}
]}}
"""


def call_llm(prompt: str) -> List[dict]:
    response = client.generate_content(
        prompt,
        generation_config={
            "temperature": 0.7,
            "response_mime_type": "application/json"
        }
    )
    raw = response.text
    parsed = json.loads(raw)
    blocks = parsed.get("blocks", parsed if isinstance(parsed, list) else [])
    return blocks


def normalize_blocks(blocks: List[dict]) -> List[dict]:
    """Fill in any fields the model dropped and guard against bad method names."""
    for b in blocks:
        b.setdefault("energy", "med")
        if b.get("source") not in METHOD_NAMES:
            b["source"] = b.get("method") or "Pomodoro / timeboxing"
        b.setdefault("method", b["source"])
        b.setdefault("tag", "Study block")
        b.setdefault("signal", "")
        b.setdefault("why", "Generated from your profile.")
    return blocks


# --------------------------------------------------------------------------
# Plan generation — deterministic fallback (no API key, or LLM call failed)
# --------------------------------------------------------------------------
CHRONO_ORDER = {
    "morning": ["high", "high", "med", "low", "med", "high"],
    "afternoon": ["med", "med", "high", "high", "med", "low"],
    "night": ["low", "med", "med", "high", "high", "high"],
}
TIME_SLOTS = ["8:00", "9:00", "11:30", "14:00", "16:30", "19:00"]


def _chrono_key(chronotype: str) -> str:
    c = chronotype.lower()
    if "morning" in c:
        return "morning"
    if "night" in c:
        return "night"
    return "afternoon"


def _block_len_minutes(attention: str) -> int:
    if "15" in attention:
        return 20
    if "45" in attention:
        return 50
    return 25


def fallback_plan(profile: StudentProfile, user_id: str = storage.DEFAULT_USER, missed_reason: Optional[str] = None) -> List[dict]:
    confidence = latest_confidence_by_subject(user_id)
    subjects = weighted_subjects(subject_names(profile), confidence, slots=6)

    chrono = _chrono_key(profile.chronotype)
    energies = CHRONO_ORDER[chrono]
    length = _block_len_minutes(profile.attention)

    # Base method rotation now comes from retrieval (RAG) rather than a
    # fixed hardcoded list, so it's tuned to this student's failure
    # pattern / goal / learning style even offline.
    reason_key = missed_reason or profile.failure.lower()
    retrieved = retrieve_methods(_retrieval_query(profile, user_id), k=6)
    methods_cycle = [m["name"] for m in retrieved]
    for name in METHOD_NAMES:
        if len(methods_cycle) >= 6:
            break
        if name not in methods_cycle:
            methods_cycle.append(name)
    methods_cycle = methods_cycle[:6]

    # Reason-specific overrides, same behavior as before, just layered on
    # top of the retrieved base order instead of a hardcoded one.
    if "distract" in reason_key or "phone" in reason_key:
        methods_cycle[2] = "Pomodoro / timeboxing"
    if "bor" in reason_key:
        methods_cycle[2] = "Active recall / retrieval practice"
    if "tired" in reason_key or "burnout" in reason_key or "burn out" in reason_key:
        energies = ["low" if e == "high" else e for e in energies[3:]] + energies[:3]
    if "overwhelm" in reason_key:
        methods_cycle[3] = "Cognitive load management (chunking, worked examples)"

    blocks = []
    for i in range(6):
        start_h, start_m = map(int, TIME_SLOTS[i].split(":"))
        end_total = start_h * 60 + start_m + length
        end_h, end_m = divmod(end_total, 60)
        time_str = f"{start_h}:{start_m:02d} - {end_h}:{end_m:02d}"
        subject_conf = confidence.get(subjects[i])

        # Confidence overrides the base method cycle: low confidence pulls
        # in an extra-reinforcement method, high confidence trades down to
        # a lighter one — this is where "confidence actually influences
        # planning" happens, not just in which subject gets the slot.
        if subject_conf is not None and subject_conf <= 2:
            method = LOW_CONFIDENCE_METHODS[i % len(LOW_CONFIDENCE_METHODS)]
        elif subject_conf is not None and subject_conf >= 4:
            method = HIGH_CONFIDENCE_METHOD
        else:
            # No strong confidence signal either way — lean on what the
            # study-science literature favors for this *kind* of subject
            # before falling back to the generic retrieved rotation.
            subject_pick = next(
                (m for m in recommend_methods_for_subject(subjects[i]) if m in METHOD_NAMES), None
            )
            method = subject_pick or methods_cycle[i % len(methods_cycle)]

        if subject_conf is not None and subject_conf <= 2:
            why = (
                f"Your self-rated confidence in {subjects[i]} is low ({subject_conf}/5), so this block "
                f"leans on {method.lower()} for extra reinforcement instead of the usual rotation."
            )
        elif subject_conf is not None and subject_conf >= 4:
            why = (
                f"Your self-rated confidence in {subjects[i]} is high ({subject_conf}/5), so this is a "
                f"lighter touch — {method.lower()} to keep it fresh without over-repeating what already sticks."
            )
        else:
            why = (
                f"{length}-minute block sized to your {profile.attention} attention span, "
                f"using {method.lower()} because {profile.failure.lower()} and your goal is "
                f"\"{profile.goal.lower()}\"."
            )
        blocks.append({
            "time": time_str,
            "subject": subjects[i],
            "method": method.split(" / ")[0].split(" (")[0],
            "energy": energies[i % len(energies)],
            "why": why,
            "signal": f"Attention span: {profile.attention} · Goal: {profile.goal}" + (f" · Confidence: {subject_conf}/5" if subject_conf is not None else ""),
            "tag": method.split(" / ")[0][:24],
            "source": method,
        })
    return blocks


def build_plan(profile: StudentProfile, user_id: str = storage.DEFAULT_USER, extra_context: str = "", missed_reason: Optional[str] = None) -> (List[dict], str):
    """Shared LLM-then-fallback path used by /generate-plan, /reflow, and
    /check-patterns, so all three behave identically and can't drift."""
    if client:
        try:
            prompt = build_prompt(profile, user_id, extra_context=extra_context)
            blocks = normalize_blocks(call_llm(prompt))
            return blocks, "llm"
        except Exception as e:
            print(f"[build_plan] LLM call failed, using fallback: {e}")
    blocks = fallback_plan(profile, user_id, missed_reason=missed_reason)
    return blocks, "fallback"


# --------------------------------------------------------------------------
# Pattern detection / commitment-rule helpers
# --------------------------------------------------------------------------
def infer_time_slot_from_index(idx: Optional[int], total: Optional[int]) -> Optional[str]:
    """Buckets a block's position in the day into morning/afternoon/evening
    by thirds — robust regardless of how the block's "time" string is
    formatted (12h/24h/ambiguous AM-PM)."""
    if idx is None or not total:
        return None
    third = total / 3.0
    if idx < third:
        return "morning"
    elif idx < 2 * third:
        return "afternoon"
    return "evening"


def adaptation_facts(kind: str, context: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    """Breaks a single adaptation event into a short sequence of discrete
    facts — 'X sessions missed', 'Y detected', 'schedule adjusted' — for the
    Today screen's adaptation-trail cards, instead of one paragraph."""
    context = context or {}
    facts: List[Dict[str, str]] = []
    if kind == "pattern_morning":
        facts.append({"icon": "🌅", "text": f"{context.get('count', 3)} morning sessions missed."})
        facts.append({"icon": "🔧", "text": "Demanding subjects moved later, mornings lightened."})
    elif kind == "pattern_distracted":
        facts.append({"icon": "📱", "text": f"Phone distraction detected {context.get('count', 3)} times."})
        facts.append({"icon": "🔧", "text": "Switched to shorter Pomodoro sprints."})
    elif kind == "reflow":
        reason = context.get("reason")
        facts.append({"icon": "⚠️", "text": f"Session skipped — {REASON_LABELS.get(reason, reason or 'no reason given')}."})
        facts.append({"icon": "🔧", "text": REASON_TO_TIMELINE.get(reason, "Rest of today adjusted") + "."})
    elif kind == "commitment_rule":
        facts.append({"icon": "🎯", "text": f"{context.get('streak', 'Several')} skips in a row — your own rule triggered."})
        facts.append({"icon": "🔔", "text": context.get("message", "Notification sent.")})
    if facts:
        facts.append({"icon": "✅", "text": "Schedule adjusted."})
    return facts


def evaluate_commitment_rule(user_id: str = storage.DEFAULT_USER) -> Dict[str, Any]:
    """Checks the student's own stored 'if X then Y' rule against current
    logs and fires a notification the first time it's crossed."""
    rule = storage.get_commitment_rule(user_id)
    if not rule:
        return {"triggered": False}

    if rule["trigger_type"] == "consecutive_skips":
        streak = storage.get_recent_skip_streak(user_id)
        if streak >= rule["threshold"]:
            existing = [n for n in storage.get_notifications(user_id, unseen_only=True) if n["kind"] == "commitment_rule"]
            message = rule.get("raw_text") or f"You've skipped {streak} session(s) in a row — your commitment rule ({rule['action']}) has been triggered."
            if not existing:
                storage.add_notification(message, kind="commitment_rule", user_id=user_id)
                storage.add_timeline_event("commitment_rule", "Your commitment rule triggered", user_id=user_id)
            return {
                "triggered": True,
                "streak": streak,
                "message": message,
                "adaptation_steps": adaptation_facts("commitment_rule", {"streak": streak, "message": message}),
            }

    return {"triggered": False}


def check_patterns(user_id: str = storage.DEFAULT_USER) -> Dict[str, Any]:
    """Background check meant to run automatically on Today-screen load:
    3+ missed morning sessions, or 3+ 'distracted' skips, triggers a
    self-initiated reflow and a notification — no manual click needed."""
    logs = storage.get_session_log(user_id)
    skipped = [l for l in logs if l["status"] == "skipped"]
    morning_misses = [l for l in skipped if l.get("time_slot") == "morning"]
    distracted_misses = [l for l in skipped if l.get("reason") and failure_engine.classify(l["reason"]) == "attention_leak"]

    kind, reason_key, human_note = None, None, None
    if len(morning_misses) >= 3:
        kind, reason_key = "pattern_morning", "tired"
        human_note = f"I noticed you've missed {len(morning_misses)} morning sessions — I moved your demanding subjects later and lightened the morning blocks."
    elif len(distracted_misses) >= 3:
        kind, reason_key = "pattern_distracted", "distracted"
        human_note = f"I noticed you've been distracted {len(distracted_misses)} times — I shortened your blocks and switched to Pomodoro timeboxing."

    if not kind:
        return {"triggered": False}

    existing = [n for n in storage.get_notifications(user_id, unseen_only=True) if n["kind"] == kind]
    if existing:
        return {"triggered": True, "message": existing[0]["message"], "already_notified": True}

    profile_data = storage.get_profile(user_id)
    if not profile_data:
        return {"triggered": False}
    profile = StudentProfile(**profile_data)

    extra_context = f"IMPORTANT: Proactive pattern detected — {human_note} Adjust the plan accordingly without the student having to ask."
    blocks, source = build_plan(profile, user_id, extra_context=extra_context, missed_reason=reason_key)
    storage.save_plan(blocks, user_id)
    storage.add_notification(human_note, kind=kind, user_id=user_id)
    storage.add_timeline_event(kind, human_note, user_id=user_id)

    return {
        "triggered": True,
        "message": human_note,
        "plan": blocks,
        "source": source,
        "adaptation_steps": adaptation_facts(kind, {"count": len(morning_misses) if kind == "pattern_morning" else len(distracted_misses)}),
    }


# --------------------------------------------------------------------------
# Backward planning — Ebbinghaus-curve chunking from today to exam day
# --------------------------------------------------------------------------
def plan_backward(exam_date_str: str, topics: List[str]) -> List[Dict[str, Any]]:
    exam_dt = date.fromisoformat(exam_date_str)
    today_dt = date.today()
    days_remaining = (exam_dt - today_dt).days
    if days_remaining < 0:
        raise ValueError("exam_date is in the past")
    if not topics:
        raise ValueError("topics must not be empty")

    days_remaining = max(days_remaining, 1)
    n_topics = len(topics)
    review_buffer = min(2, max(0, days_remaining - n_topics))
    learn_days = max(1, days_remaining - review_buffer)
    per_day = max(1, math.ceil(n_topics / learn_days))

    chunks: List[Dict[str, Any]] = []
    topic_learn_day: Dict[str, int] = {}
    day_cursor = 0
    for i, topic in enumerate(topics):
        d = min(day_cursor, learn_days - 1)
        topic_learn_day[topic] = d
        chunks.append({
            "day_offset": d,
            "date": (today_dt + timedelta(days=d)).isoformat(),
            "topic": topic,
            "stage": "learn",
        })
        if (i + 1) % per_day == 0:
            day_cursor += 1

    # Ebbinghaus forgetting-curve review touchpoints: day 1, 2, 4, 6 after
    # first exposure, clipped to before the exam.
    for topic, learn_day in topic_learn_day.items():
        for offset in (1, 2, 4, 6):
            review_day = learn_day + offset
            if review_day < days_remaining:
                chunks.append({
                    "day_offset": review_day,
                    "date": (today_dt + timedelta(days=review_day)).isoformat(),
                    "topic": topic,
                    "stage": "review",
                })

    chunks.sort(key=lambda c: (c["day_offset"], c["stage"] != "learn"))
    return chunks


# --------------------------------------------------------------------------
# Dashboard — powers the improved Today/homepage overview: a welcome
# message, yesterday's progress, a today's-focus-score heuristic, and
# whatever CHRONOS changed overnight (auto pattern-detection + any
# commitment-rule firing), all in one call so the frontend doesn't have to
# orchestrate several requests just to render the top of the Today screen.
# --------------------------------------------------------------------------
def compute_focus_score(user_id: str = storage.DEFAULT_USER) -> int:
    """Lightweight heuristic (not a validated instrument): blends today's
    completion rate with today's logged confidence, if any. Defaults to a
    neutral 70 on a day with no data yet so the UI never shows a 0 before
    the student has done anything."""
    logs = storage.get_session_log(user_id)
    today = date.today().isoformat()
    todays = [l for l in logs if l["ts"].startswith(today)]
    completed = sum(1 for l in todays if l["status"] == "completed")
    skipped = sum(1 for l in todays if l["status"] == "skipped")
    total = completed + skipped
    completion_score = (completed / total * 100) if total else 70.0

    conf_log = storage.get_confidence_log(user_id)
    todays_conf = [c["rating"] for c in conf_log if c["ts"].startswith(today)]
    if todays_conf:
        conf_score = sum(todays_conf) / len(todays_conf) / 5 * 100
        score = completion_score * 0.6 + conf_score * 0.4
    else:
        score = completion_score
    return max(0, min(100, round(score)))


def build_morning_briefing(y_completed: int, y_total: int, account: Optional[Dict[str, Any]], user_id: str = storage.DEFAULT_USER) -> List[str]:
    """Short, spoken-feeling lines for the top of the Today screen —
    'Good morning', hardest task today, yesterday's outcome, plan status —
    instead of the student having to piece that together from the grid."""
    first_name = account["name"].split(" ")[0] if account and account.get("name") else None
    lines = [f"Good morning{', ' + first_name if first_name else ''}."]

    plan = storage.get_plan(user_id)
    if plan:
        hardest = next((b for b in plan if b.get("energy") == "high"), plan[0])
        lines.append(f"Today's most demanding task is {hardest.get('subject', 'your first block')}.")
    else:
        lines.append("No plan built yet today — generate one to get started.")

    if y_total:
        lines.append(f"Yesterday you completed {y_completed}/{y_total} sessions.")
    else:
        lines.append("No sessions were logged yesterday.")

    lines.append("Today's plan has been optimized based on your recent patterns.")
    return lines


@app.get("/dashboard")
async def dashboard(user_id: str = Depends(get_current_user_id)):
    """Meant to be called once when the Today screen loads. Runs the same
    proactive pattern check /check-patterns exposes (so a reflow triggered
    overnight is picked up here too), then bundles yesterday's outcomes,
    today's focus score, a morning briefing, and a plain-language list of
    whatever changed overnight so the homepage can lead with that instead
    of just a bare timetable."""
    pattern_result = check_patterns(user_id)

    logs = storage.get_session_log(user_id)
    today = date.today().isoformat()
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    y_logs = [l for l in logs if l["ts"].startswith(yesterday)]
    y_completed = sum(1 for l in y_logs if l["status"] == "completed")
    y_skipped = sum(1 for l in y_logs if l["status"] == "skipped")
    y_total = y_completed + y_skipped

    account = storage.get_account(user_id)
    unseen = storage.get_notifications(unseen_only=True, user_id=user_id)
    overnight_changes = [n["message"] for n in unseen]
    if unseen:
        storage.mark_notifications_seen(user_id)

    return {
        "name": account["name"].split(" ")[0] if account and account.get("name") else None,
        "yesterday": {
            "completed": y_completed,
            "skipped": y_skipped,
            "total": y_total,
        },
        "focus_score": compute_focus_score(user_id),
        "overnight_changes": overnight_changes,
        "pattern_check": pattern_result,
        "adaptation_steps": pattern_result.get("adaptation_steps", []),
        "morning_briefing": build_morning_briefing(y_completed, y_total, account, user_id),
    }


# --------------------------------------------------------------------------
# Learning DNA — a single-glance summary of the student, replacing scattered
# profile fields with a card that also derives a few things the raw profile
# can't: consistency, focus level, which methods actually stick, the
# subject that needs the most help, and a burnout-risk read.
# --------------------------------------------------------------------------
def consistency_score(user_id: str = storage.DEFAULT_USER) -> Optional[int]:
    """% completed over the most recent logged sessions (last 20). None
    (not 0) when nothing's been logged yet, so the UI can show '—' instead
    of a misleadingly bad number."""
    logs = storage.get_session_log(user_id)
    if not logs:
        return None
    recent = logs[-20:]
    completed = sum(1 for l in recent if l["status"] == "completed")
    return round(completed / len(recent) * 100)


def burnout_risk(user_id: str = storage.DEFAULT_USER) -> str:
    """Rule-based, not clinical: leans on the current skip streak and how
    often 'too tired'/'felt overwhelmed' show up as skip reasons."""
    logs = storage.get_session_log(user_id)
    streak = storage.get_recent_skip_streak(user_id)
    skipped = [l for l in logs if l["status"] == "skipped"]
    burnout_reasons = sum(1 for l in skipped if l.get("reason") and failure_engine.classify(l["reason"]) in ("low_energy_mistiming", "cognitive_overload"))
    ratio = burnout_reasons / len(skipped) if skipped else 0.0

    if streak >= 3 or (len(skipped) >= 3 and ratio >= 0.5):
        return "High"
    if streak == 2 or (len(skipped) >= 2 and ratio >= 0.3):
        return "Medium"
    return "Low"


def preferred_methods(user_id: str = storage.DEFAULT_USER, top_n: int = 3) -> List[str]:
    """Ranks methods by how often a session using them was actually
    completed (not just scheduled) — what the student's behavior says
    works, not what the plan merely proposed."""
    logs = storage.get_session_log(user_id)
    counts = Counter(l["source"] for l in logs if l["status"] == "completed" and l.get("source"))
    return [name for name, _ in counts.most_common(top_n)]


def method_ranking(user_id: str = storage.DEFAULT_USER) -> List[Dict[str, Any]]:
    """Full ranked list across the *entire* knowledge base (not just the
    top 3) by completed-session count — e.g. 'Active recall works best,
    Pomodoro is second, Reading is least effective' derived from what the
    student actually finished, not from a hardcoded opinion. Methods never
    logged yet still appear, ranked last at count 0, so the list is stable
    and always covers all of METHODS_DB."""
    logs = storage.get_session_log(user_id)
    counts = Counter(l["source"] for l in logs if l["status"] == "completed" and l.get("source"))
    ranked = sorted(METHOD_NAMES, key=lambda m: counts.get(m, 0), reverse=True)
    return [{"rank": i + 1, "method": m, "completed_count": counts.get(m, 0)} for i, m in enumerate(ranked)]


def biggest_weakness(user_id: str = storage.DEFAULT_USER) -> Optional[str]:
    """Prefers the subject with the lowest average self-rated confidence;
    falls back to the most-skipped subject if no confidence has been
    logged yet."""
    conf_log = storage.get_confidence_log(user_id)
    by_subject: Dict[str, List[int]] = {}
    for e in conf_log:
        by_subject.setdefault(e["subject"], []).append(e["rating"])
    if by_subject:
        return min(by_subject.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[0]

    logs = storage.get_session_log(user_id)
    skip_counts = Counter(l["subject"] for l in logs if l["status"] == "skipped")
    if skip_counts:
        return skip_counts.most_common(1)[0][0]
    return None


# --------------------------------------------------------------------------
# Analytics (Priority 5) — momentum, streaks, and graph-ready time series
# on top of the existing focus/consistency/burnout scores above.
# --------------------------------------------------------------------------
def learning_momentum(user_id: str = storage.DEFAULT_USER) -> Dict[str, Any]:
    """Compares this week's completion rate to the prior week's so the
    student sees whether they're trending up or down, not just a
    snapshot. 'new' means there's no prior week to compare against yet."""
    logs = storage.get_session_log(user_id)
    now = datetime.utcnow()
    this_week_start = now - timedelta(days=7)
    last_week_start = now - timedelta(days=14)

    def _rate(entries: List[Dict[str, Any]]) -> Optional[float]:
        total = len(entries)
        if not total:
            return None
        completed = sum(1 for e in entries if e["status"] == "completed")
        return completed / total * 100

    this_week = [l for l in logs if datetime.fromisoformat(l["ts"]) >= this_week_start]
    last_week = [l for l in logs if last_week_start <= datetime.fromisoformat(l["ts"]) < this_week_start]
    this_rate = _rate(this_week)
    last_rate = _rate(last_week)

    if this_rate is None:
        return {"trend": "flat", "this_week": None, "last_week": round(last_rate) if last_rate is not None else None, "delta": 0}
    if last_rate is None:
        return {"trend": "new", "this_week": round(this_rate), "last_week": None, "delta": 0}

    delta = round(this_rate - last_rate)
    trend = "up" if delta > 3 else "down" if delta < -3 else "flat"
    return {"trend": trend, "this_week": round(this_rate), "last_week": round(last_rate), "delta": delta}


def study_streak(user_id: str = storage.DEFAULT_USER) -> Dict[str, int]:
    """Consecutive *calendar days* with at least one completed session —
    distinct from the skip-streak used by the commitment rule. Returns
    both the current run and the longest run on record."""
    logs = storage.get_session_log(user_id)
    completed_dates = sorted({l["ts"][:10] for l in logs if l["status"] == "completed"})
    if not completed_dates:
        return {"current": 0, "longest": 0}

    dates = [date.fromisoformat(d) for d in completed_dates]
    longest = 1
    run = 1
    for i in range(1, len(dates)):
        gap = (dates[i] - dates[i - 1]).days
        if gap == 1:
            run += 1
        elif gap == 0:
            continue  # same day, already counted
        else:
            run = 1
        longest = max(longest, run)

    today = date.today()
    if (today - dates[-1]).days > 1:
        current = 0
    else:
        current = 1
        i = len(dates) - 1
        while i > 0 and (dates[i] - dates[i - 1]).days == 1:
            current += 1
            i -= 1
    return {"current": current, "longest": longest}


def weekly_improvement(user_id: str = storage.DEFAULT_USER, days: int = 7) -> List[Dict[str, Any]]:
    """Day-by-day completion rate for the last `days` days — graph-ready
    for a 'Weekly Improvement' line/bar chart on the frontend."""
    logs = storage.get_session_log(user_id)
    today = date.today()
    out = []
    for i in range(days - 1, -1, -1):
        d_str = (today - timedelta(days=i)).isoformat()
        day_logs = [l for l in logs if l["ts"].startswith(d_str)]
        completed = sum(1 for l in day_logs if l["status"] == "completed")
        skipped = sum(1 for l in day_logs if l["status"] == "skipped")
        total = completed + skipped
        out.append({
            "date": d_str,
            "completed": completed,
            "skipped": skipped,
            "completion_rate": round(completed / total * 100) if total else None,
        })
    return out


def confidence_trend(user_id: str = storage.DEFAULT_USER) -> Dict[str, List[Dict[str, Any]]]:
    """Full per-subject confidence history (date + rating), graph-ready
    for a 'Confidence Trend' line chart with one line per subject."""
    log = storage.get_confidence_log(user_id)
    out: Dict[str, List[Dict[str, Any]]] = {}
    for e in log:
        out.setdefault(e["subject"], []).append({"date": e["ts"][:10], "rating": e["rating"]})
    return out


def _mastery_label(score: Optional[int]) -> str:
    if score is None:
        return "Not enough data"
    if score >= 85:
        return "Mastered"
    if score >= 65:
        return "Solid"
    if score >= 45:
        return "Developing"
    return "Needs work"


def subject_mastery(user_id: str = storage.DEFAULT_USER) -> Dict[str, Dict[str, Any]]:
    """One dashboard row per subject: latest confidence, completion rate,
    exam readiness, and a plain-language mastery label — the single place
    that answers 'how am I actually doing in each subject'."""
    profile_data = storage.get_profile(user_id)
    subjects = subject_names(StudentProfile(**profile_data)) if profile_data else []
    conf = latest_confidence_by_subject(user_id)
    readiness = estimate_exam_readiness(user_id)
    logs = storage.get_session_log(user_id)

    out = {}
    for s in subjects:
        s_logs = [l for l in logs if l["subject"] == s]
        completed = sum(1 for l in s_logs if l["status"] == "completed")
        total = len(s_logs)
        r = readiness.get(s)
        out[s] = {
            "confidence": conf.get(s),
            "completion_rate": round(completed / total * 100) if total else None,
            "sessions_logged": total,
            "exam_readiness": r,
            "mastery_level": _mastery_label(r),
        }
    return out


@app.get("/analytics")
async def analytics(user_id: str = Depends(get_current_user_id)):
    """One call powering the Analytics dashboard: focus/consistency/
    burnout scores, learning momentum, study streak, and the graph-ready
    series (weekly improvement, confidence trend, subject mastery)."""
    return {
        "focus_score": compute_focus_score(user_id),
        "consistency_score": consistency_score(user_id),
        "burnout_risk": burnout_risk(user_id),
        "learning_momentum": learning_momentum(user_id),
        "study_streak": study_streak(user_id),
        "weekly_improvement": weekly_improvement(user_id),
        "confidence_trend": confidence_trend(user_id),
        "subject_mastery": subject_mastery(user_id),
    }


@app.get("/exam-readiness")
async def exam_readiness_endpoint(user_id: str = Depends(get_current_user_id)):
    """Standalone exam-readiness read per subject (also folded into
    /weekly-report and /analytics's subject_mastery, exposed here too for
    a dedicated 'exam readiness' widget)."""
    return {"readiness": estimate_exam_readiness(user_id)}


@app.get("/methods/ranking")
async def methods_ranking_endpoint(user_id: str = Depends(get_current_user_id)):
    """Full preferred-method ranking (e.g. Active recall first, Pomodoro
    second, Reading last) derived from completed-session behavior."""
    return {"ranking": method_ranking(user_id)}


@app.get("/methods/for-subject/{subject}")
async def methods_for_subject_endpoint(subject: str, user_id: str = Depends(get_current_user_id)):
    """Study-science method shortlist for a given subject name, e.g.
    Math -> Deliberate practice + Interleaving."""
    return {"subject": subject, "recommended": recommend_methods_for_subject(subject)}


@app.get("/learning-dna/legacy-summary")
async def learning_dna_legacy_summary(user_id: str = Depends(get_current_user_id)):
    """DEPRECATED — kept only for pre-redesign clients still on the old
    StudentProfile onboarding flow. This was a page of *derived stats*,
    not an evolving object; it never persisted or fed back into planning.
    The real Learning DNA now lives at GET /learning-dna (see
    intelligence_api.py) and is what plan_engine/method_kb/
    prediction_engine/dashboard_engine actually read from."""
    profile_data = storage.get_profile(user_id)
    profile = StudentProfile(**profile_data) if profile_data else None
    return {
        "chronotype": profile.chronotype if profile else None,
        "attention": profile.attention if profile else None,
        "learning_style": profile.learning_style if profile else None,
        "consistency": consistency_score(user_id),
        "focus_level": compute_focus_score(user_id),
        "preferred_methods": preferred_methods(user_id),
        "biggest_weakness": biggest_weakness(user_id),
        "burnout_risk": burnout_risk(user_id),
    }


# --------------------------------------------------------------------------
# AI Timeline — day-grouped, plain-language log of what CHRONOS and the
# student did: plans created, sessions missed, methods switched,
# confidence shifts, retros generated. Populated by add_timeline_event()
# calls threaded through the endpoints above; this just reads it back out.
# --------------------------------------------------------------------------
@app.get("/timeline")
async def get_timeline(user_id: str = Depends(get_current_user_id)):
    events = storage.get_timeline_events(user_id)
    grouped: Dict[str, List[Dict[str, str]]] = {}
    for e in events:
        day = e["ts"][:10]
        grouped.setdefault(day, []).append({
            "event_type": e["event_type"],
            "message": e["message"],
            "time": e["ts"][11:16],
        })
    days = [{"date": d, "events": evts} for d, evts in sorted(grouped.items())]
    return {"days": days}


# --------------------------------------------------------------------------
# Exam readiness, Evening Reflection, Weekly Coaching Report
# --------------------------------------------------------------------------
def estimate_exam_readiness(user_id: str = storage.DEFAULT_USER) -> Dict[str, int]:
    """Rough heuristic (not a validated predictor): blends self-rated
    confidence with actual completion rate per subject, so a subject the
    student says they feel good about but keeps skipping doesn't read as
    'ready'."""
    profile_data = storage.get_profile(user_id)
    subjects = subject_names(StudentProfile(**profile_data)) if profile_data else []
    conf = latest_confidence_by_subject(user_id)
    logs = storage.get_session_log(user_id)

    readiness = {}
    for s in subjects:
        conf_score = (conf.get(s, 3) / 5) * 100
        s_logs = [l for l in logs if l["subject"] == s]
        completed = sum(1 for l in s_logs if l["status"] == "completed")
        total = len(s_logs)
        completion_score = (completed / total * 100) if total else 50.0
        readiness[s] = round(conf_score * 0.6 + completion_score * 0.4)
    return readiness


@app.get("/evening-reflection")
async def evening_reflection(user_id: str = Depends(get_current_user_id)):
    """Meant to be pulled up in the evening: today's outcome, how
    confidence moved today, and a preview of what tomorrow's plan will
    likely emphasize given current confidence levels."""
    logs = storage.get_session_log(user_id)
    today = date.today().isoformat()
    todays_logs = [l for l in logs if l["ts"].startswith(today)]
    completed = sum(1 for l in todays_logs if l["status"] == "completed")
    skipped = sum(1 for l in todays_logs if l["status"] == "skipped")

    conf_log = storage.get_confidence_log(user_id)
    todays_conf = [e for e in conf_log if e["ts"].startswith(today)]
    confidence_changes = []
    for e in todays_conf:
        prior = [c["rating"] for c in conf_log if c["subject"] == e["subject"] and c["ts"] < e["ts"]]
        if prior:
            direction = "up" if e["rating"] > prior[-1] else "down" if e["rating"] < prior[-1] else "steady"
            confidence_changes.append({"subject": e["subject"], "rating": e["rating"], "previous": prior[-1], "direction": direction})
        else:
            confidence_changes.append({"subject": e["subject"], "rating": e["rating"], "previous": None, "direction": "new"})

    profile_data = storage.get_profile(user_id)
    tomorrow_preview = []
    if profile_data:
        profile = StudentProfile(**profile_data)
        conf = latest_confidence_by_subject(user_id)
        weighted = weighted_subjects(subject_names(profile), conf, slots=6)
        low_conf_subjects = [s for s in dict.fromkeys(weighted) if conf.get(s, 3) <= 2]
        if low_conf_subjects:
            tomorrow_preview.append(f"Tomorrow leans extra review/Active Recall toward {', '.join(low_conf_subjects)}.")
        high_conf_subjects = [s for s in dict.fromkeys(weighted) if conf.get(s, 3) >= 4]
        if high_conf_subjects:
            tomorrow_preview.append(f"{', '.join(high_conf_subjects)} stay light — no need to over-repeat what's already sticking.")
    else:
        # Try to use Learning DNA if no old profile exists
        dna_data = storage.get_learning_dna(user_id)
        if dna_data and dna_data.get('subject_weight'):
            from learning_dna import LearningDNA
            dna = LearningDNA.from_dict(dna_data)
            low_conf_subjects = [s for s, conf in dna.confidence_per_subject.items() if conf <= 2]
            if low_conf_subjects:
                tomorrow_preview.append(f"Tomorrow leans extra review/Active Recall toward {', '.join(low_conf_subjects)}.")
            high_conf_subjects = [s for s, conf in dna.confidence_per_subject.items() if conf >= 4]
            if high_conf_subjects:
                tomorrow_preview.append(f"{', '.join(high_conf_subjects)} stay light — no need to over-repeat what's already sticking.")
    if not tomorrow_preview:
        tomorrow_preview.append("Tomorrow's plan will rebalance based on whatever you log tonight.")

    progress_summary = f"{completed} session(s) completed, {skipped} skipped today." if (completed or skipped) else "Nothing logged today yet."

    return {
        "progress_summary": progress_summary,
        "completed": completed,
        "skipped": skipped,
        "confidence_changes": confidence_changes,
        "tomorrow_preview": tomorrow_preview,
    }


@app.get("/weekly-report")
async def weekly_report(user_id: str = Depends(get_current_user_id)):
    """A step up from /retro: wins, the single biggest challenge, a
    recommended strategy for next week, and an estimated exam-readiness
    read per subject."""
    logs = storage.get_session_log(user_id)
    completed_by_subject = Counter(l["subject"] for l in logs if l["status"] == "completed")
    wins = [f"Completed {count} session(s) in {subject}." for subject, count in completed_by_subject.most_common(3)]
    streak = 0
    consecutive = 0
    for l in logs:
        if l["status"] == "completed":
            consecutive += 1
            streak = max(streak, consecutive)
        else:
            consecutive = 0
    if streak >= 2:
        wins.append(f"Longest completed-session streak this period: {streak}.")
    if not wins:
        wins.append("No completed sessions logged yet — the first one starts the wins list.")

    weakness = biggest_weakness(user_id)
    risk = burnout_risk(user_id)
    if weakness:
        challenge = f"{weakness} is the subject needing the most attention right now."
    else:
        challenge = "Not enough logged data yet to identify a specific weak spot."

    if weakness:
        strategy = f"Next week, prioritize {weakness} with Active Recall, Feynman technique, or a Spaced Repetition pass before anything else."
    else:
        strategy = "Log a few more sessions and confidence ratings so a specific strategy can be recommended."
    if risk == "High":
        strategy += " Also dial back total load for a day or two — burnout risk is currently high."

    return {
        "wins": wins,
        "biggest_challenge": challenge,
        "recommended_strategy": strategy,
        "burnout_risk": risk,
        "exam_readiness": estimate_exam_readiness(user_id),
    }


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/health")
async def health_check():
    return {
        "status": "CHRONOS engine is running",
        "llm_enabled": client is not None,
    }


@app.get("/methods")
async def list_methods():
    return {"methods": METHODS_DB}


@app.get("/methods/retrieve")
async def retrieve_methods_endpoint(query: str, k: int = 6):
    """Exposes the RAG retrieval step directly — lets the frontend (or a
    curious judge) see which methods get pulled for a given profile
    description, on demand, instead of trusting a hardcoded prompt."""
    return {"query": query, "methods": retrieve_methods(query, k=k)}


@app.post("/account")
async def create_account(request: AccountCreateRequest):
    """Create a new account and return session token for multi-user support"""
    email = request.email.strip().lower()
    name = request.name.strip()
    
    # Check if email already exists
    existing_account = storage.get_account_by_email(email)
    if existing_account:
        raise HTTPException(status_code=409, detail="An account with this email already exists — log in instead.")
    
    # Generate unique user_id
    user_id = str(uuid.uuid4())
    pw_hash = hash_password(request.password)
    account = storage.save_account(name, email, pw_hash, user_id)
    
    # Create session
    session_token = create_session(user_id, account)
    
    return {"account": account, "session_token": session_token}


@app.get("/account")
async def get_account_endpoint(current_user: Dict[str, Any] = Depends(get_current_user)):
    """Get current user's account info"""
    account = current_user["account"]
    return {"account": {"name": account["name"], "email": account["email"]}}


@app.post("/account/login")
async def login(request: LoginRequest):
    """Login and return session token"""
    email = request.email.strip().lower()
    account = storage.get_account_by_email(email)
    if not account or not verify_password(request.password, account["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    
    # Create session
    session_token = create_session(account["user_id"], account)
    
    return {"account": {"name": account["name"], "email": account["email"]}, "session_token": session_token}


@app.post("/account/logout")
async def logout(session_token: str = Header(..., alias="X-Session-Token")):
    """Logout and invalidate session"""
    invalidate_session(session_token)
    return {"message": "Logged out successfully"}


@app.post("/profile")
async def save_profile(profile: StudentProfile, user_id: str = Depends(get_current_user_id)):
    data = profile.model_dump()
    storage.save_profile(data, user_id)
    return {"profile": data, "nearest_exam": nearest_exam(profile)}


@app.get("/profile")
async def get_profile(user_id: str = Depends(get_current_user_id)):
    profile = storage.get_profile(user_id)
    if not profile:
        raise HTTPException(status_code=404, detail="No profile saved yet — POST /profile first.")
    return {"profile": profile}


@app.get("/plan")
async def get_current_plan(user_id: str = Depends(get_current_user_id)):
    """Returns whatever plan is already on disk, without touching the LLM —
    lets a returning student's browser hydrate today's blocks on login
    before deciding whether a fresh /generate-plan call is even needed."""
    return {"plan": storage.get_plan(user_id)}


@app.post("/generate-plan")
async def generate_plan(request: GeneratePlanRequest, user_id: str = Depends(get_current_user_id)):
    profile = request.profile
    storage.save_profile(profile.model_dump(), user_id)
    blocks, source = build_plan(profile, user_id)
    storage.save_plan(blocks, user_id)
    if not storage.has_timeline_event_today("plan_created", user_id=user_id):
        storage.add_timeline_event("plan_created", "Plan created", user_id)
    return {"plan": blocks, "source": source}


@app.post("/reflow")
async def reflow_plan(request: ReflowRequest, user_id: str = Depends(get_current_user_id)):
    """Regenerate today's plan after a missed session, given whatever the
    student typed about why — no longer restricted to a fixed picklist.
    request.missed_reason is free text; REASON_LABELS is still consulted
    for the small set of legacy short keys ("distracted", "tired", ...)
    so any client still sending those keeps working unchanged, but any
    other text is used as-is."""
    profile = request.profile
    label = REASON_LABELS.get(request.missed_reason, request.missed_reason)

    subject = "Unknown"
    time_slot = None
    missed_source = None
    total_blocks = len(request.current_plan) if request.current_plan else None
    if request.current_plan and request.missed_index is not None and 0 <= request.missed_index < len(request.current_plan):
        subject = request.current_plan[request.missed_index].subject
        missed_source = request.current_plan[request.missed_index].source
        time_slot = infer_time_slot_from_index(request.missed_index, total_blocks)

    # Log the miss immediately so pattern detection / retro / commitment
    # rule all see it, regardless of which path (LLM or fallback) runs below.
    storage.append_session_log(subject, "skipped", request.missed_reason, time_slot=time_slot, source=missed_source, user_id=user_id)
    storage.add_timeline_event("missed_session", f"Missed {subject}", user_id)
    storage.add_timeline_event("method_switch", REASON_TO_TIMELINE.get(request.missed_reason, "Schedule adjusted"), user_id)
    commitment_result = evaluate_commitment_rule(user_id)

    extra_context = f"""
IMPORTANT: The student just missed a study block and reported the reason: "{label}".
Adjust today's remaining timetable to account for this:
- If distracted by phone: shorten blocks and use "Pomodoro / timeboxing".
- If too tired: move demanding subjects to their peak energy window, make the next block lighter.
- If topic felt boring: replace passive methods with "Active recall / retrieval practice" or "Feynman technique".
- If ran out of time: shorten blocks and reduce total block count for what's left today.
- If felt overwhelmed: use "Cognitive load management (chunking, worked examples)" and lighten intensity.
"""
    blocks, source = build_plan(profile, user_id, extra_context=extra_context, missed_reason=request.missed_reason)
    storage.save_plan(blocks, user_id)

    skip_log = [e for e in storage.get_session_log(user_id) if e["status"] == "skipped"]
    repeat_count = failure_engine.count_matching_cause(request.missed_reason, skip_log)
    coach_message = generate_coach_message(request.missed_reason, subject=subject, repeat_count=repeat_count)

    return {
        "plan": blocks,
        "source": source,
        "coach_message": coach_message,
        "commitment_alert": commitment_result,
        "adaptation_steps": adaptation_facts("reflow", {"reason": request.missed_reason}),
    }


@app.get("/check-patterns")
async def check_patterns_endpoint(user_id: str = Depends(get_current_user_id)):
    """Meant to be called automatically when the Today screen loads.
    Scans logged sessions for 3+ missed mornings or 3+ distraction-related
    skips and, if found, reflows the plan and returns a notification
    without the user having to click anything."""
    return check_patterns(user_id)


@app.post("/session/log")
async def log_session(entry: SessionLogRequest, user_id: str = Depends(get_current_user_id)):
    time_slot = infer_time_slot_from_index(entry.block_index, entry.total_blocks)
    record = storage.append_session_log(entry.subject, entry.status, entry.reason, time_slot=time_slot, source=entry.source, user_id=user_id)

    if entry.status == "skipped":
        storage.add_timeline_event("missed_session", f"Missed {entry.subject}", user_id)

    # Small slice of pattern detection: if this same underlying cause has
    # now come up 3+ times (classified from free text, not matched
    # verbatim), surface a heads-up (full auto-reflow lives in
    # /check-patterns, called proactively from the Today screen).
    adaptation_triggered = None
    if entry.status == "skipped" and entry.reason:
        skip_log = [e for e in storage.get_session_log(user_id) if e["status"] == "skipped"]
        count = failure_engine.count_matching_cause(entry.reason, skip_log)
        if count >= 3:
            cause = failure_engine.classify(entry.reason).replace("_", " ")
            adaptation_triggered = f"'{cause}' has come up {count} times — consider a method swap next reflow."

    commitment_result = evaluate_commitment_rule(user_id) if entry.status == "skipped" else {"triggered": False}

    return {"logged": record, "adaptation_triggered": adaptation_triggered, "commitment_alert": commitment_result}


@app.post("/confidence")
async def log_confidence(entry: ConfidenceRequest, user_id: str = Depends(get_current_user_id)):
    prior = [e["rating"] for e in storage.get_confidence_log(user_id) if e["subject"] == entry.subject]
    record = storage.append_confidence_log(entry.subject, entry.rating, user_id)
    if prior:
        if entry.rating > prior[-1] and not storage.has_timeline_event_today("confidence_change", f"Confidence improved in {entry.subject}", user_id):
            storage.add_timeline_event("confidence_change", f"Confidence improved in {entry.subject}", user_id)
        elif entry.rating < prior[-1] and not storage.has_timeline_event_today("confidence_change", f"Confidence dipped in {entry.subject}", user_id):
            storage.add_timeline_event("confidence_change", f"Confidence dipped in {entry.subject}", user_id)
    return {"logged": record}


@app.get("/session/today")
async def today_status(user_id: str = Depends(get_current_user_id)):
    """Quick completed/skipped/total counts for today's plan — powers the 'X of 6 blocks done' badge."""
    plan = storage.get_plan(user_id)
    today = date.today().isoformat()
    todays_logs = [e for e in storage.get_session_log(user_id) if e["ts"].startswith(today)]
    completed = sum(1 for e in todays_logs if e["status"] == "completed")
    skipped = sum(1 for e in todays_logs if e["status"] == "skipped")
    return {"total": len(plan), "completed": completed, "skipped": skipped}


@app.post("/reset")
async def reset_all():
    """Wipe all stored data — handy for demoing the onboarding flow again from scratch."""
    import os as _os
    if _os.path.exists(storage.DB_PATH):
        _os.remove(storage.DB_PATH)
    storage.init_db()
    return {"reset": True}


@app.get("/retro")
async def weekly_retro(user_id: str = Depends(get_current_user_id)):
    """Plain-language weekly summary built from whatever's been logged so far."""
    session_log = storage.get_session_log(user_id)
    confidence_log = storage.get_confidence_log(user_id)

    skip_reasons = Counter(
        e["reason"] for e in session_log if e["status"] == "skipped" and e["reason"]
    )
    completed = sum(1 for e in session_log if e["status"] == "completed")
    skipped = sum(1 for e in session_log if e["status"] == "skipped")

    by_subject_conf: Dict[str, List[int]] = {}
    for e in confidence_log:
        by_subject_conf.setdefault(e["subject"], []).append(e["rating"])

    notes = []
    if completed or skipped:
        notes.append(f"{completed} block(s) completed, {skipped} skipped this period.")
    if skip_reasons:
        top_reason, count = skip_reasons.most_common(1)[0]
        notes.append(f"Most common reason for skipping: \"{REASON_LABELS.get(top_reason, top_reason)}\" ({count}x).")
    for subject, ratings in by_subject_conf.items():
        if len(ratings) >= 2 and ratings[-1] < ratings[0]:
            notes.append(f"{subject} confidence dipped from {ratings[0]} to {ratings[-1]} — worth a method swap.")
        elif len(ratings) >= 2 and ratings[-1] > ratings[0]:
            notes.append(f"{subject} confidence climbed from {ratings[0]} to {ratings[-1]} — current method is working, keep it.")

    if not notes:
        notes.append("Not enough logged sessions yet to generate a retro — complete or skip a few blocks first.")

    if not storage.has_timeline_event_today("retro_generated", user_id=user_id):
        storage.add_timeline_event("retro_generated", "Weekly retrospective generated", user_id)

    return {
        "period_end": date.today().isoformat(),
        "completed": completed,
        "skipped": skipped,
        "skip_reasons": dict(skip_reasons),
        "confidence_by_subject": by_subject_conf,
        "notes": notes,
    }


# --------------------------------------------------------------------------
# Backward planning
# --------------------------------------------------------------------------
@app.post("/backward-plan")
async def create_backward_plan(request: BackwardPlanRequest, user_id: str = Depends(get_current_user_id)):
    try:
        chunks = plan_backward(request.exam_date, request.topics)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    storage.save_semester_plan(request.subject, request.exam_date, chunks, user_id)
    return {"subject": request.subject, "exam_date": request.exam_date, "chunks": chunks}


@app.get("/backward-plan")
async def list_backward_plans(user_id: str = Depends(get_current_user_id)):
    return {"plans": storage.get_all_semester_plans(user_id)}


@app.get("/backward-plan/{subject}")
async def get_backward_plan(subject: str, user_id: str = Depends(get_current_user_id)):
    plan = storage.get_semester_plan(subject, user_id)
    if not plan:
        raise HTTPException(status_code=404, detail=f"No backward plan saved for '{subject}' yet.")
    return plan


# --------------------------------------------------------------------------
# Pre-commitment rule
# --------------------------------------------------------------------------
@app.post("/commitment-rule")
async def save_commitment_rule_endpoint(request: CommitmentRuleRequest, user_id: str = Depends(get_current_user_id)):
    saved = storage.save_commitment_rule(request.trigger_type, request.threshold, request.action, request.raw_text, user_id)
    return {"rule": saved}


@app.get("/commitment-rule")
async def get_commitment_rule_endpoint(user_id: str = Depends(get_current_user_id)):
    rule = storage.get_commitment_rule(user_id)
    if not rule:
        raise HTTPException(status_code=404, detail="No commitment rule saved yet — POST /commitment-rule first.")
    return {"rule": rule}


# --------------------------------------------------------------------------
# Notifications
# --------------------------------------------------------------------------
@app.get("/notifications")
async def list_notifications(unseen_only: bool = False, user_id: str = Depends(get_current_user_id)):
    return {"notifications": storage.get_notifications(unseen_only=unseen_only, user_id=user_id)}


@app.post("/notifications/mark-seen")
async def notifications_mark_seen(user_id: str = Depends(get_current_user_id)):
    storage.mark_notifications_seen(user_id)
    return {"ok": True}


# --------------------------------------------------------------------------
# NOTE on persistence:
# Data survives a restart via SQLite (see storage.py), but it's still
# intentionally single-user — everything is keyed under one "default" user
# id, matching the "Single-user accounts, local/session profile, basic auth"
# row in your own MVP-vs-roadmap table. When you're ready to move past the
# hackathon: swap DEFAULT_USER for a real per-session/user id and add an
# auth dependency to each endpoint. No endpoint signatures need to change.
# --------------------------------------------------------------------------