"""
learning_dna.py — the Learning DNA object.

This is the single source of truth CHRONOS now plans from. Nothing else
in the system is allowed to hardcode a plan shape; every engine (plan_engine,
method_kb.recommend, prediction_engine, dashboard_engine) reads its inputs
from a LearningDNA instance and nothing else.

LearningDNA is built once from the onboarding conversation
(build_from_onboarding) and then mutated in small, explained steps by
adaptive_engine.evolve() as real behavior comes in. Every mutation is
appended to `history` so the dashboard and retro can say *why* the plan
looks the way it does, not just what it looks like today.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional

import ai_client


def _now() -> str:
    return datetime.utcnow().isoformat()


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


@dataclass
class LearningDNA:
    user_id: str = "default"
    version: int = 1
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)

    # --- student profile from onboarding conversation ---
    student_name: str = ""
    academic_level: str = ""                         # high_school, university, self_learning
    field_of_study: str = ""
    semester_year: str = ""

    # --- identity of how this student learns ---
    chronotype: str = "flexible"                     # early_bird | night_owl | flexible
    best_study_windows: List[str] = field(default_factory=lambda: ["morning"])
    focus_span_minutes: int = 25
    preferred_session_length: int = 25                # what we actually schedule; adapts over time

    # --- study habits from conversation ---
    study_duration: int = 25                          # typical study session length in minutes
    study_frequency: str = "daily"                   # daily, few_times_week, weekly, etc
    recent_session_quality: str = "neutral"          # how recent sessions have been going

    # --- profiles built from onboarding + reinforced by behavior ---
    motivation_profile: Dict[str, float] = field(default_factory=lambda: {"intrinsic": 0.5, "extrinsic": 0.5})
    distraction_profile: Dict[str, Any] = field(
        default_factory=lambda: {"phone": 0.3, "environment": 0.3, "primary_trigger": None}
    )
    memory_strength: Dict[str, float] = field(default_factory=lambda: {"short_term": 0.5, "long_term": 0.5})
    stress_tolerance: float = 0.5                     # 0 = fragile under pressure, 1 = thrives
    cognitive_load_tolerance: float = 0.5              # 0 = overwhelmed easily, 1 = handles dense material
    revision_style: str = "little_and_often"           # little_and_often | crammer | mixed
    consistency_score: float = 0.5                     # rolling, driven by actual completion rate
    burnout_risk: float = 0.2                           # 0-1, rises with skip streaks / overload signals

    # --- per-subject state (the thing plan_engine actually schedules from) ---
    confidence_per_subject: Dict[str, int] = field(default_factory=dict)      # 1-5
    difficulty_per_subject: Dict[str, int] = field(default_factory=dict)      # 1-10, student-reported
    interest_per_subject: Dict[str, int] = field(default_factory=dict)        # 1-5
    subject_weight: Dict[str, float] = field(default_factory=dict)            # relative scheduling priority, adapts
    weakest_subjects: List[str] = field(default_factory=list)
    struggle_tags: Dict[str, List[str]] = field(default_factory=dict)         # subject -> ["memory","attention",...]
    exam_dates: Dict[str, str] = field(default_factory=dict)

    # --- method preferences (evolve from what actually gets completed) ---
    preferred_methods: List[str] = field(default_factory=list)
    method_success_rate: Dict[str, float] = field(default_factory=dict)       # method -> completion rate seen so far
    avoided_methods: List[str] = field(default_factory=list)
    pinned_methods: Dict[str, str] = field(default_factory=dict)           # subject -> method (student override)

    # --- environment / logistics, mostly static but student-editable ---
    environment: str = "unspecified"                   # library | home | other
    goals: List[str] = field(default_factory=list)      # e.g. ["gpa_target","exam_prep"]
    career_goal: Optional[str] = None

  
    risk_factors: List[str] = field(default_factory=list)
    history: List[Dict[str, Any]] = field(default_factory=list)   # evolution log: {ts, change, reason}

    # ---------------------------------------------------------------
    def record_change(self, change: str, reason: str) -> None:
        self.history.append({"ts": _now(), "change": change, "reason": reason})
        self.version += 1
        self.updated_at = _now()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LearningDNA":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# ---------------------------------------------------------------------------
# Onboarding answer -> Learning DNA
# ---------------------------------------------------------------------------
def _scale_to_unit(v: Optional[float], lo: float = 1, hi: float = 5) -> float:
    if v is None:
        return 0.5
    return _clamp((float(v) - lo) / (hi - lo))


def build_from_onboarding(answers: Dict[str, Any], user_id: str = "default") -> LearningDNA:
    """Turn the flat dict of onboarding answers (keyed by question id — see
    onboarding_engine.QUESTION_BANK) into a first-generation LearningDNA.
    Every field here is *derived*, not asked directly — the student never
    fills out a "chronotype" dropdown, they answer "when do you feel
    sharpest" and this function does the mapping."""

    dna = LearningDNA(user_id=user_id)

    # --- chronotype & study windows ---
    peak = answers.get("energy_peak", "flexible")
    if peak in ("early_morning", "morning"):
        dna.chronotype = "early_bird"
        dna.best_study_windows = ["morning", "early_afternoon"]
    elif peak in ("night", "late_night"):
        dna.chronotype = "night_owl"
        dna.best_study_windows = ["evening", "late_night"]
    else:
        dna.chronotype = "flexible"
        dna.best_study_windows = ["morning", "afternoon"]

    # --- focus span & session length ---
    focus_minutes = answers.get("focus_span_minutes")
    if isinstance(focus_minutes, (int, float)):
        dna.focus_span_minutes = int(focus_minutes)
        dna.preferred_session_length = min(90, max(15, int(focus_minutes)))

    # --- distraction profile ---
    phone_distraction = _scale_to_unit(answers.get("phone_distraction_level"))  # 1-5 scale asked
    env_noise = _scale_to_unit(answers.get("environment_noise_sensitivity"))
    dna.distraction_profile = {
        "phone": phone_distraction,
        "environment": env_noise,
        "primary_trigger": answers.get("biggest_distraction_freeform"),
    }
    if phone_distraction >= 0.6:
        dna.preferred_session_length = min(dna.preferred_session_length, 25)
        dna.risk_factors.append("phone_distraction")

    # --- stress / cognitive load ---
    dna.stress_tolerance = 1 - _scale_to_unit(answers.get("exam_anxiety_level"))
    dna.cognitive_load_tolerance = 1 - _scale_to_unit(answers.get("overwhelm_frequency"))

    # --- burnout risk seed ---
    burnout_freq = _scale_to_unit(answers.get("burnout_frequency"))
    sleep_quality = 1 - _scale_to_unit(answers.get("sleep_disruption_level"))
    procrastination = _scale_to_unit(answers.get("procrastination_level"))
    dna.burnout_risk = _clamp(0.4 * burnout_freq + 0.3 * (1 - sleep_quality) + 0.3 * procrastination)
    if dna.burnout_risk >= 0.6:
        dna.risk_factors.append("burnout_risk")
    if procrastination >= 0.65:
        dna.risk_factors.append("procrastination")
        dna.revision_style = "crammer"
    else:
        dna.revision_style = "little_and_often"

    # --- consistency seed (behavior hasn't happened yet — start neutral-ish) ---
    dna.consistency_score = _clamp(0.6 - 0.3 * procrastination)

    # --- motivation profile ---
    goals = answers.get("goals", []) or []
    dna.goals = goals
    intrinsic_signal = 1.0 if any(g in ("mastery", "career_prep") for g in goals) else 0.5
    extrinsic_signal = 1.0 if any(g in ("gpa_target", "scholarship") for g in goals) else 0.5
    dna.motivation_profile = {"intrinsic": intrinsic_signal, "extrinsic": extrinsic_signal}
    dna.career_goal = answers.get("career_goal")

    # --- environment ---
    dna.environment = answers.get("study_environment", "unspecified")

    # --- memory / weakness self-report ---
    weakness_tags = answers.get("weakness_tags", []) or []
    if "memory" in weakness_tags:
        dna.memory_strength["long_term"] = 0.3
    if "attention" in weakness_tags:
        dna.focus_span_minutes = min(dna.focus_span_minutes, 20)

    # --- per-subject data (subjects loop populated these keys: subject_<name>_*) ---
    subjects = answers.get("subjects", []) or []
    for s in subjects:
        name = s.get("name")
        if not name:
            continue
        if s.get("confidence") is not None:
            dna.confidence_per_subject[name] = int(s["confidence"])
        if s.get("difficulty") is not None:
            dna.difficulty_per_subject[name] = int(s["difficulty"])
        if s.get("interest") is not None:
            dna.interest_per_subject[name] = int(s["interest"])
        if s.get("exam_date"):
            dna.exam_dates[name] = s["exam_date"]
        tags = []
        if s.get("biggest_struggle"):
            tags.append(s["biggest_struggle"])
        if tags:
            dna.struggle_tags[name] = tags

        # initial scheduling weight: harder + less confident + exam sooner = more weight
        conf = s.get("confidence", 3) or 3
        diff = s.get("difficulty", 5) or 5
        weight = _clamp((diff / 10) * 0.6 + ((5 - conf) / 5) * 0.4, 0.05, 1.0)
        dna.subject_weight[name] = round(weight, 3)

    dna.weakest_subjects = sorted(
        dna.subject_weight, key=lambda s: dna.subject_weight[s], reverse=True
    )[:3]

    # --- learning-method preference seed (from stated preferences, not yet behavior) ---
    method_pref_map = {
        "videos": ["Dual coding", "Elaboration"],
        "books": ["SQ3R", "Cornell note-taking"],
        "practice": ["Deliberate practice", "Active recall / retrieval practice"],
        "flashcards": ["Leitner system", "Spaced repetition"],
        "quizzes": ["Active recall / retrieval practice", "Blurting method"],
        "discussion": ["Feynman technique", "Self-explanation"],
        "projects": ["Deliberate practice", "Elaboration"],
    }
    preferred = []
    for pref in answers.get("learning_preferences", []) or []:
        preferred.extend(method_pref_map.get(pref, []))
    dna.preferred_methods = list(dict.fromkeys(preferred)) or ["Active recall / retrieval practice", "Spaced repetition"]

    dna.record_change(
        change="initial Learning DNA generated from onboarding",
        reason="onboarding conversation completed",
    )
    return dna


# ---------------------------------------------------------------------------
# Dynamic course entry — adding a course isn't limited to onboarding
# anymore. A student can add one any time, either with structured fields
# or by just typing a description of the course.
# ---------------------------------------------------------------------------
def add_subject(
    dna: LearningDNA,
    name: str,
    difficulty: int = 5,
    confidence: int = 3,
    interest: int = 3,
    exam_date: Optional[str] = None,
    biggest_struggle: Optional[str] = None,
) -> None:
    """Add (or update) a course using the same weighting logic onboarding
    uses, so a course added mid-term is scheduled exactly as seriously as
    one declared on day one."""
    name = name.strip()
    # Case-insensitive check: if subject exists with different casing, use the existing name
    for existing in list(dna.subject_weight.keys()):
        if name.lower() == existing.lower():
            name = existing
            break
    dna.confidence_per_subject[name] = confidence
    dna.difficulty_per_subject[name] = difficulty
    dna.interest_per_subject[name] = interest
    if exam_date:
        dna.exam_dates[name] = exam_date
    if biggest_struggle:
        dna.struggle_tags[name] = [biggest_struggle]

    weight = _clamp((difficulty / 10) * 0.6 + ((5 - confidence) / 5) * 0.4, 0.05, 1.0)
    dna.subject_weight[name] = round(weight, 3)
    dna.weakest_subjects = sorted(
        dna.subject_weight, key=lambda s: dna.subject_weight[s], reverse=True
    )[:3]

    dna.record_change(
        change=f"added '{name}' to the course list",
        reason="student added this course directly, outside onboarding",
    )


def add_subject_from_text(dna: LearningDNA, raw_text: str) -> str:
    """The student typed a free-text description of a new course instead
    of filling out a form — e.g. 'Organic Chemistry, it's brutal, exam
    Aug 5th'. Extracts what it can via an LLM when one's configured;
    otherwise falls back to using the raw text as the course name with
    mid-range defaults for everything else, so this never blocks. Returns
    the course name that was actually stored."""
    parsed = ai_client.ask_json(
        "Extract a single course the student is adding to their study schedule from free text. Return ONLY "
        "JSON with keys: name (string, required — just the course/subject name), difficulty (1-10 int, "
        "default 5 if not mentioned), confidence (1-5 int, default 3), interest (1-5 int, default 3), "
        "exam_date (YYYY-MM-DD or null if not mentioned/unclear), biggest_struggle (short string or null).",
        raw_text,
    )
    if parsed and parsed.get("name"):
        name = str(parsed["name"]).strip()
        add_subject(
            dna,
            name=name,
            difficulty=int(parsed.get("difficulty") or 5),
            confidence=int(parsed.get("confidence") or 3),
            interest=int(parsed.get("interest") or 3),
            exam_date=parsed.get("exam_date") or None,
            biggest_struggle=parsed.get("biggest_struggle") or None,
        )
        return name

    # deterministic fallback — no LLM configured, or the call failed:
    # strip a common lead-in phrase, take the first clause as the course
    # name, and use neutral defaults rather than blocking the student
    # from adding the course at all.
    cleaned = re.sub(
        r"^\s*(also\s+)?(i\s+)?(need\s+to\s+|want\s+to\s+|have\s+to\s+)?(please\s+)?"
        r"(add|include|enter|new course:?|course:?)\s+",
        "", raw_text.strip(), flags=re.IGNORECASE,
    )
    name = (cleaned.split(",")[0].split(".")[0].strip() or raw_text.strip())[:80]
    add_subject(dna, name=name)
    return name
