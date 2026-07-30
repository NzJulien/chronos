"""
onboarding_engine.py — the adaptive "academic coach" conversation that
replaces the old 5-field onboarding form.

Design: a linear list of *sections*, each a list of question specs. Most
questions are asked once; the "subjects" section is a loop that repeats a
fixed set of sub-questions once per subject the student listed. Branching
is handled by `depends_on` (skip a question if a prior answer doesn't
warrant it) rather than a giant if/else tree, so adding a question is
adding one dict, not touching control flow.

State lives in storage as a single JSON blob per user (see storage.
save_onboarding_state / get_onboarding_state) — small enough that we don't
need a dedicated table per answer.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import ai_client

# ---------------------------------------------------------------------------
# Question bank
# ---------------------------------------------------------------------------
# type: "text" | "number" | "select" | "multi_select" | "scale"
# depends_on: optional (question_id, predicate_fn) — question is skipped
# unless the predicate is true against answers-so-far.

QUESTION_BANK: List[Dict[str, Any]] = [
    # ---- Academic information ----
    {"id": "school_level", "section": "academic", "type": "select",
     "prompt": "What level are you studying at right now?",
     "options": ["high_school", "undergraduate", "graduate", "self_study"]},
    {"id": "school_name", "section": "academic", "type": "text",
     "prompt": "Which school or university?"},
    {"id": "semester_end_date", "section": "academic", "type": "text",
     "prompt": "When does this semester/term end? (YYYY-MM-DD, skip if unsure)", "optional": True},
    {"id": "subject_count", "section": "academic", "type": "number",
     "prompt": "How many subjects or courses are you actively juggling right now?"},

    # ---- Goals ----
    {"id": "goals", "section": "goals", "type": "multi_select",
     "prompt": "What are you actually optimizing for this term? Pick everything that applies.",
     "options": ["gpa_target", "scholarship", "exam_prep", "mastery", "job_interview_prep",
                 "programming_practice", "competitive_exam"]},
    {"id": "gpa_target", "section": "goals", "type": "text",
     "prompt": "What GPA are you aiming for?",
     "depends_on": ("goals", lambda a: "gpa_target" in (a.get("goals") or []))},
    {"id": "career_goal", "section": "goals", "type": "select",
     "prompt": "Longer-term — what direction are you pointed?",
     "options": ["ai_ml", "medicine", "engineering", "research", "graduate_school",
                 "business", "law", "undecided"]},

    # ---- Subjects loop (driven dynamically per subject in onboarding_engine.next_question) ----
    # sub-questions asked once per subject name the student supplies:
    #   subject_name, difficulty, confidence, interest, previous_grade,
    #   hours_studied, biggest_struggle, hardest_topic, exam_date

    # ---- Learning behavior ----
    {"id": "energy_peak", "section": "behavior", "type": "select",
     "prompt": "When do you feel sharpest — genuinely sharpest, not when you wish you were?",
     "options": ["early_morning", "morning", "afternoon", "night", "late_night", "flexible"]},
    {"id": "focus_span_minutes", "section": "behavior", "type": "number",
     "prompt": "Realistically, how many minutes can you stay locked in before your attention drifts?"},
    {"id": "phone_distraction_level", "section": "behavior", "type": "scale",
     "prompt": "How often does your phone pull you out of a study session? (1 = never, 5 = constantly)"},
    {"id": "biggest_distraction_freeform", "section": "behavior", "type": "text",
     "prompt": "Besides your phone, what actually breaks your focus most?", "optional": True},
    {"id": "procrastination_level", "section": "behavior", "type": "scale",
     "prompt": "How much do you put things off until the last minute? (1 = rarely, 5 = always)"},
    {"id": "burnout_frequency", "section": "behavior", "type": "scale",
     "prompt": "How often do you hit a wall and burn out on studying? (1 = rarely, 5 = often)"},
    {"id": "sleep_disruption_level", "section": "behavior", "type": "scale",
     "prompt": "How consistent is your sleep schedule? (1 = very consistent, 5 = a mess)"},
    {"id": "exercise_habit", "section": "behavior", "type": "select",
     "prompt": "Do you exercise regularly?",
     "options": ["daily", "few_times_week", "rarely", "never"]},

    # ---- Learning preferences ----
    {"id": "learning_preferences", "section": "preferences", "type": "multi_select",
     "prompt": "How do you actually learn best? Pick everything that's true, not what sounds good.",
     "options": ["videos", "books", "practice", "flashcards", "quizzes", "discussion", "projects"]},

    # ---- Weakness detection ----
    {"id": "weakness_tags", "section": "weakness", "type": "multi_select",
     "prompt": "Where do you actually lose points or time? Be honest — this shapes everything else.",
     "options": ["memory", "attention", "conceptual_understanding", "consistency",
                 "exam_anxiety", "time_management", "reading_speed", "motivation"]},
    {"id": "exam_anxiety_level", "section": "weakness", "type": "scale",
     "prompt": "How much does exam anxiety actually affect your performance? (1 = not at all, 5 = a lot)"},
    {"id": "overwhelm_frequency", "section": "weakness", "type": "scale",
     "prompt": "How often does the workload just feel like too much at once? (1 = rarely, 5 = constantly)"},

    # ---- Environment ----
    {"id": "study_environment", "section": "environment", "type": "select",
     "prompt": "Where do you actually get work done?",
     "options": ["library", "home", "cafe", "dorm_room", "other"]},
    {"id": "environment_noise_sensitivity", "section": "environment", "type": "scale",
     "prompt": "How much does background noise throw you off? (1 = doesn't bother me, 5 = need silence)"},
    {"id": "study_partners", "section": "environment", "type": "select",
     "prompt": "Do you study better alone or with others?",
     "options": ["alone", "with_others", "depends"]},
]

SECTION_ORDER = ["academic", "goals", "subjects", "behavior", "preferences", "weakness", "environment"]

SUBJECT_SUBQUESTIONS = [
    {"id": "name", "prompt": "Name this subject/course."},
    {"id": "difficulty", "prompt": "How difficult is it for you, 1-10?", "type": "number"},
    {"id": "confidence", "prompt": "How confident do you feel in it right now, 1-5?", "type": "number"},
    {"id": "interest", "prompt": "How interested are you in it, 1-5?", "type": "number"},
    {"id": "previous_grade", "prompt": "Your most recent grade in it, if any?", "optional": True},
    {"id": "hours_studied", "prompt": "Roughly how many hours have you already put in this term?",
     "type": "number", "optional": True},
    {"id": "biggest_struggle", "prompt": "What's the single biggest struggle with it?", "optional": True},
    {"id": "hardest_topic", "prompt": "Which specific topic is hardest?", "optional": True},
    {"id": "exam_date", "prompt": "When's the next exam/deadline for it? (YYYY-MM-DD, skip if none)",
     "optional": True},
]


# ---------------------------------------------------------------------------
# Free-text interpretation
# ---------------------------------------------------------------------------
# The student now types every answer instead of picking from a button —
# no more select/multi_select/scale UI. QUESTION_BANK's `type` still
# describes the *structured* value build_from_onboarding() expects (that
# logic was left untouched deliberately), so what changes is only how we
# get there: next_question() now always tells the frontend to render a
# plain text box, and submit_answer() runs the typed string through
# interpret_answer() before storing it. Each interpreter tries a cheap,
# deterministic match first and only calls the LLM for the ambiguous
# cases — and if there's no LLM configured, or the call fails, every
# interpreter still returns a sane value rather than blocking onboarding.

_SCALE_HIGH_WORDS = ["always", "constantly", "a lot", "very", "extremely", "often", "frequently", "most days"]
_SCALE_LOW_WORDS = ["never", "rarely", "not at all", "hardly", "barely", "almost never"]
_SCALE_MID_WORDS = ["sometimes", "occasionally", "somewhat", "moderate", "now and then"]

# Deterministic word->number fallback so "just two courses" or "maybe
# twenty minutes" resolve without needing the LLM path at all.
_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "ninety": 90, "hundred": 100,
    "a couple": 2, "couple": 2, "a few": 3, "few": 3, "several": 4, "dozen": 12,
}


def _option_matches(text: str, option: str) -> bool:
    """Fuzzy, deterministic match between a free-text answer and a
    picklist-style option — used only as the offline fallback (the LLM
    path handles paraphrase and synonyms far better). Short words/acronyms
    (<=3 chars, e.g. 'ai') require a whole-word match; longer words match
    on a 5-character prefix so plurals/tense ('exams' vs 'exam') still hit."""
    words = [w for w in option.replace("_", " ").split() if w]
    if not words:
        return False
    for w in words:
        if len(w) <= 3:
            if not re.search(r"\b" + re.escape(w) + r"\b", text):
                return False
        elif w[:5] not in text:
            return False
    return True


def _interpret_scale(raw: str) -> int:
    m = re.search(r"\b([1-5])\b", raw)
    if m:
        return int(m.group(1))
    text = raw.lower()
    if any(w in text for w in _SCALE_HIGH_WORDS):
        return 4
    if any(w in text for w in _SCALE_LOW_WORDS):
        return 1
    if any(w in text for w in _SCALE_MID_WORDS):
        return 3
    result = ai_client.ask_json(
        "Convert a student's free-text self-report into a 1-5 integer rating on the scale implied by the "
        "question (1 = low/rarely, 5 = high/constantly). Return ONLY JSON {\"rating\": <int 1-5>}.",
        f"Question context: {raw}",
    )
    if result and isinstance(result.get("rating"), (int, float)):
        return max(1, min(5, int(round(result["rating"]))))
    return 3  # neutral, deterministic last resort — never blocks onboarding


def _interpret_number(raw: str) -> float:
    m = re.search(r"-?\d+(\.\d+)?", raw)
    if m:
        return float(m.group())
    text = raw.lower()
    for word, val in _NUMBER_WORDS.items():
        if re.search(r"\b" + re.escape(word) + r"\b", text):
            return float(val)
    result = ai_client.ask_json(
        "Extract a single number from the student's free-text answer. If no explicit number is stated, "
        "estimate a reasonable one from context. Return ONLY JSON {\"value\": <number>}.",
        raw,
    )
    if result and isinstance(result.get("value"), (int, float)):
        return float(result["value"])
    return 0.0


def _interpret_choice(raw: str, options: List[str]) -> str:
    text = raw.lower()
    for opt in options:
        if _option_matches(text, opt):
            return opt
    result = ai_client.ask_json(
        "Map the student's free-text answer to the single closest option from the allowed list. Return ONLY "
        "JSON {\"option\": \"<one value from the allowed list, exactly as given>\"}.",
        f"Allowed options: {options}\nStudent answer: {raw}",
    )
    if result and result.get("option") in options:
        return result["option"]
    # Return None instead of guessing wrong - let the caller handle unmatched answers
    return None


def _interpret_multi_choice(raw: str, options: List[str]) -> List[str]:
    text = raw.lower()
    matched = [opt for opt in options if _option_matches(text, opt)]
    if matched:
        return matched
    result = ai_client.ask_json(
        "Map the student's free-text answer to every option from the allowed list that applies. Return ONLY "
        "JSON {\"options\": [\"...\"]} using only values from the allowed list, exactly as given.",
        f"Allowed options: {options}\nStudent answer: {raw}",
    )
    if result and isinstance(result.get("options"), list):
        cleaned = [o for o in result["options"] if o in options]
        if cleaned:
            return cleaned
    return []


def interpret_answer(spec: Dict[str, Any], raw_value: Any) -> Any:
    """Turns whatever the student typed into the structured value
    build_from_onboarding() / the subjects loop already expect. Non-string
    input (e.g. a programmatic caller, or a test) passes through
    unchanged so nothing else has to special-case its own callers."""
    if not isinstance(raw_value, str):
        return raw_value
    raw = raw_value.strip()
    qtype = spec.get("type", "text")
    if spec.get("optional") and not raw:
        return None
    if qtype == "scale":
        return _interpret_scale(raw)
    if qtype == "number":
        return _interpret_number(raw)
    if qtype == "select":
        return _interpret_choice(raw, spec.get("options", []))
    if qtype == "multi_select":
        return _interpret_multi_choice(raw, spec.get("options", []))
    return raw  # "text" — already free text, nothing to interpret


def _hint_for(spec: Dict[str, Any]) -> Optional[str]:
    """Short guidance shown under a text box so the student knows roughly
    what kind of answer is useful, without ever presenting buttons."""
    qtype = spec.get("type", "text")
    if qtype == "scale":
        return "Answer however feels natural — a number 1-5, or words like \"rarely\" or \"most days\"."
    if qtype == "select":
        opts = spec.get("options", [])
        examples = ", ".join(o.replace("_", " ") for o in opts[:4])
        return f"Just type your answer — e.g. {examples}{'…' if len(opts) > 4 else ''}."
    if qtype == "multi_select":
        opts = spec.get("options", [])
        examples = ", ".join(o.replace("_", " ") for o in opts[:4])
        return f"List as many as apply, in your own words — e.g. {examples}{'…' if len(opts) > 4 else ''}."
    if qtype == "number":
        return "Just type the number."
    return None


def _for_frontend(spec: Dict[str, Any]) -> Dict[str, Any]:
    """The outward-facing version of a question spec: always a plain text
    box, never a picklist, regardless of how the value gets interpreted
    internally."""
    out = dict(spec)
    out["input_mode"] = "text"
    hint = _hint_for(spec)
    if hint:
        out["hint"] = hint
    return out


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------
def new_state() -> Dict[str, Any]:
    return {
        "section_index": 0,
        "question_index": 0,
        "subject_index": 0,          # which subject we're looping sub-questions for
        "subject_subq_index": 0,
        "subjects": [],              # list of dicts being filled in
        "answers": {},                # flat answers for non-subject questions
        "completed": False,
    }


def _questions_for_section(section: str) -> List[Dict[str, Any]]:
    return [q for q in QUESTION_BANK if q["section"] == section]


def _next_fixed_question(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Walk sections in order (skipping the special 'subjects' loop section,
    handled separately) looking for the next question whose depends_on
    condition is satisfied."""
    while state["section_index"] < len(SECTION_ORDER):
        section = SECTION_ORDER[state["section_index"]]
        if section == "subjects":
            return None  # handled by caller
        qs = _questions_for_section(section)
        while state["question_index"] < len(qs):
            q = qs[state["question_index"]]
            dep = q.get("depends_on")
            if dep:
                dep_id, pred = dep
                if not pred(state["answers"]):
                    state["question_index"] += 1
                    continue
            return q
        state["section_index"] += 1
        state["question_index"] = 0
    return None


def next_question(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Returns the next question spec to show, or None if onboarding is done.
    Subject-loop questions get a synthesized id like 'subject_2_difficulty'."""
    if state["completed"]:
        return None

    section = SECTION_ORDER[state["section_index"]] if state["section_index"] < len(SECTION_ORDER) else None

    if section == "subjects":
        target_count = int(state["answers"].get("subject_count") or 1)
        target_count = max(1, min(target_count, 12))
        if state["subject_index"] >= target_count:
            state["section_index"] += 1
            state["question_index"] = 0
            return next_question(state)
        subq_list = SUBJECT_SUBQUESTIONS
        if state["subject_subq_index"] >= len(subq_list):
            # finalize this subject, move to next
            state["subject_index"] += 1
            state["subject_subq_index"] = 0
            return next_question(state)
        subq = subq_list[state["subject_subq_index"]]
        spec = {
            "id": f"subject_{state['subject_index']}_{subq['id']}",
            "section": "subjects",
            "type": subq.get("type", "text"),
            "optional": subq.get("optional", False),
            "prompt": f"[Subject {state['subject_index'] + 1} of {target_count}] {subq['prompt']}",
            "_subject_index": state["subject_index"],
            "_subject_field": subq["id"],
        }
        return _for_frontend(spec)

    q = _next_fixed_question(state)
    if q is None and state["section_index"] < len(SECTION_ORDER):
        # _next_fixed_question stops the instant it reaches the "subjects"
        # boundary (it doesn't know how to run that loop) — hand control
        # back here so the section=="subjects" branch above can take over.
        return next_question(state)
    return _for_frontend(q) if q is not None else None


def submit_answer(state: Dict[str, Any], question_id: str, value: Any) -> Dict[str, Any]:
    """Records an answer and advances the state machine. `value` is
    whatever the student typed (a plain string, for every question type —
    there are no more picklists), interpreted here into the structured
    value the rest of the system expects before it's stored. Returns the
    (possibly mutated) state — caller persists it."""
    parts = question_id.split("_", 2)
    is_subject_loop_question = (
        question_id.startswith("subject_") and len(parts) == 3 and parts[1].isdigit()
    )
    if is_subject_loop_question:
        idx = int(parts[1])
        field_name = parts[2]
        subq_spec = next((s for s in SUBJECT_SUBQUESTIONS if s["id"] == field_name), {"type": "text"})
        interpreted = interpret_answer(subq_spec, value)
        while len(state["subjects"]) <= idx:
            state["subjects"].append({})
        state["subjects"][idx][field_name] = interpreted
        state["subject_subq_index"] += 1
    else:
        spec = next((q for q in QUESTION_BANK if q["id"] == question_id), {"type": "text"})
        interpreted = interpret_answer(spec, value)
        state["answers"][question_id] = interpreted
        state["question_index"] += 1

    if next_question(state) is None:
        state["completed"] = True
        state["answers"]["subjects"] = state["subjects"]
    return state


def progress(state: Dict[str, Any]) -> Dict[str, Any]:
    """Rough percent-complete estimate for a progress bar."""
    total_sections = len(SECTION_ORDER)
    done = state["section_index"]
    frac = done / total_sections if total_sections else 1.0
    return {"percent": round(min(99, frac * 100)) if not state["completed"] else 100}
