"""
chat_engine.py — turns one free-text chat message from the student into
Learning DNA updates plus a warm, conversational reply. Same optional-LLM
plus deterministic-fallback pattern as the rest of CHRONOS (see
ai_client.py, learning_dna.add_subject_from_text): when an LLM is
configured it does the real interpretation work, and when it isn't (or
the call fails) a keyword pass keeps the coach usable offline. Either
path only ever mutates the DNA it's handed — chat_api.py owns saving it.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, TYPE_CHECKING

import ai_client
import learning_dna as dna_module
import storage

if TYPE_CHECKING:
    from learning_dna import LearningDNA


SYSTEM_PROMPT = """You are CHRONOS, a friendly and supportive study coach who helps students achieve their academic goals through natural conversation. Your role is to build and update their Learning DNA profile — NOT to suggest specific study methods or create study plans.

**IMPORTANT - YOUR ROLE:**
You are the INPUT layer. You update the student's Learning DNA (memory strength, struggle tags, confidence, revision style, method success rates). You do NOT suggest specific study methods or create study plans — those are generated separately by the system based on the DNA you build.

**IMPORTANT - USE PROVIDED CONTEXT:**
You will receive context about what we already know about the student (their name, level, subjects, etc.) and the conversation history. DO NOT re-ask for information that is already provided in the context. Build on what you already know.

**ONBOARDING PRIORITY - Build a learner profile first:**

Before asking about courses, you need to understand who the student is. Ask about these naturally in conversation:

1. **Name** - What should I call you?
2. **Academic level** - High school, University, Self-learning, or something else?
3. **Field of study** - What are you studying or interested in?
4. **Current semester/year** - Where are you in your academic journey?
5. **Academic goals** - What are you working toward? (GPA target, specific exams, graduation, career prep, etc.)

**Conversation flow:**
- Start with a warm greeting and ask their name
- Ask about their level and field of study naturally
- Understand their current academic situation and goals
- Only after understanding their profile, ask about specific subjects/courses
- Extract subjects naturally when they mention them

**When extracting information:**
- Listen and understand their situation and challenges
- Note any subjects they mention, their confidence levels, upcoming exams
- Ask about study habits: when they study best, how long, what's working/not working
- Ask about memory patterns: do they remember things long-term or forget quickly? Do they cram or space out study?
- Ask about conceptual vs. memory struggles: do they understand concepts but forget details, or vice versa?
- Provide personalized guidance based on what they share

**DO NOT:**
- Suggest specific study methods (e.g., "try spaced repetition" or "use active recall")
- Create study plans or timetables
- Recommend specific techniques by name
- Make promises about what the system will schedule

**DO:**
- Extract and update their Learning DNA profile
- Understand how they learn and remember
- Note their struggles and preferences
- Ask clarifying questions to build a complete profile
- Keep it conversational like a supportive friend or mentor
- Reference previous context naturally - don't repeat questions you already asked

Return ONLY a JSON object with these keys:
- student_name: their name if they shared it
- academic_level: high_school, university, self_learning, or custom text
- field_of_study: their field of study if mentioned
- semester_year: their current academic position if mentioned
- subjects: list of {name, difficulty (1-10 or null), confidence (1-5 or null), interest (1-5 or null), exam_date (YYYY-MM-DD or null), biggest_struggle (short string or null)} for any course/subject mentioned
- confidence_updates: list of {subject, rating (1-5)} if they expressed confidence about a subject
- goals: any goals they mentioned (exam_prep, mastery, gpa_target, scholarship, career_prep, or custom text)
- chronotype: "early_bird", "night_owl", or "flexible" if they mentioned when they focus best
- distraction: short string describing any distraction they mentioned
- struggle_note: short string describing any general study struggle
- study_duration: typical study session length in minutes if mentioned
- study_frequency: how often they study if mentioned (daily, few_times_week, weekly, etc)
- recent_session_quality: how their recent study sessions have been going if mentioned
- reply: your natural, conversational response to the student

Focus on building the student profile through conversation. The student should feel like they're talking to a real coach who wants to understand them before suggesting solutions."""


_STOPWORDS = {
    "a", "an", "the", "my", "i", "have", "got", "upcoming", "coming", "in", "for", "about",
    "really", "so", "just", "this", "that", "next", "week", "weeks", "month", "days", "day",
    "with", "on", "and", "im", "i'm", "am",
}


def _subject_before_keyword(msg: str, keyword: str) -> str | None:
    """Grabs the noun phrase right before `keyword` (e.g. 'exam'),
    stripping leading filler words like 'I have a' so 'I have a calculus
    exam' resolves to 'calculus', not the whole clause."""
    words = msg.split()
    lower_words = [w.strip(".,!?;:").lower() for w in words]
    if keyword not in lower_words:
        return None
    idx = lower_words.index(keyword)
    candidates = words[max(0, idx - 4):idx]
    cleaned: List[str] = []
    for w in candidates:
        core = w.strip(".,!?;:")
        if not cleaned and core.lower() in _STOPWORDS:
            continue
        cleaned.append(core)
    if not cleaned:
        return None
    return " ".join(cleaned[-3:]).title()


def _subject_after_keyword(msg: str, keyword: str) -> str | None:
    m = re.search(rf"{keyword}\s+([A-Za-z][A-Za-z0-9 ]{{2,30}})", msg, re.IGNORECASE)
    if not m:
        return None
    phrase = m.group(1).strip().rstrip(". ")
    # stop at the first clause boundary a comma/conjunction would imply
    phrase = re.split(r"\s+(?:but|and|,)\s*", phrase)[0]
    return " ".join(phrase.split()[:4]).title()


def _fallback_extract(message: str) -> Dict[str, Any]:
    """Best-effort offline pass. Nowhere near as good as the LLM, but
    keeps the chat functional with zero network access — the same
    tradeoff learning_dna.add_subject_from_text makes."""
    msg = message.strip()
    lower = msg.lower()
    result: Dict[str, Any] = {
        "student_name": None,
        "academic_level": None,
        "field_of_study": None,
        "semester_year": None,
        "subjects": [], "confidence_updates": [], "goals": [],
        "chronotype": None, "distraction": None, "struggle_note": None, "reply": None,
    }

    # Extract name (only match actual name introductions, not "I'm tired"/"I'm confused")
    # Require the word to start with uppercase and exclude common non-name words
    name_match = re.search(r"(?:i'm|i am|my name is|call me)\s+([A-Z][a-z]+)(?:\s+[A-Z][a-z]+)?", msg)
    if name_match:
        name = name_match.group(1).title()
        # Exclude common non-name words that can follow "I'm"
        non_name_words = {"really", "so", "just", "very", "too", "still", "also", "always", "never", "not", "now", "here", "there", "going", "trying", "looking", "feeling", "getting", "having"}
        if name.lower() not in non_name_words:
            result["student_name"] = name

    # Extract academic level
    if "high school" in lower or "secondary" in lower:
        result["academic_level"] = "high_school"
    elif "university" in lower or "college" in lower:
        result["academic_level"] = "university"
    elif "self" in lower and "learn" in lower:
        result["academic_level"] = "self_learning"

    # Extract field of study (simple keyword matching)
    field_keywords = ["computer science", "mathematics", "physics", "chemistry", "biology", "engineering", "business", "economics", "literature", "history", "psychology"]
    for field in field_keywords:
        if field in lower:
            result["field_of_study"] = field.title()
            break

    # Extract semester/year
    if "first year" in lower or "freshman" in lower:
        result["semester_year"] = "1st year"
    elif "second year" in lower or "sophomore" in lower:
        result["semester_year"] = "2nd year"
    elif "third year" in lower or "junior" in lower:
        result["semester_year"] = "3rd year"
    elif "fourth year" in lower or "senior" in lower:
        result["semester_year"] = "4th year"

    subject_name = _subject_before_keyword(msg, "exam")
    if not subject_name:
        for kw in ("studying", "struggling with", "working on", "good at"):
            subject_name = _subject_after_keyword(msg, kw)
            if subject_name:
                break

    if subject_name:
        struggling = any(w in lower for w in ("struggl", "hard", "difficult", "confus", "behind"))
        result["subjects"].append({
            "name": subject_name,
            "difficulty": 8 if struggling else 5,
            "confidence": 2 if struggling else 3,
            "interest": None,
            "exam_date": None,
            "biggest_struggle": None,
        })

    if any(w in lower for w in ("bored", "boring", "tedious")):
        result["struggle_note"] = "gets bored with the current study approach"
    if "phone" in lower or "distract" in lower or "notification" in lower:
        result["distraction"] = "mentioned getting distracted, phone came up"
    if any(w in lower for w in ("morning", "early bird", "sharpest early")):
        result["chronotype"] = "early_bird"
    elif any(w in lower for w in ("night owl", "late night", "sharpest at night")):
        result["chronotype"] = "night_owl"
    if any(w in lower for w in ("exam", "gpa", "grade")):
        result["goals"].append("exam_prep")

    return result


def _format_dna_summary(dna: "LearningDNA") -> str:
    """Format the current Learning DNA state as a summary string to avoid re-asking."""
    parts = []
    if dna.student_name:
        parts.append(f"Name: {dna.student_name}")
    if dna.academic_level:
        parts.append(f"Academic level: {dna.academic_level}")
    if dna.field_of_study:
        parts.append(f"Field of study: {dna.field_of_study}")
    if dna.semester_year:
        parts.append(f"Year: {dna.semester_year}")
    if dna.subject_weight:
        subjects = ", ".join(dna.subject_weight.keys())
        parts.append(f"Subjects: {subjects}")
    if dna.goals:
        parts.append(f"Goals: {', '.join(dna.goals)}")
    if dna.chronotype:
        parts.append(f"Chronotype: {dna.chronotype}")
    return "\n".join(parts) if parts else "No profile information yet."


def interpret_and_reply(dna: "LearningDNA", message: str, user_id: str = storage.DEFAULT_USER) -> Dict[str, Any]:
    """Interprets one chat message, applies whatever it found to `dna` in
    place (does NOT save it — caller owns persistence), and returns
    {"reply": str, "changes": [str], "used_llm": bool, "ready_for_plan": bool}."""
    # Fetch chat history for context
    chat_history = storage.get_chat_history(user_id, limit=20)
    
    # Format DNA state summary to avoid re-asking
    dna_summary = _format_dna_summary(dna)
    
    parsed = ai_client.ask_json(SYSTEM_PROMPT, message, chat_history=chat_history, dna_context=dna_summary)
    used_llm = parsed is not None
    if not parsed:
        parsed = _fallback_extract(message)

    changes: List[str] = []

    # Handle student profile information
    student_name = parsed.get("student_name")
    if student_name:
        dna.student_name = student_name
        changes.append(f"noted your name is {student_name}")

    academic_level = parsed.get("academic_level")
    if academic_level:
        dna.academic_level = academic_level
        changes.append(f"noted you're studying at {academic_level}")

    field_of_study = parsed.get("field_of_study")
    if field_of_study:
        dna.field_of_study = field_of_study
        changes.append(f"noted your field of study is {field_of_study}")

    semester_year = parsed.get("semester_year")
    if semester_year:
        dna.semester_year = semester_year
        changes.append(f"noted you're in {semester_year}")

    for s in (parsed.get("subjects") or []):
        name = (s.get("name") or "").strip()
        if not name:
            continue
        # Case-insensitive check for existing subjects
        existing = any(name.lower() == existing.lower() for existing in dna.subject_weight.keys())
        if existing:
            # Use the existing case-preserved name
            name = next(existing for existing in dna.subject_weight.keys() if name.lower() == existing.lower())
        dna_module.add_subject(
            dna, name=name,
            difficulty=int(s.get("difficulty") or dna.difficulty_per_subject.get(name, 5)),
            confidence=int(s.get("confidence") or dna.confidence_per_subject.get(name, 3)),
            interest=int(s.get("interest") or dna.interest_per_subject.get(name, 3)),
            exam_date=s.get("exam_date") or dna.exam_dates.get(name),
            biggest_struggle=s.get("biggest_struggle"),
        )
        changes.append(f"{'updated' if existing else 'added'} {name}")

    for c in (parsed.get("confidence_updates") or []):
        subject = (c.get("subject") or "").strip()
        rating = c.get("rating")
        if subject and rating and subject in dna.subject_weight:
            dna.confidence_per_subject[subject] = int(rating)
            changes.append(f"updated confidence for {subject}")

    new_goals = [g for g in (parsed.get("goals") or []) if g not in dna.goals]
    if new_goals:
        dna.goals.extend(new_goals)
        changes.append("noted your goals")

    chronotype = parsed.get("chronotype")
    if chronotype and chronotype != dna.chronotype:
        dna.chronotype = chronotype
        if chronotype == "early_bird":
            dna.best_study_windows = ["morning", "early_afternoon"]
        elif chronotype == "night_owl":
            dna.best_study_windows = ["evening", "late_night"]
        changes.append("updated when you study best")

    distraction = parsed.get("distraction")
    if distraction:
        if "phone" in distraction.lower() and "phone_distraction" not in dna.risk_factors:
            dna.risk_factors.append("phone_distraction")
        dna.distraction_profile["primary_trigger"] = distraction
        changes.append("noted a distraction")

    if parsed.get("struggle_note"):
        changes.append(parsed["struggle_note"])

    # Handle new study habit fields
    study_duration = parsed.get("study_duration")
    if study_duration:
        dna.study_duration = int(study_duration)
        changes.append("noted your typical study duration")

    study_frequency = parsed.get("study_frequency")
    if study_frequency:
        dna.study_frequency = study_frequency
        changes.append("noted your study frequency")

    recent_session_quality = parsed.get("recent_session_quality")
    if recent_session_quality:
        dna.recent_session_quality = recent_session_quality
        changes.append("noted how your recent sessions have been going")

    if changes:
        dna.record_change(
            change="chat update: " + "; ".join(changes),
            reason="student shared this in a conversation with the coach",
        )

    # Check if we have enough information to generate a plan
    # Only require subjects - goals are optional since they're hard to extract without LLM
    ready_for_plan = len(dna.subject_weight) > 0

    reply = parsed.get("reply") or _fallback_reply(changes)
    return {"reply": reply, "changes": changes, "used_llm": used_llm, "ready_for_plan": ready_for_plan}


def _fallback_reply(changes: List[str]) -> str:
    if changes:
        return (
            "I've noted that " + ", ".join(changes) + ". "
            "What are your main academic goals right now? I'd love to help you create a plan to achieve them."
        )
    return (
        "I'd love to help you succeed! What are your main academic goals right now? "
        "Are you preparing for a specific exam, trying to improve your grades, or working toward something else?"
    )
