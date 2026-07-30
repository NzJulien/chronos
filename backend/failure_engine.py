"""
failure_engine.py — diagnoses *why* a session actually failed from
whatever the student actually typed, instead of matching a fixed reason
string off a picklist. A stable cause bucket is still produced (adaptive_
engine and plan_engine need something reliable to act on), but it's
reached by classifying free text — a lightweight LLM call when one is
configured, a deterministic keyword fallback otherwise, so this never
blocks or crashes offline. Whichever path classifies it, the explanation
handed back to the student is long-form: what happened, why that
undermines learning (grounded in real study-science reasoning), and
specifically why the replacement approach fixes it — not a one-line
platitude.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import ai_client

if TYPE_CHECKING:
    from learning_dna import LearningDNA

# Underlying cause taxonomy. `keywords` drives the offline fallback
# classifier; `fix` + `rationale` are the deterministic, always-available
# explanation an LLM-authored explanation gets layered on top of (or used
# verbatim with no LLM configured) — so the *fix that actually gets
# applied* is never something a model invented, only how it gets narrated
# to the student is.
CAUSE_TAXONOMY: Dict[str, Dict[str, Any]] = {
    "attention_leak": {
        "keywords": ["phone", "distract", "notification", "social media", "scroll", "instagram",
                     "tiktok", "text message", "whatsapp", "youtube", "snapchat"],
        "fix": "shorter, tightly timeboxed sessions with a harder stop and the phone physically out of reach",
        "rationale": (
            "Long, unstructured blocks give attention more places to leak out of — every extra minute is another "
            "decision point where a phone check can creep in. A visible countdown and a hard stop remove most of "
            "those decision points instead of relying on willpower to resist them, and physically separating "
            "yourself from the phone works because it removes the option rather than asking you to keep declining "
            "it, which tends to be a far more reliable strategy than willpower alone."
        ),
    },
    "low_energy_mistiming": {
        "keywords": ["tired", "sleepy", "exhausted", "no energy", "fatigue", "drained",
                     "couldn't keep my eyes open", "sleep", "yawning"],
        "fix": "move this subject to a higher-energy window and shorten it until then",
        "rationale": (
            "Working memory and sustained attention both track energy level closely — the same material studied "
            "in a low-energy window takes measurably longer to process and sticks less than identical material "
            "studied while alert. Rather than fighting the dip, it's more effective to reschedule demanding work "
            "into whatever window this student's own history shows they're sharpest in, and treat a low-energy "
            "slot as recovery time instead of forcing output out of it."
        ),
    },
    "passive_engagement": {
        "keywords": ["boring", "bored", "zoned out", "not interesting", "dull", "uninteresting",
                     "couldn't focus", "mind wandered"],
        "fix": "switch to active recall instead of re-reading or re-watching",
        "rationale": (
            "Passive review — re-reading a chapter, re-watching a lecture — creates a feeling of familiarity "
            "that's easy to mistake for actual retention, and that familiarity is exactly what makes it feel "
            "boring: nothing new is being asked of the brain. Retrieval-based methods force real engagement "
            "because they require producing the answer rather than recognizing it, which is both more effective "
            "for long-term memory and, in practice, harder to disengage from because there's an active task to "
            "complete."
        ),
    },
    "unrealistic_session_length": {
        "keywords": ["ran out of time", "no time", "too long", "too busy", "didn't have time",
                     "schedule", "packed day", "had to leave"],
        "fix": "shorten the remaining sessions to something that actually fits the day",
        "rationale": (
            "A plan that doesn't fit the actual shape of the day gets skipped wholesale, not partially completed "
            "— so a shorter, realistic session that actually happens beats a longer, ideal one that gets "
            "abandoned every time. The fix here isn't more willpower, it's a plan-length problem, and the "
            "correction is to resize the remaining blocks around the time genuinely left rather than the time "
            "that was originally hoped for."
        ),
    },
    "cognitive_overload": {
        "keywords": ["overwhelmed", "too much", "too dense", "couldn't process", "lost",
                     "confusing amount", "everything at once", "too complicated"],
        "fix": "chunk the remaining material into smaller pieces with a clear finish line",
        "rationale": (
            "Working memory has a hard capacity limit at any one time, and dense, unchunked material blows past "
            "that limit before any of it has a real chance to consolidate. Breaking it into smaller pieces — each "
            "with a visible finish line — keeps every individual piece inside that capacity, and finishing a "
            "piece gives a completion signal the brain uses to actually file the material away instead of "
            "holding it all in an overloaded working-memory buffer."
        ),
    },
    "motivation_collapse": {
        "keywords": ["don't care", "pointless", "why bother", "not motivated", "gave up",
                     "lost interest", "no point", "what's the point"],
        "fix": "shrink the next session to something trivially completable and reconnect it to the stated goal",
        "rationale": (
            "Motivation collapse is usually not a character problem, it's a feedback-loop problem — effort "
            "stopped visibly producing results, so the brain stopped valuing the effort. The fix is to "
            "reintroduce a short, guaranteed win (a session small enough to finish easily) and explicitly tie it "
            "back to the goal stated at onboarding, which restores the effort-to-payoff link that's currently "
            "broken."
        ),
    },
    "external_disruption": {
        "keywords": ["family", "emergency", "sick", "friend", "roommate", "noise", "interrupted",
                     "power", "internet", "wifi", "work shift", "brother", "sister", "parents", "mom", "dad"],
        "fix": "treat this as a one-off and keep the rest of the plan as-is",
        "rationale": (
            "Not every skip is a signal about the plan itself — sometimes life genuinely got in the way, and "
            "over-correcting a plan that's actually working in response to a one-off external event just adds "
            "churn without fixing anything real. This still gets logged so a genuine pattern can be caught if it "
            "recurs, but no structural change gets applied on a single occurrence."
        ),
    },
    "unclassified": {
        "keywords": [],
        "fix": "lighten the remaining load and keep an eye on what keeps causing this",
        "rationale": (
            "This didn't cleanly match a known failure pattern, which is worth taking at face value rather than "
            "forcing it into the wrong bucket — the safest move is a light, low-risk adjustment now, while the "
            "raw explanation stays on file so a real pattern can still be caught if it repeats."
        ),
    },
}


def classify(reason_text: str) -> str:
    """Deterministic keyword classification — always available, no
    network required. Used directly when there's no LLM configured, and
    used by diagnose_pattern() for consistent bucketing either way
    (pattern detection needs a stable key, not prose an LLM might phrase
    differently call to call)."""
    text = (reason_text or "").lower()
    best_cause, best_score = "unclassified", 0
    for cause, info in CAUSE_TAXONOMY.items():
        score = sum(1 for kw in info["keywords"] if kw in text)
        if score > best_score:
            best_cause, best_score = cause, score
    return best_cause


def count_matching_cause(reason_text: str, skip_events: List[Dict[str, Any]]) -> int:
    """How many prior skip events (any subject) classify to the same
    underlying cause as this one, free text and all. Replaces the old
    exact-string repeat count now that reasons aren't picked off a fixed
    list — free text almost never repeats verbatim, but the underlying
    cause does."""
    cause = classify(reason_text)
    return sum(1 for e in skip_events if e.get("reason") and classify(e["reason"]) == cause)


def _llm_explanation(reason_text: str, subject: Optional[str], cause: str, fix: str,
                      repeat_count: int) -> Optional[Dict[str, str]]:
    subj = subject or "this subject"
    result = ai_client.ask_json(
        "You are a study-science coach writing a diagnosis for a student who just skipped a study session. "
        "You are given the underlying cause category and the fix that has already been decided for them — do "
        "not invent a different fix. Write two long-form fields, each 3-5 full sentences, warm but direct, "
        "grounded in real study-science reasoning (working memory, spaced repetition, retrieval practice, "
        "attention, motivation), and specific to what the student actually typed. Return ONLY JSON of the shape "
        "{\"why_failed\": \"...\", \"why_better\": \"...\"}.",
        f"Student's own words for why they skipped: \"{reason_text}\"\n"
        f"Subject: {subj}\nUnderlying cause category: {cause}\nDecided fix: {fix}\n"
        f"This exact underlying cause has now happened {repeat_count} time(s) recently.",
    )
    if result and result.get("why_failed") and result.get("why_better"):
        return {"why_failed": str(result["why_failed"]), "why_better": str(result["why_better"])}
    return None


def diagnose(reason_text: str, subject: Optional[str], dna: "LearningDNA", repeat_count: int = 0) -> Dict[str, Any]:
    """Returns a structured, long-form diagnosis from whatever the student
    actually typed. cause/fix always come from the deterministic taxonomy
    (so plan_engine/adaptive_engine act on a stable value); why_failed/
    why_better are long-form, and personalized to the student's own words
    when an LLM is configured, or the taxonomy's rationale text otherwise."""
    reason_text = reason_text or ""
    cause = classify(reason_text)
    info = CAUSE_TAXONOMY[cause]
    subj = subject or "that subject"

    llm = _llm_explanation(reason_text, subject, cause, info["fix"], repeat_count)
    if llm:
        why_failed, why_better = llm["why_failed"], llm["why_better"]
    else:
        said = f"You said: \"{reason_text.strip()}\" about {subj}. " if reason_text.strip() else f"About {subj}: "
        why_failed = f"{said}That points to {cause.replace('_', ' ')}. {info['rationale']}"
        why_better = (
            f"Switching to {info['fix']} directly targets that — it's not a generic tweak, it's aimed "
            f"specifically at what just went wrong."
        )

    escalate = repeat_count >= 3
    return {
        "cause": cause,
        "fix": info["fix"],
        "student_said": reason_text,
        "why_failed": why_failed,
        "why_better": why_better,
        "escalate_to_dna_change": escalate,
    }


def diagnose_pattern(skip_events: List[Dict[str, Any]], dna: "LearningDNA") -> List[Dict[str, Any]]:
    """Scan free-text skip reasons for recurring underlying *causes* (not
    recurring exact strings — free text will almost never repeat
    verbatim) worth a permanent DNA change, plus subject/time-slot
    patterns which are already structured fields and don't need
    classification."""
    findings: List[Dict[str, Any]] = []

    causes = [classify(e["reason"]) for e in skip_events if e.get("reason")]
    cause_counts = Counter(causes)
    for cause, count in cause_counts.items():
        if count >= 3 and cause != "unclassified":
            sample = next(
                (e["reason"] for e in reversed(skip_events) if e.get("reason") and classify(e["reason"]) == cause),
                "",
            )
            findings.append({
                "pattern": f"repeated_{cause}",
                "count": count,
                "diagnosis": diagnose(sample, None, dna, repeat_count=count),
            })

    subject_counts = Counter(e["subject"] for e in skip_events if e.get("subject"))
    for subject, count in subject_counts.items():
        if count >= 3:
            findings.append({
                "pattern": "subject_avoidance",
                "subject": subject,
                "count": count,
                "diagnosis": {
                    "cause": "subject_avoidance",
                    "fix": f"shrink {subject} sessions, switch method, and move it earlier in the day",
                    "why_failed": (
                        f"{subject} has been skipped {count} times now, across different stated reasons — when "
                        "the same subject keeps getting skipped regardless of the excuse, the excuse usually "
                        "isn't the real story. The subject itself has become something to avoid, which is often "
                        "a sign the current session shape, method, or time slot has stopped matching how this "
                        "student actually engages with it, rather than a run of bad luck."
                    ),
                    "why_better": (
                        "Earlier placement uses higher willpower and energy reserves before the day wears them "
                        "down, and swapping the method breaks the learned association between this specific "
                        "subject and disengagement — repeating the same failing approach is often exactly what "
                        "turns a merely hard subject into an actively avoided one."
                    ),
                    "escalate_to_dna_change": True,
                },
            })

    time_slot_counts = Counter(e["time_slot"] for e in skip_events if e.get("time_slot"))
    for slot, count in time_slot_counts.items():
        if count >= 3:
            findings.append({
                "pattern": "time_slot_failure",
                "time_slot": slot,
                "count": count,
                "diagnosis": {
                    "cause": "chronotype_mismatch",
                    "fix": f"stop scheduling demanding work in the {slot} slot",
                    "why_failed": (
                        f"Sessions placed in the {slot} slot have been skipped {count} times now, regardless of "
                        "which subject was scheduled there — that consistency across different subjects is a "
                        "strong signal this window doesn't match this student's actual energy curve, not that "
                        "any one subject or excuse is the real problem."
                    ),
                    "why_better": (
                        "Chronotype-aligned scheduling puts demanding work where energy and attention are "
                        "genuinely available instead of where the calendar happened to have space, which is a "
                        "meaningfully better predictor of whether a session actually gets completed at all."
                    ),
                    "escalate_to_dna_change": True,
                },
            })

    return findings
