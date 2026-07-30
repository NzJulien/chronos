"""
adaptive_engine.py — this is what makes the DNA a living object instead of
a one-time onboarding summary. Every logged session outcome is a chance to
nudge the DNA; every 3+ repeat of a failure pattern is a chance to change
it outright. Nothing here regenerates a plan from scratch by template —
it mutates the existing DNA in small, explained steps, and plan_engine
reads the result.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, TYPE_CHECKING

import failure_engine

if TYPE_CHECKING:
    from learning_dna import LearningDNA


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def on_session_completed(dna: "LearningDNA", subject: str, method: str, time_slot: str) -> None:
    """Small positive reinforcement: this method/time worked for this
    subject, so weight it up slightly."""
    prior = dna.method_success_rate.get(method, 0.5)
    dna.method_success_rate[method] = round(_clamp(prior * 0.8 + 1.0 * 0.2), 3)

    # succeeding consistently in a slot nudges best_study_windows toward it
    # for demanding subjects (only once we have some signal, not on one data point)
    if dna.subject_weight.get(subject, 0) >= 0.5 and time_slot not in dna.best_study_windows:
        dna.best_study_windows.append(time_slot)
        dna.record_change(
            change=f"added '{time_slot}' to best study windows",
            reason=f"repeated success completing demanding subject '{subject}' in that slot",
        )

    # consistency score ticks up slowly with completions
    dna.consistency_score = round(_clamp(dna.consistency_score + 0.02), 3)
    dna.burnout_risk = round(_clamp(dna.burnout_risk - 0.01), 3)


def on_session_skipped(dna: "LearningDNA", subject: str, reason: str, method: str, repeat_count: int) -> Dict[str, Any]:
    """Apply the small per-event nudge and return the diagnosis so the
    caller (main.py) can hand it to the student as an explanation."""
    diagnosis = failure_engine.diagnose(reason, subject, dna, repeat_count=repeat_count)

    if method:
        prior = dna.method_success_rate.get(method, 0.5)
        dna.method_success_rate[method] = round(_clamp(prior * 0.8 + 0.0 * 0.2), 3)

    dna.consistency_score = round(_clamp(dna.consistency_score - 0.03), 3)
    dna.burnout_risk = round(_clamp(dna.burnout_risk + 0.02), 3)

    # single-event reactive changes (today's reflow), independent of the
    # bigger 3+ pattern escalation handled in apply_pattern_findings
    if diagnosis["cause"] == "attention_leak":
        dna.preferred_session_length = max(15, dna.preferred_session_length - 5)
    elif diagnosis["cause"] == "unrealistic_session_length":
        dna.preferred_session_length = max(15, dna.preferred_session_length - 5)
    elif diagnosis["cause"] == "cognitive_overload":
        dna.preferred_session_length = max(15, dna.preferred_session_length - 5)

    return diagnosis


def apply_pattern_findings(dna: "LearningDNA", skip_events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Run failure_engine.diagnose_pattern over recent skip history and
    make the *permanent* DNA changes it calls for (not just today's
    reflow). Returns the findings so the caller can surface them as
    explained notifications. This is what 'if patterns emerge,
    automatically modify the Learning DNA' means concretely."""
    findings = failure_engine.diagnose_pattern(skip_events, dna)

    for finding in findings:
        diag = finding["diagnosis"]
        if finding["pattern"] == "subject_avoidance":
            subject = finding["subject"]
            dna.subject_weight[subject] = round(_clamp(dna.subject_weight.get(subject, 0.5) + 0.15), 3)
            if subject not in dna.weakest_subjects:
                dna.weakest_subjects.append(subject)
            dna.weakest_subjects = sorted(
                dna.subject_weight, key=lambda s: dna.subject_weight[s], reverse=True
            )[:3]
            # push this subject's preferred method away from whatever's been failing
            current = dna.preferred_methods[0] if dna.preferred_methods else None
            if current and current not in dna.avoided_methods:
                dna.avoided_methods.append(current)
            dna.record_change(
                change=f"increased scheduling priority for '{subject}', flagged current method as avoided",
                reason=diag["why_failed"],
            )
        elif finding["pattern"] == "time_slot_failure":
            slot = finding["time_slot"]
            if slot in dna.best_study_windows:
                dna.best_study_windows.remove(slot)
                dna.record_change(
                    change=f"removed '{slot}' from best study windows",
                    reason=diag["why_failed"],
                )
        elif finding["pattern"].startswith("repeated_"):
            reason = finding["pattern"].replace("repeated_", "")
            if reason == "distracted" and "phone_distraction" not in dna.risk_factors:
                dna.risk_factors.append("phone_distraction")
                dna.preferred_session_length = max(15, dna.preferred_session_length - 5)
                dna.record_change(
                    change="reduced preferred session length and flagged phone distraction as a standing risk factor",
                    reason=diag["why_failed"],
                )
            elif reason == "overwhelmed" and dna.cognitive_load_tolerance > 0.2:
                dna.cognitive_load_tolerance = round(_clamp(dna.cognitive_load_tolerance - 0.15), 3)
                dna.record_change(
                    change="lowered cognitive load tolerance estimate",
                    reason=diag["why_failed"],
                )

    return findings


def on_confidence_logged(dna: "LearningDNA", subject: str, rating: int, prior_ratings: List[int]) -> None:
    """Low, sustained self-rated confidence increases a subject's
    scheduling weight; high sustained confidence frees up time elsewhere."""
    dna.confidence_per_subject[subject] = rating
    if len(prior_ratings) >= 2 and all(r <= 2 for r in prior_ratings[-2:]) and rating <= 2:
        dna.subject_weight[subject] = round(_clamp(dna.subject_weight.get(subject, 0.5) + 0.1), 3)
        if subject not in dna.weakest_subjects:
            dna.weakest_subjects.append(subject)
        dna.weakest_subjects = sorted(
            dna.subject_weight, key=lambda s: dna.subject_weight[s], reverse=True
        )[:3]
        dna.record_change(
            change=f"increased scheduling weight for '{subject}'",
            reason=f"confidence has stayed low ({rating}/5) across the last several check-ins",
        )
    elif len(prior_ratings) >= 2 and all(r >= 4 for r in prior_ratings[-2:]) and rating >= 4:
        dna.subject_weight[subject] = round(_clamp(dna.subject_weight.get(subject, 0.5) - 0.1, 0.05), 3)
        dna.record_change(
            change=f"reduced scheduling weight for '{subject}'",
            reason=f"confidence has stayed high ({rating}/5) across the last several check-ins",
        )
