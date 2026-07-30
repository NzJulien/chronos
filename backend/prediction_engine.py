"""
prediction_engine.py — lightweight, explainable heuristic forecasts driven
by DNA + logged history. Deliberately not a black-box model: every number
here is a transparent weighted combination of signals already visible in
the DNA/logs, so the dashboard can say *why* a prediction is what it is.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from learning_dna import LearningDNA


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def burnout_risk(dna: "LearningDNA", recent_skip_streak: int) -> Dict[str, Any]:
    score = _clamp(dna.burnout_risk + recent_skip_streak * 0.05)
    if score >= 0.7:
        label = "high"
    elif score >= 0.4:
        label = "moderate"
    else:
        label = "low"
    return {"score": round(score, 2), "label": label}


def skip_likelihood_tomorrow(dna: "LearningDNA", session_log: List[Dict[str, Any]]) -> Dict[str, Any]:
    recent = session_log[-10:]
    if not recent:
        base = 1 - dna.consistency_score
    else:
        skip_rate = sum(1 for e in recent if e["status"] == "skipped") / len(recent)
        base = 0.5 * skip_rate + 0.5 * (1 - dna.consistency_score)
    score = _clamp(base)
    return {"score": round(score, 2), "label": "high" if score >= 0.6 else "moderate" if score >= 0.35 else "low"}


def confidence_trajectory(confidence_log: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_subject: Dict[str, List[int]] = {}
    for e in confidence_log:
        by_subject.setdefault(e["subject"], []).append(e["rating"])

    out = {}
    for subject, ratings in by_subject.items():
        if len(ratings) < 2:
            trend = "insufficient_data"
            delta = 0
        else:
            delta = ratings[-1] - ratings[0]
            trend = "improving" if delta > 0 else "declining" if delta < 0 else "flat"
        out[subject] = {"trend": trend, "delta": delta, "latest": ratings[-1] if ratings else None}
    return out


def subject_mastery(dna: "LearningDNA", session_log: List[Dict[str, Any]], confidence_log: List[Dict[str, Any]]) -> Dict[str, float]:
    """0-1 mastery estimate per subject: confidence + completion rate,
    penalized by current difficulty rating."""
    completions: Dict[str, List[str]] = {}
    for e in session_log:
        completions.setdefault(e["subject"], []).append(e["status"])

    subjects = set(dna.confidence_per_subject) | set(completions)
    out = {}
    for subject in subjects:
        conf = dna.confidence_per_subject.get(subject, 3) / 5
        statuses = completions.get(subject, [])
        completion_rate = (sum(1 for s in statuses if s == "completed") / len(statuses)) if statuses else 0.5
        difficulty_penalty = dna.difficulty_per_subject.get(subject, 5) / 10
        score = _clamp(0.5 * conf + 0.4 * completion_rate - 0.1 * difficulty_penalty + 0.1)
        out[subject] = round(score, 2)
    return out


def exam_readiness(dna: "LearningDNA", subject: str, confidence_log: List[Dict[str, Any]]) -> Dict[str, Any]:
    exam_date_str = dna.exam_dates.get(subject)
    conf_ratings = [e["rating"] for e in confidence_log if e["subject"] == subject]
    latest_conf = conf_ratings[-1] if conf_ratings else dna.confidence_per_subject.get(subject, 3)

    days_left = None
    if exam_date_str:
        try:
            days_left = (date.fromisoformat(exam_date_str) - date.today()).days
        except ValueError:
            days_left = None

    readiness = _clamp(latest_conf / 5)
    if days_left is not None and days_left <= 3 and readiness < 0.6:
        risk = "at_risk"
    elif days_left is not None and days_left <= 7 and readiness < 0.4:
        risk = "at_risk"
    else:
        risk = "on_track"

    return {
        "subject": subject,
        "days_left": days_left,
        "readiness": round(readiness, 2),
        "risk": risk,
    }
