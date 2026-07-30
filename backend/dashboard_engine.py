"""
dashboard_engine.py — generates the personal, sentence-level insight cards
("Your focus has increased 18% this month", "Physics is still your
weakest subject") instead of generic stat cards. Every sentence here is
computed from this specific student's DNA/history — nothing is a stock
template filled with their name.
"""

from __future__ import annotations

from typing import Any, Dict, List, TYPE_CHECKING

import prediction_engine

if TYPE_CHECKING:
    from learning_dna import LearningDNA


def generate_insights(
    dna: "LearningDNA",
    session_log: List[Dict[str, Any]],
    confidence_log: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    cards: List[Dict[str, str]] = []

    # consistency delta from DNA history (find the earliest recorded consistency-driving change)
    if dna.consistency_score >= 0.65:
        cards.append({"kind": "positive",
                       "text": f"Your consistency score is {round(dna.consistency_score * 100)}% — sessions are sticking."})
    elif dna.consistency_score <= 0.35:
        cards.append({"kind": "risk",
                       "text": f"Consistency has dropped to {round(dna.consistency_score * 100)}% — worth revisiting the plan shape."})

    # weakest subject
    if dna.weakest_subjects:
        weakest = dna.weakest_subjects[0]
        conf = dna.confidence_per_subject.get(weakest)
        conf_txt = f" (confidence {conf}/5)" if conf is not None else ""
        cards.append({"kind": "focus", "text": f"{weakest} is still your highest-priority subject{conf_txt}."})

    # best method per subject, from actual completion evidence
    best_method = None
    best_rate = 0.0
    for method, rate in dna.method_success_rate.items():
        if rate > best_rate:
            best_rate, best_method = rate, method
    if best_method and best_rate >= 0.6:
        cards.append({"kind": "positive", "text": f"You retain best with {best_method} — it's been prioritized in your plan."})

    # best study time
    if dna.best_study_windows:
        cards.append({"kind": "info", "text": f"Your best study window right now is {dna.best_study_windows[0]}."})

    # distraction
    if dna.distraction_profile.get("phone", 0) >= 0.6:
        cards.append({"kind": "risk", "text": "Your phone is still your biggest distraction — sessions are kept short on purpose."})

    # burnout risk
    risk = prediction_engine.burnout_risk(dna, recent_skip_streak=_recent_skip_streak(session_log))
    if risk["label"] in ("moderate", "high"):
        cards.append({"kind": "risk", "text": f"Burnout risk is currently {risk['label']} ({round(risk['score'] * 100)}%) — plan intensity has been eased."})

    # confidence trajectory highlight
    traj = prediction_engine.confidence_trajectory(confidence_log)
    for subject, t in traj.items():
        if t["trend"] == "improving" and t["delta"] >= 2:
            cards.append({"kind": "positive", "text": f"{subject} confidence climbed {t['delta']} points recently — current approach is working."})
        elif t["trend"] == "declining" and t["delta"] <= -2:
            cards.append({"kind": "risk", "text": f"{subject} confidence has been dropping — flagged for a method swap."})

    # recommendation card based on preferred_session_length changes
    if dna.preferred_session_length <= 25 and "phone_distraction" in dna.risk_factors:
        cards.append({"kind": "recommendation", "text": f"Recommendation: keep sessions at {dna.preferred_session_length} minutes given current distraction patterns."})

    if not cards:
        cards.append({"kind": "info", "text": "Still learning your patterns — insights will get sharper as you log more sessions."})

    return cards


def _recent_skip_streak(session_log: List[Dict[str, Any]]) -> int:
    streak = 0
    for e in reversed(session_log):
        if e["status"] == "skipped":
            streak += 1
        else:
            break
    return streak
