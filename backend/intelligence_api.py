"""
intelligence_api.py — the new CHRONOS intelligence layer, mounted onto the
existing FastAPI app as a router (see main.py: `app.include_router(intelligence_api.router)`).

Why a separate router instead of editing every existing endpoint in place:
the old profile-based endpoints (/profile, /generate-plan, /reflow) still
work for anyone mid-session on the old flow, and nothing about this file
depends on them. Once onboarding-v2 has run for a student, storage holds a
`learning_dna` row and every endpoint below reads/writes *that* — the
static StudentProfile model, the fixed subject list, and the hardcoded
6-block-a-day shape are gone from this path entirely.

Endpoints:
  POST /onboarding/start           — begin (or restart) the adaptive conversation
  GET  /onboarding/next            — get the next question to ask
  POST /onboarding/answer          — submit an answer, get the next question (or completion)
  GET  /onboarding/status          — progress + whether DNA has been generated yet
  GET  /learning-dna               — the current Learning DNA object
  POST /learning-dna/evolve        — internal/manual trigger to re-scan history for pattern-based DNA changes
  POST /subjects/add               — add a course any time, typed as free text ("Organic Chem, exam Aug 5th")
  GET  /subjects                   — list courses currently in the Learning DNA
  POST /plan/generate              — build today's plan purely from Learning DNA
  POST /plan/reflow                — diagnose a missed session and regenerate the remainder, evolving DNA
  POST /session/log-v2             — log a completed/skipped session against Learning DNA (mirrors /session/log
                                      but also runs adaptive_engine)
  POST /confidence-v2              — log confidence against Learning DNA (mirrors /confidence + adaptive_engine)
  GET  /dashboard/insights         — personalized natural-language insight cards
  GET  /predictions                — burnout risk, skip likelihood, mastery, confidence trajectory, exam readiness
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Header, Depends
from pydantic import BaseModel

import storage
import onboarding_engine
import learning_dna as dna_module
import adaptive_engine
import failure_engine
import plan_engine
import prediction_engine
import dashboard_engine
import main

router = APIRouter()

get_current_user_id = main.get_current_user_id

def _load_dna(user_id: str = storage.DEFAULT_USER) -> dna_module.LearningDNA:
    data = storage.get_learning_dna(user_id)
    if not data:
        raise HTTPException(status_code=404, detail="No Learning DNA yet — complete /onboarding/* first.")
    return dna_module.LearningDNA.from_dict(data)


def _save_dna(dna: dna_module.LearningDNA, user_id: str = storage.DEFAULT_USER) -> None:
    storage.save_learning_dna(dna.to_dict(), user_id)


# ---------------------------------------------------------------------------
# Adaptive onboarding
# ---------------------------------------------------------------------------
@router.post("/onboarding/start")
async def onboarding_start(user_id: str = Depends(get_current_user_id)):
    state = onboarding_engine.new_state()
    storage.save_onboarding_state(state, user_id)
    q = onboarding_engine.next_question(state)
    return {"question": q, "progress": onboarding_engine.progress(state)}


@router.get("/onboarding/next")
async def onboarding_next(user_id: str = Depends(get_current_user_id)):
    state = storage.get_onboarding_state(user_id)
    if not state:
        raise HTTPException(status_code=404, detail="No onboarding in progress — POST /onboarding/start first.")
    q = onboarding_engine.next_question(state)
    return {"question": q, "progress": onboarding_engine.progress(state), "completed": state["completed"]}


class OnboardingAnswerRequest(BaseModel):
    question_id: str
    value: Any


@router.post("/onboarding/answer")
async def onboarding_answer(request: OnboardingAnswerRequest, user_id: str = Depends(get_current_user_id)):
    state = storage.get_onboarding_state(user_id)
    if not state:
        raise HTTPException(status_code=404, detail="No onboarding in progress — POST /onboarding/start first.")

    state = onboarding_engine.submit_answer(state, request.question_id, request.value)
    storage.save_onboarding_state(state, user_id)

    if state["completed"]:
        dna = dna_module.build_from_onboarding(state["answers"])
        dna.user_id = user_id
        _save_dna(dna, user_id)
        storage.add_timeline_event("dna_generated", "Learning DNA generated from onboarding", user_id)
        return {
            "completed": True,
            "learning_dna": dna.to_dict(),
            "progress": {"percent": 100},
        }

    q = onboarding_engine.next_question(state)
    return {"completed": False, "question": q, "progress": onboarding_engine.progress(state)}


@router.get("/onboarding/status")
async def onboarding_status(user_id: str = Depends(get_current_user_id)):
    state = storage.get_onboarding_state(user_id)
    has_dna = storage.get_learning_dna(user_id) is not None
    return {
        "in_progress": bool(state and not state["completed"]),
        "completed": bool(state and state["completed"]),
        "learning_dna_ready": has_dna,
        "progress": onboarding_engine.progress(state) if state else {"percent": 0},
    }


# ---------------------------------------------------------------------------
# Learning DNA
# ---------------------------------------------------------------------------
@router.get("/learning-dna")
async def get_learning_dna(user_id: str = Depends(get_current_user_id)):
    dna = _load_dna(user_id)
    return {"learning_dna": dna.to_dict()}


@router.post("/learning-dna/evolve")
async def evolve_learning_dna(user_id: str = Depends(get_current_user_id)):
    """Re-scans recent session history for 3+ occurrence patterns and
    applies any permanent DNA changes they call for. Also called
    automatically from /plan/reflow and /session/log-v2 — exposed here so
    the frontend can trigger an explicit 'CHRONOS, re-check my patterns'
    action (mirrors the old /check-patterns behavior, DNA-driven)."""
    dna = _load_dna(user_id)
    skip_events = [e for e in storage.get_session_log(user_id) if e["status"] == "skipped"]
    findings = adaptive_engine.apply_pattern_findings(dna, skip_events[-30:])
    _save_dna(dna, user_id)
    for f in findings:
        msg = f["diagnosis"]["why_failed"] + " " + f["diagnosis"]["why_better"]
        storage.add_notification(msg, kind="dna_evolution", user_id=user_id)
        storage.add_timeline_event("dna_evolution", msg, user_id)
    return {"findings": findings, "learning_dna": dna.to_dict()}


@router.get("/methods/for-subject-v2/{subject}")
async def methods_for_subject_dna(subject: str, k: int = 3, user_id: str = Depends(get_current_user_id)):
    """DNA-based method recommendations for a subject, using method_kb.recommend()
    instead of static keyword matching. This is the v2 endpoint that should be
    used by the Methods page."""
    import method_kb
    dna = _load_dna(user_id)
    methods = method_kb.recommend(dna, subject, k=k, energy_now=0.5)
    return {"subject": subject, "recommended": [m["name"] for m in methods]}


@router.get("/methods/current/{subject}")
async def current_method_for_subject(subject: str, user_id: str = Depends(get_current_user_id)):
    """Get the currently scheduled method for a subject from Today's plan,
    along with the reasoning. This shows what method is actually being used
    right now and why, providing the context the Methods page needs."""
    import method_kb
    import plan_engine
    
    dna = _load_dna(user_id)
    
    # Get current plan to find scheduled method for this subject
    plan_data = storage.get_plan(user_id)
    current_plan = plan_data.get("plan", []) if plan_data else []
    
    # Find the block for this subject
    scheduled_block = None
    for block in current_plan:
        if block.get("subject") == subject:
            scheduled_block = block
            break
    
    # If no block found, recommend the best method
    if not scheduled_block:
        methods = method_kb.recommend(dna, subject, k=1, energy_now=0.5)
        top_method = methods[0] if methods else None
        return {
            "subject": subject,
            "current_method": top_method["name"] if top_method else None,
            "reason": "No block scheduled for this subject yet. This is the recommended method based on your Learning DNA.",
            "duration_minutes": top_method.get("time_requirement_minutes") if top_method else None,
            "scheduled": False
        }
    
    # Return the scheduled method with its reasoning
    return {
        "subject": subject,
        "current_method": scheduled_block.get("method"),
        "reason": scheduled_block.get("why") or scheduled_block.get("reason") or "Method selected based on your learning profile",
        "duration_minutes": scheduled_block.get("duration_minutes"),
        "time_slot": scheduled_block.get("time_slot") or scheduled_block.get("time"),
        "scheduled": True
    }


class PinMethodRequest(BaseModel):
    subject: str
    method: str


@router.post("/methods/pin")
async def pin_method(request: PinMethodRequest, user_id: str = Depends(get_current_user_id)):
    """Pin a specific method for a subject. This overrides the automatic
    method selection from method_kb.recommend() for future plan generations."""
    dna = _load_dna(user_id)
    dna.pinned_methods[request.subject] = request.method
    dna.record_change(
        change=f"Pinned {request.method} for {request.subject}",
        reason="Student manually selected this method on the Methods page"
    )
    _save_dna(dna, user_id)
    return {"pinned": True, "subject": request.subject, "method": request.method}


@router.delete("/methods/pin/{subject}")
async def unpin_method(subject: str, user_id: str = Depends(get_current_user_id)):
    """Remove the pinned method for a subject, reverting to automatic
    method selection from method_kb.recommend()."""
    dna = _load_dna(user_id)
    if subject in dna.pinned_methods:
        removed = dna.pinned_methods.pop(subject)
        dna.record_change(
            change=f"Unpinned method for {subject}",
            reason="Student removed manual override, reverting to automatic selection"
        )
        _save_dna(dna, user_id)
        return {"unpinned": True, "subject": subject, "previous_method": removed}
    return {"unpinned": False, "subject": subject}


# ---------------------------------------------------------------------------
# Dynamic course entry — not limited to onboarding
# ---------------------------------------------------------------------------
class AddSubjectRequest(BaseModel):
    text: str  # free text, e.g. "Organic Chemistry, it's brutal, exam Aug 5th"


@router.post("/subjects/add")
async def add_subject_endpoint(request: AddSubjectRequest, user_id: str = Depends(get_current_user_id)):
    data = storage.get_learning_dna(user_id)
    dna = dna_module.LearningDNA.from_dict(data) if data else dna_module.LearningDNA(user_id=user_id)
    name = dna_module.add_subject_from_text(dna, request.text)
    _save_dna(dna, user_id)
    storage.add_timeline_event("subject_added", f"Added course: {name}", user_id)
    return {"added": name, "learning_dna": dna.to_dict()}


@router.get("/subjects")
async def list_subjects(user_id: str = Depends(get_current_user_id)):
    dna = _load_dna(user_id)
    return {"subjects": sorted(dna.subject_weight, key=lambda s: dna.subject_weight[s], reverse=True)}


# ---------------------------------------------------------------------------
# Plan generation — purely DNA-driven
# ---------------------------------------------------------------------------
@router.post("/plan/generate")
async def generate_plan_v2(user_id: str = Depends(get_current_user_id)):
    dna = _load_dna(user_id)
    blocks = plan_engine.generate_plan(dna)
    storage.save_plan(blocks, user_id)
    if not storage.has_timeline_event_today("plan_created", user_id=user_id):
        storage.add_timeline_event("plan_created", "Plan created from Learning DNA", user_id)
    return {"plan": blocks, "source": "learning_dna"}


class ReflowV2Request(BaseModel):
    current_plan: List[Dict[str, Any]]
    missed_index: int
    missed_reason: str


@router.post("/plan/reflow")
async def reflow_plan_v2(request: ReflowV2Request, user_id: str = Depends(get_current_user_id)):
    dna = _load_dna(user_id)
    if not (0 <= request.missed_index < len(request.current_plan)):
        raise HTTPException(status_code=400, detail="missed_index out of range")

    missed_block = request.current_plan[request.missed_index]
    subject = missed_block.get("subject", "Unknown")
    method = missed_block.get("method")

    skip_log = [e for e in storage.get_session_log(user_id) if e["status"] == "skipped"]
    repeat_count = failure_engine.count_matching_cause(request.missed_reason, skip_log) + 1

    diagnosis = adaptive_engine.on_session_skipped(dna, subject, request.missed_reason, method, repeat_count)
    storage.append_session_log(subject, "skipped", request.missed_reason, time_slot=missed_block.get("time_slot"), source=method, user_id=user_id)
    storage.add_timeline_event("missed_session", f"Missed {subject}", user_id)

    new_plan = plan_engine.reflow_plan(dna, request.current_plan, request.missed_index, diagnosis)
    storage.save_plan(new_plan, user_id)
    _save_dna(dna, user_id)

    # 3+ repeats of the same failure escalate to a permanent DNA change,
    # not just today's reflow.
    findings = []
    if diagnosis["escalate_to_dna_change"]:
        skip_events = [e for e in storage.get_session_log(user_id) if e["status"] == "skipped"]
        findings = adaptive_engine.apply_pattern_findings(dna, skip_events[-30:])
        _save_dna(dna, user_id)

    return {
        "plan": new_plan,
        "diagnosis": diagnosis,
        "dna_evolved": bool(findings),
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# Session / confidence logging that feeds the adaptive engine
# ---------------------------------------------------------------------------
class SessionLogV2Request(BaseModel):
    subject: str
    status: str  # "completed" | "skipped"
    reason: Optional[str] = None
    time_slot: Optional[str] = None
    method: Optional[str] = None


@router.post("/session/log-v2")
async def log_session_v2(entry: SessionLogV2Request, user_id: str = Depends(get_current_user_id)):
    dna = _load_dna(user_id)
    record = storage.append_session_log(entry.subject, entry.status, entry.reason, time_slot=entry.time_slot, source=entry.method, user_id=user_id)

    diagnosis = None
    if entry.status == "completed":
        adaptive_engine.on_session_completed(dna, entry.subject, entry.method or "", entry.time_slot or "")
    else:
        skip_log = [e for e in storage.get_session_log(user_id) if e["status"] == "skipped"]
        repeat_count = failure_engine.count_matching_cause(entry.reason or "", skip_log)
        diagnosis = adaptive_engine.on_session_skipped(dna, entry.subject, entry.reason or "", entry.method or "", repeat_count)
        storage.add_timeline_event("missed_session", f"Missed {entry.subject}", user_id)

    _save_dna(dna, user_id)
    return {"logged": record, "diagnosis": diagnosis, "learning_dna_version": dna.version}


class ConfidenceV2Request(BaseModel):
    subject: str
    rating: int


@router.post("/confidence-v2")
async def log_confidence_v2(entry: ConfidenceV2Request, user_id: str = Depends(get_current_user_id)):
    dna = _load_dna(user_id)
    prior_ratings = [e["rating"] for e in storage.get_confidence_log(user_id) if e["subject"] == entry.subject]
    record = storage.append_confidence_log(entry.subject, entry.rating, user_id)
    adaptive_engine.on_confidence_logged(dna, entry.subject, entry.rating, prior_ratings)
    _save_dna(dna, user_id)
    return {"logged": record, "learning_dna_version": dna.version}


# ---------------------------------------------------------------------------
# Dashboard + predictions
# ---------------------------------------------------------------------------
@router.get("/dashboard/insights")
async def dashboard_insights(user_id: str = Depends(get_current_user_id)):
    dna = _load_dna(user_id)
    cards = dashboard_engine.generate_insights(dna, storage.get_session_log(user_id), storage.get_confidence_log(user_id))
    return {"insights": cards, "learning_dna_version": dna.version}


@router.get("/predictions")
async def predictions(user_id: str = Depends(get_current_user_id)):
    dna = _load_dna(user_id)
    session_log = storage.get_session_log(user_id)
    confidence_log = storage.get_confidence_log(user_id)
    streak = storage.get_recent_skip_streak(user_id)

    exam_readiness = [
        prediction_engine.exam_readiness(dna, subject, confidence_log)
        for subject in dna.exam_dates
    ]

    return {
        "burnout_risk": prediction_engine.burnout_risk(dna, streak),
        "skip_likelihood_tomorrow": prediction_engine.skip_likelihood_tomorrow(dna, session_log),
        "confidence_trajectory": prediction_engine.confidence_trajectory(confidence_log),
        "subject_mastery": prediction_engine.subject_mastery(dna, session_log, confidence_log),
        "exam_readiness": exam_readiness,
    }


@router.get("/analytics/method-success")
async def method_success_analytics(user_id: str = Depends(get_current_user_id)):
    """Method success rate per subject, for analytics visualization.
    Returns completion rate by method for each subject based on session logs."""
    session_log = storage.get_session_log(user_id)
    
    # Group sessions by (subject, method) and calculate completion rate
    method_stats = {}  # {(subject, method): {completed: int, total: int}}
    
    for session in session_log:
        subject = session.get("subject")
        method = session.get("source")
        status = session.get("status")
        
        if not subject or not method:
            continue
            
        key = (subject, method)
        if key not in method_stats:
            method_stats[key] = {"completed": 0, "total": 0}
        
        method_stats[key]["total"] += 1
        if status == "completed":
            method_stats[key]["completed"] += 1
    
    # Convert to per-subject structure
    by_subject = {}
    for (subject, method), stats in method_stats.items():
        if subject not in by_subject:
            by_subject[subject] = []
        
        completion_rate = stats["completed"] / stats["total"] if stats["total"] > 0 else 0
        by_subject[subject].append({
            "method": method,
            "completion_rate": completion_rate,
            "total_sessions": stats["total"],
            "completed_sessions": stats["completed"]
        })
    
    # Sort each subject's methods by completion rate
    for subject in by_subject:
        by_subject[subject].sort(key=lambda x: x["completion_rate"], reverse=True)
    
    return {"by_subject": by_subject}
