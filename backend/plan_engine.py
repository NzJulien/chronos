"""
plan_engine.py — replaces the old "same 6-block template for everyone"
generator. Every block's subject selection, ordering, method, and length
comes from the student's current LearningDNA. Two students with different
DNA get structurally different plans (see docstring examples below) —
not the same shape with different labels.

  DNA: low attention span, phone risk_factor, exam soon, early_bird
    -> several short (~20min) blocks, Pomodoro-flavored ordering,
       hard/exam subject placed in best_study_windows[0]

  DNA: high focus_span, night_owl, low subject_weight everywhere (nothing urgent)
    -> fewer, longer (60-90min) deep-work-shaped blocks, placed in evening
"""

from __future__ import annotations

from typing import Any, Dict, List, TYPE_CHECKING

import method_kb

if TYPE_CHECKING:
    from learning_dna import LearningDNA


def _session_length_for(dna: "LearningDNA", subject: str) -> int:
    # Use study_duration from conversation if available, otherwise use preferred_session_length
    base = dna.study_duration if hasattr(dna, 'study_duration') and dna.study_duration > 0 else dna.preferred_session_length
    weight = dna.subject_weight.get(subject, 0.3)
    # heavier-weighted (harder/less confident/exam-soon) subjects get a
    # slightly longer block, capped by focus span and cognitive load room
    length = base + round(15 * weight)
    if "phone_distraction" in dna.risk_factors:
        length = min(length, 30)
    if dna.cognitive_load_tolerance < 0.35:
        length = min(length, 25)
    return max(15, min(length, 90))


def _ordered_subjects(dna: "LearningDNA", slots: int) -> List[str]:
    """Higher subject_weight = scheduled more often and earlier within a
    student's best window. Falls back evenly if no weights are set."""
    if not dna.subject_weight:
        return []
    ranked = sorted(dna.subject_weight, key=lambda s: dna.subject_weight[s], reverse=True)
    out: List[str] = []
    i = 0
    while len(out) < slots and ranked:
        out.append(ranked[i % len(ranked)])
        i += 1
    return out[:slots]


def generate_plan(dna: "LearningDNA", energy_now: float = 0.6) -> List[Dict[str, Any]]:
    """Pure-DNA plan generation. No subject list, block count, or method
    is hardcoded — everything is read off `dna`."""
    weighted_subjects = list(dna.subject_weight.keys())
    if not weighted_subjects:
        # brand new DNA with no subjects yet — nothing to schedule
        return []

    # number of blocks scales with study frequency from conversation
    study_freq = getattr(dna, 'study_frequency', 'daily')
    if study_freq == 'daily':
        base_blocks = 6
    elif study_freq == 'few_times_week':
        base_blocks = 4
    elif study_freq == 'weekly':
        base_blocks = 3
    else:
        base_blocks = 4
    
    # Adjust based on cognitive load
    max_blocks = base_blocks if dna.cognitive_load_tolerance < 0.35 else base_blocks + 2 if dna.cognitive_load_tolerance < 0.7 else base_blocks + 4
    slots = min(max_blocks, max(2, len(weighted_subjects)))
    subjects = _ordered_subjects(dna, slots)

    windows = dna.best_study_windows or ["morning"]
    blocks: List[Dict[str, Any]] = []
    for i, subject in enumerate(subjects):
        # Check if student has pinned a method for this subject
        pinned_method = dna.pinned_methods.get(subject)
        if pinned_method:
            method = pinned_method
            reason = f"You pinned {method} for this subject"
        else:
            methods = method_kb.recommend(dna, subject, k=1, energy_now=energy_now)
            method = methods[0]["name"] if methods else "Active recall / retrieval practice"
            reason = _why_this_block(dna, subject, method, windows[min(i, len(windows) - 1)])
        
        window = windows[min(i, len(windows) - 1)]
        length = _session_length_for(dna, subject)
        
        # Adjust method based on recent session quality (only if not pinned)
        if not pinned_method:
            recent_quality = getattr(dna, 'recent_session_quality', 'neutral')
            if recent_quality == 'poor' and 'recall' not in method.lower():
                method = "Active recall / retrieval practice"
                reason = _why_this_block(dna, subject, method, window)
            elif recent_quality == 'excellent' and 'spaced' not in method.lower():
                method = "Spaced repetition"
                reason = _why_this_block(dna, subject, method, window)
        
        blocks.append({
            "index": i,
            "subject": subject,
            "method": method,
            "time_slot": window,
            "duration_minutes": length,
            "reason": reason,
        })
    return blocks


def _why_this_block(dna: "LearningDNA", subject: str, method: str, window: str) -> str:
    weight = dna.subject_weight.get(subject, 0.3)
    conf = dna.confidence_per_subject.get(subject, None)
    bits = []
    if weight >= 0.6:
        bits.append(f"{subject} is currently one of your highest-priority subjects")
    if conf is not None and conf <= 2:
        bits.append(f"confidence is still low ({conf}/5)")
    bits.append(f"{method} was the best fit for how you currently focus and learn")
    bits.append(f"placed in your {window} window based on your energy pattern")
    return "; ".join(bits)


def reflow_plan(dna: "LearningDNA", current_plan: List[Dict[str, Any]], missed_index: int, diagnosis: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Regenerate the remainder of today's plan after a skip, honoring the
    freshly-nudged DNA (adaptive_engine already mutated it) rather than
    patching the old plan in place."""
    remaining_subjects = [b["subject"] for b in current_plan[missed_index + 1:]] or [current_plan[missed_index]["subject"]]
    new_blocks = []
    windows = dna.best_study_windows or ["afternoon"]
    for i, subject in enumerate(remaining_subjects):
        methods = method_kb.recommend(dna, subject, k=1)
        method = methods[0]["name"] if methods else "Active recall / retrieval practice"
        length = _session_length_for(dna, subject)
        new_blocks.append({
            "index": missed_index + 1 + i,
            "subject": subject,
            "method": method,
            "time_slot": windows[min(i, len(windows) - 1)],
            "duration_minutes": length,
            "reason": diagnosis.get("why_better", _why_this_block(dna, subject, method, windows[0])),
        })
    return current_plan[:missed_index + 1] + new_blocks
