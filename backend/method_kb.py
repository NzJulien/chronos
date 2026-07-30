"""
method_kb.py — study methods as scored metadata, not a hardcoded
subject -> method lookup table.

Each method carries attributes (attention_requirement, memory_requirement,
concept_vs_practice, energy_level, time_requirement_minutes, best_for /
worst_for tags). recommend() scores every method against the student's
current LearningDNA + the specific subject/situation and returns a ranked
shortlist — this is the seam the redesign asked for: "the AI should
dynamically choose methods," not read them off a fixed subject map.
"""

from __future__ import annotations

from typing import Any, Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from learning_dna import LearningDNA

METHODS_DB: List[Dict[str, Any]] = [
    {
        "name": "Spaced repetition",
        "suits": "Anything you need to retain long-term, especially facts/vocab",
        "solves": "Forgetting material you technically already studied",
        "attention_requirement": 0.3, "memory_requirement": 0.9,
        "concept_vs_practice": "recall", "energy_level": 0.3,
        "time_requirement_minutes": 15, "best_for": ["memory", "reading_speed"],
        "worst_for": ["conceptual_understanding"],
    },
    {
        "name": "Active recall / retrieval practice",
        "suits": "Exam prep, especially recall-heavy subjects",
        "solves": "Passive re-reading that feels like studying but isn't",
        "attention_requirement": 0.6, "memory_requirement": 0.7,
        "concept_vs_practice": "recall", "energy_level": 0.5,
        "time_requirement_minutes": 25, "best_for": ["exam_anxiety", "memory"],
        "worst_for": [],
    },
    {
        "name": "Interleaving",
        "suits": "Subjects with several problem types (e.g. math, chemistry)",
        "solves": "Overfitting to one problem type in a single block",
        "attention_requirement": 0.7, "memory_requirement": 0.4,
        "concept_vs_practice": "practice", "energy_level": 0.6,
        "time_requirement_minutes": 40, "best_for": ["conceptual_understanding"],
        "worst_for": ["low_energy"],
    },
    {
        "name": "Pomodoro / timeboxing",
        "suits": "Students who get distracted or lose track of time",
        "solves": "Sessions that drift, or starting friction",
        "attention_requirement": 0.2, "memory_requirement": 0.2,
        "concept_vs_practice": "either", "energy_level": 0.3,
        "time_requirement_minutes": 25, "best_for": ["attention", "time_management"],
        "worst_for": [],
    },
    {
        "name": "Cornell note-taking",
        "suits": "Reading-heavy or lecture-heavy subjects",
        "solves": "Notes that are unusable for later review",
        "attention_requirement": 0.4, "memory_requirement": 0.3,
        "concept_vs_practice": "concept", "energy_level": 0.3,
        "time_requirement_minutes": 30, "best_for": ["reading_speed"],
        "worst_for": [],
    },
    {
        "name": "Deep work / single-tasking blocks",
        "suits": "Hard, unfamiliar material that needs full attention",
        "solves": "Shallow engagement with genuinely difficult topics",
        "attention_requirement": 0.9, "memory_requirement": 0.3,
        "concept_vs_practice": "concept", "energy_level": 0.9,
        "time_requirement_minutes": 60, "best_for": ["conceptual_understanding"],
        "worst_for": ["attention", "low_energy"],
    },
    {
        "name": "Feynman technique",
        "suits": "Concepts you think you understand but can't yet explain",
        "solves": "False confidence in understanding",
        "attention_requirement": 0.6, "memory_requirement": 0.2,
        "concept_vs_practice": "concept", "energy_level": 0.5,
        "time_requirement_minutes": 30, "best_for": ["conceptual_understanding", "motivation"],
        "worst_for": [],
    },
    {
        "name": "Cognitive load management (chunking, worked examples)",
        "suits": "Dense or overwhelming material",
        "solves": "Working-memory overload that stalls progress entirely",
        "attention_requirement": 0.4, "memory_requirement": 0.3,
        "concept_vs_practice": "concept", "energy_level": 0.3,
        "time_requirement_minutes": 20, "best_for": ["conceptual_understanding"],
        "worst_for": [],
    },
    {
        "name": "Chronotype-aligned scheduling",
        "suits": "Everyone — placement of the hardest work",
        "solves": "Hard subjects landing in low-energy hours",
        "attention_requirement": 0.0, "memory_requirement": 0.0,
        "concept_vs_practice": "either", "energy_level": 0.0,
        "time_requirement_minutes": 0, "best_for": ["motivation", "time_management"],
        "worst_for": [],
    },
    {
        "name": "Habit-loop / dopamine-driven consistency design",
        "suits": "Students who fall off after a few days",
        "solves": "Motivation collapse after an initial burst",
        "attention_requirement": 0.1, "memory_requirement": 0.0,
        "concept_vs_practice": "either", "energy_level": 0.2,
        "time_requirement_minutes": 10, "best_for": ["motivation", "consistency"],
        "worst_for": [],
    },
    {
        "name": "SQ3R",
        "suits": "Textbook chapters and dense reading assignments",
        "solves": "Reading passively without extracting what's actually testable",
        "attention_requirement": 0.5, "memory_requirement": 0.3,
        "concept_vs_practice": "concept", "energy_level": 0.4,
        "time_requirement_minutes": 40, "best_for": ["reading_speed"],
        "worst_for": [],
    },
    {
        "name": "Leitner system",
        "suits": "Vocabulary, formulas, and other flashcard-friendly facts",
        "solves": "Reviewing everything equally instead of focusing time on what you keep missing",
        "attention_requirement": 0.2, "memory_requirement": 0.7,
        "concept_vs_practice": "recall", "energy_level": 0.2,
        "time_requirement_minutes": 15, "best_for": ["memory"],
        "worst_for": [],
    },
    {
        "name": "Blurting method",
        "suits": "Quickly checking retention right after a study block",
        "solves": "Mistaking recognition of your own notes for actually knowing the material",
        "attention_requirement": 0.3, "memory_requirement": 0.5,
        "concept_vs_practice": "recall", "energy_level": 0.2,
        "time_requirement_minutes": 10, "best_for": ["memory"],
        "worst_for": [],
    },
    {
        "name": "Dual coding",
        "suits": "Visual/spatial subjects — diagrams, structures, processes",
        "solves": "Text-only notes that don't stick for visually-driven material",
        "attention_requirement": 0.4, "memory_requirement": 0.4,
        "concept_vs_practice": "concept", "energy_level": 0.3,
        "time_requirement_minutes": 25, "best_for": ["conceptual_understanding"],
        "worst_for": [],
    },
    {
        "name": "Deliberate practice",
        "suits": "Skill-based subjects like programming, math problem sets, or music",
        "solves": "Repeating what you're already good at instead of targeting weak spots",
        "attention_requirement": 0.7, "memory_requirement": 0.2,
        "concept_vs_practice": "practice", "energy_level": 0.7,
        "time_requirement_minutes": 45, "best_for": ["conceptual_understanding"],
        "worst_for": ["low_energy"],
    },
    {
        "name": "Elaboration",
        "suits": "Concept-heavy material that needs to connect to what you already know",
        "solves": "Isolated facts that don't transfer to novel exam questions",
        "attention_requirement": 0.5, "memory_requirement": 0.4,
        "concept_vs_practice": "concept", "energy_level": 0.4,
        "time_requirement_minutes": 30, "best_for": ["conceptual_understanding"],
        "worst_for": [],
    },
    {
        "name": "Retrieval grid",
        "suits": "Comparing similar concepts across a unit (formulas, dates, reactions)",
        "solves": "Confusing similar-looking concepts under exam pressure",
        "attention_requirement": 0.5, "memory_requirement": 0.6,
        "concept_vs_practice": "recall", "energy_level": 0.4,
        "time_requirement_minutes": 20, "best_for": ["memory", "conceptual_understanding"],
        "worst_for": [],
    },
    {
        "name": "Memory palace",
        "suits": "Ordered lists, sequences, or named facts you must recall exactly",
        "solves": "Forgetting the order or details of a long list",
        "attention_requirement": 0.6, "memory_requirement": 0.8,
        "concept_vs_practice": "recall", "energy_level": 0.5,
        "time_requirement_minutes": 20, "best_for": ["memory"],
        "worst_for": [],
    },
    {
        "name": "Exam wrappers",
        "suits": "Right after getting a graded test or quiz back",
        "solves": "Repeating the same mistakes on the next exam without knowing why",
        "attention_requirement": 0.3, "memory_requirement": 0.1,
        "concept_vs_practice": "either", "energy_level": 0.2,
        "time_requirement_minutes": 15, "best_for": ["time_management", "exam_anxiety"],
        "worst_for": [],
    },
    {
        "name": "Self-explanation",
        "suits": "Worked examples and step-by-step procedures",
        "solves": "Following a solution without understanding why each step happens",
        "attention_requirement": 0.5, "memory_requirement": 0.2,
        "concept_vs_practice": "concept", "energy_level": 0.4,
        "time_requirement_minutes": 25, "best_for": ["conceptual_understanding"],
        "worst_for": [],
    },
]
METHOD_BY_NAME = {m["name"]: m for m in METHODS_DB}


def _score(method: Dict[str, Any], dna: "LearningDNA", subject: str, energy_now: float) -> float:
    """Higher is better. Rewards matching the student's actual constraints
    right now, not a fixed subject->method table."""
    score = 0.0

    struggles = set(dna.struggle_tags.get(subject, [])) | set(
        t for t in dna.risk_factors if t in ("phone_distraction", "procrastination")
    )
    if struggles & set(method.get("best_for", [])):
        score += 2.0
    if struggles & set(method.get("worst_for", [])):
        score -= 1.5

    # attention budget: don't recommend high-attention methods when focus span is short
    attn_budget = _clamp01(dna.focus_span_minutes / 45)
    score -= abs(method["attention_requirement"] - attn_budget) * 1.2

    # energy fit
    score -= abs(method["energy_level"] - energy_now) * 1.0

    # confidence-driven recall vs concept balance
    conf = dna.confidence_per_subject.get(subject, 3)
    if conf <= 2 and method["concept_vs_practice"] == "recall":
        score += 1.2
    if conf >= 4 and method["concept_vs_practice"] == "recall":
        score -= 0.5

    # memory strength: boost long-term retention methods when long-term memory is weak
    mem_strength = dna.memory_strength
    if mem_strength.get("long_term", 0.5) < 0.4 and method["memory_requirement"] > 0.6:
        score += 1.5  # Boost methods that build long-term retention
    if mem_strength.get("short_term", 0.5) < 0.4 and method["memory_requirement"] > 0.5:
        score -= 1.0  # Penalize high-memory-load methods for weak short-term memory

    # revision style: bias methods based on cramming vs spaced preference
    revision = dna.revision_style
    if revision == "crammer":
        # Boost retrieval/cramming-friendly methods (active recall, blurting)
        if method["name"] in ["Active recall / retrieval practice", "Blurting method", "Retrieval grid"]:
            score += 1.2
        # Penalize spaced methods that don't fit cramming
        if method["name"] in ["Spaced repetition", "Leitner system"]:
            score -= 0.8
    elif revision == "little_and_often":
        # Boost spaced methods
        if method["name"] in ["Spaced repetition", "Leitner system", "Habit-loop / dopamine-driven consistency design"]:
            score += 1.2
        # Penalize cramming-focused methods
        if method["name"] in ["Blurting method", "Retrieval grid"]:
            score -= 0.5

    # concept-vs-practice fit per subject struggle tags
    subject_struggles = dna.struggle_tags.get(subject, [])
    if "conceptual_understanding" in subject_struggles and method["concept_vs_practice"] == "concept":
        score += 1.5
    if "memory" in subject_struggles and method["concept_vs_practice"] == "recall":
        score += 1.5
    if "attention" in subject_struggles and method["attention_requirement"] < 0.4:
        score += 1.0

    # honor stated preference and past success, penalize avoided methods
    if method["name"] in dna.preferred_methods:
        score += 0.8
    success = dna.method_success_rate.get(method["name"])
    if success is not None:
        score += (success - 0.5) * 1.5
    if method["name"] in dna.avoided_methods:
        score -= 2.0

    # time fit: don't hand out a 60-minute method inside a 25-minute session
    if method["time_requirement_minutes"] > dna.preferred_session_length + 10:
        score -= 1.0

    return score


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def recommend(dna: "LearningDNA", subject: str, k: int = 2, energy_now: float = 0.5) -> List[Dict[str, Any]]:
    """Ranked method shortlist for this subject, right now, for this
    student's current DNA — recomputed every time, never cached statically."""
    scored = [(m, _score(m, dna, subject, energy_now)) for m in METHODS_DB]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [m for m, _ in scored[:k]]


def method_text(m: Dict[str, Any]) -> str:
    return f"{m['name']}. Suits: {m['suits']}. Solves: {m['solves']}"
