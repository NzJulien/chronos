"""
smoke_test_freetext.py — regression check for the free-text redesign:
every onboarding answer is typed, not picked; every skip reason is typed,
not picked; and a course can be added mid-term by typing a description.
Runs entirely offline (no OPENAI_API_KEY) so it also proves the
deterministic fallbacks work with zero network access — that's the path
most graders/demos will actually be on.
"""
import os
os.environ.setdefault("CHRONOS_ALLOWED_ORIGINS", "*")
os.environ.pop("GEMINI_API_KEY", None)  # force the offline/deterministic path
if os.path.exists("chronos.db"):
    os.remove("chronos.db")

from fastapi.testclient import TestClient
import main

c = TestClient(main.app)

# --- create account and login to get session token ---
r = c.post("/account", json={"name": "Test User", "email": "test@example.com", "password": "testpass123"})
assert r.status_code == 200, r.text
session_token = r.json()["session_token"]
headers = {"X-Session-Token": session_token}
print("account created and logged in")

# --- every fixed-question answer typed as free text, not a picked value ---
free_text_answers = {
    "school_level": "I'm an undergrad",
    "school_name": "University of Buea",
    "semester_end_date": "2026-12-01",
    "subject_count": "just two courses right now",
    "goals": "mostly trying to prep for exams and actually master the material",
    "gpa_target": "3.8",
    "career_goal": "I want to go into AI and machine learning",
    "energy_peak": "honestly I feel sharpest first thing in the morning",
    "focus_span_minutes": "maybe twenty minutes before I drift",
    "phone_distraction_level": "constantly, my phone pulls me out every few minutes",
    "biggest_distraction_freeform": "group chats blowing up",
    "procrastination_level": "somewhat, I put things off sometimes",
    "burnout_frequency": "rarely",
    "sleep_disruption_level": "pretty consistent honestly",
    "exercise_habit": "I hit the gym a few times a week",
    "learning_preferences": "I learn best by doing practice problems and using flashcards",
    "weakness_tags": "I lose focus easily and get anxious before exams",
    "exam_anxiety_level": "a lot, it really gets to me",
    "overwhelm_frequency": "sometimes it all feels like too much at once",
    "study_environment": "I usually get work done at the library",
    "environment_noise_sensitivity": "background noise throws me off a lot",
    "study_partners": "I focus best completely alone",
}
subject_free_text = [
    {
        "name": "Data Structures and Algorithms",
        "difficulty": "it's really hard, like an 8 out of 10",
        "confidence": "not confident at all, maybe a 2",
        "interest": "pretty interested, 4 out of 5",
        "previous_grade": "B-",
        "hours_studied": "around ten hours so far",
        "biggest_struggle": "understanding recursion conceptually",
        "hardest_topic": "recursion",
        "exam_date": "2026-07-25",
    },
    {
        "name": "Linear Algebra",
        "difficulty": "moderate, maybe a 6",
        "confidence": "fairly confident, a 4",
        "interest": "somewhat interested, a 3",
        "previous_grade": "A-",
        "hours_studied": "fifteen hours or so",
        "biggest_struggle": "",
        "hardest_topic": "",
        "exam_date": "2026-08-10",
    },
]

r = c.post("/onboarding/start", headers=headers)
assert r.status_code == 200, r.text
q = r.json()["question"]
assert q["input_mode"] == "text", "onboarding must always render a text box, never a picklist"

steps = 0
result = None
while q is not None:
    steps += 1
    assert q.get("input_mode") == "text", f"question {q['id']} was not rendered as free text"
    qid = q["id"]
    parts = qid.split("_")
    if qid.startswith("subject_") and len(parts) >= 3 and parts[1].isdigit():
        idx = int(parts[1])
        field = qid.split("_", 2)[2]
        value = subject_free_text[idx][field]
    else:
        value = free_text_answers.get(qid, "not sure, whatever's typical")
    r = c.post("/onboarding/answer", json={"question_id": qid, "value": value}, headers=headers)
    assert r.status_code == 200, r.text
    result = r.json()
    if result["completed"]:
        break
    q = result["question"]

assert steps < 200, "onboarding loop did not terminate sanely"
print(f"free-text onboarding completed in {steps} typed answers")
dna = result["learning_dna"]
print("chronotype:", dna["chronotype"], "| preferred_session_length:", dna["preferred_session_length"])
print("subject_weight:", dna["subject_weight"])
print("goals:", dna["goals"])
# "morning" free text should still resolve to early_bird, same as the old select flow
assert dna["chronotype"] == "early_bird", f"expected early_bird from typed 'morning', got {dna['chronotype']}"
assert "Data Structures and Algorithms" in dna["subject_weight"]
assert set(dna["goals"]) & {"exam_prep", "mastery"}, f"typed goals should still resolve to known tags, got {dna['goals']}"

# --- plan generation ---
r = c.post("/plan/generate", headers=headers)
assert r.status_code == 200, r.text
plan = r.json()["plan"]
print(f"generated plan with {len(plan)} blocks")
assert len(plan) >= 2

# --- free-text skip reasons (no picking from a list) instead of a fixed reason key ---
free_text_reasons = [
    "I kept checking my phone the entire time, could not stay off Instagram",
    "got pulled onto my phone again scrolling TikTok instead of studying",
    "my phone notifications would not stop going off so I gave up",
]
reflow_result = None
for reason in free_text_reasons:
    r = c.post("/plan/reflow", json={
        "current_plan": plan,
        "missed_index": 0,
        "missed_reason": reason,
    }, headers=headers)
    assert r.status_code == 200, r.text
    reflow_result = r.json()
    plan = reflow_result["plan"]
    diag = reflow_result["diagnosis"]
    assert len(diag["why_failed"]) > 120, "diagnosis should be long-form, not a one-liner"
    assert len(diag["why_better"]) > 60, "diagnosis should be long-form, not a one-liner"

print("\nlast diagnosis cause:", reflow_result["diagnosis"]["cause"])
print("why_failed:", reflow_result["diagnosis"]["why_failed"])
print("why_better:", reflow_result["diagnosis"]["why_better"])
assert reflow_result["diagnosis"]["cause"] == "attention_leak", "three phone-related free-text reasons should classify to the same cause"
assert reflow_result["dna_evolved"], "3 same-cause skips should trigger permanent DNA evolution"
print("dna_evolved:", reflow_result["dna_evolved"], "| findings:", [f["pattern"] for f in reflow_result["findings"]])

# --- dynamic course entry, typed as free text mid-term ---
r = c.post("/subjects/add", json={"text": "Also add Organic Chemistry, it's brutal, exam is August 5th 2026"}, headers=headers)
assert r.status_code == 200, r.text
added = r.json()["added"]
print("\nadded course via free text:", added)
r = c.get("/subjects", headers=headers)
assert r.status_code == 200
subjects = r.json()["subjects"]
print("subjects now:", subjects)
assert len(subjects) == 3, f"expected 3 subjects after adding one, got {subjects}"

print("\nALL FREE-TEXT SMOKE TESTS PASSED")
