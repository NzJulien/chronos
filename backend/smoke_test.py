import os
os.environ.setdefault("CHRONOS_ALLOWED_ORIGINS", "*")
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

# --- drive the whole onboarding conversation with plausible answers ---
answers_by_id = {
    "school_level": "undergraduate",
    "school_name": "University of Buea",
    "semester_end_date": "2026-12-01",
    "subject_count": 2,
    "goals": ["exam_prep", "mastery"],
    "gpa_target": "3.8",
    "career_goal": "ai_ml",
    "energy_peak": "morning",
    "focus_span_minutes": 20,
    "phone_distraction_level": 4,
    "biggest_distraction_freeform": "group chats",
    "procrastination_level": 3,
    "burnout_frequency": 2,
    "sleep_disruption_level": 2,
    "exercise_habit": "few_times_week",
    "learning_preferences": ["practice", "flashcards"],
    "weakness_tags": ["attention", "exam_anxiety"],
    "exam_anxiety_level": 4,
    "overwhelm_frequency": 3,
    "study_environment": "library",
    "environment_noise_sensitivity": 3,
    "study_partners": "alone",
}
subject_answers = [
    {"name": "Data Structures", "difficulty": 8, "confidence": 2, "interest": 4,
     "previous_grade": "B-", "hours_studied": 10, "biggest_struggle": "conceptual_understanding",
     "hardest_topic": "recursion", "exam_date": "2026-07-25"},
    {"name": "Linear Algebra", "difficulty": 6, "confidence": 4, "interest": 3,
     "previous_grade": "A-", "hours_studied": 15, "biggest_struggle": "", "hardest_topic": "",
     "exam_date": "2026-08-10"},
]

r = c.post("/onboarding/start", headers=headers)
assert r.status_code == 200, r.text
q = r.json()["question"]

steps = 0
result = None
while q is not None:
    steps += 1
    qid = q["id"]
    parts = qid.split("_")
    if qid.startswith("subject_") and len(parts) >= 3 and parts[1].isdigit():
        idx = int(parts[1])
        field = qid.split("_", 2)[2]
        value = subject_answers[idx][field]
    else:
        value = answers_by_id.get(qid, "n/a")
    r = c.post("/onboarding/answer", json={"question_id": qid, "value": value}, headers=headers)
    assert r.status_code == 200, r.text
    result = r.json()
    if result["completed"]:
        break
    q = result["question"]

assert steps < 200, "onboarding loop did not terminate sanely"
print(f"onboarding completed in {steps} answers")
dna = result["learning_dna"]
print("chronotype:", dna["chronotype"], "| preferred_session_length:", dna["preferred_session_length"])
print("subject_weight:", dna["subject_weight"])
print("weakest_subjects:", dna["weakest_subjects"])
assert dna["chronotype"] == "early_bird"
assert "Data Structures" in dna["subject_weight"]

# --- learning-dna endpoint ---
r = c.get("/learning-dna", headers=headers)
assert r.status_code == 200
print("GET /learning-dna OK, version:", r.json()["learning_dna"]["version"])

# --- generate plan purely from DNA ---
r = c.post("/plan/generate", headers=headers)
assert r.status_code == 200, r.text
plan = r.json()["plan"]
print(f"generated plan with {len(plan)} blocks:")
for b in plan:
    print(" -", b["subject"], "|", b["method"], "|", b["duration_minutes"], "min |", b["time_slot"])
assert len(plan) >= 2

# --- simulate 3 skips on the same subject/reason to trigger pattern escalation ---
for i in range(3):
    r = c.post("/plan/reflow", json={
        "current_plan": plan,
        "missed_index": 0,
        "missed_reason": "distracted",
    }, headers=headers)
    assert r.status_code == 200, r.text
    reflow_result = r.json()
    plan = reflow_result["plan"]

print("after 3 skips: diagnosis =", reflow_result["diagnosis"]["cause"])
print("dna_evolved:", reflow_result["dna_evolved"], "| findings:", [f["pattern"] for f in reflow_result["findings"]])

# --- log a completed session on the other subject ---
r = c.post("/session/log-v2", json={"subject": "Linear Algebra", "status": "completed", "method": "Spaced repetition", "time_slot": "morning"}, headers=headers)
assert r.status_code == 200, r.text
print("session/log-v2 completed OK, dna version now", r.json()["learning_dna_version"])

# --- confidence logging ---
for rating in (2, 2, 1):
    r = c.post("/confidence-v2", json={"subject": "Data Structures", "rating": rating}, headers=headers)
    assert r.status_code == 200, r.text
print("confidence-v2 OK, final dna version:", r.json()["learning_dna_version"])

# --- dashboard insights ---
r = c.get("/dashboard/insights", headers=headers)
assert r.status_code == 200, r.text
print("\ndashboard insights:")
for card in r.json()["insights"]:
    print(" -", f"[{card['kind']}]", card["text"])

# --- predictions ---
r = c.get("/predictions", headers=headers)
assert r.status_code == 200, r.text
pred = r.json()
print("\npredictions:")
print(" burnout_risk:", pred["burnout_risk"])
print(" skip_likelihood_tomorrow:", pred["skip_likelihood_tomorrow"])
print(" subject_mastery:", pred["subject_mastery"])
print(" exam_readiness:", pred["exam_readiness"])

# --- sanity: legacy endpoints still work untouched ---
r = c.get("/health")
assert r.status_code == 200
r = c.get("/methods")
assert r.status_code == 200
print("\nlegacy endpoints unaffected: OK")

print("\nALL SMOKE TESTS PASSED")
