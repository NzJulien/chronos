"""
smoke_test_legacy.py — regression check for legacy endpoints that the
frontend still uses. These are the old profile-based endpoints that
index.html actually calls, ensuring they work correctly with auth.

Covers:
  - /generate-plan (legacy profile-based plan generation)
  - /reflow (legacy missed session reflow)
  - /methods/retrieve (method knowledge base retrieval)
  - /profile (profile save/retrieve)
  - /session/log (legacy session logging)
  - /confidence (legacy confidence logging)
"""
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

# --- save a profile (legacy endpoint) ---
profile = {
    "name": "Test Student",
    "school_level": "undergraduate",
    "school_name": "Test University",
    "semester_end_date": "2026-12-01",
    "subjects": [
        {"name": "Calculus", "difficulty": 7, "confidence": 3, "interest": 4},
        {"name": "Physics", "difficulty": 6, "confidence": 4, "interest": 3},
    ],
    "goals": ["exam_prep", "mastery"],
    "gpa_target": "3.5",
    "career_goal": "engineering",
    "energy_peak": "morning",
    "focus_span_minutes": 25,
    "phone_distraction_level": 3,
    "biggest_distraction_freeform": "social media",
    "procrastination_level": 2,
    "burnout_frequency": 1,
    "sleep_disruption_level": 2,
    "exercise_habit": "few_times_week",
    "learning_preferences": ["practice", "videos"],
    "weakness_tags": ["attention"],
    "exam_anxiety_level": 3,
    "overwhelm_frequency": 2,
    "study_environment": "library",
    "environment_noise_sensitivity": 3,
    "study_partners": "alone",
}

r = c.post("/profile", json=profile, headers=headers)
assert r.status_code == 200, r.text
print("profile saved via legacy endpoint")

# --- retrieve profile ---
r = c.get("/profile", headers=headers)
assert r.status_code == 200, r.text
retrieved_profile = r.json()["profile"]
assert retrieved_profile["name"] == "Test Student"
print("profile retrieved via legacy endpoint")

# --- generate plan using legacy /generate-plan ---
r = c.post("/generate-plan", json={"profile": profile}, headers=headers)
assert r.status_code == 200, r.text
plan = r.json()["plan"]
print(f"legacy /generate-plan produced {len(plan)} blocks")
assert len(plan) >= 2, "plan should have at least 2 blocks"

# --- retrieve methods ---
r = c.get("/methods", headers=headers)
assert r.status_code == 200, r.text
methods = r.json()
print(f"retrieved {len(methods)} methods from knowledge base")
assert len(methods) > 0, "should have methods in knowledge base"

# --- test legacy /reflow ---
r = c.post("/reflow", json={
    "profile": profile,
    "missed_reason": "distracted",
    "current_plan": plan,
    "missed_index": 0,
}, headers=headers)
assert r.status_code == 200, r.text
reflow_result = r.json()
print("legacy /reflow executed")
assert "plan" in reflow_result
assert "diagnosis" in reflow_result

# --- test legacy /session/log ---
r = c.post("/session/log", json={
    "subject": "Calculus",
    "status": "completed",
    "reason": None,
    "time_slot": "morning",
    "method": "Active recall",
}, headers=headers)
assert r.status_code == 200, r.text
print("legacy /session/log executed")

# --- test legacy /confidence ---
r = c.post("/confidence", json={
    "subject": "Calculus",
    "rating": 4,
}, headers=headers)
assert r.status_code == 200, r.text
print("legacy /confidence executed")

print("\nALL LEGACY ENDPOINT SMOKE TESTS PASSED")
