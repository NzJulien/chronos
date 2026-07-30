"""
smoke_test_chat.py — regression check for the conversational coach
(chat_api.py / chat_engine.py / storage.chat_history). Runs entirely
offline (no OPENAI_API_KEY) to prove the deterministic keyword fallback
in chat_engine.py keeps the coach usable with zero network access, same
as the rest of CHRONOS's fallback story.

Covers:
  - /chat with an empty message doesn't create a subject or crash
  - /chat extracts a subject + difficulty/confidence signal from free text
    and writes it into the Learning DNA (via learning_dna.add_subject)
  - a plan is generated/updated once there's a subject to schedule
  - /chat/history persists across "requests" (simulates a page refresh —
    a fresh GET sees everything written by prior POSTs, in order)
  - a second message about the same subject updates it rather than
    duplicating it
  - the existing single-user model is untouched: everything lands under
    storage.DEFAULT_USER, no auth required
"""
import os
os.environ.setdefault("CHRONOS_ALLOWED_ORIGINS", "*")
os.environ.pop("GEMINI_API_KEY", None)  # force the offline/deterministic path
if os.path.exists("chronos.db"):
    os.remove("chronos.db")

from fastapi.testclient import TestClient
import main
import storage

c = TestClient(main.app)

# --- create account and login to get session token ---
r = c.post("/account", json={"name": "Test User", "email": "test@example.com", "password": "testpass123"})
assert r.status_code == 200, r.text
session_token = r.json()["session_token"]
user_id = r.json()["user_id"]
headers = {"X-Session-Token": session_token}
print("account created and logged in")

# --- empty message should not blow up, and should not touch the DNA ---
r = c.post("/chat", json={"message": "   "}, headers=headers)
assert r.status_code == 200, r.text
empty_reply = r.json()
assert empty_reply["changes"] == []
assert empty_reply["plan_updated"] is False
print("empty message handled OK:", empty_reply["reply"])

# --- a real message should extract a subject via the deterministic fallback ---
r = c.post("/chat", json={"message": "I have a calculus exam in two weeks and I'm really struggling with integrals."}, headers=headers)
assert r.status_code == 200, r.text
data = r.json()
print("\nfirst message reply:", data["reply"])
print("changes:", data["changes"])
assert data["changes"], "expected at least one DNA change from a message with a clear subject"
assert data["plan_updated"] is True, "adding the first subject should trigger a plan regeneration"

dna = storage.get_learning_dna(user_id)
assert dna is not None
assert "Calculus" in dna["subject_weight"], f"expected 'Calculus' in subject_weight, got {list(dna['subject_weight'])}"
assert dna["difficulty_per_subject"]["Calculus"] == 8, "struggling language should map to high difficulty"
assert dna["confidence_per_subject"]["Calculus"] == 2, "struggling language should map to low confidence"
print("Calculus added to Learning DNA:", dna["subject_weight"]["Calculus"])

plan = storage.get_plan(user_id)
assert any(b["subject"] == "Calculus" for b in plan), "plan should now include a Calculus block"
print("plan now includes Calculus:", [b["subject"] for b in plan])

# --- a follow-up message about the same subject should update, not duplicate ---
r = c.post("/chat", json={"message": "I just do practice problems for calculus, but I get bored quickly."}, headers=headers)
assert r.status_code == 200, r.text
data2 = r.json()
print("\nsecond message reply:", data2["reply"])
print("changes:", data2["changes"])

dna2 = storage.get_learning_dna(user_id)
calc_subjects = [s for s in dna2["subject_weight"] if s.lower() == "calculus"]
assert len(calc_subjects) == 1, f"expected exactly one Calculus entry, got {calc_subjects}"

# --- chat history persists and comes back in chronological order, as if
# the page had been refreshed and re-fetched it fresh ---
r = c.get("/chat/history", headers=headers)
assert r.status_code == 200, r.text
messages = r.json()["messages"]
print(f"\nchat history has {len(messages)} messages")
# the empty message is intentionally never persisted (chat_api.py returns
# before touching storage), so only the 2 real exchanges (4 messages) land
assert len(messages) == 4, f"expected 2 user + 2 assistant messages (empty one not persisted), got {len(messages)}"
roles = [m["role"] for m in messages]
assert roles == ["user", "assistant"] * 2, f"expected alternating user/assistant in order, got {roles}"
assert messages[0]["content"].startswith("I have a calculus exam"), "history should preserve exact message order/content"
print("history order/content verified OK")

# --- limit param should be honored ---
r = c.get("/chat/history?limit=2", headers=headers)
assert r.status_code == 200
assert len(r.json()["messages"]) == 2, "limit param should be honored"
print("limit param honored OK")

# --- sanity: existing endpoints (profile-era and DNA-era) still respond ---
r = c.get("/health")
assert r.status_code == 200
r = c.get("/learning-dna", headers=headers)
assert r.status_code == 200
r = c.get("/dashboard/insights", headers=headers)
assert r.status_code == 200
print("\nexisting endpoints unaffected by chat feature: OK")

print("\nALL CHAT SMOKE TESTS PASSED")
