"""
chat_api.py — the conversational coach. Mounted onto the existing
FastAPI app as its own router (same seam as intelligence_api.py, see
main.py) so it can read/write the same Learning DNA and plan without
touching any of the existing endpoints below it. Still single-user —
everything here reads/writes storage.DEFAULT_USER, no auth, no JWT.

Endpoints:
  POST /chat          — send a free-text message, get a reply back
  GET  /chat/history   — the persisted conversation so far
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Header, Depends
from pydantic import BaseModel

import storage
import learning_dna as dna_module
import plan_engine
import chat_engine
import main

router = APIRouter()

get_current_user_id = main.get_current_user_id


def _get_or_create_dna(user_id: str = storage.DEFAULT_USER) -> dna_module.LearningDNA:
    data = storage.get_learning_dna(user_id)
    if data:
        return dna_module.LearningDNA.from_dict(data)
    return dna_module.LearningDNA(user_id=user_id)


class ChatMessageRequest(BaseModel):
    message: str


@router.post("/chat")
async def chat(request: ChatMessageRequest, user_id: str = Depends(get_current_user_id)):
    text = (request.message or "").strip()
    if not text:
        return {"reply": "I didn't quite catch that — could you say a bit more?", "changes": [], "plan_updated": False}

    storage.add_chat_message(user_id, "user", text)

    dna = _get_or_create_dna(user_id)
    result = chat_engine.interpret_and_reply(dna, text, user_id)
    storage.save_learning_dna(dna.to_dict(), user_id)

    # Only worth regenerating the plan if something that actually feeds
    # it changed, and there's at least one subject to schedule.
    plan_updated = False
    if result["changes"] and dna.subject_weight:
        blocks = plan_engine.generate_plan(dna)
        if blocks:
            storage.save_plan(blocks, user_id)
            plan_updated = True
            storage.add_timeline_event("plan_updated", "Plan updated from a coach chat", user_id)

    storage.add_chat_message(user_id, "assistant", result["reply"])

    if result["changes"]:
        storage.add_timeline_event("chat_update", "Coach chat: " + "; ".join(result["changes"]), user_id)

    return {
        "reply": result["reply"],
        "changes": result["changes"],
        "learning_dna_version": dna.version,
        "plan_updated": plan_updated,
        "ready_for_plan": result.get("ready_for_plan", False),
        "used_llm": result.get("used_llm", False),
    }


@router.get("/chat/history")
async def chat_history(limit: int = 100, user_id: str = Depends(get_current_user_id)):
    return {"messages": storage.get_chat_history(user_id, limit=limit)}
