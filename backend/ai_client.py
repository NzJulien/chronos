"""
ai_client.py — one shared, optional Gemini client for the free-text
interpretation work that onboarding_engine.py and failure_engine.py both
now need (turning what a student actually typed into something the rest
of the DNA engine can act on). Mirrors the existing fallback pattern in
main.py: if there's no GEMINI_API_KEY, or the call fails for any reason,
callers get None back and fall back to their own deterministic keyword
heuristics. Nothing here is ever load-bearing on its own — every caller
must work correctly with ask_json() returning None.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, List

_client = {}
_attempted_init = {}


def _get_client(model: str = "gemini-flash-latest"):
    global _client, _attempted_init
    if _attempted_init.get(model):
        return _client.get(model)
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            _client[model] = genai.GenerativeModel(model)
            _attempted_init[model] = True  # Only mark as attempted after successful init
        except Exception as e:
            print(f"[ai_client] could not initialize Gemini client for model {model}, free-text interpretation will use "
                  f"deterministic fallbacks only: {e}")
            # Don't mark as attempted - allow retry on next call
            _client[model] = None
    else:
        # No API key - mark as attempted to avoid repeated checks
        _attempted_init[model] = True
    return _client.get(model)


def ask_json(system_prompt: str, user_prompt: str, model: str = "gemini-flash-latest", chat_history: Optional[List[Dict[str, Any]]] = None, dna_context: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Best-effort JSON completion. Returns None (never raises) if no
    client is configured or the call/parse fails — callers must have a
    deterministic fallback ready for that case.
    
    Args:
        system_prompt: The system prompt defining the model's behavior
        user_prompt: The current user message to respond to
        model: The Gemini model to use
        chat_history: Optional list of previous chat turns (each with 'role' and 'content')
        dna_context: Optional string summary of current Learning DNA state"""
    client = _get_client(model)
    if not client:
        return None
    try:
        combined_prompt = system_prompt
        if dna_context:
            combined_prompt += f"\n\n=== WHAT WE ALREADY KNOW ABOUT THE STUDENT ===\n{dna_context}\n=== END KNOWN INFO ==="
        if chat_history:
            combined_prompt += "\n\n=== CONVERSATION HISTORY ==="
            for msg in chat_history[-10:]:  # Last 10 turns to stay within context limits
                combined_prompt += f"\n{msg['role'].title()}: {msg['content']}"
            combined_prompt += "\n=== END HISTORY ==="
        combined_prompt += f"\n\nUser: {user_prompt}\n\nRespond with valid JSON only."
        response = client.generate_content(
            combined_prompt,
            generation_config={
                "temperature": 0.4,
                "response_mime_type": "application/json"
            }
        )
        return json.loads(response.text)
    except Exception as e:
        print(f"[ai_client] call failed, caller will use its deterministic fallback: {e}")
        return None
