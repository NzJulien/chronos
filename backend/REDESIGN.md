# CHRONOS redesign — from timetable generator to Learning DNA operating system

## What changed, in one sentence
There is now a single evolving object per student — **Learning DNA** — and
every part of the system (plan shape, method choice, block length,
ordering, dashboard copy, predictions) is *computed from it live*. Nothing
downstream of onboarding is a template anymore.

## New files (the redesign)
| File | Role |
|---|---|
| `learning_dna.py` | The `LearningDNA` object + `build_from_onboarding()` — the only place onboarding answers turn into a profile. |
| `onboarding_engine.py` | The adaptive conversation: ~40 questions across academic/goals/subjects/behavior/preferences/weakness/environment, with a per-subject loop and conditional branching (`depends_on`). |
| `method_kb.py` | 20 study methods as **scored metadata** (attention/memory/energy/time requirements, best-for/worst-for tags). `recommend()` re-ranks them against the current DNA + subject + energy every call — no subject→method lookup table. |
| `failure_engine.py` | Turns a skip reason into a real cause + "why the old approach failed / why the new one is better" explanation. `diagnose_pattern()` scans history for 3+ repeats worth a permanent change. |
| `adaptive_engine.py` | The thing that actually *mutates* the DNA — on every completion, skip, and confidence log, plus `apply_pattern_findings()` for the bigger structural changes (move a subject earlier, drop a bad time slot, flag a risk factor). Every mutation is appended to `dna.history` with a reason. |
| `prediction_engine.py` | Burnout risk, skip-likelihood-tomorrow, confidence trajectory, subject mastery, exam readiness — transparent weighted heuristics over the DNA + logs, not a black box. |
| `plan_engine.py` | Generates the day's blocks purely from DNA: block count from `cognitive_load_tolerance`, subject order from `subject_weight`, length from `preferred_session_length` (adjusted per subject), method from `method_kb.recommend()`. Two students with different DNA get *structurally* different plans — see the docstring for a worked example. |
| `dashboard_engine.py` | Turns DNA + logs into the personal insight-card copy ("Your focus has increased...", "X is still your weakest subject") — every sentence is computed from this student's data, not a filled-in template. |
| `intelligence_api.py` | FastAPI router exposing all of the above. Mounted onto the existing app in `main.py` via `app.include_router(intelligence_api.router)`. |

## Why a router instead of rewriting main.py in place
`main.py` (1750 lines) had a lot of working, tested infrastructure that
has nothing to do with the "make personalization the core" ask — auth,
notifications, backward-planning, the commitment rule, the AI timeline.
Rewriting all of it in one pass risked breaking things the redesign didn't
need to touch. Instead:

- **Everything new lives in `intelligence_api.py`** and reads/writes a
  `learning_dna` row in SQLite (`storage.py` gained `learning_dna` and
  `onboarding_state` tables).
- **The old profile-based endpoints still exist** (`/profile`,
  `/generate-plan`, `/reflow`, `/session/log`, `/confidence`) for anyone
  who onboarded before the redesign — they're now explicitly the *legacy*
  path.
- One real name collision existed: the old build already had a
  `GET /learning-dna` that returned a page of *derived stats* (consistency
  %, focus score, preferred methods) — never persisted, never fed back
  into planning. That's renamed to `GET /learning-dna/legacy-summary` and
  the real, evolving Learning DNA object now owns `GET /learning-dna`.
  `index.html`'s existing DNA card was repointed at the renamed endpoint
  so it keeps working unchanged — see "Frontend" below for wiring the
  richer object in.

## New endpoints
```
POST /onboarding/start        — begin the adaptive conversation
GET  /onboarding/next         — current question (for reload/resume)
POST /onboarding/answer       — {question_id, value} -> next question, or
                                 {completed: true, learning_dna: {...}} on the last one
GET  /onboarding/status       — progress %, whether DNA exists yet

GET  /learning-dna            — the full, current LearningDNA object
POST /learning-dna/evolve     — force a pattern re-scan (manual "recheck my patterns")

POST /plan/generate           — today's plan, purely from DNA
POST /plan/reflow             — {current_plan, missed_index, missed_reason}
                                 -> diagnosis + regenerated remainder + any DNA mutation

POST /session/log-v2          — completion/skip, feeds adaptive_engine
POST /confidence-v2           — confidence rating, feeds adaptive_engine

GET  /dashboard/insights      — personalized insight cards
GET  /predictions             — burnout risk, skip likelihood, mastery, exam readiness
```

Full request/response shapes are visible at `/docs` once the server is
running (FastAPI's built-in Swagger UI).

## Two students, two different plans (verified — see `smoke_test.py`)
Student A — early_bird, 20-minute focus span, phone distraction, Data
Structures exam in a week at low confidence:
```
Data Structures  | Retrieval grid                     | 30 min | morning
Linear Algebra   | Active recall / retrieval practice | 27 min | early_afternoon
```
Student B — night_owl, 90-minute focus span, high confidence everywhere,
nothing urgent:
```
Programming      | Deep work / single-tasking blocks | 90 min | evening
Thesis Reading   | Deep work / single-tasking blocks | 90 min | late_night
```
Same engine, zero hardcoded plan shape, genuinely different structure.

## Running it
```bash
pip install fastapi pydantic python-dotenv openai uvicorn --break-system-packages
uvicorn main:app --reload --port 55000
```
`smoke_test.py` drives a full onboarding conversation through
`TestClient` and exercises plan generation, three repeated skips
(triggers pattern-based DNA evolution), a completion, confidence
logging, dashboard insights, and predictions end to end — run it as a
regression check after any change:
```bash
python3 smoke_test.py
```

## Frontend — what's done and what's left
`index.html`'s existing screens (Today, Dashboard, Retro, Timeline,
Analytics) all call the **legacy** endpoints, which are untouched, so the
app still runs exactly as before out of the box. The one line that
changed is the DNA card's fetch target (renamed endpoint, same response
shape — no visual change).

**Not done, and the real remaining work:** a new onboarding screen that
replaces the old 5-question form with the adaptive conversation. The
backend fully supports it (`/onboarding/start` → repeated
`/onboarding/answer` calls → `{completed: true, learning_dna}`), but
building 40+ question UI states across 7 sections plus a per-subject
loop, in your exact visual language, is a genuinely separate,
sizable frontend task from the backend redesign. The shape to build
against:

1. `POST /onboarding/start` → render `question.prompt` using
   `question.type` (`select`/`multi_select`/`scale`/`number`/`text`) and
   `question.options` where present.
2. On answer: `POST /onboarding/answer {question_id: question.id, value}`.
   If `completed: false`, render the next `question`. If `completed:
   true`, onboarding is done — the response includes the full
   `learning_dna` object; route to the Today screen and call
   `POST /plan/generate`.
3. Use `progress.percent` from either response to drive a progress bar.
4. Once a student has a `learning_dna` (check via
   `GET /onboarding/status`), switch Today/session-logging/confidence
   calls from `/generate-plan` `/reflow` `/session/log` `/confidence` to
   `/plan/generate` `/plan/reflow` `/session/log-v2` `/confidence-v2`,
   and point the DNA card and dashboard insight cards at `/learning-dna`
   and `/dashboard/insights`.

Happy to build that onboarding screen next — reusing your existing
`--ink-900` / `--gold-500` / chip / `.auth-*` tokens, it's a bounded,
well-specified follow-up now that the engine underneath it is real.

---

## Follow-up: no more picklists — everything is typed

The onboarding select/multi_select/scale questions, the skip-reason
picklist, and course entry all used fixed buttons. That's gone. New
files/changes:

- **`ai_client.py`** (new) — one shared, optional OpenAI wrapper (`ask_json`)
  used only for free-text interpretation. Every caller has a deterministic
  fallback and works with `OPENAI_API_KEY` unset — both smoke tests below
  run with no key configured.
- **`onboarding_engine.py`** — every question's outward `type` is now
  effectively free text (`input_mode: "text"` on every returned question,
  plus a short `hint`). `interpret_answer()` turns what the student typed
  into the same structured values `learning_dna.build_from_onboarding()`
  already expected — a 5-char-prefix/word-boundary matcher for the offline
  path, `ai_client.ask_json()` for anything ambiguous. Nothing downstream
  of onboarding had to change.
- **`failure_engine.py`** — rewritten around a `CAUSE_TAXONOMY` that a
  free-text skip reason gets classified into (`classify()`), with long-form
  (3-5 sentence) `why_failed` / `why_better` explanations, personalized to
  the student's actual words when an LLM is configured. `diagnose_pattern()`
  now buckets by classified cause instead of exact string match, since
  free text almost never repeats verbatim.
- **`learning_dna.py`** — `add_subject()` / `add_subject_from_text()`: a
  course can be added any time, not just during onboarding, by typing a
  description ("Organic Chemistry, it's brutal, exam Aug 5th").
- **`intelligence_api.py`** — new `POST /subjects/add` (free text) and
  `GET /subjects`; reflow/session-log now use
  `failure_engine.count_matching_cause()` for repeat detection instead of
  exact-string matching.
- **`main.py`** (legacy endpoints) — `/reflow` and `/session/log` no
  longer 400 on a reason outside `REASON_LABELS`; both now accept free
  text and run it through `failure_engine.classify()` for repeat-detection
  and coach-message selection, so the existing demo flow (and anyone still
  on it) gets the same free-text behavior without a breaking change.
- **`index.html`** — the reason-picker chips are now a textarea ("Tell
  CHRONOS"); the onboarding chat's chip buttons are now a text input
  (`submitChatAnswer()` + a client-side `fuzzyMatchOption()` mirroring the
  backend's offline matcher); a new "+ Add a course" control posts free
  text to `/subjects/add`. The Today screen's hardcoded demo plan/blocks
  are unchanged — course entry updates the Learning DNA, which is what
  `/plan/generate` (v2) reads from; wiring Today itself onto the v2
  DNA-driven plan instead of the static demo blocks is the next step.

Two regression scripts:
```bash
python3 smoke_test.py            # original — structured answers, still supported
python3 smoke_test_freetext.py   # new — everything typed, entirely offline
```
