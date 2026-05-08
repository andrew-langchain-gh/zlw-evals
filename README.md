# zlw-evals

A runnable demo of four LangSmith capabilities end-to-end:

1. **Multi-turn, threaded conversation evaluation** of a real-estate chatbot.
2. **Multimodal (voice) evaluation** of a caller-intent + tonality classifier.
3. **Conversation-level multimodal evaluation** — listen to a whole
   two-speaker phone call and grade it (the shape needed for LangSmith's
   "online evaluator that listens to a thread of voice runs" pattern).
4. **Align Evals** — calibrate an LLM-as-judge against human-corrected
   scores using a deliberately-strict judge twin and a human annotation
   queue, then iterate the prompt in the evaluator playground.

Plus error-capture (the chatbot's tools intentionally fail sometimes),
synthetic load generation, and a cookbook for the alpha **`langsmith` CLI**
as a trace-triage tool.

## What this demonstrates

- **`@traceable` + `thread_id` metadata** — the load generator drives the
  chatbot through scripted user turns; each script becomes one LangSmith
  thread (Threads tab).
- **Multi-turn conversation dataset** — hand-authored conversation snippets
  (some satisfiable, some not) uploaded to LangSmith. The target replays
  the history through the agent and the experiment scores the final reply.
- **Trajectory + LLM-as-judge evaluators** — `tool_trajectory` (deterministic
  subsequence match), `no_unhandled_errors`, `response_satisfies_user`
  (Gemini judge).
- **Audio attachments** — voice clips synthesized with Gemini TTS, attached
  as binary `audio/wav` to dataset examples.
- **Multimodal target & evaluator** — Gemini consumes audio bytes directly
  (no STT step) for both classification and judging. Each clip is labeled
  along *two* dimensions (intent + tonality), and adversarial sarcastic
  clips are included where the words alone would mislead a text-only
  classifier — e.g. *"Two point three million — what an absolute steal"*
  is `ask_pricing` + `sarcastic`, only audible on listen.
- **Tool-error capture** — `search_listings` raises on a malformed zip,
  `schedule_tour` raises on a malformed date, and `get_school_rating` fails
  on ~20% of inputs (seeded by name). All show up as red runs in the UI.

## Layout

| File | Purpose |
| --- | --- |
| `agent.py` | Real-estate chatbot built with `langchain.agents.create_agent` (Claude Sonnet 4.6). |
| `tools.py` | `@tool` functions: `search_listings`, `get_school_rating` (flaky), `schedule_tour`. |
| `load_gen.py` | 8 scripted conversations → 8 traced threads in LangSmith. |
| `conversations.py` | 10 hand-authored multi-turn examples (mix of satisfiable / not). |
| `conversation_dataset.py` | Uploads the conversation dataset (`zlw-conversations`). |
| `conversation_eval.py` | Runs the conversation experiment via `evaluate(...)`. |
| `voice_clips.py` | 17 (id, intent, tonality, text, style, voice) entries — includes 3 adversarial sarcastic clips. |
| `generate_audio.py` | Gemini TTS → `audio/*.wav`. |
| `voice_dataset.py` | Uploads the single-clip voice dataset (`zlw-voice-eval`) with WAV attachments and dual labels. |
| `voice_target.py` | Multimodal Gemini classifier predicting both intent and tonality. |
| `voice_eval.py` | Runs the voice experiment via `evaluate(...)`. |
| `voice_conversations.py` | 6 short two-speaker conversations (turns + voices + outcome label). |
| `generate_conversation_audio.py` | Gemini multi-speaker TTS → one combined WAV per conversation in `audio/conversations/`. |
| `voice_conversation_dataset.py` | Uploads the conversation dataset (`zlw-voice-conversations`). |
| `voice_conversation_target.py` | Multimodal Gemini classifier predicting an outcome label from the whole call. |
| `voice_conversation_eval.py` | Runs the conversation-level experiment with the multimodal `conversation_quality` judge. |
| `evaluators.py` | All shared evaluators (conversation + voice). Includes `response_satisfies_user_strict`, the deliberately-biased Align Evals demo target. |
| `align_setup.py` | Creates the `zlw-align-satisfies-strict` annotation queue and enqueues the latest strict-judge experiment runs. |
| `align_summary.py` | Terminal-side recap: per-run agreement table between the strict judge and human `satisfied` labels. |
| `scripts/investigate.sh` | `langsmith` CLI cookbook for triaging traces (incl. annotation queues + feedback). |

## Quickstart

1. **Configure secrets.** Copy `.env.example` to `.env` and fill in keys.
   You need `LANGSMITH_API_KEY`, `ANTHROPIC_API_KEY`, and `GEMINI_API_KEY`.

   ```bash
   cp .env.example .env
   ```

2. **Install dependencies.**

   ```bash
   uv sync
   ```

3. **Generate a batch of threaded production traces.** Drives the chatbot
   through 8 scripted conversations, each tagged with a fresh `thread_id`.

   ```bash
   uv run python load_gen.py
   ```

   Open LangSmith → project `zlw-evals` → **Threads** tab. You'll see 8
   threads, each with multiple turns. Some include red (errored) tool runs
   for the bad-zip and flaky-school cases.

4. **Run the conversation experiment.** Uploads the dataset (idempotent),
   replays each example through the agent, and scores the final reply.

   ```bash
   uv run python conversation_dataset.py
   uv run python conversation_eval.py
   ```

   The experiment page shows three columns of scores: `tool_trajectory`,
   `no_unhandled_errors`, `response_satisfies_user`.

5. **Run the voice experiment.** Synthesizes WAVs (idempotent — skips
   existing files), uploads as attachments, classifies with Gemini, and
   scores with both deterministic and multimodal-LLM-as-judge evaluators.

   ```bash
   uv run python generate_audio.py
   uv run python voice_dataset.py
   uv run python voice_eval.py
   ```

   The dataset view shows playable audio attachments next to each example;
   the experiment view shows five scores per example: `intent_match`,
   `tonality_match`, `judge_intent_correct`, `judge_tonality_correct`,
   `judge_clarity`. The 3 sarcastic clips and any frustrated/satisfied
   clips are where tonality scoring earns its keep — sort the experiment
   by `tonality_match` to see where the model misses the emotional register.

6. **Run the conversation-level experiment.** Synthesizes 6 short two-speaker
   phone calls via Gemini multi-speaker TTS (one combined WAV per call),
   uploads them with a coarse `outcome` label, and runs an experiment where
   a multimodal LLM-as-judge **listens to the whole conversation** and
   grades it on four axes.

   ```bash
   uv run python generate_conversation_audio.py
   uv run python voice_conversation_dataset.py
   uv run python voice_conversation_eval.py
   ```

   The experiment view shows per-conversation scores:
   `outcome_matches_expected` (deterministic), `customer_satisfied`,
   `agent_helpful` (1-5), `tone_progression` (declined / stable / improved →
   0 / 1 / 2), `escalation_detected`. The same `conversation_quality`
   evaluator code in `evaluators.py` is the shape you would deploy as a
   LangSmith **online evaluator** wired to a project of voice traces —
   listen to the audio, return scores. Running it offline first is the
   canonical way to develop and validate that judge before turning it on
   in production.

7. **Demonstrate Align Evals.** Calibrate a deliberately-biased LLM-as-judge
   against human-corrected scores. The strict judge
   (`response_satisfies_user_strict` in `evaluators.py`) is hand-prompted to
   under-score — it punishes any apology, caveat, or clarifying question.
   That guarantees a meaningful disagreement with humans on day one, which
   is the headroom Align Evals exists to close.

   ```bash
   uv run python conversation_eval.py   # produces both the balanced and strict judge columns
   uv run python align_setup.py         # creates the zlw-align-satisfies-strict queue + enqueues runs
   ```

   The setup script prints the annotation queue URL. Then in the LangSmith UI:

   a. Open the queue and label each of the 10 runs with the correct
      `satisfied` 0/1 score per the rubric (a balanced grader counts an
      "appropriate apology for an unfulfillable request" as satisfied).

   b. Datasets & Experiments → Evaluators → `response_satisfies_user_strict`
      → **Align with experiment data** → pick the queue → **Start Alignment**.
      The playground shows the alignment score (% of runs where the judge
      agrees with humans). Sort by misalignment to find the worst rows.

   c. Iterate the prompt — typical fix is removing the "no apologies / no
      clarifying questions / no partial answers" clause. Re-run alignment
      to watch the score climb. Save once you're happy. LangSmith stores
      your corrections as few-shot examples for the self-improving loop.

   d. ```bash
      uv run python align_summary.py
      ```
      prints a per-run agreement table mirroring the playground's score —
      a sanity check from the terminal.

   e. Copy the improved prompt back into `evaluators.py` (replacing the
      strict variant's body), then re-run `conversation_eval.py`. Compare
      the new experiment's strict-judge column to the original — the
      under-scoring bias should be gone.

   The full demo arc: judge ships biased → humans correct it → playground
   proves alignment → updated prompt fixes the experiment.

8. **Investigate traces from the terminal (extra credit).**

   ```bash
   curl -fsSL https://cli.langsmith.com/install.sh | sh
   ./scripts/investigate.sh                 # survey
   ./scripts/investigate.sh trace <run-id>  # full trace dump
   ```

   The script demonstrates a triage workflow: list error runs, dump a
   trace to JSON, list threads, snapshot datasets, and compare experiments.
   Flow is shaped around the human question "what's failing and why?"
   rather than just enumerating CLI commands.

## Notes

- **Models.** Chatbot uses `claude-sonnet-4-6`; everything Gemini-side
  (TTS, voice classifier, both LLM-as-judge graders) uses `gemini-2.5-flash`.
  Using a different family for judges than the system under test reduces
  self-evaluation bias.
- **Tool errors are intentional.** `search_listings("ABC123", ...)` raises;
  `get_school_rating(name)` raises on ~20% of names (seeded by hash so a
  given name behaves consistently); `schedule_tour(date="June 15")` raises
  unless the date is ISO-8601. The agent's recovery path (apologize / ask
  for clarification / retry) is itself part of what we evaluate.
- **Thread vs. experiment.** Threads come from `load_gen.py` and live in
  the project's Threads tab. The conversation experiment is a separate
  offline replay over `conversations.py`; it produces an Experiments page
  with per-example scores. Both demonstrate "evaluating multi-turn
  conversations" but at different points in the lifecycle.
- **Idempotency.** Dataset uploads no-op if the dataset already exists;
  delete in the LangSmith UI to refresh. Audio generation skips files
  that already exist.
- **CLI is alpha.** Commands and flags in `scripts/investigate.sh` may
  drift; see https://docs.langchain.com/langsmith/langsmith-cli.
