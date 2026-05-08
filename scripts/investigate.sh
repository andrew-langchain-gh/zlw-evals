#!/usr/bin/env bash
# Trace-investigation cookbook using the (alpha) `langsmith` CLI.
#
# Install once:
#   curl -fsSL https://cli.langsmith.com/install.sh | sh
#
# Auth: this script auto-loads ../.env (LANGSMITH_API_KEY, LANGSMITH_PROJECT,
# LANGSMITH_ENDPOINT) so you don't need to export anything yourself.
#
# Each section below is a self-contained workflow. Read the comments for
# *why* it's useful — the demo's value is the workflow, not just the command.
#
# CLI is alpha; flags and output schemas may change between releases.
# See: https://docs.langchain.com/langsmith/langsmith-cli

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="$SCRIPT_DIR/../.env"
if [[ -f "$ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
else
    echo "warn: $ENV_FILE not found; relying on already-exported env" >&2
fi

if [[ -z "${LANGSMITH_API_KEY:-}" ]]; then
    echo "error: LANGSMITH_API_KEY is not set (check .env)" >&2
    exit 1
fi

PROJECT="${LANGSMITH_PROJECT:-zlw-evals}"

echo "==> Project: $PROJECT"
echo

# 1. Find runs that errored in the last hour.
#
#    Why: triage. After a load_gen run or a dataset experiment, the fastest
#    way to spot regressions is to ask "what blew up recently?". The CLI
#    surfaces failed tool calls (search_listings/get_school_rating) the
#    same way the LangSmith UI does, but in a scriptable form.
echo "==> Recent error runs"
langsmith run list \
    --project "$PROJECT" \
    --error \
    --last-n-minutes 60 \
    --format pretty \
    --limit 10 \
    || echo "(no errors in window or CLI not installed)"
echo

# 2. List all conversation threads from the load generator.
#
#    Why: the load_gen.py script tags each scripted conversation with a
#    fresh thread_id. This command surfaces the same Threads tab the UI
#    shows — useful for picking a thread to deep-dive into.
echo "==> Threads in $PROJECT"
langsmith thread list \
    --project "$PROJECT" \
    --format pretty \
    --limit 20 \
    || echo "(no threads or CLI not installed)"
echo

# 3. Pull the full nested trace for a specific run.
#
#    Why: when triaging a single failure, dump the entire trace to a JSON
#    file and grep it locally — or pipe to Claude/another LLM for a summary
#    without leaving the terminal.
#
#    Usage:  ./investigate.sh trace <RUN_ID>
if [[ "${1:-}" == "trace" && -n "${2:-}" ]]; then
    RUN_ID="$2"
    OUT="/tmp/${RUN_ID}.json"
    echo "==> Exporting full trace for $RUN_ID -> $OUT"
    langsmith trace get "$RUN_ID" --full > "$OUT"
    echo "  size: $(wc -c <"$OUT") bytes"
    echo "  inspect:  jq '.runs | length' $OUT"
    echo "  summarize: cat $OUT | claude -p 'Summarize this trace and identify the failure'"
    exit 0
fi

# 4. Bulk-export all error traces for offline analysis.
#
#    Why: regression hunts. Pull every errored run from the last day,
#    stash to ./failed_runs/, and ask another tool to cluster them.
echo "==> Exporting all error traces from last 24h to ./failed_runs/"
mkdir -p ./failed_runs
langsmith trace export ./failed_runs \
    --project "$PROJECT" \
    --error \
    --last-n-minutes 1440 \
    --limit 50 \
    || echo "(export skipped — no errors or CLI not installed)"
echo

# 5. Compare conversation experiments side-by-side.
#
#    Why: when you change the prompt or model, you re-run conversation_eval.py
#    and want to verify scores haven't regressed. The CLI lists experiments
#    against a dataset; `experiment get` dumps full per-example feedback.
echo "==> Conversation experiments"
langsmith experiment list --dataset zlw-conversations --format pretty || true
echo
echo "==> Voice experiments (single-clip)"
langsmith experiment list --dataset zlw-voice-eval --format pretty || true
echo
echo "==> Voice conversation experiments (full-call multimodal)"
langsmith experiment list --dataset zlw-voice-conversations --format pretty || true
echo

# 6. Export a dataset to JSON for diffing changes (e.g. when adding new examples).
#
#    Why: dataset versioning / portability. Keeps an audit trail of what
#    examples shipped with each experiment.
echo "==> Snapshotting datasets to ./snapshots/"
mkdir -p ./snapshots
langsmith dataset export zlw-conversations ./snapshots/conversations.json || true
langsmith dataset export zlw-voice-eval          ./snapshots/voice.json              || true
langsmith dataset export zlw-voice-conversations ./snapshots/voice_conversations.json || true
echo

# 7. Align Evals — annotation queues + human-corrected feedback.
#
#    Why: the human-labeled `satisfied` corrections are the ground truth
#    LangSmith uses to recalibrate the strict LLM judge. Listing them
#    locally is faster than clicking through the UI when you just want a
#    progress check on labeling.
echo "==> Annotation queues in this workspace"
langsmith annotation-queue list --format pretty 2>/dev/null \
    || echo "(annotation-queue subcommand not available in this CLI build — see SDK align_summary.py)"
echo
echo "==> Human 'satisfied' corrections (Align Evals ground truth)"
langsmith feedback list \
    --project "$PROJECT" \
    --key satisfied \
    --format pretty \
    2>/dev/null \
    || echo "(no corrections yet; run align_setup.py and label the queue first)"
echo

cat <<'EOF'
Workflows:
  ./investigate.sh                  # run the survey above
  ./investigate.sh trace <run-id>   # full trace dump + suggested follow-ups
EOF
