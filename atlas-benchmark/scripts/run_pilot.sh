#!/bin/bash
# Run 5 pilot scenarios with GPT-4o-mini (live API calls)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Load API keys from .env
if [ -f "$PROJECT_DIR/.env" ]; then
    set -a
    source "$PROJECT_DIR/.env"
    set +a
    echo "Loaded API keys from .env"
fi

echo "=== ATLAS Pilot Run (LIVE) ==="
echo "Running 5 pilot scenarios with GPT-4o-mini..."

cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR:${PYTHONPATH:-}"
inspect eval tasks/atlas_task.py \
    --model openai/gpt-4o-mini \
    --limit 5 \
    --log-dir results/pilot

echo "=== Pilot complete ==="
echo "Logs at: results/pilot/"
