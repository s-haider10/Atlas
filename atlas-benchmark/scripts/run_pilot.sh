#!/bin/bash
# Run 5 pilot scenarios with GPT-4o-mini
set -euo pipefail

echo "=== ATLAS Pilot Run ==="
echo "Running pilot scenarios..."

inspect eval tasks/atlas_task.py \
    --model openai/gpt-4o-mini \
    --limit 5 \
    --log-dir results/pilot

echo "=== Pilot complete ==="
echo "Logs at: results/pilot/"
