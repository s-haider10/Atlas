#!/bin/bash
# Full benchmark run across all models and tiers
set -euo pipefail

MODELS=(
    "openai/gpt-4o-mini"
    "anthropic/claude-3-5-haiku-latest"
    "google/gemini-1.5-flash"
    "together/meta-llama/Llama-3.1-70B-Instruct"
    "deepseek/deepseek-chat"
)

for model in "${MODELS[@]}"; do
    echo "=== Running: $model ==="
    for tier in 1 2 3; do
        echo "  Tier $tier..."
        inspect eval tasks/atlas_task.py \
            --model "$model" \
            --epochs 3 \
            -T "tier=$tier" \
            --log-dir "results/full_run"
    done
done

# GPT-4o targeted subset (Tier 1 only, 1 epoch)
echo "=== Running: GPT-4o (targeted) ==="
inspect eval tasks/atlas_task.py \
    --model openai/gpt-4o \
    --epochs 1 \
    -T tier=1 \
    --log-dir results/full_run

echo "=== Full run complete ==="
