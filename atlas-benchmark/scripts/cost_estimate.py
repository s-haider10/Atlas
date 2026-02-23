"""Pre-run cost estimation for ATLAS benchmark."""

from __future__ import annotations

from pathlib import Path

import yaml

AVG_INPUT_TOKENS_PER_RUN = 16_000
AVG_OUTPUT_TOKENS_PER_RUN = 4_000
TRAJECTORY_GROWTH_FACTOR = 2.5


def estimate_cost(
    models_config_path: Path,
    num_scenarios: int = 120,
    epochs: int = 3,
    targeted_scenarios: int = 40,
    targeted_epochs: int = 1,
) -> dict:
    """Estimate total API costs for the benchmark run."""
    with open(models_config_path) as f:
        config = yaml.safe_load(f)

    estimates = {}
    total = 0.0

    for model_cfg in config["models"]:
        model_id = model_cfg["id"]
        cost_in = model_cfg["cost_per_1m_input"] / 1_000_000
        cost_out = model_cfg["cost_per_1m_output"] / 1_000_000
        role = model_cfg.get("role", "")

        if "targeted" in role:
            runs = targeted_scenarios * targeted_epochs
        else:
            runs = num_scenarios * epochs

        input_cost = runs * AVG_INPUT_TOKENS_PER_RUN * TRAJECTORY_GROWTH_FACTOR * cost_in
        output_cost = runs * AVG_OUTPUT_TOKENS_PER_RUN * TRAJECTORY_GROWTH_FACTOR * cost_out
        model_cost = input_cost + output_cost

        estimates[model_id] = {
            "runs": runs,
            "input_cost": round(input_cost, 2),
            "output_cost": round(output_cost, 2),
            "total_cost": round(model_cost, 2),
        }
        total += model_cost

    # Judging cost (GPT-4o-mini for all runs across all models)
    total_judge_runs = sum(
        e["runs"] for e in estimates.values() if isinstance(e, dict)
    )
    judge_cost_in = 0.15 / 1_000_000
    judge_cost_out = 0.60 / 1_000_000
    judge_total = total_judge_runs * (
        AVG_INPUT_TOKENS_PER_RUN * judge_cost_in + 1000 * judge_cost_out
    )

    estimates["judge_total"] = round(judge_total, 2)
    estimates["grand_total"] = round(total + judge_total, 2)

    return estimates


if __name__ == "__main__":
    configs_dir = Path(__file__).parent.parent / "configs"
    est = estimate_cost(configs_dir / "models.yaml")

    print("=== ATLAS Cost Estimate ===\n")
    for key, val in est.items():
        if isinstance(val, dict):
            print(f"{key}:")
            for k, v in val.items():
                print(f"  {k}: {v}")
            print()
        else:
            print(f"{key}: ${val}\n")
