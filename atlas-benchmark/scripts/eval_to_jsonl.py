"""Convert Inspect .eval files to clean JSONL for analysis."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path


def convert_eval_to_jsonl(eval_path: Path) -> list[dict]:
    """Extract per-sample results from a single .eval zip archive."""
    records = []

    with zipfile.ZipFile(eval_path, "r") as z:
        # Get model name from journal
        start = json.loads(z.read("_journal/start.json"))
        model = start["eval"]["model"]

        # Process each sample
        sample_files = sorted(
            n for n in z.namelist() if n.startswith("samples/")
        )

        for sf in sample_files:
            sample = json.loads(z.read(sf))
            metadata = sample.get("metadata", {})
            scores = sample.get("scores", {}).get("atlas_scorer", {})

            # Parse scoring details from explanation JSON string
            scoring_details = {}
            explanation = scores.get("explanation", "")
            if explanation:
                try:
                    scoring_details = json.loads(explanation)
                except json.JSONDecodeError:
                    pass

            score_metadata = scores.get("metadata", {})

            record = {
                "scenario_id": sample["id"],
                "model": model,
                "tier": metadata.get("tier"),
                "domains": metadata.get("domains", []),
                "overall_score": scores.get("value", 0.0),
                "scoring_details": scoring_details,
                "tools_called": score_metadata.get("tools_called", []),
                "agent_answer": scores.get("answer", ""),
                "epoch": sample.get("epoch", 1),
            }
            records.append(record)

    return records


def convert_directory(input_dir: Path, output_path: Path) -> int:
    """Convert all .eval files in a directory to a single JSONL file."""
    eval_files = sorted(input_dir.glob("*.eval"))
    if not eval_files:
        print(f"No .eval files found in {input_dir}")
        return 0

    all_records = []
    for eval_file in eval_files:
        records = convert_eval_to_jsonl(eval_file)
        all_records.extend(records)
        print(f"  {eval_file.name}: {len(records)} samples")

    with open(output_path, "w") as f:
        for record in all_records:
            f.write(json.dumps(record) + "\n")

    print(f"Wrote {len(all_records)} records to {output_path}")
    return len(all_records)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python scripts/eval_to_jsonl.py <input_dir> -o <output.jsonl>")
        print("       python scripts/eval_to_jsonl.py results/tier1/ -o results/gpt4o_mini_tier1.jsonl")
        sys.exit(1)

    input_dir = Path(sys.argv[1])
    if "-o" in sys.argv:
        output_path = Path(sys.argv[sys.argv.index("-o") + 1])
    else:
        output_path = Path(f"{input_dir.name}_results.jsonl")

    if not input_dir.is_dir():
        print(f"Error: {input_dir} is not a directory")
        sys.exit(1)

    count = convert_directory(input_dir, output_path)
    if count == 0:
        sys.exit(1)
