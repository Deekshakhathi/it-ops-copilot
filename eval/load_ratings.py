"""Validate a completed human ratings CSV and refresh the evaluation summary."""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.summarize import summarize_results


def validate_ratings(path: Path) -> None:
    required = {"prompt_id", "model", "variant", "rating", "comment"}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Ratings CSV is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            if row.get("rating", "").strip() and not 1 <= int(row["rating"]) <= 5:
                raise ValueError(f"Rating must be 1-5 for prompt {row['prompt_id']}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=ROOT / "eval/results/run.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "eval/results/summary.md")
    args = parser.parse_args()
    validate_ratings(args.ratings)
    records = [
        json.loads(line)
        for line in args.results.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summarize_results(records, args.out, ratings_path=args.ratings)
    print(f"Loaded ratings and wrote {args.out}")


if __name__ == "__main__":
    main()
