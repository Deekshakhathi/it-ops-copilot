"""Metrics, Markdown summary, charts, and human-rating template for eval runs."""

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFIG = json.loads((ROOT / "eval/config.json").read_text())
NUMBER_RE = re.compile(r"(?<![\w-])\d+(?:\.\d+)?%?(?![\w-])")
TICKET_RE = re.compile(r"\b[A-Z]{2,10}-\d+\b", re.I)
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T[\w:.+-]+Z?)?\b")


def extract_numbers(text: str) -> list[float]:
    """Extract numeric claims while excluding ticket IDs and ISO date parts."""
    without_dates = DATE_RE.sub(" ", text)
    without_ids = TICKET_RE.sub(" ", without_dates)
    values = []
    for token in NUMBER_RE.findall(without_ids):
        token = token.rstrip("%")
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float | None:
    """Compute precision@k against the supplied relevant ticket set."""
    if not relevant_ids:
        return None
    top = retrieved_ids[:k]
    return sum(ticket_id in set(relevant_ids) for ticket_id in top) / max(1, k)


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float | None:
    """Compute recall@k against the supplied relevant ticket set."""
    if not relevant_ids:
        return None
    relevant = set(relevant_ids)
    return len(set(retrieved_ids[:k]) & relevant) / len(relevant)


def _all_ids(value: Any) -> set[str]:
    if isinstance(value, dict):
        found = set()
        if isinstance(value.get("ticket_id"), str):
            found.add(value["ticket_id"].upper())
        for nested in value.values():
            found.update(_all_ids(nested))
        return found
    if isinstance(value, list):
        found = set()
        for nested in value:
            found.update(_all_ids(nested))
        return found
    return set()


def _all_numbers(value: Any) -> list[float]:
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        return extract_numbers(value)
    if isinstance(value, dict):
        return [number for nested in value.values() for number in _all_numbers(nested)]
    if isinstance(value, list):
        return [number for nested in value for number in _all_numbers(nested)]
    return []


def _matches(value: float, candidates: list[float], tolerance: float) -> bool:
    return any(math.isclose(value, candidate, rel_tol=tolerance, abs_tol=tolerance) for candidate in candidates)


def score_record(record: dict[str, Any], tolerance: float | None = None, top_k: int | None = None) -> dict[str, Any]:
    """Calculate rule-based numeric, groundedness, structured, and retrieval scores."""
    tolerance = CONFIG["numerical_tolerance"] if tolerance is None else tolerance
    top_k = CONFIG["top_k"] if top_k is None else top_k
    output = str(record.get("answer", ""))
    numbers = extract_numbers(output)
    expected = _all_numbers(record.get("ground_truth", {}).get("expected_numbers", []))
    context = record.get("evaluation_context", {})
    context_numbers = _all_numbers(context)
    relevant = record.get("ground_truth", {}).get("relevant_ticket_ids", [])
    retrieved = record.get("retrieved_ids", [])
    context_ids = _all_ids(context)
    output_ids = {match.upper() for match in TICKET_RE.findall(output)}
    numeric_supported = [_matches(number, context_numbers, tolerance) for number in numbers]
    citation_supported = [ticket_id in context_ids for ticket_id in output_ids]
    claim_support = numeric_supported + citation_supported
    groundedness = (
        sum(claim_support) / len(claim_support)
        if claim_support
        else 1.0
    )
    numerical_accuracy = None
    if expected:
        matched = 0
        unused_expected = list(expected)
        for number in numbers:
            match = next(
                (
                    index
                    for index, candidate in enumerate(unused_expected)
                    if math.isclose(
                        number,
                        candidate,
                        rel_tol=tolerance,
                        abs_tol=tolerance,
                    )
                ),
                None,
            )
            if match is not None:
                matched += 1
                unused_expected.pop(match)
        numerical_accuracy = matched / max(len(numbers), len(expected))
    return {
        "extracted_numbers": numbers,
        "numerical_accuracy": numerical_accuracy,
        "groundedness": groundedness,
        "hallucination_rate": 1.0 - groundedness,
        "precision_at_k": (
            precision_at_k(retrieved, relevant, top_k)
            if record.get("group") == "retrieval"
            else None
        ),
        "recall_at_k": (
            recall_at_k(retrieved, relevant, top_k)
            if record.get("group") == "retrieval"
            else None
        ),
        "first_attempt_valid": record.get("first_attempt_valid"),
        "used_fallback": record.get("used_fallback"),
    }


def _mean(values: list[float | int | None]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return sum(clean) / len(clean) if clean else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return float(sorted(values)[min(len(values) - 1, math.ceil(percentile * len(values)) - 1)])


def _model_price(model: str) -> dict[str, float]:
    price_table = CONFIG["prices_per_1k_tokens"]
    return price_table.get(model, price_table["default"])


def aggregate_groups(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[(record["model"], record["variant"])].append(record)
    rows = []
    for (model, variant), group in sorted(grouped.items()):
        scores = [score_record(record) for record in group]
        latencies = [float(record.get("latency_seconds", 0)) for record in group]
        price = _model_price(model)
        cost = sum(
            (record.get("input_tokens_estimate", 0) * price["input"]
             + record.get("output_tokens_estimate", 0) * price["output"]) / 1000
            for record in group
        )
        rows.append({
            "model": model,
            "variant": variant,
            "runs": len(group),
            "numerical_accuracy": _mean([score["numerical_accuracy"] for score in scores]),
            "groundedness": _mean([score["groundedness"] for score in scores]),
            "hallucination_rate": _mean([score["hallucination_rate"] for score in scores]),
            "first_attempt_valid": _mean([
                None if score["first_attempt_valid"] is None
                else float(score["first_attempt_valid"])
                for score in scores
            ]),
            "fallback_rate": _mean([
                None if score["used_fallback"] is None
                else float(score["used_fallback"])
                for score in scores
            ]),
            "precision_at_k": _mean([score["precision_at_k"] for score in scores]),
            "recall_at_k": _mean([score["recall_at_k"] for score in scores]),
            "llm_judge_groundedness": _mean([
                record.get("llm_judge", {}).get("groundedness")
                for record in group
                if isinstance(record.get("llm_judge"), dict)
            ]),
            "latency_mean": _mean(latencies),
            "latency_p95": _percentile(latencies, 0.95),
            "approx_cost": cost,
            "human_rating": None,
        })
    return rows


def load_human_ratings(path: Path | None) -> dict[tuple[str, str], float]:
    if path is None or not path.exists():
        return {}
    collected: dict[tuple[str, str], list[int]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if not row.get("rating", "").strip():
                continue
            rating = int(row["rating"])
            if not 1 <= rating <= 5:
                raise ValueError(f"Rating must be 1-5 for prompt {row.get('prompt_id')}.")
            collected[(row["model"], row["variant"])].append(rating)
    return {key: sum(values) / len(values) for key, values in collected.items()}


def _tradeoff_scores(rows: list[dict[str, Any]]) -> None:
    weights = CONFIG["tradeoff_weights"]
    for metric, weight, invert in (
        ("numerical_accuracy", weights["numerical_accuracy"], False),
        ("groundedness", weights["groundedness"], False),
        ("latency_mean", weights["latency"], True),
        ("approx_cost", weights["cost"], True),
    ):
        values = [row[metric] for row in rows if row[metric] is not None]
        minimum, maximum = min(values, default=0), max(values, default=0)
        for row in rows:
            value = row[metric]
            normalized = 1.0 if maximum == minimum else (
                (value - minimum) / (maximum - minimum)
            )
            if invert:
                normalized = 1.0 - normalized
            row["tradeoff_score"] = row.get("tradeoff_score", 0.0) + weight * normalized


def write_charts(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    labels = [f"{row['model']}\n{row['variant']}" for row in rows]
    metrics = [
        ("numerical_accuracy", "Numerical accuracy", True),
        ("groundedness", "Groundedness", True),
        ("latency_mean", "Mean latency (s)", False),
        ("approx_cost", "Approx. cost", False),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    for axis, (key, title, percentage) in zip(axes.flat, metrics):
        values = [row[key] or 0 for row in rows]
        axis.bar(range(len(labels)), values, color="#4472C4")
        axis.set_title(title)
        axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=7)
        if percentage:
            axis.set_ylim(0, 1)
    figure.tight_layout()
    figure.savefig(output_dir / "evaluation_metrics.png", dpi=150)
    plt.close(figure)


def summarize_results(
    records: list[dict[str, Any]],
    output_path: Path,
    ratings_path: Path | None = None,
) -> str:
    """Write summary.md and metric charts; return the Markdown content."""
    rows = aggregate_groups(records)
    ratings = load_human_ratings(ratings_path)
    for row in rows:
        row["human_rating"] = ratings.get((row["model"], row["variant"]))
    _tradeoff_scores(rows)
    winner = max(rows, key=lambda row: row["tradeoff_score"]) if rows else None
    lines = [
        "# IT Ops Copilot Evaluation",
        "",
        f"Runs summarized: **{len(records)}**.",
        "",
        "| Model | Variant | Runs | Numeric accuracy | Groundedness | LLM judge | Hallucination | First-attempt valid | Fallback | Precision@5 | Recall@5 | Mean latency (s) | P95 latency (s) | Approx. cost | Human rating | Trade-off |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        values = [
            row["model"], row["variant"], str(row["runs"]),
            _fmt_pct(row["numerical_accuracy"]), _fmt_pct(row["groundedness"]),
            _fmt_pct(row["llm_judge_groundedness"]), _fmt_pct(row["hallucination_rate"]),
            _fmt_pct(row["first_attempt_valid"]),
            _fmt_pct(row["fallback_rate"]), _fmt_pct(row["precision_at_k"]),
            _fmt_pct(row["recall_at_k"]), _fmt(row["latency_mean"]),
            _fmt(row["latency_p95"]), f"${row['approx_cost']:.6f}",
            _fmt(row["human_rating"]), f"{row['tradeoff_score']:.3f}",
        ]
        if winner is row:
            values[0] = f"**{values[0]} (best)**"
        line = "| " + " | ".join(values) + " |"
        lines.append(line)
    if winner:
        lines.extend([
            "",
            (
                f"**Best weighted trade-off:** {winner['model']} / {winner['variant']} "
                f"(score {winner['tradeoff_score']:.3f}; weighted accuracy, groundedness, "
                "latency, and estimated cost)."
            ),
        ])
    lines.extend([
        "",
        "Metrics are rule-based estimates. Numerical accuracy compares output numbers "
        "against prompt ground truth with a count-sensitive match score; groundedness "
        "checks numeric and ticket-ID claims against stored context. Precision/recall "
        "are reported for retrieval prompts with non-empty relevant-ticket labels. "
        "Step 2 variants affect analytics report prompts; agent and retrieval prompts "
        "retain their existing dedicated strategies.",
        "",
        "Cost is approximate and uses `eval/config.json`; zero-priced local models report "
        "zero estimated API cost. Human ratings are included when `--ratings` points to "
        "a completed ratings CSV.",
        "",
        "Charts: `evaluation_metrics.png`.",
        "",
    ])
    content = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    write_charts(rows, output_path.parent)
    return content


def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def write_human_template(records: list[dict[str, Any]], path: Path) -> None:
    """Write a rating sheet once; never overwrite a user's filled template."""
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["prompt_id", "model", "variant", "prompt", "output", "rating", "comment"],
        )
        writer.writeheader()
        for record in records:
            writer.writerow({
                "prompt_id": record.get("prompt_id"),
                "model": record.get("model"),
                "variant": record.get("variant"),
                "prompt": record.get("prompt"),
                "output": record.get("answer"),
                "rating": "",
                "comment": "",
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "eval/results/run.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "eval/results/summary.md")
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    records = [
        json.loads(line)
        for line in args.results.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    summarize_results(records, args.out, args.ratings)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
