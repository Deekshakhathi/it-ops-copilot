# IT Ops Copilot Evaluation

Runs summarized: **30**.

| Model | Variant | Runs | Numeric accuracy | Groundedness | LLM judge | Hallucination | First-attempt valid | Fallback | Precision@5 | Recall@5 | Mean latency (s) | P95 latency (s) | Approx. cost | Human rating | Trade-off |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **mock-cloud (best)** | cot_style | 5 | 0.0% | 100.0% | — | 0.0% | 100.0% | 0.0% | 40.0% | 7.4% | 0.032 | 0.155 | $0.000000 | — | 0.900 |
| mock-cloud | few_shot | 5 | 0.0% | 100.0% | — | 0.0% | 100.0% | 0.0% | 40.0% | 7.4% | 0.041 | 0.199 | $0.000000 | — | 0.857 |
| mock-cloud | zero_shot | 5 | 0.0% | 100.0% | — | 0.0% | 100.0% | 0.0% | 40.0% | 7.4% | 0.053 | 0.255 | $0.000000 | — | 0.800 |
| mock-local | cot_style | 5 | 0.0% | 100.0% | — | 0.0% | 100.0% | 0.0% | 40.0% | 7.4% | 0.039 | 0.190 | $0.000000 | — | 0.865 |
| mock-local | few_shot | 5 | 0.0% | 100.0% | — | 0.0% | 100.0% | 0.0% | 40.0% | 7.4% | 0.035 | 0.171 | $0.000000 | — | 0.884 |
| mock-local | zero_shot | 5 | 0.0% | 100.0% | — | 0.0% | 100.0% | 0.0% | 40.0% | 7.4% | 0.038 | 0.187 | $0.000000 | — | 0.869 |

**Best weighted trade-off:** mock-cloud / cot_style (score 0.900; weighted accuracy, groundedness, latency, and estimated cost).

Metrics are rule-based estimates. Numerical accuracy compares output numbers against prompt ground truth with a count-sensitive match score; groundedness checks numeric and ticket-ID claims against stored context. Precision/recall are reported for retrieval prompts with non-empty relevant-ticket labels. Step 2 variants affect analytics report prompts; agent and retrieval prompts retain their existing dedicated strategies.

Cost is approximate and uses `eval/config.json`; zero-priced local models report zero estimated API cost. Human ratings are included when `--ratings` points to a completed ratings CSV.

Charts: `evaluation_metrics.png`.
