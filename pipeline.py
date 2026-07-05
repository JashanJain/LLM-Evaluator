"""
The main script: run every question in the dataset against every model,
score the answers, and save everything to a CSV so the dashboard can
read it.

Run it with:
    python pipeline.py
"""

import time
import pandas as pd

from config import MODELS_TO_TEST, check_keys_are_set
from model_clients import call_model
from metrics import word_overlap_score, judge_answer

DATASET_PATH = "sample_dataset.csv"
RESULTS_PATH = "results.csv"

# Rough free-tier reference: as of writing, both Gemini's and Groq's free
# tiers cost $0 per token, so estimated cost is 0 unless you swap in a
# paid model later. Keeping this dict means that swap is a one-line change.
COST_PER_1K_TOKENS = {
    "gemini-flash": 0.0,
    "llama-70b": 0.0,
    "llama-8b": 0.0,
}

# Small pause between calls so a free-tier run doesn't trip rate limits.
SECONDS_BETWEEN_CALLS = 1


def run_benchmark():
    check_keys_are_set()
    dataset = pd.read_csv(DATASET_PATH)
    rows_of_results = []

    total_calls = len(dataset) * len(MODELS_TO_TEST)
    call_number = 0

    for _, row in dataset.iterrows():
        for model_label, model_config in MODELS_TO_TEST.items():
            call_number += 1
            print(f"[{call_number}/{total_calls}] {model_label} -> question {row['id']}")

            response = call_model(
                model_config["provider"], model_config["model_name"], row["question"]
            )

            if response.error:
                print(f"   ! {model_label} failed: {response.error}")

            overlap_score = word_overlap_score(response.text, row["expected_answer"])
            judge_scores = judge_answer(
                question=row["question"],
                context=row["context"],
                expected_answer=row["expected_answer"],
                model_answer=response.text,
            )

            total_tokens = response.input_tokens + response.output_tokens
            estimated_cost = (total_tokens / 1000) * COST_PER_1K_TOKENS.get(model_label, 0.0)

            rows_of_results.append({
                "question_id": row["id"],
                "model": model_label,
                "question": row["question"],
                "model_answer": response.text,
                "expected_answer": row["expected_answer"],
                "word_overlap_score": overlap_score,
                "accuracy": judge_scores.get("accuracy"),
                "faithfulness": judge_scores.get("faithfulness"),
                "hallucination_risk": judge_scores.get("hallucination_risk"),
                "judge_reason": judge_scores.get("reason"),
                "latency_seconds": response.latency_seconds,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "estimated_cost_usd": round(estimated_cost, 6),
                "error": response.error,
            })

            time.sleep(SECONDS_BETWEEN_CALLS)

    results_df = pd.DataFrame(rows_of_results)
    results_df.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {len(results_df)} rows to {RESULTS_PATH}")
    print_summary(results_df)


def print_summary(results_df: pd.DataFrame):
    """Quick console summary, so you don't have to open the dashboard
    just to see which model came out ahead."""
    print("\n--- Average scores per model ---")
    summary = results_df.groupby("model").agg(
        avg_accuracy=("accuracy", "mean"),
        avg_faithfulness=("faithfulness", "mean"),
        avg_hallucination_risk=("hallucination_risk", "mean"),
        avg_latency_seconds=("latency_seconds", "mean"),
        total_cost_usd=("estimated_cost_usd", "sum"),
    ).round(2)
    print(summary)


if __name__ == "__main__":
    run_benchmark()
