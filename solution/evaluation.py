"""Calculate the five required metrics on labelled evaluation data."""

import json
import math
import os
import subprocess
from pathlib import Path


def f1_score(expected, predicted):
    tp = sum(gold and actual for gold, actual in zip(expected, predicted))
    fp = sum(not gold and actual for gold, actual in zip(expected, predicted))
    fn = sum(gold and not actual for gold, actual in zip(expected, predicted))
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 1.0


def calculate_metrics(gold, predictions):
    count = len(gold)
    if not count or count != len(predictions):
        raise ValueError("Evaluation requires a nonempty dataset with one prediction per ticket.")
    eligible = [i for i, item in enumerate(gold) if item["relevant_source_ids"]]
    hits = sum(bool(set(gold[i]["relevant_source_ids"]) &
                    {citation["id"] for citation in predictions[i]["citations"]})
               for i in eligible)
    metrics = {
        "solvability_accuracy": sum(
            item["solvable_by_ai"] == prediction["solvable_by_ai"]["value"]
            for item, prediction in zip(gold, predictions)) / count,
        "clarity_f1": f1_score([not item["is_clear"] for item in gold],
                              [not p["clarity"]["is_clear"] for p in predictions]),
        "technical_routing_f1": f1_score([item["requires_technical_team"] for item in gold],
                                         [p["requires_technical_team"] for p in predictions]),
        "citation_hit_rate": hits / len(eligible) if eligible else 0.0,
        "avg_cost_usd_per_ticket": sum(p["telemetry"]["cost_usd"] for p in predictions) / count,
    }
    return {key: round(value, 4) for key, value in metrics.items()}


def candidate_name():
    name = os.environ.get("CANDIDATE_NAME", "").strip()
    if name:
        return name
    try:
        git_name = subprocess.run(["git", "config", "user.name"], capture_output=True,
                                  text=True, check=True, timeout=3).stdout.strip()
        return git_name or "Unspecified"
    except (OSError, subprocess.SubprocessError):
        return "Unspecified"


def evaluate(assistant, gold_path, out_path):
    data = json.loads(Path(gold_path).read_text(encoding="utf-8-sig"))
    predictions = [assistant.predict(item["input"]) for item in data]
    metrics = calculate_metrics([item["gold"] for item in data], predictions)
    result = {
        "schema_version": "1.0",
        "candidate_name": candidate_name(),
        "dataset": Path(gold_path).name,
        "n_tickets": len(data),
        "metrics": metrics,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    latencies = sorted(p["telemetry"]["latency_ms"] for p in predictions)
    p95 = latencies[math.ceil(0.95 * len(latencies)) - 1] / 1000
    within_target = sum(ms <= 15000 for ms in latencies) / len(latencies)
    print(json.dumps(result, indent=2))
    print(f"p95_latency_seconds: {p95:.6f}")
    print(f"tickets_within_15_seconds: {within_target:.1%}")
