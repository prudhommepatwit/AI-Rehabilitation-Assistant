"""Evaluate fact_extraction.py against manually labeled MedDialog rows.

The source messages are read locally but never printed or copied to this report.
Only row IDs, labeled facts, and aggregate metrics are emitted.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from typing import Any

from fact_extraction import extract_facts


def fact_key(fact: dict[str, Any]) -> tuple[Any, ...]:
    return (fact["type"], fact["value"], fact["status"], fact["body_site"], fact["affected_side"])


def score(gold: set[tuple[Any, ...]], predicted: set[tuple[Any, ...]]) -> tuple[int, int, int, float, float, float]:
    tp = len(gold & predicted)
    fp = len(predicted - gold)
    fn = len(gold - predicted)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return tp, fp, fn, precision, recall, f1


def ratio_ci(counts: list[tuple[int, int, int]], iterations: int = 2000) -> tuple[tuple[float, float], ...]:
    """Percentile bootstrap intervals, resampling messages as the sampling units."""
    rng = random.Random(20261020)
    samples: list[tuple[float, float, float]] = []
    for _ in range(iterations):
        tp = fp = fn = 0
        for index in (rng.randrange(len(counts)) for _ in counts):
            a, b, c = counts[index]
            tp += a
            fp += b
            fn += c
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        samples.append((precision, recall, f1))
    result = []
    for metric_index in range(3):
        values = sorted(sample[metric_index] for sample in samples)
        result.append((values[int(0.025 * iterations)], values[min(iterations - 1, int(0.975 * iterations))]))
    return tuple(result)


def field_agreement(gold: set[tuple[Any, ...]], predicted: set[tuple[Any, ...]]) -> dict[str, list[int]]:
    """Field accuracy after one-to-one matching on fact type and value."""
    groups: dict[tuple[Any, ...], tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]] = {}
    for fact in gold:
        groups.setdefault(fact[:2], ([], []))[0].append(fact)
    for fact in predicted:
        groups.setdefault(fact[:2], ([], []))[1].append(fact)
    totals = {name: [0, 0] for name in ("status", "body_site", "affected_side")}
    for gold_facts, predicted_facts in groups.values():
        candidates = []
        for g in gold_facts:
            for p in predicted_facts:
                matches = sum(g[i] == p[i] for i in (2, 3, 4))
                candidates.append((-matches, g, p))
        used_gold: set[tuple[Any, ...]] = set()
        used_predicted: set[tuple[Any, ...]] = set()
        for _, g, p in sorted(candidates, key=lambda item: item[0]):
            if g in used_gold or p in used_predicted:
                continue
            used_gold.add(g)
            used_predicted.add(p)
            for name, index in (("status", 2), ("body_site", 3), ("affected_side", 4)):
                totals[name][0] += g[index] == p[index]
                totals[name][1] += 1
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--labels", type=Path, default=Path(__file__).with_name("meddialog_gold_sample.json"))
    args = parser.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    source = args.data_root / "MedDialogs" / f"{labels['source_split']}.json"
    with source.open(encoding="utf-8") as stream:
        rows = json.load(stream)

    total_gold: set[tuple[int, tuple[Any, ...]]] = set()
    total_predicted: set[tuple[int, tuple[Any, ...]]] = set()
    by_type: dict[str, dict[str, set[tuple[int, tuple[Any, ...]]]]] = {}
    mismatch_rows = []
    row_counts: list[tuple[int, int, int]] = []
    field_totals = {name: [0, 0] for name in ("status", "body_site", "affected_side")}
    for item in labels["rows"]:
        index = item["row_index"]
        if index >= len(rows):
            raise IndexError(f"Labeled row index {index} is outside the source split.")
        message = rows[index].get("patient_message") or ""
        gold = {fact_key(fact) for fact in item["facts"]}
        predicted = {fact_key(fact) for fact in extract_facts(message)}
        row_fields = field_agreement(gold, predicted)
        for name, values in row_fields.items():
            field_totals[name][0] += values[0]
            field_totals[name][1] += values[1]
        row_counts.append((len(gold & predicted), len(predicted - gold), len(gold - predicted)))
        total_gold.update((index, fact) for fact in gold)
        total_predicted.update((index, fact) for fact in predicted)
        if gold != predicted:
            mismatch_rows.append(index)
        for kind in {fact[0] for fact in gold | predicted}:
            scores = by_type.setdefault(kind, {"gold": set(), "predicted": set()})
            scores["gold"].update((index, fact) for fact in gold if fact[0] == kind)
            scores["predicted"].update((index, fact) for fact in predicted if fact[0] == kind)

    # Row-qualified metrics avoid conflating identical facts in separate notes.
    tp, fp, fn, precision, recall, f1 = score(total_gold, total_predicted)
    print(f"sample_messages={len(labels['rows'])} gold_facts={len(total_gold)} predicted_facts={len(total_predicted)}")
    print(f"micro_exact_fact: TP={tp} FP={fp} FN={fn} precision={precision:.3f} recall={recall:.3f} F1={f1:.3f}")
    ci_p, ci_r, ci_f = ratio_ci(row_counts)
    print(f"message-bootstrap 95% CI: precision={ci_p[0]:.3f}-{ci_p[1]:.3f} recall={ci_r[0]:.3f}-{ci_r[1]:.3f} F1={ci_f[0]:.3f}-{ci_f[1]:.3f}")
    for kind, groups in sorted(by_type.items()):
        result = score(groups["gold"], groups["predicted"])
        print(f"{kind}: TP={result[0]} FP={result[1]} FN={result[2]} precision={result[3]:.3f} recall={result[4]:.3f} F1={result[5]:.3f}")
    for name, (correct, total) in field_totals.items():
        accuracy = correct / total if total else 0.0
        print(f"{name}_accuracy_given_type_and_value_match: {correct}/{total}={accuracy:.3f}")
    print(f"rows_with_any_mismatch={mismatch_rows}")
    print("Note: field accuracies condition on a one-to-one type/value match; unmatched facts are excluded. Bootstrap intervals resample messages. Interpret small hand-labeled samples with care.")


if __name__ == "__main__":
    main()
