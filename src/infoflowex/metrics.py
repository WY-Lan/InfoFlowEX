"""Strict span/type NER and relation metrics used by NER-bench and RE-bench."""
from __future__ import annotations

from collections import defaultdict
import json
import random
import re
from typing import Any, Iterable, Sequence


def _entity_key(item: dict[str, Any]) -> tuple:
    span = item.get("span", item.get("text", item.get("mention", "")))
    label = item.get("label", item.get("type", "Unknown"))
    start, end = item.get("start"), item.get("end")
    # Offsets are preferred; exact surface form is the portable fallback.
    return (label, start, end, span)


def _relation_key(item: dict[str, Any]) -> tuple:
    return (item.get("label", item.get("type", "Unknown")), item.get("head", item.get("source", "")), item.get("tail", item.get("target", "")))


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, tp + fn


def strict_f1(gold: Sequence[Sequence[dict]], pred: Sequence[Sequence[dict]], *, labels: Iterable[str] | None = None) -> dict[str, Any]:
    labels_set = set(labels or [])
    counts = defaultdict(lambda: [0, 0, 0])
    for expected, actual in zip(gold, pred):
        g = {_entity_key(x) for x in expected}
        p = {_entity_key(x) for x in actual}
        for item in g | p:
            label = str(item[0])
            labels_set.add(label)
            if item in g and item in p:
                counts[label][0] += 1
            elif item in p:
                counts[label][1] += 1
            else:
                counts[label][2] += 1
    per_label = {}
    for label in sorted(labels_set):
        tp, fp, fn = counts[label]
        precision, recall, f1, support = _prf(tp, fp, fn)
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    macro = sum(x["f1"] for x in per_label.values()) / len(per_label) if per_label else 0.0
    all_tp = sum(x[0] for x in counts.values()); all_fp = sum(x[1] for x in counts.values()); all_fn = sum(x[2] for x in counts.values())
    precision, recall, micro, _ = _prf(all_tp, all_fp, all_fn)
    return {"macro_f1": macro, "micro_f1": micro, "micro_precision": precision, "micro_recall": recall, "per_label": per_label, "n": len(gold)}


def relation_f1(gold: Sequence[Sequence[dict]], pred: Sequence[Sequence[dict]], *, labels: Iterable[str] | None = None) -> dict[str, Any]:
    labels_set = set(labels or [])
    counts = defaultdict(lambda: [0, 0, 0])
    for expected, actual in zip(gold, pred):
        g = {_relation_key(x) for x in expected}; p = {_relation_key(x) for x in actual}
        for item in g | p:
            label = str(item[0]); labels_set.add(label)
            if item in g and item in p: counts[label][0] += 1
            elif item in p: counts[label][1] += 1
            else: counts[label][2] += 1
    per_label = {}
    for label in sorted(labels_set):
        precision, recall, f1, support = _prf(*counts[label])
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
    macro = sum(x["f1"] for x in per_label.values()) / len(per_label) if per_label else 0.0
    return {"macro_f1": macro, "per_label": per_label, "n": len(gold)}


def bootstrap_ci(values: Sequence[float], *, n_resamples: int = 1000, seed: int = 42) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "se": 0.0, "lower": 0.0, "upper": 0.0}
    rng = random.Random(seed)
    means = [sum(rng.choice(values) for _ in values) / len(values) for _ in range(n_resamples)]
    means.sort()
    mean = sum(values) / len(values)
    se = (sum((x - mean) ** 2 for x in values) / max(1, len(values) - 1)) ** 0.5 / len(values) ** 0.5
    return {"mean": mean, "se": se, "lower": means[int(0.025 * n_resamples)], "upper": means[int(0.975 * n_resamples) - 1]}


def parse_generated_output(text: str) -> dict[str, Any]:
    """Parse a model response, tolerating markdown fences and trailing prose."""
    text = text.strip()
    if "```" in text:
        blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
        if blocks: text = blocks[0].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
    return {"entities": [], "relations": []}
