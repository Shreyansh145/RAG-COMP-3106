"""Metrics for retrieval, abstention and answer quality (no external deps)."""

from __future__ import annotations

import re
import string
from collections import Counter


# ---- retrieval -----------------------------------------------------------

def first_relevant_rank(ranked_ids: list[str], relevant: set[str]) -> int | None:
    for rank, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id in relevant:
            return rank
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Share of questions with at least one evidence chunk in the top k."""
    return sum(r is not None and r <= k for r in ranks) / len(ranks) if ranks else float("nan")


def mrr(ranks: list[int | None]) -> float:
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks) if ranks else float("nan")


# ---- abstention ----------------------------------------------------------

def auroc(scores: list[float], labels: list[int]) -> float:
    """Probability a random positive scores higher than a random negative (ties = 0.5)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    # Rank-sum (Mann-Whitney U) with average ranks for ties.
    ordered = sorted(scores)
    rank_of: dict[float, float] = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1] == ordered[i]:
            j += 1
        rank_of[ordered[i]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(rank_of[s] for s in pos)
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def binary_scores(predicted: list[bool], actual: list[bool]) -> dict:
    """Precision/recall/F1 for the positive class (here: 'abstain' / 'unanswerable')."""
    tp = sum(p and a for p, a in zip(predicted, actual))
    fp = sum(p and not a for p, a in zip(predicted, actual))
    fn = sum(a and not p for p, a in zip(predicted, actual))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def best_threshold(confidences: list[float], unanswerable: list[bool]) -> float:
    """Threshold on confidence (abstain if conf < t) that maximises F1 for
    detecting unanswerable questions. Chosen on validation data only."""
    candidates = sorted(set(confidences))
    best_t, best_f1 = candidates[0], -1.0
    for i, c in enumerate(candidates):
        t = (c + candidates[i + 1]) / 2 if i + 1 < len(candidates) else c + 1e-9
        f1 = binary_scores([x < t for x in confidences], unanswerable)["f1"]
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t


def risk_coverage(confidences: list[float], unsupported: list[bool]) -> list[tuple[float, float]]:
    """Answer the most confident questions first; return (coverage, risk) points.

    risk = share of answered questions that are unsupported.
    """
    order = sorted(range(len(confidences)), key=lambda i: confidences[i], reverse=True)
    points, bad = [], 0
    for answered, i in enumerate(order, start=1):
        bad += unsupported[i]
        points.append((answered / len(order), bad / answered))
    return points


def area_under_risk_coverage(points: list[tuple[float, float]]) -> float:
    """Mean risk over all coverage levels (lower is better)."""
    return sum(r for _, r in points) / len(points) if points else float("nan")


# ---- answer quality (SQuAD/QASPER-style token F1) --------------------------

_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")


def normalize_answer(text: str) -> str:
    text = _CITATION.sub(" ", text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = normalize_answer(prediction).split(), normalize_answer(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred), same / len(ref)
    return 2 * precision * recall / (precision + recall)


def best_f1(prediction: str, references: list[str]) -> float:
    return max((token_f1(prediction, r) for r in references), default=0.0)
