import math
import re
import string
from collections import Counter

import numpy as np

from .data import squeeze


def covered(evidence: list[str], context: list[str]) -> float:
    """Share of the evidence, in characters, that is present in the context."""
    lines = [s for text in context for line in text.split("\n") if (s := squeeze(line))]
    found = total = 0
    for paragraph in dict.fromkeys(evidence):
        marks = bytearray(len(paragraph))
        for line in lines:
            # A few words can match any paragraph by chance.
            if len(line) < 20 and line != paragraph:
                continue
            start = paragraph.find(line)
            if start >= 0:
                marks[start : start + len(line)] = b"\1" * len(line)
            elif paragraph in line:
                marks[:] = b"\1" * len(marks)
        found += sum(marks)
        total += len(paragraph)
    return found / total


def truncate(passages: list[str], max_chars: int) -> list[str]:
    """Exactly max_chars of text, so that systems with long and short passages compare."""
    kept = []
    for passage in passages:
        if max_chars <= 0:
            break
        kept.append(passage[:max_chars])
        max_chars -= len(passage)
    return kept


def evidence_recall(evidence: list[list[str]], passages: list[str], max_chars: int) -> float:
    """Recall against the annotator who agrees best, as QASPER scores answers."""
    context = truncate(passages, max_chars)
    return max(covered(marked, context) for marked in evidence if marked)


def answer_f1(prediction: str, reference: str) -> float:
    """Token F1 as in the official QASPER evaluator."""
    a, b = _tokens(prediction), _tokens(reference)
    same = sum((Counter(a) & Counter(b)).values())
    return 2 * same / (len(a) + len(b)) if same else 0.0


def _tokens(text: str) -> list[str]:
    text = "".join(ch for ch in text.lower() if ch not in set(string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def ndcg(ranking: list, relevant: set, k: int = 10) -> float:
    gain = sum(1 / math.log2(r + 2) for r, item in enumerate(ranking[:k]) if item in relevant)
    best = sum(1 / math.log2(r + 2) for r in range(min(k, len(relevant))))
    return gain / best


def interval(values, groups, rounds: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval of the mean, drawing whole papers, not single questions."""
    names = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    sums, counts = np.zeros(len(names)), np.zeros(len(names))
    for value, group in zip(values, groups, strict=True):
        sums[names[group]] += value
        counts[names[group]] += 1
    draws = np.random.default_rng(seed).integers(len(names), size=(rounds, len(names)))
    means = sums[draws].sum(1) / counts[draws].sum(1)
    return tuple(np.percentile(means, [2.5, 97.5]))
