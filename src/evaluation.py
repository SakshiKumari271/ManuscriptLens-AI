"""OCR evaluation metrics: CER, WER, edit distance, and exact alignment diffs.

Computes exact Levenshtein edit distance on characters and whitespace-tokenized
words — no approximations and no fabricated accuracy metrics.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Literal, Sequence, Tuple

AlignmentOp = Literal["equal", "substitute", "insert", "delete"]


@dataclass
class AlignmentStep:
    """Single word-level alignment entry between reference and OCR hypothesis."""

    ref_token: str
    hyp_token: str
    op: AlignmentOp


@dataclass
class EvaluationReport:
    """Exact OCR evaluation summary comparing ground-truth text to OCR output."""

    cer: float
    wer: float
    char_distance: int
    word_distance: int
    ref_chars: int
    hyp_chars: int
    ref_words: int
    hyp_words: int
    exact_match: bool
    substitutions: int
    insertions: int
    deletions: int
    correct_words: int
    alignment: List[AlignmentStep]

    @property
    def char_accuracy_pct(self) -> float:
        return max(0.0, (1.0 - self.cer) * 100.0)

    @property
    def word_accuracy_pct(self) -> float:
        return max(0.0, (1.0 - self.wer) * 100.0)


def normalize_for_eval(
    text: str,
    normalize_unicode: bool = True,
    collapse_whitespace: bool = True,
    ignore_punctuation: bool = False,
) -> str:
    """Normalize text consistently before computing CER / WER."""
    out = text or ""
    if normalize_unicode:
        out = unicodedata.normalize("NFC", out)
    if ignore_punctuation:
        # Remove ASCII & Devanagari danda punctuation while preserving letters, combining marks, digits, and spaces.
        out = "".join(
            ch
            for ch in out
            if ch.isspace() or unicodedata.category(ch)[0] in ("L", "M", "N")
        )
    if collapse_whitespace:
        out = re.sub(r"\s+", " ", out).strip()
    return out


def levenshtein_distance(seq_a: Sequence, seq_b: Sequence) -> int:
    """Compute exact Levenshtein edit distance between two sequences."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n

    # Memory-efficient O(min(n, m)) two-row dynamic programming.
    if m < n:
        seq_a, seq_b = seq_b, seq_a
        n, m = m, n

    previous = list(range(m + 1))
    for i, item_a in enumerate(seq_a, start=1):
        current = [i] + [0] * m
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            current[j] = min(
                previous[j] + 1,       # deletion
                current[j - 1] + 1,    # insertion
                previous[j - 1] + cost,  # substitution / match
            )
        previous = current
    return previous[m]


def align_tokens(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> Tuple[int, List[AlignmentStep]]:
    """Compute exact edit distance and backtracked word-level alignment."""
    n, m = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        r_tok = ref_tokens[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_tok == hyp_tokens[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    steps: List[AlignmentStep] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref_tokens[i - 1] == hyp_tokens[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                op: AlignmentOp = "equal" if cost == 0 else "substitute"
                steps.append(AlignmentStep(ref_tokens[i - 1], hyp_tokens[j - 1], op))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            steps.append(AlignmentStep(ref_tokens[i - 1], "", "delete"))
            i -= 1
        else:
            steps.append(AlignmentStep("", hyp_tokens[j - 1], "insert"))
            j -= 1

    steps.reverse()
    return dp[n][m], steps


def evaluate_ocr_output(
    reference_text: str,
    hypothesis_text: str,
    normalize_unicode: bool = True,
    collapse_whitespace: bool = True,
    ignore_punctuation: bool = False,
) -> EvaluationReport:
    """Compare manually verified ground truth against OCR output.

    Raises ``ValueError`` if the normalized reference text is empty because
    CER/WER division by zero is undefined.
    """
    ref = normalize_for_eval(
        reference_text,
        normalize_unicode=normalize_unicode,
        collapse_whitespace=collapse_whitespace,
        ignore_punctuation=ignore_punctuation,
    )
    hyp = normalize_for_eval(
        hypothesis_text,
        normalize_unicode=normalize_unicode,
        collapse_whitespace=collapse_whitespace,
        ignore_punctuation=ignore_punctuation,
    )

    if not ref:
        raise ValueError("Ground-truth reference text cannot be empty for CER/WER calculation.")

    char_dist = levenshtein_distance(list(ref), list(hyp))
    cer = char_dist / len(ref)

    ref_words = ref.split()
    hyp_words = hyp.split()
    word_dist, alignment = align_tokens(ref_words, hyp_words)
    wer = word_dist / len(ref_words) if ref_words else 0.0

    subs = sum(1 for step in alignment if step.op == "substitute")
    ins = sum(1 for step in alignment if step.op == "insert")
    dels = sum(1 for step in alignment if step.op == "delete")
    correct = sum(1 for step in alignment if step.op == "equal")

    return EvaluationReport(
        cer=round(cer, 4),
        wer=round(wer, 4),
        char_distance=char_dist,
        word_distance=word_dist,
        ref_chars=len(ref),
        hyp_chars=len(hyp),
        ref_words=len(ref_words),
        hyp_words=len(hyp_words),
        exact_match=(ref == hyp),
        substitutions=subs,
        insertions=ins,
        deletions=dels,
        correct_words=correct,
        alignment=alignment,
    )
