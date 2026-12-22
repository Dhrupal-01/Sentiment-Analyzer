import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_CLASSES: list[str] = ["positive", "neutral", "negative"]


@dataclass(frozen=True)
class ClassMetrics:
    """Precision, recall, F1, and support count for a single class."""

    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class EvaluationReport:
    """Comprehensive performance metrics for a model on a dataset."""

    sample_size: int
    accuracy: float
    macro_f1: float
    per_class: dict[str, ClassMetrics]
    confusion_matrix: dict[str, dict[str, int]]  # [true_label][pred_label]
    bootstrap_ci_macro_f1: tuple[float, float]  # (low_95, high_95)


def compute_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Compute 2D confusion matrix counting [true_label][pred_label]."""
    labels = list(classes or DEFAULT_CLASSES)
    matrix: dict[str, dict[str, int]] = {t: dict.fromkeys(labels, 0) for t in labels}

    for t, p in zip(y_true, y_pred, strict=True):
        if t in matrix and p in matrix[t]:
            matrix[t][p] += 1

    return matrix


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> EvaluationReport:
    """Calculate accuracy, per-class P/R/F1, macro-F1, confusion matrix, and bootstrap 95% CI.

    Args:
        y_true: Ground-truth target labels.
        y_pred: Model predicted labels.
        classes: Ordered list of classification categories.
        n_bootstrap: Number of bootstrap iterations for macro-F1 confidence interval.
        seed: Random seed for reproducible bootstrap sampling.
        confidence_level: Desired coverage probability (default 0.95).

    Returns:
        EvaluationReport instance.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Mismatched label counts: {len(y_true)} ground-truth vs {len(y_pred)} predicted."
        )

    labels = classes or DEFAULT_CLASSES
    n = len(y_true)
    if n == 0:
        empty_classes = {c: ClassMetrics(0.0, 0.0, 0.0, 0) for c in labels}
        empty_matrix = {t: dict.fromkeys(labels, 0) for t in labels}
        return EvaluationReport(
            sample_size=0,
            accuracy=0.0,
            macro_f1=0.0,
            per_class=empty_classes,
            confusion_matrix=empty_matrix,
            bootstrap_ci_macro_f1=(0.0, 0.0),
        )

    # 1. Accuracy
    correct = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == p)
    accuracy = float(correct / n)

    # 2. Per-class metrics
    per_class: dict[str, ClassMetrics] = {}
    f1_scores: list[float] = []

    for c in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == c and p != c)
        support = sum(1 for t in y_true if t == c)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[c] = ClassMetrics(
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            support=support,
        )
        f1_scores.append(f1)

    macro_f1 = float(sum(f1_scores) / len(f1_scores)) if f1_scores else 0.0

    # 3. Confusion Matrix
    matrix = compute_confusion_matrix(y_true, y_pred, labels)

    # 4. Bootstrap 95% Confidence Interval for Macro-F1
    bootstrap_ci = compute_bootstrap_macro_f1_ci(
        y_true=y_true,
        y_pred=y_pred,
        classes=labels,
        n_bootstrap=n_bootstrap,
        seed=seed,
        confidence_level=confidence_level,
    )

    return EvaluationReport(
        sample_size=n,
        accuracy=round(accuracy, 4),
        macro_f1=round(macro_f1, 4),
        per_class=per_class,
        confusion_matrix=matrix,
        bootstrap_ci_macro_f1=bootstrap_ci,
    )


def compute_bootstrap_macro_f1_ci(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str],
    n_bootstrap: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    """Compute empirical percentile bootstrap confidence interval for Macro-F1."""
    n = len(y_true)
    if n == 0 or n_bootstrap <= 0:
        return (0.0, 0.0)

    rng = random.Random(seed)
    macro_f1_samples: list[float] = []

    pairs = list(zip(y_true, y_pred, strict=True))

    for _ in range(n_bootstrap):
        # Sample with replacement
        resampled = rng.choices(pairs, k=n)

        # Compute Macro-F1 on resampled set
        f1s: list[float] = []
        for c in classes:
            tp = sum(1 for t, p in resampled if t == c and p == c)
            fp = sum(1 for t, p in resampled if t != c and p == c)
            fn = sum(1 for t, p in resampled if t == c and p != c)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            f1s.append(f1)

        macro_f1_samples.append(sum(f1s) / len(f1s) if f1s else 0.0)

    macro_f1_samples.sort()
    alpha = (1.0 - confidence_level) / 2.0
    low_idx = int(alpha * n_bootstrap)
    high_idx = int((1.0 - alpha) * n_bootstrap) - 1
    high_idx = max(0, min(high_idx, n_bootstrap - 1))

    low_val = round(macro_f1_samples[low_idx], 4)
    high_val = round(macro_f1_samples[high_idx], 4)
    return (low_val, high_val)


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Macro-F1 of model A minus model B on the same test rows, with a bootstrap interval."""

    macro_f1_a: float
    macro_f1_b: float
    difference: float  # macro_f1_a - macro_f1_b on the full test set
    ci_low: float
    ci_high: float
    n_resamples: int
    seed: int
    confidence_level: float


def _macro_f1_from_counts(tp: list[int], fp: list[int], fn: list[int]) -> float:
    f1s = []
    for t, p, n in zip(tp, fp, fn, strict=True):
        denom = 2 * t + p + n
        f1s.append(2 * t / denom if denom else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def paired_bootstrap_macro_f1_difference(
    y_true: Sequence[str],
    y_pred_a: Sequence[str],
    y_pred_b: Sequence[str],
    classes: Sequence[str] | None = None,
    n_resamples: int = 10_000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> PairedBootstrapResult:
    """Paired percentile bootstrap of the macro-F1 difference between two models.

    Each resample draws test rows with replacement and scores both models on those same
    rows, so the interval reflects how the two models differ rather than how hard the
    sample happened to be. The difference is A minus B: an interval above zero means A is
    better on this test set.
    """
    if not len(y_true) == len(y_pred_a) == len(y_pred_b):
        raise ValueError(
            "Both models must be scored on the same test rows: got "
            f"{len(y_true)} labels, {len(y_pred_a)} and {len(y_pred_b)} predictions."
        )
    labels = list(classes or DEFAULT_CLASSES)
    index = {c: i for i, c in enumerate(labels)}
    k = len(labels)
    # One row per sentence: (true class, A's class, B's class); -1 for a label outside classes.
    rows = [
        (index.get(t, -1), index.get(a, -1), index.get(b, -1))
        for t, a, b in zip(y_true, y_pred_a, y_pred_b, strict=True)
    ]

    def difference(sample: Sequence[tuple[int, int, int]]) -> tuple[float, float]:
        counts = [[0] * k for _ in range(6)]  # tp, fp, fn for A, then for B
        for t, a, b in sample:
            for offset, p in ((0, a), (3, b)):
                if t == p:
                    if t >= 0:
                        counts[offset][t] += 1
                    continue
                if p >= 0:
                    counts[offset + 1][p] += 1
                if t >= 0:
                    counts[offset + 2][t] += 1
        return _macro_f1_from_counts(*counts[:3]), _macro_f1_from_counts(*counts[3:])

    f1_a, f1_b = difference(rows)
    n = len(rows)
    if n == 0 or n_resamples <= 0:
        low = high = 0.0
    else:
        rng = random.Random(seed)
        diffs = sorted(
            a - b for a, b in (difference(rng.choices(rows, k=n)) for _ in range(n_resamples))
        )
        alpha = (1.0 - confidence_level) / 2.0
        low = diffs[int(alpha * n_resamples)]
        high = diffs[max(0, min(int((1.0 - alpha) * n_resamples) - 1, n_resamples - 1))]

    return PairedBootstrapResult(
        macro_f1_a=round(f1_a, 4),
        macro_f1_b=round(f1_b, 4),
        difference=round(f1_a - f1_b, 4),
        ci_low=round(low, 4),
        ci_high=round(high, 4),
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )


@dataclass(frozen=True)
class IndependentBootstrapResult:
    """Macro-F1 on set A minus macro-F1 on set B, two sets of different sentences."""

    macro_f1_a: float
    macro_f1_b: float
    difference: float  # macro_f1_a - macro_f1_b on the full sets
    ci_low: float
    ci_high: float
    n_resamples: int
    seed: int
    confidence_level: float


def _row_codes(y_true: Sequence[str], y_pred: Sequence[str], labels: list[str]) -> list[int]:
    """One integer per row: true class * (k + 1) + predicted class; k for an unknown label."""
    index = {c: i for i, c in enumerate(labels)}
    k = len(labels)
    return [
        index.get(t, k) * (k + 1) + index.get(p, k) for t, p in zip(y_true, y_pred, strict=True)
    ]


def _macro_f1_of_codes(counts: Counter[int], k: int) -> float:
    tp, fp, fn = [0] * k, [0] * k, [0] * k
    for code, n in counts.items():
        t, p = divmod(code, k + 1)
        if t == p:
            if t < k:
                tp[t] += n
            continue
        if p < k:
            fp[p] += n
        if t < k:
            fn[t] += n
    return _macro_f1_from_counts(tp, fp, fn)


def independent_bootstrap_macro_f1_difference(
    y_true_a: Sequence[str],
    y_pred_a: Sequence[str],
    y_true_b: Sequence[str],
    y_pred_b: Sequence[str],
    n_resamples: int = 10_000,
    seed: int = 42,
    confidence_level: float = 0.95,
    classes: Sequence[str] | None = None,
) -> IndependentBootstrapResult:
    """Percentile bootstrap of macro-F1 on set A minus macro-F1 on set B.

    The two sets hold different sentences, so nothing pairs them: each resample draws set A
    from itself and then set B from itself, each with replacement and at its own size
    (ADR-049). A positive difference means the model scored lower on set B.
    """
    if not y_true_a or not y_true_b:
        raise ValueError("Both sets need at least one sentence; one of them is empty.")
    labels = list(classes or DEFAULT_CLASSES)
    k = len(labels)
    codes_a = _row_codes(y_true_a, y_pred_a, labels)
    codes_b = _row_codes(y_true_b, y_pred_b, labels)
    f1_a = _macro_f1_of_codes(Counter(codes_a), k)
    f1_b = _macro_f1_of_codes(Counter(codes_b), k)

    rng = random.Random(seed)
    diffs = sorted(
        _macro_f1_of_codes(Counter(rng.choices(codes_a, k=len(codes_a))), k)
        - _macro_f1_of_codes(Counter(rng.choices(codes_b, k=len(codes_b))), k)
        for _ in range(n_resamples)
    )
    alpha = (1.0 - confidence_level) / 2.0
    low = diffs[int(alpha * n_resamples)]
    high = diffs[max(0, min(int((1.0 - alpha) * n_resamples) - 1, n_resamples - 1))]

    return IndependentBootstrapResult(
        macro_f1_a=round(f1_a, 4),
        macro_f1_b=round(f1_b, 4),
        difference=round(f1_a - f1_b, 4),
        ci_low=round(low, 4),
        ci_high=round(high, 4),
        n_resamples=n_resamples,
        seed=seed,
        confidence_level=confidence_level,
    )
