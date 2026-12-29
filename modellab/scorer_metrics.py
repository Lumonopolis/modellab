"""Pure-stdlib agreement, calibration, per-class, and order-swap metrics for scorer checks."""

import collections
import math

POSITION_PAIRS = (
    ("a", "b"),
    ("1", "2"),
    ("left", "right"),
    ("first", "second"),
)
TIE_LABELS = frozenset({"tie", "draw", "equal", "neither", "both"})


def rank_average(values):
    """1-based average ranks (midranks for ties)."""
    n = len(values)
    indexed = sorted(range(n), key=lambda idx: values[idx])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[indexed[j]] == values[indexed[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k]] = avg
        i = j
    return ranks


def _pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


def spearman(xs, ys):
    """Spearman rank correlation; 0.0 when either side is constant or fewer than 2 items."""
    if len(xs) < 2:
        return 0.0
    return _pearson(rank_average(xs), rank_average(ys))


def kendall_tau_b(xs, ys):
    """Tie-adjusted Kendall's tau-b; 0.0 when either side is constant or fewer than 2 items."""
    n = len(xs)
    if n < 2:
        return 0.0
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            dx = xs[j] - xi
            dy = ys[j] - yi
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom == 0.0:
        return 0.0
    return max(-1.0, min(1.0, (concordant - discordant) / denom))


def cohen_kappa(humans, scorers):
    """Unweighted Cohen's kappa; 0.0 when expected agreement is 1.0 (single class)."""
    n = len(humans)
    if n == 0:
        return 0.0
    observed = sum(h == s for h, s in zip(humans, scorers)) / n
    h_counts = collections.Counter(humans)
    s_counts = collections.Counter(scorers)
    expected = sum((h_counts[c] / n) * (s_counts[c] / n) for c in set(h_counts) | set(s_counts))
    if expected >= 1.0:
        return 0.0
    return (observed - expected) / (1.0 - expected)


def _center_scale(humans, scorers):
    """Center around pooled mean before scaling so large offsets (e.g. 1e15) never lose precision."""
    n = len(humans)
    pooled_mean = (sum(humans) + sum(scorers)) / (2 * n)
    hc = [h - pooled_mean for h in humans]
    sc = [s - pooled_mean for s in scorers]
    scale = max(max(abs(v) for v in hc), max(abs(v) for v in sc))
    if scale == 0.0 or not math.isfinite(scale):
        return None, None
    return [v / scale for v in hc], [v / scale for v in sc]


def weighted_kappa(humans, scorers):
    """Quadratic weighted Cohen's kappa for paired numeric/ordinal values (exact O(n))."""
    n = len(humans)
    if n == 0:
        return 0.0
    hs, ss = _center_scale(humans, scorers)
    if hs is None:
        return 0.0
    mh = sum(hs) / n
    ms = sum(ss) / n
    obs = sum((h - s) ** 2 for h, s in zip(hs, ss)) / n
    var_h = sum((h - mh) ** 2 for h in hs) / n
    var_s = sum((s - ms) ** 2 for s in ss) / n
    exp = var_h + var_s + (mh - ms) ** 2
    if not (math.isfinite(obs) and math.isfinite(exp)) or exp <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, 1.0 - obs / exp))


def krippendorff_alpha_nominal(humans, scorers):
    """Exact nominal Krippendorff's alpha for two paired coders (O(n))."""
    n = len(humans)
    if n == 0:
        return 0.0
    d_o = sum(h != s for h, s in zip(humans, scorers)) / n
    pooled = collections.Counter(humans)
    pooled.update(scorers)
    m = 2 * n
    d_e = 1.0 - sum(c * (c - 1) for c in pooled.values()) / (m * (m - 1))
    if d_e <= 0.0:
        return 0.0
    return 1.0 - d_o / d_e


def krippendorff_alpha_interval(humans, scorers):
    """Exact interval Krippendorff's alpha for two paired numeric coders (O(n))."""
    n = len(humans)
    if n == 0:
        return 0.0
    hs, ss = _center_scale(humans, scorers)
    if hs is None:
        return 0.0
    d_o = sum((h - s) ** 2 for h, s in zip(hs, ss)) / n
    pooled = [*hs, *ss]
    m = 2 * n
    mean = sum(pooled) / m
    d_e = 2.0 * sum((v - mean) ** 2 for v in pooled) / (m - 1)
    if not (math.isfinite(d_o) and math.isfinite(d_e)) or d_e <= 0.0:
        return 0.0
    return 1.0 - d_o / d_e


def krippendorff_alpha_ordinal(humans, scorers):
    """Exact ordinal Krippendorff's alpha for two paired numeric coders (O(n log n))."""
    n = len(humans)
    if n == 0:
        return 0.0
    ranks = rank_average([*humans, *scorers])
    return krippendorff_alpha_interval(ranks[:n], ranks[n:])


def balanced_accuracy(humans, scorers, *, classes=None):
    """Macro recall across human classes (fixed `classes` prevents bootstrap rare-class dropout inflation)."""
    target_classes = sorted(set(humans)) if classes is None else list(classes)
    if not target_classes:
        return 0.0
    recalls = []
    for cls in target_classes:
        total = sum(h == cls for h in humans)
        if total == 0:
            recalls.append(0.0)
            continue
        hits = sum(h == cls and s == cls for h, s in zip(humans, scorers))
        recalls.append(hits / total)
    return sum(recalls) / len(recalls)


def per_class_metrics(humans, scorers):
    """Per-class support, predicted count, TP, recall, precision, F1, and macro F1 across all observed classes."""
    classes = sorted(set(humans) | set(scorers))
    h_counts = collections.Counter(humans)
    s_counts = collections.Counter(scorers)
    tp_counts = collections.Counter(h for h, s in zip(humans, scorers) if h == s)
    out = {}
    f1s = []
    for cls in classes:
        support = h_counts[cls]
        predicted = s_counts[cls]
        tp = tp_counts[cls]
        recall = tp / support if support else 0.0
        precision = tp / predicted if predicted else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1s.append(f1)
        out[cls] = {
            "support": support,
            "predicted": predicted,
            "tp": tp,
            "recall": recall,
            "precision": precision,
            "f1": f1,
        }
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return out, macro_f1


def calibration_metrics(targets, probs, *, n_bins=10):
    """ECE, MCE, Brier score, base-rate Brier, Brier skill score, and overconfidence on [0, 1]."""
    if len(targets) != len(probs):
        raise ValueError(f"calibration_metrics requires equal lengths (got {len(targets)} targets vs {len(probs)} probs)")
    n = len(targets)
    if n == 0:
        return None
    brier = sum((p - y) ** 2 for y, p in zip(targets, probs)) / n
    mean_y = sum(targets) / n
    baseline_brier = sum((mean_y - y) ** 2 for y in targets) / n
    if len(set(targets)) < 2 or baseline_brier <= 1e-15:
        baseline_brier = 0.0
        brier_skill = None
    else:
        brier_skill = 1.0 - brier / baseline_brier
    overconfidence = sum(p - y for y, p in zip(targets, probs)) / n

    bin_probs = [[] for _ in range(n_bins)]
    bin_targets = [[] for _ in range(n_bins)]
    for y, p in zip(targets, probs):
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bin_probs[idx].append(p)
        bin_targets[idx].append(y)

    ece = 0.0
    mce = 0.0
    bins = []
    for idx in range(n_bins):
        count = len(bin_probs[idx])
        if count == 0:
            continue
        avg_p = sum(bin_probs[idx]) / count
        avg_y = sum(bin_targets[idx]) / count
        gap = abs(avg_p - avg_y)
        ece += (count / n) * gap
        if gap > mce:
            mce = gap
        bins.append({
            "low": round(idx / n_bins, 4),
            "high": round((idx + 1) / n_bins, 4),
            "count": count,
            "avg_prob": round(avg_p, 4),
            "avg_target": round(avg_y, 4),
            "gap": round(gap, 4),
        })
    return {
        "n": n,
        "ece": ece,
        "mce": mce,
        "brier": brier,
        "baseline_brier": baseline_brier,
        "brier_skill": brier_skill,
        "overconfidence": overconfidence,
        "n_bins": n_bins,
        "bins": bins,
    }


def two_sided_sign_test_p(pos_count, neg_count):
    """Exact two-sided binomial sign-test p-value for positive vs negative non-zero differences."""
    total = pos_count + neg_count
    if total == 0:
        return 1.0
    k = min(pos_count, neg_count)
    tail = sum(math.comb(total, i) for i in range(k + 1)) / (2 ** total)
    return min(1.0, 2.0 * tail)


def _split_position_prefix(label):
    """Split 'model a' / 'response_1' / 'option-left' into (prefix_with_sep, suffix), or (None, label)."""
    for sep in (" ", "_", "-"):
        if sep in label:
            head, tail = label.rsplit(sep, 1)
            if head and tail:
                return head + sep, tail
    return None, label


def detect_position_pair(labels):
    """Identify a canonical pairwise position pair (bare e.g. ('a','b') or prefixed e.g. ('model a','model b'))."""
    non_ties = {label for label in labels if label not in TIE_LABELS}
    if not non_ties:
        return None
    for pair in POSITION_PAIRS:
        if non_ties <= set(pair):
            return pair
    split = [_split_position_prefix(tok) for tok in non_ties]
    prefixes = {p for p, _ in split}
    if len(prefixes) == 1 and None not in prefixes:
        prefix = next(iter(prefixes))
        suffixes = {s for _, s in split}
        for p0, p1 in POSITION_PAIRS:
            if suffixes <= {p0, p1}:
                return (prefix + p0, prefix + p1)
    return None


def overlapping_position_pair(labels):
    """Return a canonical position pair if BOTH pair tokens appear alongside extra tokens (avoids 0/1 -> 1/2 trap)."""
    non_ties = {label for label in labels if label not in TIE_LABELS}
    if not non_ties:
        return None
    for pair in POSITION_PAIRS:
        if set(pair) <= non_ties and not (non_ties <= set(pair)):
            return pair
    by_prefix = collections.defaultdict(set)
    for tok in non_ties:
        prefix, suffix = _split_position_prefix(tok)
        if prefix is not None:
            by_prefix[prefix].add(suffix)
    for prefix, suffixes in by_prefix.items():
        for p0, p1 in POSITION_PAIRS:
            if {p0, p1} <= suffixes:
                pair = (prefix + p0, prefix + p1)
                if not (non_ties <= set(pair)):
                    return pair
    return None


def unswap_label(label, pair):
    """Map a position-space label from swapped order back into forward coordinates."""
    if pair is None:
        return label
    first, second = pair
    if label == first:
        return second
    if label == second:
        return first
    return label
