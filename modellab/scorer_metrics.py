"""Statistical agreement, calibration, and pairwise swap-bias helpers for `modellab scorer check`.

Standard library only. Separated from orchestration/CLI so metric formulas stay easy to audit
and reuse independently.
"""

import collections
from fractions import Fraction
import math

POSITION_PAIRS = (
    ("a", "b"),
    ("1", "2"),
    ("left", "right"),
    ("first", "second"),
    ("[[a]]", "[[b]]"),
    ("a>b", "b>a"),
    ("a>>b", "b>>a"),
    ("a > b", "b > a"),
    ("a >> b", "b >> a"),
    ("a>b", "a<b"),
    ("a>>b", "a<<b"),
    ("a > b", "a < b"),
    ("a >> b", "a << b"),
    ("b<a", "a<b"),
    ("b<<a", "a<<b"),
    ("b < a", "a < b"),
    ("b << a", "a << b"),
)
MULTI_TIER_FAMILIES = (
    (("a>b", "b>a"), ("a>>b", "b>>a")),
    (("a > b", "b > a"), ("a >> b", "b >> a")),
    (("a>b", "a<b"), ("a>>b", "a<<b")),
    (("a > b", "a < b"), ("a >> b", "a << b")),
    (("b<a", "a<b"), ("b<<a", "a<<b")),
    (("b < a", "a < b"), ("b << a", "a << b")),
)
TIE_LABELS = frozenset({"tie", "draw", "equal", "neither", "both", "both bad", "bothbad", "both_bad", "both good", "a=b", "a = b", "tie (bothbad)", "tie (both bad)", "tie (both_bad)"})


def _check_equal_lengths(xs, ys, name):
    if len(xs) != len(ys):
        raise ValueError(f"{name} requires equal lengths (got {len(xs)} vs {len(ys)})")


def _finite_real(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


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
    _check_equal_lengths(xs, ys, "_pearson")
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
    _check_equal_lengths(xs, ys, "spearman")
    if len(xs) < 2:
        return 0.0
    return _pearson(rank_average(xs), rank_average(ys))


def kendall_tau_b(xs, ys):
    """Tie-adjusted Kendall's tau-b; 0.0 when either side is constant or fewer than 2 items."""
    _check_equal_lengths(xs, ys, "kendall_tau_b")
    n = len(xs)
    if n < 2:
        return 0.0
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            xj, yj = xs[j], ys[j]
            # Compare directly instead of subtracting so mixed int/float near 2**53 never rounds to 0.
            sx = (1 if xj > xi else (-1 if xj < xi else 0))
            sy = (1 if yj > yi else (-1 if yj < yi else 0))
            if sx == 0 and sy == 0:
                continue
            if sx == 0:
                ties_x += 1
            elif sy == 0:
                ties_y += 1
            elif sx == sy:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom == 0.0:
        return 0.0
    return max(-1.0, min(1.0, (concordant - discordant) / denom))


def cohen_kappa(humans, scorers):
    """Unweighted Cohen's kappa; 0.0 when expected agreement is 1.0 (single class)."""
    _check_equal_lengths(humans, scorers, "cohen_kappa")
    n = len(humans)
    if n == 0:
        return 0.0
    # Compute numerator and denominator in exact integers so exact-zero kappa never rounds positive.
    hits = sum(h == s for h, s in zip(humans, scorers))
    h_counts = collections.Counter(humans)
    s_counts = collections.Counter(scorers)
    expected_num = sum(h_counts[c] * s_counts[c] for c in set(h_counts) | set(s_counts))
    denom = n * n - expected_num
    if denom <= 0:
        return 0.0
    num = n * hits - expected_num
    if num == 0:
        return 0.0
    return num / denom


def _center_scale(humans, scorers):
    """Center around pooled mean before scaling without overflowing near +/-1e308 or losing precision at 2**60."""
    n = len(humans)
    if not all(_finite_real(v) for v in humans) or not all(_finite_real(v) for v in scorers):
        return None, None
    # Exact integer or rational shift preserves precision for huge/mixed integer offsets (e.g. 2**53 + i or 2**60 + i).
    if all(type(v) is int for v in humans) and all(type(v) is int for v in scorers):
        lo = min(min(humans), min(scorers))
        hi = max(max(humans), max(scorers))
        if lo == hi:
            return None, None
        mid = (lo + hi) // 2
        h_int = [h - mid for h in humans]
        s_int = [s - mid for s in scorers]
        span = max(max(abs(v) for v in h_int), max(abs(v) for v in s_int))
        if span == 0:
            return None, None
        return [v / span for v in h_int], [v / span for v in s_int]
    if (any((isinstance(v, Fraction) or (type(v) is int and abs(v) >= (1 << 53))) for v in humans)
            or any((isinstance(v, Fraction) or (type(v) is int and abs(v) >= (1 << 53))) for v in scorers)):
        hf = [Fraction(v) for v in humans]
        sf = [Fraction(v) for v in scorers]
        lo = min(min(hf), min(sf))
        hi = max(max(hf), max(sf))
        if lo == hi:
            return None, None
        mid = (lo + hi) / 2
        span = (hi - lo) / 2
        return [float((v - mid) / span) for v in hf], [float((v - mid) / span) for v in sf]
    # Exact power-of-two pre-scale prevents overflow on values near 1e308 without mantissa rounding.
    max_abs = max(max(abs(float(h)) for h in humans), max(abs(float(s)) for s in scorers))
    if max_abs == 0.0 or not math.isfinite(max_abs):
        return None, None
    if max_abs > 1e150:
        shift = math.ldexp(1.0, -512)
        h_work = [float(h) * shift for h in humans]
        s_work = [float(s) * shift for s in scorers]
    else:
        h_work = [float(h) for h in humans]
        s_work = [float(s) for s in scorers]
    denom = 2.0 * n
    pooled_mean = sum(v / denom for v in h_work) + sum(v / denom for v in s_work)
    hc = [h - pooled_mean for h in h_work]
    sc = [s - pooled_mean for s in s_work]
    scale = max(max(abs(v) for v in hc), max(abs(v) for v in sc))
    if scale == 0.0 or not math.isfinite(scale):
        return None, None
    return [v / scale for v in hc], [v / scale for v in sc]


def weighted_kappa(humans, scorers):
    """Quadratic weighted Cohen's kappa for paired numeric/ordinal values (exact O(n))."""
    _check_equal_lengths(humans, scorers, "weighted_kappa")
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
    _check_equal_lengths(humans, scorers, "krippendorff_alpha_nominal")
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
    _check_equal_lengths(humans, scorers, "krippendorff_alpha_interval")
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
    _check_equal_lengths(humans, scorers, "krippendorff_alpha_ordinal")
    n = len(humans)
    if n == 0:
        return 0.0
    ranks = rank_average([*humans, *scorers])
    return krippendorff_alpha_interval(ranks[:n], ranks[n:])


def balanced_accuracy(humans, scorers, *, classes=None):
    """Macro recall across human classes (fixed `classes` prevents bootstrap rare-class dropout inflation)."""
    _check_equal_lengths(humans, scorers, "balanced_accuracy")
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
    _check_equal_lengths(humans, scorers, "per_class_metrics")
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
    _check_equal_lengths(targets, probs, "calibration_metrics")
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer (got {n_bins!r})")
    n = len(targets)
    if n == 0:
        return None
    for idx, (y, p) in enumerate(zip(targets, probs)):
        if not _finite_real(y) or not (0 <= y <= 1):
            raise ValueError(f"calibration_metrics target[{idx}] must be finite in [0, 1]: {y!r}")
        if not _finite_real(p) or not (0 <= p <= 1):
            raise ValueError(f"calibration_metrics prob[{idx}] must be finite in [0, 1]: {p!r}")
    raw_targets = list(targets)
    raw_probs = list(probs)
    targets = [float(y) for y in raw_targets]
    probs = [float(p) for p in raw_probs]
    brier = math.fsum((p - y) ** 2 for y, p in zip(targets, probs)) / n
    # Shift by min_y before computing target variance to avoid cancellation near 1.0 (e.g. 1.0 vs 1.0 - 2**-53).
    min_y = min(targets)
    dy = [y - min_y for y in targets]
    mean_dy = math.fsum(dy) / n
    baseline_brier = math.fsum((v - mean_dy) ** 2 for v in dy) / n
    if len(set(targets)) < 2:
        baseline_brier = 0.0
        brier_skill = None
    elif baseline_brier >= 1e-200:
        raw_skill = 1.0 - brier / baseline_brier
        brier_skill = raw_skill if math.isfinite(raw_skill) else None
    else:
        # Exact rational Brier skill prevents subnormal underflow and arbitrary cutoff loss on tiny-variance targets.
        yf = [Fraction(y) for y in targets]
        pf = [Fraction(p) for p in probs]
        mean_yf = sum(yf, Fraction(0)) / n
        base_f = sum(((y - mean_yf) ** 2 for y in yf), Fraction(0))
        if base_f <= 0:
            baseline_brier = 0.0
            brier_skill = None
        else:
            brier_f = sum(((p - y) ** 2 for y, p in zip(yf, pf)), Fraction(0))
            try:
                raw_skill = float(Fraction(1) - brier_f / base_f)
                brier_skill = raw_skill if math.isfinite(raw_skill) else None
            except OverflowError:
                brier_skill = None
    overconfidence = math.fsum(p - y for y, p in zip(targets, probs)) / n

    bin_probs = [[] for _ in range(n_bins)]
    bin_targets = [[] for _ in range(n_bins)]
    bin_diffs = [Fraction(0) for _ in range(n_bins)]
    for y, p, ry, rp in zip(targets, probs, raw_targets, raw_probs):
        # Preserve exact Fraction or shortest decimal representation so 0.3 / Fraction(3, 10) lands in [0.3, 0.4).
        pf = rp if isinstance(rp, Fraction) else (Fraction(rp) if type(rp) is int else Fraction(str(rp)))
        yf = ry if isinstance(ry, Fraction) else (Fraction(ry) if type(ry) is int else Fraction(str(ry)))
        idx = min(n_bins - 1, max(0, int(pf * n_bins)))
        while idx > 0 and pf < Fraction(idx, n_bins):
            idx -= 1
        while idx < n_bins - 1 and pf >= Fraction(idx + 1, n_bins):
            idx += 1
        bin_probs[idx].append(p)
        bin_targets[idx].append(y)
        bin_diffs[idx] += pf - yf

    ece_f = Fraction(0)
    mce = 0.0
    bins = []
    for idx in range(n_bins):
        count = len(bin_probs[idx])
        if count == 0:
            continue
        avg_p = math.fsum(bin_probs[idx]) / count
        avg_y = math.fsum(bin_targets[idx]) / count
        abs_diff = abs(bin_diffs[idx])
        gap = float(abs_diff / count)
        ece_f += abs_diff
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
    ece = float(ece_f / n)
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
    num = sum(math.comb(total, i) for i in range(k + 1))
    denom = 1 << total
    if 2 * num >= denom:
        return 1.0
    return float(Fraction(2 * num, denom))


def _split_position_prefix(label):
    """Split 'model a' / 'response_1' / 'Model Response_A' / 'responsea' into (prefix, suffix)."""
    best_pos, best_sep = -1, None
    for sep in (" ", "_", "-"):
        pos = label.rfind(sep)
        if pos > best_pos and pos < len(label) - 1:
            best_pos, best_sep = pos, sep
    if best_sep is not None and best_pos > 0:
        return label[:best_pos + 1], label[best_pos + 1:]
    if len(label) >= 3 and label[-1] in ("a", "b", "1", "2") and label[:-1].isalpha():
        return label[:-1], label[-1]
    return None, label


def detect_position_pairs(labels, *, allow_zero_one=False):
    """Identify one or more canonical mirror position pairs (including multi-tier families like A>>B/A>B/B>A/B>>A)."""
    non_ties = {label for label in labels if label not in TIE_LABELS}
    if not non_ties:
        return []
    for fam in MULTI_TIER_FAMILIES:
        fam_toks = {t for p in fam for t in p}
        if non_ties <= fam_toks:
            present = [p for p in fam if non_ties & set(p)]
            if present:
                return present
    single = detect_position_pair(labels, allow_zero_one=allow_zero_one)
    return [single] if single is not None else []


def detect_position_pair(labels, *, allow_zero_one=False):
    """Identify a canonical pairwise position pair (bare e.g. ('a','b') or prefixed e.g. ('model a','model b'))."""
    non_ties = {label for label in labels if label not in TIE_LABELS}
    if not non_ties:
        return None
    for fam in MULTI_TIER_FAMILIES:
        fam_toks = {t for p in fam for t in p}
        if non_ties <= fam_toks:
            for p in fam:
                if non_ties & set(p):
                    return p
    pairs = POSITION_PAIRS + ((("0", "1"),) if allow_zero_one else ())
    for pair in pairs:
        if non_ties <= set(pair):
            return pair
    split = [_split_position_prefix(tok) for tok in non_ties]
    prefixes = {p for p, _ in split}
    if len(prefixes) == 1 and None not in prefixes:
        prefix = next(iter(prefixes))
        suffixes = {s for _, s in split}
        for p0, p1 in pairs:
            if suffixes <= {p0, p1}:
                return (prefix + p0, prefix + p1)
    return None


def overlapping_position_pairs(labels):
    """Return all canonical position pairs (including multi-tier families) present alongside extra tokens."""
    non_ties = {label for label in labels if label not in TIE_LABELS}
    if not non_ties:
        return []
    for fam in MULTI_TIER_FAMILIES:
        fam_toks = {t for p in fam for t in p}
        present = [p for p in fam if set(p) <= non_ties]
        if present and not (non_ties <= fam_toks):
            return [p for p in fam if non_ties & set(p)]
    single = overlapping_position_pair(labels)
    return [single] if single is not None else []


def overlapping_position_pair(labels):
    """Return a canonical position pair if BOTH pair tokens appear alongside extra tokens (avoids 0/1/2 -> 1/2 trap)."""
    non_ties = {label for label in labels if label not in TIE_LABELS}
    if not non_ties:
        return None
    for pair in POSITION_PAIRS:
        if pair == ("1", "2") and "0" in non_ties:
            continue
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
