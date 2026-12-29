"""Core categorical and ordinal agreement evaluators with C-accelerated exact bootstraps."""

import collections
from fractions import Fraction
import itertools
import math
import random

from . import report, scorer_metrics
from .scorer_loaders import (
    MIN_CATEGORICAL_N,
    MIN_CLASS_SUPPORT,
    MIN_COVERAGE,
    MIN_ORDINAL_N,
    RESAMPLES,
    _check_human_label_collisions,
    _finite_number,
    _fmt_ece_pair,
    _fmt_pct_below,
    _fmt_threshold_pair,
    _integer_like,
    _normal_category,
)
from .scorer_metrics import (
    balanced_accuracy,
    calibration_metrics,
    cohen_kappa,
    kendall_tau_b,
    krippendorff_alpha_interval,
    krippendorff_alpha_nominal,
    krippendorff_alpha_ordinal,
    per_class_metrics,
    spearman,
    weighted_kappa,
)


def infer_kind(pairs, requested="auto", hinted_kind=None):
    """Resolve 'categorical' or 'ordinal' from explicit flag, question kind, and paired values."""
    if requested in ("categorical", "ordinal"):
        return requested
    if hinted_kind in ("categorical", "ordinal"):
        return hinted_kind
    humans = [h for h, _ in pairs]
    scorers = [s for _, s in pairs]
    if all(isinstance(v, bool) for v in humans) and all(_finite_number(v) for v in scorers):
        return "ordinal" if any(not _integer_like(v) or v not in (0, 1) for v in scorers) else "categorical"
    if all(_finite_number(v) for v in humans) and all(_finite_number(v) for v in scorers):
        human_set = set(humans)
        if (len(human_set) <= 2 and all(_integer_like(v) for v in humans)
                and all(_integer_like(v) for v in scorers) and len(human_set | set(scorers)) <= 3):
            return "categorical"
        return "ordinal"
    return "categorical"


def _align_bool_binary(humans, scorers):
    """Align normalized boolean true/false tokens with binary 1/0 tokens when human labels are strictly boolean or binary."""
    hset, sset = set(humans), set(scorers)
    if hset <= {"true", "false"} and (sset & {"0", "1"}):
        return [("true" if s == "1" else ("false" if s == "0" else s)) for s in scorers]
    if hset <= {"0", "1"} and (sset & {"true", "false"}):
        return [("1" if s == "true" else ("0" if s == "false" else s)) for s in scorers]
    return scorers


_BOOTSTRAP_CHUNK = 65536


def _bootstrap_code_counts(rng, n, codes, n_codes, resamples):
    """Yield exact per-draw (code, weight) iterables matching [rng.randrange(n) for _ in range(n)]."""
    gb = rng.getrandbits
    k = n.bit_length()
    repeat = itertools.repeat
    scale = (1 << k) / n
    get_code = codes.__getitem__
    use_bytes = n_codes <= 16
    code_ids = tuple(range(n_codes)) if use_bytes else None
    counter = collections.Counter
    batch = max(1, min(resamples, _BOOTSTRAP_CHUNK // max(n, 1)))
    buf = []
    remaining = resamples
    while remaining > 0:
        take = batch if remaining >= batch else remaining
        need_total = take * n
        while (missing := need_total - len(buf)) > 0:
            est = int(missing * scale) + max(64, n)
            buf.extend(r for r in map(gb, repeat(k, est)) if r < n)
        chunk = buf[:need_total]
        buf = buf[need_total:]
        if use_bytes:
            mapped = bytes(map(get_code, chunk))
            for off in range(0, need_total, n):
                cnt = mapped[off:off + n].count
                yield [(c, w) for c in code_ids if (w := cnt(c))]
        else:
            mapped = list(map(get_code, chunk))
            for off in range(0, need_total, n):
                yield counter(mapped[off:off + n]).items()
        remaining -= take


def _bootstrap_categorical(humans, scorers, human_classes, best, seed, resamples=RESAMPLES):
    """Bit-exact paired bootstrap over unique (human, scorer) pair codes."""
    n = len(humans)
    all_classes = sorted(set(humans) | set(scorers))
    cls_to_id = {c: idx for idx, c in enumerate(all_classes)}
    human_cls_ids = [cls_to_id[c] for c in human_classes]
    best_ids = [cls_to_id[c] for c in best]
    pair_meta = sorted({(cls_to_id[h], cls_to_id[s]) for h, s in zip(humans, scorers)})
    code_map = {p: idx for idx, p in enumerate(pair_meta)}
    codes = [code_map[(cls_to_id[h], cls_to_id[s])] for h, s in zip(humans, scorers)]
    k_all, k_human, n2 = len(all_classes), len(human_cls_ids), n * n
    zeros = [0] * k_all

    acc_draws, kappa_draws, bal_draws = [], [], []
    gaps = {cid: [] for cid in best_ids}
    for items in _bootstrap_code_counts(random.Random(seed), n, codes, len(pair_meta), resamples):
        h_cnt, s_cnt, tp = zeros[:], zeros[:], zeros[:]
        hits = 0
        for code, w in items:
            hi, si = pair_meta[code]
            h_cnt[hi] += w
            s_cnt[si] += w
            if hi == si:
                hits += w
                tp[hi] += w
        acc_draws.append(hits / n)
        expected_num = 0
        for c in range(k_all):
            expected_num += h_cnt[c] * s_cnt[c]
        denom = n2 - expected_num
        kappa_draws.append(0.0 if denom <= 0 or (num := n * hits - expected_num) == 0 else num / denom)
        rec_sum = 0.0
        for c in human_cls_ids:
            if hc := h_cnt[c]:
                rec_sum += tp[c] / hc
        bal_draws.append(rec_sum / k_human)
        for cid in best_ids:
            gaps[cid].append((hits - h_cnt[cid]) / n)

    return (
        report._interval(acc_draws),
        report._interval(kappa_draws),
        report._interval(bal_draws),
        min(report._interval(gap) for gap in gaps.values()),
    )


def _bootstrap_ordinal(humans, scorers, seed, resamples=RESAMPLES):
    """Bit-exact paired Spearman bootstrap via pre-sorted value buckets (zero per-draw sorting)."""
    n = len(humans)
    uniq_h, uniq_s = sorted(set(humans)), sorted(set(scorers))
    uh, us = len(uniq_h), len(uniq_s)
    if n < 2 or uh < 2 or us < 2:
        return [0.0, 0.0]
    h_map = {v: idx for idx, v in enumerate(uniq_h)}
    s_map = {v: idx for idx, v in enumerate(uniq_s)}
    pair_meta = sorted({(h_map[h], s_map[s]) for h, s in zip(humans, scorers)})
    code_map = {p: idx for idx, p in enumerate(pair_meta)}
    codes = [code_map[(h_map[h], s_map[s])] for h, s in zip(humans, scorers)]
    mean_r = (n + 1) * 0.5
    zeros_h, zeros_s = [0] * uh, [0] * us
    hr_bkt, sr_bkt = [0.0] * uh, [0.0] * us
    sqrt = math.sqrt
    rho_draws = []
    for items in _bootstrap_code_counts(random.Random(seed), n, codes, len(pair_meta), resamples):
        if not isinstance(items, list):
            items = list(items)
        hc, sc = zeros_h[:], zeros_s[:]
        for code, w in items:
            hb, sb = pair_meta[code]
            hc[hb] += w
            sc[sb] += w
        pos, vx = 0, 0.0
        for b in range(uh):
            if c := hc[b]:
                r = pos + (c + 1) * 0.5 - mean_r
                hr_bkt[b] = r
                vx += c * r * r
                pos += c
        if vx == 0.0:
            rho_draws.append(0.0)
            continue
        pos, vy = 0, 0.0
        for b in range(us):
            if c := sc[b]:
                r = pos + (c + 1) * 0.5 - mean_r
                sr_bkt[b] = r
                vy += c * r * r
                pos += c
        if vy == 0.0:
            rho_draws.append(0.0)
            continue
        num = 0.0
        for code, w in items:
            hb, sb = pair_meta[code]
            num += w * hr_bkt[hb] * sr_bkt[sb]
        val = num / (sqrt(vx) * sqrt(vy))
        rho_draws.append(1.0 if val > 1.0 else (-1.0 if val < -1.0 else val))
    return report._interval(rho_draws)


def _evaluate_categorical(matched, seed, *, min_class_recall=None, max_ece=None, prob_requested=False,
                          expected_human_counts=None, allow_subset=False, attempted_human_counts=None,
                          resamples=RESAMPLES):
    n = len(matched)
    _check_human_label_collisions([m["human"] for m in matched])
    humans = [_normal_category(m["human"]) for m in matched]
    scorers = _align_bool_binary(humans, [_normal_category(m["scorer"]) for m in matched])
    agreement = sum(h == s for h, s in zip(humans, scorers)) / n
    bal_acc = balanced_accuracy(humans, scorers)
    kappa = cohen_kappa(humans, scorers)
    k_alpha = krippendorff_alpha_nominal(humans, scorers)
    per_cls, macro_f1 = per_class_metrics(humans, scorers)

    human_counts = collections.Counter(humans)
    scorer_counts = collections.Counter(scorers)
    human_classes = sorted(human_counts)
    confusion = {}
    for h, s in zip(humans, scorers):
        confusion.setdefault(h, {})[s] = confusion.get(h, {}).get(s, 0) + 1

    baselines = {cls: count / n for cls, count in sorted(human_counts.items())}
    top = max(baselines.values())
    best = [cls for cls, share in baselines.items() if share == top]
    acc_ci, kappa_ci, bal_ci, difference = _bootstrap_categorical(
        humans, scorers, human_classes, best, seed, resamples=resamples,
    )

    prob_pairs = [(1.0 if h == s else 0.0, m["prob"])
                  for m, h, s in zip(matched, humans, scorers) if m.get("prob") is not None]
    calibration = calibration_metrics([y for y, _ in prob_pairs], [p for _, p in prob_pairs]) if prob_pairs else None

    collapsed, class_cov_failures, unchecked = [], [], []
    all_eval_classes = sorted(set(per_cls) | (set(expected_human_counts) if expected_human_counts else set()))
    gate_label = "attempted items" if (allow_subset and attempted_human_counts is not None) else "human-labeled items"
    for cls in all_eval_classes:
        stats = per_cls.get(cls, {"tp": 0, "support": 0, "predicted": 0, "recall": 0.0, "precision": 0.0, "f1": 0.0})
        exp_sup = expected_human_counts.get(cls, stats["support"]) if expected_human_counts is not None else stats["support"]
        if exp_sup == 0:
            continue
        matched_sup = stats["support"]
        gate_sup = (
            attempted_human_counts.get(cls, 0) if (allow_subset and attempted_human_counts is not None)
            else (exp_sup if (not allow_subset and expected_human_counts is not None) else None)
        )
        if gate_sup is not None and gate_sup > 0 and matched_sup < gate_sup:
            if gate_sup < MIN_CLASS_SUPPORT:
                detail = f"0/{gate_sup} {gate_label} scored; support < {MIN_CLASS_SUPPORT}" if matched_sup == 0 else f"support={matched_sup}/{gate_sup} < {MIN_CLASS_SUPPORT}"
                unchecked.append(f"per-class recall for {cls!r}: unchecked ({detail})")
                continue
            per_cls.setdefault(cls, stats)
            if matched_sup == 0:
                collapsed.append(cls)
                class_cov_failures.append(f"per-class coverage/recall collapse: human class {cls!r} has 0/{gate_sup} {gate_label} scored")
                continue
            if matched_sup / gate_sup < MIN_COVERAGE:
                class_cov_failures.append(
                    f"per-class coverage incomplete for {cls!r}: {matched_sup}/{gate_sup} "
                    f"({_fmt_pct_below(matched_sup / gate_sup, MIN_COVERAGE)}) {gate_label} scored (need at least {int(MIN_COVERAGE * 100)}%)"
                )
            eff_recall = stats["tp"] / gate_sup
            if (eff_recall <= 0.0) if min_class_recall is None else (eff_recall < min_class_recall):
                collapsed.append(cls)
            continue
        if matched_sup == 0:
            if allow_subset and exp_sup > 0:
                unchecked.append(f"per-class recall for {cls!r}: unchecked (0/{exp_sup} human-labeled items evaluated in subset mode)")
            continue
        if matched_sup < MIN_CLASS_SUPPORT:
            unchecked.append(f"per-class recall for {cls!r}: unchecked (support={matched_sup} < {MIN_CLASS_SUPPORT})")
            continue
        if (stats["recall"] <= 0.0) if min_class_recall is None else (stats["recall"] < min_class_recall):
            collapsed.append(cls)

    chance_bal = 1.0 / len(human_counts) if human_counts else 1.0
    better_than_trivial = len(human_counts) >= 2 and n >= MIN_CATEGORICAL_N and kappa_ci[0] > 0 and bal_ci[0] > chance_bal

    reasons = []
    if "" in human_counts or "" in scorer_counts:
        reasons.append("blank/empty categorical labels cannot be evaluated as a class")
    if len(human_counts) < 2:
        reasons.append("human labels have only one class; cannot distinguish a scorer from a constant")
    elif n < MIN_CATEGORICAL_N:
        reasons.append(f"fewer than {MIN_CATEGORICAL_N} items; cannot establish agreement above trivial")
    elif not better_than_trivial:
        if set(human_counts).isdisjoint(set(scorer_counts)):
            reasons.append(f"label vocabulary mismatch: human labels {sorted(human_counts)[:6]} and scorer outputs {sorted(scorer_counts)[:6]} share no values")
        else:
            reasons.append("no better than trivial: 95% interval of Cohen's kappa (or balanced accuracy over 1/K) does not lie above chance")

    reasons.extend(class_cov_failures)
    non_zero_collapsed = [cls for cls in collapsed if per_cls[cls]["support"] > 0]
    if non_zero_collapsed:
        gate_counts_detail = attempted_human_counts if allow_subset else expected_human_counts
        gate_lbl = "attempted" if allow_subset else "expected"

        def _cls_detail(cls):
            st = per_cls[cls]
            exp = gate_counts_detail.get(cls, st["support"]) if gate_counts_detail else st["support"]
            eff = st["tp"] / exp if exp else 0.0
            eff_s = _fmt_threshold_pair(eff, min_class_recall, min_digits=2)[0] if min_class_recall is not None else f"{eff:.2f}"
            if exp != st["support"]:
                return f"{cls!r} ({st['tp']}/{exp} = {eff_s} over {gate_lbl}, {st['tp']}/{st['support']} scored)"
            return f"{cls!r} ({st['tp']}/{st['support']} = {eff_s})"

        detail = ", ".join(_cls_detail(cls) for cls in non_zero_collapsed)
        if min_class_recall is None:
            reasons.append(f"per-class recall collapse (0.00 recall): {detail}")
        else:
            worst = max(
                per_cls[cls]["tp"] / (gate_counts_detail.get(cls, per_cls[cls]["support"]) if gate_counts_detail else per_cls[cls]["support"])
                for cls in non_zero_collapsed
            )
            _, lim_s = _fmt_threshold_pair(worst, min_class_recall, min_digits=2)
            reasons.append(f"per-class recall collapse (below {lim_s}): {detail}")

    if calibration is not None and calibration["n"] < n:
        missing_p_err = sum(1 for m, h, s in zip(matched, humans, scorers) if m.get("prob") is None and h != s)
        err_note = f" (including {missing_p_err} disagreement(s))" if missing_p_err else ""
        unchecked.append(f"calibration: {n - calibration['n']}/{n} matched item(s) lacked valid probabilities{err_note} and were excluded from ECE/Brier")

    if prob_requested or max_ece is not None:
        flag = "--max-ece" if max_ece is not None else "--prob-field"
        if calibration is None:
            reasons.append(f"{flag} requested but no valid scorer probabilities were provided")
        elif calibration["n"] / n < MIN_COVERAGE:
            reasons.append(f"{flag} requires valid probabilities on at least {int(MIN_COVERAGE * 100)}% of matched items (got {calibration['n']}/{n})")
        elif max_ece is not None and calibration["ece"] > max_ece + (0.0 if max_ece == 0.0 else 1e-12):
            ece_s, lim_s = _fmt_ece_pair(calibration["ece"], max_ece)
            reasons.append(f"calibration ECE {ece_s} exceeds --max-ece {lim_s}")

    passed = len(reasons) == 0
    if passed:
        reason = (
            "better than trivial: paired 95% intervals of Cohen's kappa, balanced accuracy over 1/K, and agreement over the best constant scorer all lie above chance"
            if difference[0] > 0 else
            "better than trivial: 95% intervals of Cohen's kappa (> 0) and balanced accuracy (> 1/K) both lie above chance (skewed dataset; raw agreement interval vs constant includes <= 0)"
        )
    else:
        reason = "; ".join(reasons)

    items = [
        {"id": e["id"], "human": h, "scorer": s, "disagreement": 0.0 if h == s else 1.0, "reason": e.get("reason"),
         **({"prob": e["prob"]} if e.get("prob") is not None else {})}
        for e, h, s in zip(matched, humans, scorers)
    ]
    metrics = {
        "agreement": agreement, "agreement_interval": acc_ci,
        "balanced_accuracy": bal_acc, "balanced_accuracy_interval": bal_ci,
        "macro_f1": macro_f1, "cohen_kappa": kappa, "cohen_kappa_interval": kappa_ci,
        "krippendorff_alpha": k_alpha, "baselines": baselines, "difference_vs_trivial": difference,
        **({"calibration": calibration} if calibration is not None else {}),
    }
    summary = {
        "passed": passed, "better_than_trivial": better_than_trivial, "kind": "categorical",
        "n": n, "disagreements": sum(item["disagreement"] > 0 for item in items),
        "seed": seed, "reason": reason, "metrics": metrics,
        "human_counts": dict(human_counts), "scorer_counts": dict(scorer_counts),
        "confusion": confusion, "per_class": per_cls, "collapsed_classes": collapsed,
        "class_coverage_failures": class_cov_failures, "unchecked": unchecked,
        **({"failure_reasons": reasons} if reasons else {}),
    }
    return items, summary


def _evaluate_ordinal(matched, seed, *, max_ece=None, resamples=RESAMPLES):
    all_bool_human = all(isinstance(m["human"], bool) for m in matched)
    for entry in matched:
        if not (all_bool_human or _finite_number(entry["human"])):
            raise SystemExit(f"item {entry['id']}: human label {entry['human']!r} is not a finite number for ordinal check")
        if not _finite_number(entry["scorer"]):
            raise SystemExit(f"item {entry['id']}: scorer value {entry['scorer']!r} is not a finite number for ordinal check")

    n = len(matched)
    humans = [(1 if m["human"] else 0) if all_bool_human else (m["human"] if isinstance(m["human"], (int, Fraction)) else float(m["human"])) for m in matched]
    scorers = [m["scorer"] if isinstance(m["scorer"], (int, Fraction)) else float(m["scorer"]) for m in matched]
    rho, tau, w_kappa = spearman(humans, scorers), kendall_tau_b(humans, scorers), weighted_kappa(humans, scorers)
    k_alpha_ord, k_alpha_int = krippendorff_alpha_ordinal(humans, scorers), krippendorff_alpha_interval(humans, scorers)
    try:
        hf, sf = [Fraction(h) for h in humans], [Fraction(s) for s in scorers]
        mae = float(sum((abs(h - s) for h, s in zip(hf, sf)), Fraction(0)) / n)
        ordered = sorted(hf)
        mid = n // 2
        med_f = ordered[mid] if (n % 2) else (ordered[mid - 1] + ordered[mid]) / 2
        median_mae = float(sum((abs(h - med_f) for h in hf), Fraction(0)) / n)
    except OverflowError:
        raise SystemExit("Ordinal values overflow finite arithmetic when computing MAE") from None
    if not (math.isfinite(mae) and math.isfinite(median_mae)):
        raise SystemExit("Ordinal values overflow finite arithmetic when computing MAE")

    calibration = calibration_metrics(humans, scorers) if (all(0.0 <= h <= 1.0 for h in humans) and all(0.0 <= s <= 1.0 for s in scorers)) else None
    rho_ci = _bootstrap_ordinal(humans, scorers, seed, resamples=resamples)
    human_constant, scorer_constant = len(set(humans)) < 2, len(set(scorers)) < 2
    better_than_trivial = not human_constant and not scorer_constant and n >= MIN_ORDINAL_N and rho_ci[0] > 0 and tau > 0

    reasons = []
    if human_constant:
        reasons.append("human labels are constant; cannot distinguish a scorer from a trivial constant")
    elif scorer_constant:
        reasons.append("no better than trivial: scorer outputs are constant")
    elif n < MIN_ORDINAL_N:
        reasons.append(f"fewer than {MIN_ORDINAL_N} items; cannot establish rank agreement above trivial")
    elif not better_than_trivial:
        reasons.append(
            f"no better than trivial: Kendall tau-b ({tau:.3f}) does not lie above zero"
            if (rho_ci[0] > 0 and tau <= 0) else
            "no better than trivial: 95% interval of Spearman rho against a constant scorer does not lie above zero"
        )
    if max_ece is not None:
        if calibration is None:
            reasons.append("--max-ece requires human and scorer values in [0, 1]")
        elif calibration["ece"] > max_ece + (0.0 if max_ece == 0.0 else 1e-12):
            ece_s, lim_s = _fmt_ece_pair(calibration["ece"], max_ece)
            reasons.append(f"calibration ECE {ece_s} exceeds --max-ece {lim_s}")

    passed = len(reasons) == 0
    reason = ("better than trivial: paired 95% interval of Spearman rho lies above zero (constant scorer = 0)"
              if passed else "; ".join(reasons))

    h_ranks, s_ranks = scorer_metrics.rank_average(humans), scorer_metrics.rank_average(scorers)
    span = max(n - 1, 1)
    items, disagreements = [], 0
    for entry, h, s, hr, sr in zip(matched, humans, scorers, h_ranks, s_ranks):
        raw_gap = abs((hr - 1.0) / span - (sr - 1.0) / span)
        disagreements += raw_gap > 0
        items.append({"id": entry["id"], "human": h, "scorer": s, "disagreement": round(raw_gap, 6), "reason": entry.get("reason")})
    metrics = {
        "spearman": rho, "spearman_interval": rho_ci, "kendall_tau_b": tau, "weighted_kappa": w_kappa,
        "krippendorff_alpha": k_alpha_ord, "krippendorff_alpha_interval": k_alpha_int,
        "mae": mae, "median_baseline_mae": median_mae, "trivial_spearman": 0.0,
        **({"calibration": calibration} if calibration is not None else {}),
    }
    summary = {
        "passed": passed, "better_than_trivial": better_than_trivial, "kind": "ordinal",
        "n": n, "disagreements": disagreements, "seed": seed, "reason": reason,
        "metrics": metrics, "unchecked": [],
        **({"failure_reasons": reasons} if reasons else {}),
    }
    return items, summary
