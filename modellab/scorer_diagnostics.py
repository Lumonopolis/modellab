"""Subgroup slice gating and pairwise order-swap / position-bias diagnostics."""

import collections
import json
import math
import random

from . import report, scorer_metrics
from .scorer_eval import _align_bool_binary, _bootstrap_code_counts, _evaluate_categorical, _evaluate_ordinal
from .scorer_loaders import (
    DEFAULT_MAX_FLIP_RATE,
    MAX_OOV_SWAP_RATE,
    MIN_CATEGORICAL_N,
    MIN_COVERAGE,
    MIN_ORDINAL_N,
    MIN_ORDINAL_SLICE_NON_MODAL,
    MIN_POSITION_BIAS,
    MIN_SLICE_CAL_N,
    MIN_SLICE_MINORITY,
    RESAMPLES,
    _derived_seed,
    _fmt_ece_pair,
    _fmt_pct_below,
    _fmt_threshold_pair,
    _normal_category,
)


def _slice_key_map(item_ids, items_by_id, field):
    def _tag(val):
        if val is None:
            return "none"
        if isinstance(val, bool):
            return "bool"
        return "num" if isinstance(val, (int, float)) else type(val).__name__

    def _text(val):
        if isinstance(val, float) and math.isfinite(val) and val.is_integer():
            return str(int(val))
        return json.dumps(val, sort_keys=True, ensure_ascii=False) if isinstance(val, (dict, list)) else str(val)

    raw_by_str = collections.defaultdict(set)
    for iid in item_ids:
        raw_val = items_by_id.get(iid, {}).get(field)
        raw_by_str["<missing>" if raw_val is None else _text(raw_val)].add(_tag(raw_val))

    has_collision = any(len(tags) > 1 for tags in raw_by_str.values())
    key_for_id = {}
    for iid in item_ids:
        raw_val = items_by_id.get(iid, {}).get(field)
        key_for_id[iid] = "<missing>" if raw_val is None else (f"{_tag(raw_val)}:{_text(raw_val)}" if has_collision else _text(raw_val))
    return key_for_id


def _evaluate_slices(matched, items_by_id, slice_fields, resolved_kind, seed, *,
                     min_class_recall=None, max_ece=None, prob_requested=False,
                     all_human_ids=None, all_human_labels=None, allow_subset=False,
                     attempted_ids=None, attempted_count=None, total_human_count=None,
                     resamples=RESAMPLES):
    results, failures, unchecked = {}, [], []
    min_n = MIN_CATEGORICAL_N if resolved_kind == "categorical" else MIN_ORDINAL_N
    min_non_modal = MIN_SLICE_MINORITY if resolved_kind == "categorical" else MIN_ORDINAL_SLICE_NON_MODAL
    matched_ids = [m["id"] for m in matched]
    enum_ids = list(dict.fromkeys(list(all_human_ids) + matched_ids)) if all_human_ids is not None else matched_ids
    cov_label = "attempted items" if (allow_subset and attempted_ids is not None) else "human-labeled items"

    for field in slice_fields:
        if not any(field in items_by_id.get(iid, {}) and items_by_id[iid][field] is not None for iid in enum_ids):
            sample_keys = sorted({k for iid in enum_ids for k in items_by_id.get(iid, {}) if k != "id"})
            raise SystemExit(f"--slice-by {field!r}: no item has field {field!r} (available: {', '.join(sample_keys[:12]) or 'none'})")

        key_for_id = _slice_key_map(enum_ids, items_by_id, field)
        expected_counts = collections.Counter(key_for_id[iid] for iid in enum_ids)
        expected_ids_by_val = collections.defaultdict(list)
        for iid in enum_ids:
            expected_ids_by_val[key_for_id[iid]].append(iid)
        groups = collections.defaultdict(list)
        for entry in matched:
            groups[key_for_id[entry["id"]]].append(entry)

        field_report, sized_slices, full_tested_slices = {}, 0, 0
        for val in sorted(expected_counts):
            sub = groups.get(val, [])
            expected_n = expected_counts[val]
            slice_cov = (len(sub) / expected_n) if expected_n else 1.0
            if not allow_subset or (attempted_ids is None and attempted_count is not None and total_human_count is not None and attempted_count >= total_human_count):
                slice_attempted = expected_n
            elif attempted_ids is not None:
                slice_attempted = len(set(expected_ids_by_val[val]) & attempted_ids)
            else:
                slice_attempted = len(sub)
            att_cov = (len(sub) / slice_attempted) if slice_attempted else 1.0
            cov_fail = slice_attempted > 0 and att_cov < MIN_COVERAGE
            cov_note = (
                f"coverage incomplete: {len(sub)}/{slice_attempted} ({_fmt_pct_below(att_cov, MIN_COVERAGE)}) "
                f"{cov_label} scored (need at least {int(MIN_COVERAGE * 100)}%)"
            ) if cov_fail else None
            if not sub:
                if cov_fail:
                    sized_slices += 1
                    full_tested_slices += 1
                    status, passed_v, note = "fail", False, cov_note
                    failures.append(f"subgroup slice {field}={val} failed: {note}")
                else:
                    status, passed_v, note = "missing", None, f"0/{expected_n} human-labeled items scored (subset mode)"
                    unchecked.append(f"subgroup slice {field}={val}: unchecked ({note})")
                field_report[val] = {"n": 0, "expected_n": expected_n, "coverage": 0.0, "disagreements": 0,
                                     "status": status, "passed": passed_v, "reason": note, "metrics": {}}
                continue

            sub_seed = _derived_seed(seed, field, val)
            slice_max_ece = max_ece if len(sub) >= MIN_SLICE_CAL_N else None
            if resolved_kind == "ordinal":
                _, sub_sum = _evaluate_ordinal(sub, sub_seed, max_ece=slice_max_ece, resamples=resamples)
                val_counts = collections.Counter(m["human"] for m in sub)
                single_class, non_modal = len(val_counts) < 2, len(sub) - max(val_counts.values())
            else:
                slice_exp = (collections.Counter(_normal_category(all_human_labels[i]) for i in expected_ids_by_val[val] if i in all_human_labels)
                             if all_human_labels is not None else None)
                slice_att = (collections.Counter(_normal_category(all_human_labels[i]) for i in expected_ids_by_val[val] if i in attempted_ids and i in all_human_labels)
                             if (allow_subset and attempted_ids is not None and all_human_labels is not None) else None)
                _, sub_sum = _evaluate_categorical(
                    sub, sub_seed, min_class_recall=min_class_recall, max_ece=slice_max_ece, prob_requested=prob_requested,
                    expected_human_counts=slice_exp, allow_subset=allow_subset, attempted_human_counts=slice_att, resamples=resamples,
                )
                single_class = len(sub_sum["human_counts"]) < 2
                non_modal = len(sub) - max(sub_sum["human_counts"].values())

            if max_ece is not None and len(sub) < MIN_SLICE_CAL_N:
                unchecked.append(f"subgroup slice {field}={val}: calibration ECE unchecked on small slice (n={len(sub)} < {MIN_SLICE_CAL_N})")
            unchecked.extend(f"subgroup slice {field}={val}: {u}" for u in sub_sum.get("unchecked", ()))

            if cov_fail:
                sized_slices += 1
                full_tested_slices += 1
                status, note = "fail", (cov_note if sub_sum["passed"] else f"{cov_note}; {sub_sum['reason']}")
                failures.append(f"subgroup slice {field}={val} failed: {note}")
            elif len(sub) < min_n:
                status, note = "insufficient", f"only {len(sub)} items (need {min_n} to gate)"
                unchecked.append(f"subgroup slice {field}={val}: unchecked ({note})")
            elif single_class or non_modal < min_non_modal:
                sized_slices += 1
                sub_reasons = []
                if resolved_kind == "categorical":
                    recall_floor = min_class_recall if min_class_recall is not None else 0.5
                    if sub_sum["metrics"]["agreement"] < recall_floor:
                        agg_s, flr_s = _fmt_threshold_pair(sub_sum["metrics"]["agreement"], recall_floor, min_digits=2)
                        sub_reasons.append(f"collapsed on skewed/single-class slice ({agg_s} < {flr_s})")
                    sub_reasons.extend(sub_sum.get("class_coverage_failures", ()))
                    if sub_sum.get("collapsed_classes"):
                        sub_reasons.append(f"per-class recall collapse: {', '.join(sub_sum['collapsed_classes'])}")
                    if not single_class and non_modal >= 3 and (
                        sub_sum["metrics"]["cohen_kappa"] <= 0.0
                        or sub_sum["metrics"]["balanced_accuracy"] <= 1.0 / len(sub_sum["human_counts"])
                    ):
                        sub_reasons.append(
                            f"at or below chance on skewed slice (kappa={sub_sum['metrics']['cohen_kappa']:.3f}, "
                            f"balanced_accuracy={sub_sum['metrics']['balanced_accuracy']:.3f})"
                        )
                elif not single_class and non_modal >= 3 and sub_sum["metrics"]["spearman"] <= 0.0:
                    sub_reasons.append(f"non-positive rank correlation on skewed slice (Spearman={sub_sum['metrics']['spearman']:.3f})")
                if prob_requested or max_ece is not None:
                    cal = sub_sum["metrics"].get("calibration")
                    if cal is None:
                        sub_reasons.append("calibration requested without valid probabilities")
                    elif cal["n"] / len(sub) < MIN_COVERAGE:
                        sub_reasons.append(f"low probability coverage ({cal['n']}/{len(sub)})")
                    elif slice_max_ece is not None and cal["ece"] > slice_max_ece + (0.0 if slice_max_ece == 0.0 else 1e-12):
                        ece_s, lim_s = _fmt_ece_pair(cal["ece"], slice_max_ece)
                        sub_reasons.append(f"calibration ECE {ece_s} exceeds --max-ece {lim_s}")
                if sub_reasons:
                    full_tested_slices += 1
                    status, note = "fail", "; ".join(sub_reasons)
                    failures.append(f"subgroup slice {field}={val} failed: {note}")
                elif single_class:
                    status, note = "single_class", "single human class in slice; cannot separate from constant"
                    unchecked.append(f"subgroup slice {field}={val}: unchecked (single human class; collapse check only)")
                else:
                    status, note = "underpowered", f"only {non_modal} non-majority items (need {min_non_modal} for bootstrap); no collapse detected"
                    unchecked.append(f"subgroup slice {field}={val}: unchecked (underpowered, {non_modal} non-majority items)")
            elif sub_sum["passed"]:
                sized_slices += 1
                full_tested_slices += 1
                status, note = "pass", sub_sum["reason"]
            else:
                sized_slices += 1
                full_tested_slices += 1
                status, note = "fail", sub_sum["reason"]
                failures.append(f"subgroup slice {field}={val} failed (n={len(sub)}): {note}")

            sm = sub_sum["metrics"]
            metric_keys = (
                ("agreement", "balanced_accuracy", "cohen_kappa", "cohen_kappa_interval", "krippendorff_alpha", "difference_vs_trivial")
                if resolved_kind == "categorical" else ("spearman", "spearman_interval", "kendall_tau_b", "weighted_kappa")
            )
            compact_metrics = {k: sm[k] for k in metric_keys}
            if "calibration" in sm:
                compact_metrics["calibration"] = {k: sm["calibration"][k] for k in ("n", "ece", "brier")}
            field_report[val] = {
                "n": len(sub), "expected_n": expected_n, "coverage": round(slice_cov, 4),
                "disagreements": sub_sum["disagreements"], "status": status,
                "passed": True if status == "pass" else (False if status == "fail" else None),
                "reason": note, "metrics": compact_metrics,
                **({"collapsed_classes": sub_sum["collapsed_classes"]} if (resolved_kind == "categorical" and sub_sum.get("collapsed_classes")) else {}),
            }
        if sized_slices == 0:
            failures.append(f"subgroup slice {field}: no slice has at least {min_n} items to test")
        elif full_tested_slices == 0:
            failures.append(f"subgroup slice {field}: no slice had enough class diversity and sample size for full agreement testing")
        results[field] = field_report
    return results, failures, unchecked


def _bootstrap_swap(flips, fwd_hits, swp_hits, both_hits, bias_items, seed, resamples=RESAMPLES):
    """Bit-exact paired bootstrap over unique item outcome tuples."""
    n = len(flips)
    has_bias = bias_items is not None
    rows = [(flips[i], fwd_hits[i] - swp_hits[i], both_hits[i], bias_items[i] if has_bias else 0.0) for i in range(n)]
    unique = sorted(set(rows))
    code_map = {t: idx for idx, t in enumerate(unique)}
    codes = [code_map[r] for r in rows]
    flip_draws, shift_draws, cons_draws = [], [], []
    bias_draws = [] if has_bias else None
    for items in _bootstrap_code_counts(random.Random(_derived_seed(seed, "swap")), n, codes, len(unique), resamples):
        fl = sh = co = bi = 0.0
        for code, w in items:
            f, d, b, bs = unique[code]
            fl += w * f
            sh += w * d
            co += w * b
            bi += w * bs
        flip_draws.append(fl / n)
        shift_draws.append(sh / n)
        cons_draws.append(co / n)
        if has_bias:
            bias_draws.append(bi / n)
    return (
        report._interval(flip_draws),
        report._interval(shift_draws),
        report._interval(cons_draws),
        report._interval(bias_draws) if has_bias else None,
    )


def _evaluate_swap(matched, swap_scores, seed, *, swap_mode="auto", max_flip_rate=DEFAULT_MAX_FLIP_RATE,
                   min_class_recall=None, resamples=RESAMPLES):
    paired, missing_swap = [], 0
    for entry in matched:
        item_id = entry["id"]
        if item_id not in swap_scores:
            missing_swap += 1
            continue
        swap_val, _ = swap_scores[item_id]
        paired.append((entry, _normal_category(entry["human"]), _normal_category(entry["scorer"]), _normal_category(swap_val)))

    if not paired:
        raise SystemExit("--swap source shares no scored items with the primary scorer outputs")

    all_scorer_labels = [fwd for _, _, fwd, _ in paired] + [swp for _, _, _, swp in paired]
    all_human_labels = [h for _, h, _, _ in paired]
    human_pairs = scorer_metrics.detect_position_pairs(all_human_labels)
    scorer_pairs = scorer_metrics.detect_position_pairs(all_scorer_labels)
    overlap_pairs = scorer_metrics.overlapping_position_pairs(all_scorer_labels)
    overlap_extends_human = bool(human_pairs) and len(overlap_pairs) > len(human_pairs) and set(human_pairs) <= set(overlap_pairs)

    unexpected_tokens, human_allowed, mirror_pairs = [], set(all_human_labels), []
    if swap_mode == "position":
        scorer_non_ties = {t for t in all_scorer_labels if t not in scorer_metrics.TIE_LABELS}
        human_zo_pairs = scorer_metrics.detect_position_pairs(all_human_labels, allow_zero_one=True)
        if len(scorer_non_ties) <= 1 and (human_pairs or human_zo_pairs):
            mirror_pairs = human_pairs or human_zo_pairs
        else:
            mirror_pairs = (scorer_pairs or (overlap_pairs if overlap_extends_human else human_pairs)
                            or overlap_pairs or scorer_metrics.detect_position_pairs(all_scorer_labels, allow_zero_one=True) or human_zo_pairs)
        pair = mirror_pairs[0] if mirror_pairs else None
        if pair is None:
            raise SystemExit(f"--swap-mode position expects position labels such as A/B, 1/2, 0/1, left/right, or first/second "
                             f"(found: {sorted(set(all_scorer_labels))[:8]})")
        resolved_mode = "position"
    elif swap_mode == "canonical":
        resolved_mode, pair = "canonical", None
    else:
        all_swap_toks = set(all_scorer_labels) | human_allowed
        non_tie_toks = all_swap_toks - scorer_metrics.TIE_LABELS
        human_multiclass = (({"a", "b", "c"} <= human_allowed or {"1", "2", "3"} <= human_allowed)
                            and len(human_allowed - scorer_metrics.TIE_LABELS) >= 4)
        if {"0", "1", "2"} <= all_swap_toks:
            raise SystemExit(
                f"Ambiguous --swap labels {sorted(all_swap_toks)[:6]} under --swap-mode auto: "
                "if one code represents a tie, relabel the tie as 'tie' (e.g. 1/2/tie or A/B/tie); "
                "otherwise pass --swap-mode canonical if 0/1/2 are content classes"
            )
        if not human_multiclass and not human_pairs and len(non_tie_toks) == 3 and ({"a", "b", "c"} <= non_tie_toks or {"1", "2", "3"} <= non_tie_toks):
            raise SystemExit(
                f"Ambiguous --swap labels {sorted(all_swap_toks)[:6]} under --swap-mode auto: "
                "pass --swap-mode canonical (if A/B/C or 1/2/3 are three content classes) "
                "or --swap-mode position (if the third label represents a tie and A/B or 1/2 are slot positions)"
            )
        if human_multiclass:
            resolved_mode, pair = "canonical", None
        elif chosen_pairs := (scorer_pairs or (overlap_pairs if overlap_extends_human else (human_pairs or overlap_pairs))):
            resolved_mode, mirror_pairs, pair = "position", chosen_pairs, chosen_pairs[0]
        else:
            if scorer_metrics.detect_position_pair(all_scorer_labels, allow_zero_one=True) or scorer_metrics.detect_position_pair(all_human_labels, allow_zero_one=True):
                raise SystemExit(
                    f"Ambiguous --swap labels {sorted(all_swap_toks)[:6]} under --swap-mode auto: "
                    "pass --swap-mode position (if 0/1 are slot positions) or --swap-mode canonical (if labels are content/binary classes)"
                )
            resolved_mode, pair = "canonical", None

    if resolved_mode == "position" and (swap_mode == "position" or not scorer_pairs):
        allowed = {t for p in mirror_pairs for t in p} | scorer_metrics.TIE_LABELS | human_allowed
        unexpected_tokens = sorted({tok for tok in all_scorer_labels if tok not in allowed})

    n, humans = len(paired), all_human_labels
    fwds = _align_bool_binary(humans, [f for _, _, f, _ in paired])
    swps_raw = _align_bool_binary(humans, [s for _, _, _, s in paired])
    if mirror_pairs:
        mirror_pairs = [tuple(_align_bool_binary(humans, list(p))) for p in mirror_pairs]
        pair = mirror_pairs[0]

    def _unswap_multi(lbl):
        for mp in mirror_pairs:
            if (res := scorer_metrics.unswap_label(lbl, mp)) != lbl:
                return res
        return lbl

    swps_canon = [_unswap_multi(s) for s in swps_raw] if mirror_pairs else list(swps_raw)
    flips = [1.0 if f != sc else 0.0 for f, sc in zip(fwds, swps_canon)]
    fwd_hits = [1.0 if f == h else 0.0 for h, f in zip(humans, fwds)]
    swp_hits = [1.0 if sc == h else 0.0 for h, sc in zip(humans, swps_canon)]
    both_hits = [1.0 if (f == h and sc == h) else 0.0 for h, f, sc in zip(humans, fwds, swps_canon)]

    flip_rate, fwd_acc, swp_acc, consistent_acc = sum(flips) / n, sum(fwd_hits) / n, sum(swp_hits) / n, sum(both_hits) / n
    acc_shift = fwd_acc - swp_acc

    bias_items = pos_bias = pos_bias_p = first_pick_rate = second_pick_rate = None
    if mirror_pairs:
        first_toks, second_toks = {p[0] for p in mirror_pairs}, {p[1] for p in mirror_pairs}
        bias_items = [0.5 * ((f in first_toks) + (s in first_toks)) - 0.5 * ((f in second_toks) + (s in second_toks))
                      for f, s in zip(fwds, swps_raw)]
        pos_bias = sum(bias_items) / n
        pos_bias_p = scorer_metrics.two_sided_sign_test_p(sum(b > 0 for b in bias_items), sum(b < 0 for b in bias_items))
        first_pick_rate = sum((f in first_toks) + (s in first_toks) for f, s in zip(fwds, swps_raw)) / (2 * n)
        second_pick_rate = sum((f in second_toks) + (s in second_toks) for f, s in zip(fwds, swps_raw)) / (2 * n)

    flip_ci, shift_ci, cons_ci, bias_ci = _bootstrap_swap(flips, fwd_hits, swp_hits, both_hits, bias_items, seed, resamples=resamples)

    swapped_matched = [{"id": entry["id"], "human": h, "scorer": sc, "reason": None}
                       for (entry, h, _, _), sc in zip(paired, swps_canon)]
    expected_swap_counts = collections.Counter(_normal_category(m["human"]) for m in matched)
    _, swapped_eval = _evaluate_categorical(
        swapped_matched, _derived_seed(seed, "swap_eval"),
        min_class_recall=min_class_recall, expected_human_counts=expected_swap_counts, allow_subset=False, resamples=resamples,
    )

    failures = []
    unchecked = [f"swap: {u}" for u in swapped_eval.get("unchecked", ())]
    if resolved_mode == "canonical":
        unchecked.append("position_bias: unchecked (canonical swap mode — labels were not recognized as position slots; pass --swap-mode position if they are)")
        if n >= MIN_CATEGORICAL_N and fwds == swps_raw:
            unchecked.append("order-swap outputs are 100% identical to forward outputs in canonical mode; confirm the swap file was run with swapped presentation order")
    unexpected_item_count = 0
    if unexpected_tokens:
        allowed_aligned = {t for p in mirror_pairs for t in p} | scorer_metrics.TIE_LABELS | human_allowed
        unexpected_item_count = sum((f not in allowed_aligned or s not in allowed_aligned) for f, s in zip(fwds, swps_raw))
        if unexpected_item_count / n >= MAX_OOV_SWAP_RATE:
            failures.append(f"unexpected non-position scorer outputs on {unexpected_item_count}/{n} paired items: {unexpected_tokens[:6]}")
    swap_coverage = n / len(matched)
    if swap_coverage < MIN_COVERAGE:
        failures.append(f"order-swap coverage incomplete: {n}/{len(matched)} ({_fmt_pct_below(swap_coverage, MIN_COVERAGE)}) matched items paired (need at least {int(MIN_COVERAGE * 100)}%)")
    if n < MIN_CATEGORICAL_N:
        failures.append(f"order-swap check has only {n} paired items (need at least {MIN_CATEGORICAL_N})")
    else:
        if bias_ci is not None and abs(pos_bias) >= MIN_POSITION_BIAS and (bias_ci[0] > 0.0 or bias_ci[1] < 0.0) and pos_bias_p < 0.05:
            side = pair[0] if pos_bias > 0 else pair[1]
            failures.append(f"position bias detected toward slot {side!r}: signed bias {pos_bias:+.3f} (95% CI {bias_ci[0]:+.3f} to {bias_ci[1]:+.3f}, sign-test p={pos_bias_p:.4f})")
        if flip_rate > max_flip_rate:
            flip_s, lim_s = _fmt_threshold_pair(flip_rate, max_flip_rate, min_digits=3)
            failures.append(f"order-swap flip rate {flip_s} (95% CI {flip_ci[0]:.3f} to {flip_ci[1]:.3f}) exceeds limit {lim_s}")
        if not swapped_eval["passed"]:
            failures.append(f"swapped-order evaluation failed: {swapped_eval['reason']}")

    by_id = {entry["id"]: {"swap_raw": s_raw, "swap_canon": s_can, "flipped": bool(fl)}
             for (entry, _, _, _), s_raw, s_can, fl in zip(paired, swps_raw, swps_canon, flips)}
    swap_summary = {
        "passed": len(failures) == 0, "mode": resolved_mode, "position_pair": list(pair) if pair else None,
        "n_paired": n, "missing_swap": missing_swap, "coverage": round(swap_coverage, 4),
        "unexpected_tokens": unexpected_tokens, "unexpected_items": unexpected_item_count,
        "flips": int(sum(flips)), "flip_rate": flip_rate, "flip_rate_interval": flip_ci, "max_flip_rate": max_flip_rate,
        "forward_agreement": fwd_acc, "swapped_agreement": swp_acc, "accuracy_shift": acc_shift,
        "accuracy_shift_interval": shift_ci, "consistent_agreement": consistent_acc,
        "consistent_agreement_interval": cons_ci, "position_bias": pos_bias, "position_bias_interval": bias_ci,
        "position_bias_p": pos_bias_p, "first_position_rate": first_pick_rate, "second_position_rate": second_pick_rate,
        "swapped_passed": swapped_eval["passed"], "swapped_cohen_kappa": swapped_eval["metrics"]["cohen_kappa"],
        "reasons": failures,
    }
    return swap_summary, failures, by_id, unchecked
