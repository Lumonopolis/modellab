"""Scorer check: measure how well a model or agent scorer agrees with human gold labels.

Compares scorer outputs (JSONL or Inspect AI .eval log) against human gold labels, catches
triviality, per-class recall collapse, calibration drift, subgroup slice collapse, and pairwise
order-swap bias, and writes `report.md`, `verdict.json`, and `disagreements/` sheets.
"""

import collections

from . import scorer_metrics
from .scorer_diagnostics import _evaluate_slices, _evaluate_swap, _slice_key_map
from .scorer_eval import _align_bool_binary, _evaluate_categorical, _evaluate_ordinal, infer_kind
from .scorer_eval_log import load_eval_scores
from .scorer_loaders import (
    DEFAULT_MAX_FLIP_RATE, FEW, FIELDS, MAX_JSON_DEPTH, MAX_OOV_SWAP_RATE, MIN_CATEGORICAL_N,
    MIN_CLASS_SUPPORT, MIN_COVERAGE, MIN_ORDINAL_N, MIN_ORDINAL_SLICE_NON_MODAL, MIN_POSITION_BIAS,
    MIN_SLICE_CAL_N, MIN_SLICE_MINORITY, PROB_FIELD, REASON_FIELDS, RESAMPLES, SUPPORTED_QUESTION_KINDS,
    SWAP_FIELDS, _check_human_label_collisions, _check_surrogates, _derived_seed, _exact_mean,
    _finite_number, _fmt_ece_pair, _fmt_pct_below, _fmt_threshold_pair, _integer_like,
    _no_duplicate_keys, _normal_category, _parse_num_str, _raw_category_key, _read_jsonl_scores,
    _strip_int_decimal, _valid_numeric_raw, _validated_labels, load_human_labels, load_jsonl_scores,
)
from .scorer_metrics import (
    balanced_accuracy, calibration_metrics, cohen_kappa, kendall_tau_b, krippendorff_alpha_interval,
    krippendorff_alpha_nominal, krippendorff_alpha_ordinal, per_class_metrics, spearman, weighted_kappa,
)
from .scorer_report import outputs, write


def _check_coverage(summary, failures, key, usable, total, prefix, suffix):
    if total <= 0:
        return
    rate = usable / total
    summary[key] = round(rate, 4)
    if rate < MIN_COVERAGE:
        failures.append(
            f"{prefix}: {usable}/{total} ({_fmt_pct_below(rate, MIN_COVERAGE)}) "
            f"{suffix} (need at least {int(MIN_COVERAGE * 100)}%)"
        )


def evaluate(matched, *, kind="auto", hinted_kind=None, seed=1,
             min_class_recall=None, max_ece=None,
             slices_spec=None, items_by_id=None,
             swap_scores=None, swap_mode="auto", max_flip_rate=DEFAULT_MAX_FLIP_RATE,
             attempted_count=None, attempted_ids=None, allow_subset=False, total_human_count=None,
             prob_requested=False, epoch_coverage=None, swap_epoch_coverage=None,
             all_human_ids=None, all_human_labels=None,
             invalid_human_count=0, human_tie_count=0, missing_human_count=0):
    """Score agreement between human labels and scorer outputs with paired 95% bootstrap CIs and diagnostic gates."""
    if not matched:
        raise SystemExit("No items have both a human label and a scorer value")
    if min_class_recall is not None and not (0.0 < min_class_recall <= 1.0):
        raise SystemExit("--min-class-recall must be in (0.0, 1.0] (omit to use default zero-recall collapse check)")
    if max_ece is not None and not (0.0 <= max_ece <= 1.0):
        raise SystemExit("--max-ece must be between 0.0 and 1.0")
    if not (0.0 <= max_flip_rate <= 1.0):
        raise SystemExit("--max-flip-rate must be between 0.0 and 1.0")
    if all_human_ids is None and all_human_labels is not None:
        all_human_ids = set(all_human_labels)

    if kind == "ordinal" or (kind == "auto" and hinted_kind != "categorical"):
        h_parsed = [_parse_num_str(m["human"]) for m in matched]
        s_parsed = [_parse_num_str(m["scorer"]) for m in matched]
        if (kind == "auto" and hinted_kind is None and all(x is not None for x in h_parsed)
                and len(set(h_parsed)) > 2 and any(x is None for x in s_parsed)):
            bad_rows = [(m["id"], m["scorer"]) for m, sv in zip(matched, s_parsed) if sv is None]
            if len(bad_rows) < 0.5 * len(matched):
                sample_bad = ", ".join(f"{iid}={val!r}" for iid, val in bad_rows[:5])
                raise SystemExit(
                    f"Non-numeric scorer value(s) on numeric human scale ({len(bad_rows)}/{len(matched)} rows: {sample_bad}): "
                    "emit null for missing predictions or pass --kind categorical/ordinal explicitly"
                )
        if all(x is not None for x in h_parsed) and all(x is not None for x in s_parsed):
            if any(isinstance(m["human"], str) or isinstance(m["scorer"], str) for m in matched):
                h_is_ord = len(set(h_parsed)) > 2 or any(not _integer_like(h) for h in h_parsed)
                s_has_non_int = any(not _integer_like(s) for s in s_parsed)
                any_native_num = any(_finite_number(m["human"]) or _finite_number(m["scorer"]) for m in matched)
                if kind == "ordinal" or hinted_kind == "ordinal" or s_has_non_int or (any_native_num and h_is_ord):
                    matched = [{**m, "human": hv, "scorer": sv} for m, hv, sv in zip(matched, h_parsed, s_parsed)]
        elif all(isinstance(m["human"], bool) for m in matched) and all(x is not None for x in s_parsed) and any(isinstance(m["scorer"], str) for m in matched):
            if kind == "ordinal" or any(not _integer_like(s) or s not in (0, 1) for s in s_parsed):
                matched = [{**m, "scorer": sv} for m, sv in zip(matched, s_parsed)]

    resolved_kind = infer_kind([(m["human"], m["scorer"]) for m in matched], requested=kind, hinted_kind=hinted_kind)
    if resolved_kind == "ordinal":
        if min_class_recall is not None:
            raise SystemExit("--min-class-recall applies to categorical scorers; pass --kind categorical")
        if prob_requested or any(m.get("prob") is not None for m in matched):
            raise SystemExit("--prob-field applies to categorical scorers; in ordinal mode calibration is computed directly when scores lie in [0, 1]")
        items, summary = _evaluate_ordinal(matched, seed, max_ece=max_ece, resamples=RESAMPLES)
    else:
        if all_human_labels is not None:
            _check_human_label_collisions(list(all_human_labels.values()) + [m["human"] for m in matched])
        expected_human_counts = collections.Counter(_normal_category(v) for v in all_human_labels.values()) if all_human_labels is not None else None
        attempted_human_counts = (
            collections.Counter(_normal_category(all_human_labels[iid]) for iid in attempted_ids if iid in all_human_labels)
            if (allow_subset and attempted_ids is not None and all_human_labels is not None) else None
        )
        items, summary = _evaluate_categorical(
            matched, seed, min_class_recall=min_class_recall, max_ece=max_ece, prob_requested=prob_requested,
            expected_human_counts=expected_human_counts, allow_subset=allow_subset,
            attempted_human_counts=attempted_human_counts, resamples=RESAMPLES,
        )

    extra_failures = []
    unchecked = list(summary.get("unchecked", []))

    if kind == "auto" and hinted_kind is None and resolved_kind == "ordinal" and all(_integer_like(m["human"]) for m in matched):
        unchecked.append("mode auto-inferred as ordinal from integer labels; per-class recall collapse was not checked (pass --kind categorical if these are unordered class IDs)")
    if invalid_human_count > 0:
        extra_failures.append(f"{invalid_human_count} human label(s) failed task schema validation; fix labels.jsonl before certifying a scorer")
    if human_tie_count > 0:
        resolved_humans = total_human_count if total_human_count is not None else len(matched)
        consensus_pool = resolved_humans + human_tie_count
        consensus_rate = resolved_humans / consensus_pool if consensus_pool else 0.0
        if (not allow_subset) and consensus_pool > 0 and consensus_rate < MIN_COVERAGE:
            extra_failures.append(
                f"human label consensus incomplete: {human_tie_count}/{consensus_pool} "
                f"({(1.0 - consensus_rate) * 100:.1f}%) labeled items tied across labellers "
                f"(consensus {_fmt_pct_below(consensus_rate, MIN_COVERAGE)}, need at least {int(MIN_COVERAGE * 100)}%)"
            )
        else:
            unchecked.append(f"human labels: {human_tie_count} item(s) excluded due to multi-labeller tie")
    if missing_human_count > 0:
        unchecked.append(f"human labels: {missing_human_count} item(s) in gold set have no human label")

    if attempted_count is not None and attempted_count > 0:
        summary["attempted"] = attempted_count
        scope = "attempted human-labeled items" if allow_subset else "human-labeled items"
        _check_coverage(summary, extra_failures, "coverage", len(matched), attempted_count,
                        "primary scorer coverage incomplete", f"{scope} produced usable scores")
    if allow_subset and total_human_count is not None and len(matched) < total_human_count:
        summary["subset_mode"] = True
        summary["total_human_items"] = total_human_count
        unchecked.append(f"subset mode (--allow-subset): {total_human_count - len(matched)}/{total_human_count} human-labeled items were not evaluated")
    if epoch_coverage is not None:
        _check_coverage(summary, extra_failures, "epoch_coverage", epoch_coverage[0], epoch_coverage[1],
                        "epoch coverage incomplete", "epochs on matched human-labeled items produced usable scores")
    if swap_epoch_coverage is not None:
        _check_coverage(summary, extra_failures, "swap_epoch_coverage", swap_epoch_coverage[0], swap_epoch_coverage[1],
                        "swap epoch coverage incomplete", "epochs on swapped items produced usable scores")

    if slices_spec:
        if items_by_id is None:
            raise SystemExit("items_by_id is required when slices_spec is given")
        slice_results, slice_failures, slice_unchecked = _evaluate_slices(
            matched, items_by_id, list(dict.fromkeys(slices_spec)), resolved_kind, seed,
            min_class_recall=min_class_recall, max_ece=max_ece, prob_requested=prob_requested,
            all_human_ids=all_human_ids, all_human_labels=all_human_labels, allow_subset=allow_subset,
            attempted_ids=attempted_ids, attempted_count=attempted_count, total_human_count=total_human_count,
            resamples=RESAMPLES,
        )
        summary["slices"] = slice_results
        extra_failures.extend(slice_failures)
        unchecked.extend(slice_unchecked)

    if swap_scores is not None:
        if resolved_kind != "categorical":
            raise SystemExit("--swap applies to categorical / pairwise A/B judges, not ordinal scorers")
        swap_summary, swap_failures, swap_by_id, swap_unchecked = _evaluate_swap(
            matched, swap_scores, seed, swap_mode=swap_mode, max_flip_rate=max_flip_rate,
            min_class_recall=min_class_recall, resamples=RESAMPLES,
        )
        summary["swap"] = swap_summary
        extra_failures.extend(swap_failures)
        unchecked.extend(swap_unchecked)
        for item in items:
            if (sw := swap_by_id.get(item["id"])) is not None:
                item["swap_value"] = sw["swap_raw"]
                item["order_flip"] = sw["flipped"]
                if sw["flipped"]:
                    item["sheet_disagreement"] = max(item["disagreement"], 1.0)

    summary["unchecked"] = unchecked
    if extra_failures:
        base_reasons = summary.get("failure_reasons") or ([summary["reason"]] if not summary["passed"] else [])
        summary["failure_reasons"] = base_reasons + extra_failures
        summary["passed"] = False
        summary["reason"] = "; ".join(summary["failure_reasons"])
    return items, summary
