"""Inspect AI .eval log score extraction for `modellab scorer check`."""

import collections
import json
import math
import re
from pathlib import Path

from .scorer_loaders import (
    _VALID_INSPECT_STR_GRADES,
    _exact_mean,
    _finite_number,
    _integer_like,
    _normal_category,
    _parse_num_str,
    _valid_numeric_raw,
)

_EXPLICIT_GRADE_VOCAB = {"c", "i", "p", "n", "correct", "incorrect", "partial", "noanswer"}
_BIN_VOCABS = ({"yes", "no"}, {"true", "false"}, {"0", "1"}, {"y", "n"}, {"pass", "fail"}, {"correct", "incorrect"}, {"c", "i"})
_BOOL_COMPAT = {"true", "false"}
_BIN_COMPAT = {"0", "1"}
_STR_GRADE_NUM = {
    "c": 1.0, "correct": 1.0, "true": 1.0, "yes": 1.0,
    "p": 0.5, "partial": 0.5,
    "i": 0.0, "incorrect": 0.0, "false": 0.0, "no": 0.0, "n": 0.0, "noanswer": 0.0,
}


def _ambiguous(chosen, detail):
    raise SystemExit(f"Ambiguous .eval log for {chosen!r} under --use auto: {detail}")


def _row_targets(row):
    ts = row.get("targets") if isinstance(row.get("targets"), list) else ([row["target"]] if row.get("target") is not None else [])
    return [_normal_category(t) for t in ts if isinstance(t, (str, int, float, bool)) and str(t).strip() != ""]


def _ci_grade_map(hv):
    if hv <= {"c", "i", "p", "n"}:
        return {"1": "c", "true": "c", "correct": "c", "0": "i", "false": "i", "incorrect": "i",
                "0.5": "p", "partial": "p", "noanswer": "n"}
    if hv <= {"correct", "incorrect", "partial", "noanswer"}:
        return {"c": "correct", "i": "incorrect", "p": "partial", "n": "noanswer",
                "true": "correct", "false": "incorrect", "1": "correct", "0": "incorrect", "0.5": "partial"}
    if hv <= {"true", "false"}:
        return {"c": "true", "i": "false", "n": "false", "1": "true", "0": "false"}
    for pos, neg in (("yes", "no"), ("y", "n"), ("pass", "fail"), ("good", "bad"), ("acceptable", "unacceptable")):
        if hv <= {pos, neg}:
            return {"c": pos, "i": neg, "n": neg, "true": pos, "false": neg, "1": pos, "0": neg}
    if hv <= {"1", "0", "0.5"}:
        return {"c": 1, "i": 0, "p": 0.5, "n": 0, "true": 1, "false": 0,
                "correct": 1, "incorrect": 0, "partial": 0.5, "noanswer": 0, "yes": 1, "no": 0}
    return {}


def _bool_bin_map(raw_vocab, norm_hv):
    if raw_vocab <= _BOOL_COMPAT and norm_hv <= _BIN_COMPAT:
        return {"true": 1, "false": 0}
    if raw_vocab <= _BIN_COMPAT and norm_hv <= _BOOL_COMPAT:
        return {"1": "true", "0": "false"}
    return {}


def _resolve_majority(val_pairs, item_id, explanation, events, *, preserve_raw=False):
    if len(val_pairs) == 1:
        return val_pairs[0][0], val_pairs[0][1] or explanation
    top_val, top_count = collections.Counter(_normal_category(v) for v, _ in val_pairs).most_common(1)[0]
    if top_count <= len(val_pairs) / 2:
        events.append({"id": item_id, "status": "scorer_tie"})
        return None
    win_val = next(v for v, _ in val_pairs if _normal_category(v) == top_val) if preserve_raw else top_val
    win_exp = next((exp for v, exp in val_pairs if _normal_category(v) == top_val and exp), None)
    return win_val, win_exp


def load_eval_scores(log, *, scorer=None, use="auto", hinted_kind=None, human_vocab=None, human_labels=None):
    """Extract ({item_id: (value, reason)}, source_desc, events) from a parsed Inspect AI log."""
    log_name = Path(log.get("path", "log")).name
    if not log["rows"]:
        raise SystemExit(f"{log.get('path', 'log')} holds no items (was it saved with --no-log-samples?)")
    chosen = scorer or next(iter(log["scorers"]), None)
    if chosen is None:
        raise SystemExit(f"{log.get('path', 'log')} has no scores")

    name, _, key = chosen.partition(":")
    if key and use == "answer":
        raise SystemExit("--use answer cannot be combined with a sub-metric key (:key)")
    grouped, seen_epochs, events = collections.defaultdict(list), set(), []
    for row in log["rows"]:
        item_id = str(row["id"])
        epoch_val = row.get("epoch")
        if not isinstance(epoch_val, (int, str)) or isinstance(epoch_val, bool):
            raise SystemExit(f"{log_name}: item {item_id!r} has invalid epoch {epoch_val!r}")
        epoch_key = (item_id, epoch_val)
        if epoch_key in seen_epochs:
            raise SystemExit(f"{log_name}: duplicate (id, epoch) ({item_id!r}, {row['epoch']!r})")
        seen_epochs.add(epoch_key)
        score = row["scores"].get(name)
        reason = score.get("reason") if score else None
        event = {"id": item_id, "epoch": row["epoch"], "reason": reason}
        root_nan = score is not None and isinstance(score["value"], float) and math.isnan(score["value"])
        if score is not None and reason == "excluded" and (root_nan or score["value"] is None):
            events.append({**event, "status": "excluded"})
            continue
        if reason == "zeroed":
            events.append({**event, "status": "zeroed"})
            continue
        if row["error"]:
            events.append({**event, "status": "failed", "reason": row["error"]})
            continue
        if score is None:
            raise SystemExit(f"item {item_id} has no score from {name!r}; it has {sorted(row['scores'])}")
        if root_nan:
            events.append({**event, "status": "unscored"})
            continue

        if key:
            if not score["values"] or key not in score["values"]:
                raise SystemExit(f"{name!r} gives item {item_id} no value {key!r}")
            num_val = raw_val = score["values"][key]
            if isinstance(score.get("raw"), str):
                try:
                    raw_dict = json.loads(score["raw"])
                    if isinstance(raw_dict, dict) and key in raw_dict:
                        raw_val = raw_dict[key]
                except ValueError:
                    pass
        elif score["values"] is not None:
            if not score["values"]:
                raise SystemExit(f"{name!r} gives item {item_id} an empty values table")
            raise SystemExit(f"{name!r} gives several values per item ({', '.join(score['values'])}); "
                             f"check one, e.g. --scorer {name}:{next(iter(score['values']))}")
        else:
            num_val, raw_val = score["value"], score.get("raw")

        if isinstance(num_val, float) and math.isnan(num_val):
            events.append({**event, "status": "unscored"})
            continue
        if isinstance(num_val, float) and not math.isfinite(num_val):
            raise SystemExit(f"item {item_id}, epoch {row['epoch']}: {chosen!r} gives an infinite score")
        grouped[item_id].append((row["epoch"], num_val, raw_val, None if key else score.get("answer"),
                                 score.get("explanation") or row.get("reply") or None))

    if not grouped:
        raise SystemExit(f"No item of {log.get('path', 'log')} has a usable score for {chosen!r}")

    _parse_num_ans = lambda val: _parse_num_str(val, allow_fraction=False)
    if human_labels is not None and human_vocab is None:
        human_vocab = set(human_labels.values())

    all_runs = [r for runs in grouped.values() for r in runs]
    all_raws_native_num = all(_finite_number(r[2]) for r in all_runs if r[2] not in (None, ""))
    any_frac_native_raw = any(_finite_number(r[2]) and not _integer_like(r[2]) for r in all_runs)
    human_nums = [int(v) if isinstance(v, bool) else v for v in (human_vocab or ()) if isinstance(v, bool) or _finite_number(v)]
    human_is_non_numeric = bool(human_vocab) and any(not isinstance(v, bool) and not _finite_number(v) for v in human_vocab)
    if human_is_non_numeric and hinted_kind != "categorical" and human_vocab:
        str_parsed_h = [_parse_num_ans(v) for v in human_vocab]
        if all(x is not None for x in str_parsed_h) and (
            hinted_kind == "ordinal" or any(not _integer_like(x) for x in str_parsed_h)
            or any_frac_native_raw or (len(set(str_parsed_h)) > 2 and all_raws_native_num)
        ):
            human_nums, human_is_non_numeric = str_parsed_h, False
    human_is_numeric = bool(human_vocab) and not human_is_non_numeric and bool(human_nums)
    human_is_ordinal_like = human_is_numeric and (len(set(human_nums)) > 2 or any(not _integer_like(v) for v in human_nums))
    eff_ordinal = (hinted_kind == "ordinal") or (hinted_kind is None and human_is_ordinal_like)

    all_nums = [r[1] for r in all_runs if _valid_numeric_raw(r[2])]
    has_letter_grades = any(isinstance(r[2], str) and r[2].strip().lower() in _VALID_INSPECT_STR_GRADES for r in all_runs)
    all_raws = [_normal_category(r[2]) for r in all_runs if r[2] not in (None, "")]
    all_ans = [_normal_category(r[3]) for r in all_runs if r[3] not in (None, "")]
    raw_vocab, ans_vocab = set(all_raws), set(all_ans)
    norm_hv = {_normal_category(v) for v in human_vocab} if human_vocab is not None else None
    all_targets = [t for row in log.get("rows", []) for t in _row_targets(row)]
    target_vocab = set(all_targets)
    ans_in_target_rate = (sum(a in target_vocab for a in all_ans) / len(all_ans)) if (all_ans and target_vocab) else 0.0
    target_match_rate = (sum(t in norm_hv for t in all_targets) / len(all_targets)) if (all_targets and norm_hv) else 0.0
    target_matches_human_vocab = target_match_rate > 0.50
    human_is_explicit_grade = bool(norm_hv) and norm_hv <= _EXPLICIT_GRADE_VOCAB
    target_is_explicit_grade = bool(target_vocab) and (target_matches_human_vocab or target_vocab <= _EXPLICIT_GRADE_VOCAB)

    th_pairs = []
    if human_labels:
        seen_th_ids = set()
        for row in log.get("rows", []):
            iid = str(row["id"])
            if iid not in human_labels or iid in seen_th_ids:
                continue
            if ts := _row_targets(row):
                seen_th_ids.add(iid)
                th_pairs.append((tuple(sorted(ts)), _normal_category(human_labels[iid])))
    target_dep = 0.0
    if len(th_pairs) >= 4:
        n_th = len(th_pairs)
        t_cnt = collections.Counter(t for t, _ in th_pairs)
        h_cnt = collections.Counter(h for _, h in th_pairs)
        if len(t_cnt) >= 2 and len(h_cnt) >= 2:
            joint = collections.Counter(th_pairs)
            chi2 = sum(
                ((joint.get((t, h), 0) - (tc * hc) / n_th) ** 2) / ((tc * hc) / n_th)
                for t, tc in t_cnt.items() for h, hc in h_cnt.items()
            )
            phi2 = max(0.0, chi2 / n_th - ((len(t_cnt) - 1) * (len(h_cnt) - 1)) / (n_th - 1))
            rc = len(t_cnt) - ((len(t_cnt) - 1) ** 2) / (n_th - 1)
            cc = len(h_cnt) - ((len(h_cnt) - 1) ** 2) / (n_th - 1)
            if (denom := min(rc - 1.0, cc - 1.0)) > 0:
                target_dep = math.sqrt(phi2 / denom)

    target_is_bin_vocab = bool(target_vocab) and len(target_vocab) <= 2 and any(target_vocab <= bv for bv in _BIN_VOCABS)
    human_is_bin_vocab = bool(norm_hv) and len(norm_hv) <= 2 and any(norm_hv <= bv for bv in _BIN_VOCABS)
    is_discrete_binary_nums = (
        bool(all_nums) and all(_integer_like(v) for v in all_nums) and (
            set(all_nums) <= {0, 1}
            or (human_is_numeric and all(_integer_like(h) for h in human_nums)
                and len(set(human_nums)) <= 2 and len({int(h) for h in human_nums} | {int(v) for v in all_nums}) <= 3)
        )
    )
    is_letter_grade_only = bool(raw_vocab) and raw_vocab <= {"c", "i", "p", "n"}
    is_bin_score_only = bool(raw_vocab) and raw_vocab <= {"0", "1", "0.5", "true", "false"}
    is_unit_score_only = bool(all_nums) and len(all_nums) == len(all_raws) and not has_letter_grades and all(0.0 <= v <= 1.0 for v in all_nums)
    is_correctness_raw = is_letter_grade_only or is_bin_score_only or is_unit_score_only

    ans_match_rate = (sum(a in norm_hv for a in all_ans) / len(all_ans)) if (all_ans and norm_hv) else 0.0
    log_is_graded = (
        bool(all_nums) and not has_letter_grades and not human_is_non_numeric and not is_discrete_binary_nums
        and not (bool(all_ans) and (ans_match_rate >= 0.25 or ans_in_target_rate >= 0.50 or target_matches_human_vocab))
        and all(v is not None for v in all_nums) and any(v not in (0.0, 1.0) for v in all_nums)
    )

    targets_could_be_human = target_matches_human_vocab or (target_is_bin_vocab and human_is_bin_vocab) or target_dep >= 0.25
    is_model_graded = bool(re.fullmatch(r"model_graded_(?:qa|fact)\d*", name.strip().lower()))
    is_grade_or_bin = is_letter_grade_only or is_bin_score_only
    human_is_neutral_bin = bool(norm_hv) and any(norm_hv <= bv for bv in ({"0", "1"}, {"yes", "no"}, {"y", "n"}, {"true", "false"}))
    parsed_ans_all = [_parse_num_ans(r[3]) for r in all_runs if r[3] not in (None, "")]
    parsed_ok_all = sum(1 for v in parsed_ans_all if v is not None)
    ans_in_human_range = (
        bool(human_nums) and parsed_ok_all > 0
        and sum(1 for v in parsed_ans_all if v is not None and min(human_nums) <= v <= max(human_nums)) >= 0.50 * parsed_ok_all
    )
    if use == "auto" and eff_ordinal and is_model_graded and is_grade_or_bin and parsed_ans_all and parsed_ok_all >= 0.50 * len(parsed_ans_all) and (not human_nums or ans_in_human_range):
        _ambiguous(chosen, f"{name!r} stores the model completion in answer and the grader verdict in score, and both parse as numeric values in the human rating range; pass --use score (to validate the grader) or --use answer (to validate the model completion)")

    grade_map, prefer_grade = {}, False
    if use == "auto" and not eff_ordinal and raw_vocab:
        if norm_hv is not None:
            raw_hits = sum(
                1 for rv in all_raws
                if rv in norm_hv or (rv in _BOOL_COMPAT and norm_hv <= _BIN_COMPAT) or (rv in _BIN_COMPAT and norm_hv <= _BOOL_COMPAT)
            )
            raw_match_rate = (raw_hits / len(all_raws)) if all_raws else 0.0
            ci_map = _ci_grade_map(norm_hv) if is_grade_or_bin else {}
            if is_model_graded and is_grade_or_bin and (ans_match_rate >= 0.50 or (not human_is_explicit_grade and ans_match_rate >= 0.25)) and (raw_match_rate >= 0.25 or ci_map):
                _ambiguous(chosen, f"{name!r} stores the model completion in answer and the grader verdict in score, and both match the human label vocabulary; pass --use score (to validate the grader) or --use answer (to validate the model completion)")
            if not is_model_graded and is_letter_grade_only and ans_match_rate >= 0.50 and ci_map:
                grade_contradicts = bool(all_targets) and ((not target_matches_human_vocab) or (len(target_vocab) < len(norm_hv)))
                if not grade_contradicts:
                    for row in log.get("rows", []):
                        sc_r = row["scores"].get(name) if isinstance(row.get("scores"), dict) else None
                        if not sc_r:
                            continue
                        rv_n = _normal_category(sc_r.get("raw")) if sc_r.get("raw") not in (None, "") else ""
                        av_n = _normal_category(sc_r.get("answer")) if sc_r.get("answer") not in (None, "") else ""
                        if all_targets:
                            ts_n = set(_row_targets(row))
                            if rv_n == "c" and av_n and ts_n and av_n not in ts_n:
                                grade_contradicts = True
                                break
                        elif rv_n in ci_map and av_n and _normal_category(ci_map[rv_n]) != av_n:
                            grade_contradicts = True
                            break
                if grade_contradicts:
                    _ambiguous(chosen, "both parsed answers and C/I score grades match the human label vocabulary while disagreeing; pass --use score (to validate the grader) or --use answer (to validate predictions)")
            if is_correctness_raw and human_is_explicit_grade:
                eff_raw_match = 1.0 if ci_map else raw_match_rate
                if target_is_explicit_grade:
                    if ans_match_rate < 0.25 or not all_ans:
                        _ambiguous(chosen, "Inspect targets encode or match the human correctness labels; pass --use score (to validate the grader) or --use answer (to validate predictions)")
                elif raw_match_rate >= 0.25 and raw_match_rate > ans_match_rate:
                    prefer_grade = True
                elif ci_map and eff_raw_match > ans_match_rate:
                    prefer_grade, grade_map = True, ci_map
            elif ans_match_rate < 0.25:
                if not is_correctness_raw:
                    if raw_match_rate >= 0.25 and raw_match_rate > ans_match_rate:
                        prefer_grade = True
                    elif not all_ans and not targets_could_be_human and (eff_ci := _ci_grade_map(norm_hv)) and raw_vocab <= set(eff_ci):
                        prefer_grade, grade_map = True, eff_ci
                    elif all_nums and human_is_non_numeric and all_ans:
                        _ambiguous(chosen, f"scores are numeric while human labels are categorical ({sorted(norm_hv)[:4]}) and parsed answers do not match human labels; threshold scores into class labels, use numeric human labels, or pass --use score / --use answer")
                elif all_ans:
                    if ans_in_target_rate >= 0.50:
                        _ambiguous(chosen, "parsed answers match Inspect targets while scores are correctness grades against non-grade human labels; pass --use score (to validate the grader) or --use answer (to validate predictions)")
                    model_graded_ok = is_model_graded and not target_matches_human_vocab and not (human_is_neutral_bin and len(th_pairs) >= 4 and target_dep >= 0.25)
                    safe_prose_grader = model_graded_ok or (len(ans_vocab) > 1 and (target_dep < 0.25 if len(th_pairs) >= 4 else not target_matches_human_vocab))
                    if safe_prose_grader:
                        if ci_map and raw_vocab <= set(ci_map) and not (raw_vocab <= norm_hv):
                            prefer_grade, grade_map = True, ci_map
                        elif raw_match_rate >= 0.25 and raw_match_rate > ans_match_rate:
                            prefer_grade, grade_map = True, _bool_bin_map(raw_vocab, norm_hv)
                        elif ci_map:
                            prefer_grade, grade_map = True, ci_map
                    if not prefer_grade and (((len(ans_vocab) > 1 or is_model_graded) and is_grade_or_bin) or (all_nums and not has_letter_grades and human_is_non_numeric)):
                        _ambiguous(chosen, "scores are numeric/correctness grades while parsed answers do not match human labels; pass --use score (to validate the grader) or --use answer (to validate predictions)")
                elif not targets_could_be_human:
                    eff_ci_map = ci_map or (_ci_grade_map(norm_hv) if raw_vocab <= set(_ci_grade_map(norm_hv)) else {})
                    if eff_ci_map and raw_vocab <= set(eff_ci_map) and not (raw_vocab <= norm_hv):
                        prefer_grade, grade_map = True, eff_ci_map
                    elif raw_match_rate >= 0.25:
                        prefer_grade, grade_map = True, _bool_bin_map(raw_vocab, norm_hv)
                    elif eff_ci_map:
                        prefer_grade, grade_map = True, eff_ci_map
        elif has_letter_grades and ans_vocab and all(r in _VALID_INSPECT_STR_GRADES for r in raw_vocab):
            t_in_raw = (sum(t in raw_vocab for t in all_targets) / len(all_targets)) if all_targets else 0.0
            if t_in_raw <= 0.50 and sum(1 for a in all_ans if " " in a or len(a) > 15) > len(all_ans) / 2:
                prefer_grade = True

    if use == "auto" and not eff_ordinal and not prefer_grade and not all_ans and is_correctness_raw and targets_could_be_human:
        raise SystemExit(
            f"{chosen!r} records correctness grades/scores against targets that match or encode the human labels "
            "and has no parsed answer values; pass --use score to explicitly grade score values or populate answer"
        )

    ans_has_non_int_floats = any(v is not None and not _integer_like(v) for v in parsed_ans_all)
    human_str_numeric = bool(human_vocab) and all(isinstance(v, bool) or _parse_num_ans(v) is not None for v in human_vocab)
    ordinal_use_answer = (use == "answer" and (eff_ordinal or (hinted_kind is None and (human_is_numeric or human_str_numeric) and parsed_ans_all and parsed_ok_all >= 0.50 * len(parsed_ans_all) and ans_has_non_int_floats)))
    if use == "auto" and eff_ordinal:
        binary_nums = bool(all_nums) and set(all_nums) <= {0.0, 1.0}
        ans_differs_from_num = any((pa := _parse_num_ans(r[3])) is not None and r[1] is not None and pa != r[1] for r in all_runs)
        human_is_binary = bool(human_nums) and set(human_nums) <= {0, 1}
        target_nums = [t for t in (_parse_num_ans(t) for t in all_targets) if t is not None]
        target_in_human_range = (
            bool(human_nums) and bool(target_nums)
            and sum(1 for t in target_nums if min(human_nums) <= t <= max(human_nums)) >= 0.50 * len(target_nums)
        )
        ord_target_is_human = target_matches_human_vocab or (target_in_human_range and (ans_in_human_range or target_dep >= 0.25)) or (target_is_bin_vocab and human_is_binary and len(th_pairs) < 4)
        native_ratings = all_raws_native_num and bool(human_nums) and any(v not in (0, 1) for v in all_nums) and all(min(human_nums) <= v <= max(human_nums) for v in all_nums)
        if native_ratings and ord_target_is_human and ans_differs_from_num and parsed_ok_all and ans_in_human_range:
            _ambiguous(chosen, "numeric scores and answers both fit the human range; pass --use score or --use answer")
        ans_fit = bool(parsed_ans_all) and parsed_ok_all >= 0.50 * len(parsed_ans_all) and (not human_nums or ans_in_human_range)
        if ord_target_is_human and ans_fit:
            ordinal_use_answer = True
        elif has_letter_grades:
            if ans_fit:
                ordinal_use_answer = True
            elif ord_target_is_human or (all_targets and not parsed_ok_all):
                raise SystemExit(
                    f"{chosen!r} records letter grades (C/I) rather than numeric ratings for an ordinal check; "
                    "pass --use answer for parsed numeric predictions or --use score to explicitly grade C/I scores"
                )
        elif ord_target_is_human:
            raise SystemExit(
                f"{chosen!r} records scores against human targets while fewer than half of answers parse as numeric ratings "
                "for an ordinal check; pass --use answer for parsed numeric predictions or --use score to explicitly grade score values"
            )
        elif ans_fit and ((binary_nums and ans_differs_from_num) or (hinted_kind is None and not log_is_graded and not any(v not in (0.0, 1.0) for v in all_nums))):
            ordinal_use_answer = True

    score_raw_map, score_keep_raw_str = {}, False
    if use == "score" and not eff_ordinal and norm_hv is not None and raw_vocab:
        any_raw_non_num_str = any(isinstance(r[2], str) and _parse_num_ans(r[2]) is None for r in all_runs if r[2] not in (None, ""))
        if raw_vocab <= norm_hv and any_raw_non_num_str:
            score_keep_raw_str = True
        elif is_grade_or_bin and (gmap := _ci_grade_map(norm_hv)) and all(isinstance(v, str) for v in gmap.values()):
            score_keep_raw_str, score_raw_map = True, gmap
        elif any_raw_non_num_str and (raw_vocab & norm_hv):
            score_keep_raw_str, score_raw_map = True, _ci_grade_map(norm_hv)
    score_binary_majority = (not eff_ordinal) and (
        hinted_kind == "categorical" or (hinted_kind is None and is_discrete_binary_nums)
        or (hinted_kind is None and bool(all_nums) and all(_integer_like(v) for v in all_nums)
            and norm_hv is not None and len(norm_hv) == 2 and all(_normal_category(v) in norm_hv for v in all_nums))
    )
    log_uses_answer = bool(all_ans) and not prefer_grade
    used_cols, found = set(), {}

    def _pick_categorical(run, *, strict_answer=False):
        _, num_val, raw_val, ans, _ = run
        if prefer_grade and not strict_answer and raw_val not in (None, ""):
            used_cols.add("score")
            return grade_map.get(_normal_category(raw_val), raw_val)
        if ans not in (None, ""):
            used_cols.add("answer")
            return ans
        if strict_answer or (log_uses_answer and (_valid_numeric_raw(raw_val) or raw_val in (None, ""))):
            return None
        used_cols.add("score")
        return raw_val if raw_val not in (None, "") else num_val

    for item_id, runs in grouped.items():
        runs.sort(key=lambda r: (0 if isinstance(r[0], int) else 1, r[0]))
        explanation = next((r[4] for r in runs if r[4]), None)
        if ordinal_use_answer:
            used_cols.add("answer")
            nums = []
            for r in runs:
                if (nv := _parse_num_ans(r[3])) is None:
                    events.append({"id": item_id, "epoch": r[0], "status": "missing_scorer"})
                else:
                    nums.append(nv)
            if nums:
                found[item_id] = (_exact_mean(nums), explanation)
        elif score_keep_raw_str:
            used_cols.add("score")
            val_pairs = []
            for r in runs:
                if r[2] in (None, ""):
                    events.append({"id": item_id, "epoch": r[0], "status": "unscored"})
                else:
                    val_pairs.append((score_raw_map.get(_normal_category(r[2]), r[2]), r[4]))
            if val_pairs and (res := _resolve_majority(val_pairs, item_id, explanation, events)) is not None:
                found[item_id] = res
        elif use == "score" or (use == "auto" and eff_ordinal):
            used_cols.add("score")
            num_pairs = []
            for r in runs:
                if not _valid_numeric_raw(r[2]):
                    events.append({"id": item_id, "epoch": r[0], "status": "unscored", "reason": f"unparseable numeric score {r[2]!r}"})
                elif isinstance(r[2], str) and (gs := r[2].strip().lower()) in _STR_GRADE_NUM:
                    num_pairs.append((_STR_GRADE_NUM[gs], r[4]))
                elif r[1] is None:
                    raise SystemExit(f"{chosen!r} gives item {item_id} a non-numeric score {r[2]!r}")
                else:
                    num_pairs.append((r[1], r[4]))
            if not num_pairs:
                continue
            if score_binary_majority and len(num_pairs) > 1:
                if (res := _resolve_majority(num_pairs, item_id, explanation, events, preserve_raw=(hinted_kind != "categorical"))) is not None:
                    found[item_id] = res
            else:
                found[item_id] = (_exact_mean([v for v, _ in num_pairs]), explanation)
        elif use == "answer" or (use == "auto" and hinted_kind == "categorical") or not log_is_graded:
            val_pairs = []
            for r in runs:
                if (picked := _pick_categorical(r, strict_answer=(use == "answer"))) is None:
                    events.append({"id": item_id, "epoch": r[0], "status": "missing_scorer"})
                else:
                    val_pairs.append((picked, r[4]))
            if val_pairs and (res := _resolve_majority(val_pairs, item_id, explanation, events)) is not None:
                found[item_id] = res
        else:
            used_cols.add("score")
            nums = []
            for r in runs:
                if not _valid_numeric_raw(r[2]):
                    events.append({"id": item_id, "epoch": r[0], "status": "unscored", "reason": f"unparseable numeric score {r[2]!r}"})
                elif r[1] is None:
                    events.append({"id": item_id, "epoch": r[0], "status": "unscored"})
                else:
                    nums.append(r[1])
            if nums:
                found[item_id] = (_exact_mean(nums), explanation)

    used_col = next(iter(used_cols)) if len(used_cols) == 1 else ("answer+score" if len(used_cols) > 1 else ("answer" if use == "answer" else "score"))
    return found, f"{log_name}:{chosen} ({used_col})", events
