"""Scorer check: measure how well a model or agent scorer agrees with human gold labels.

Compares a scorer's outputs (JSONL or Inspect AI .eval log) against human labels (from a gold
set's labels.jsonl or an item field) and renders a `disagreements/` sheet beside a random
`sample/` via `modellab look`.

Catches aggregate triviality, per-class recall collapse, calibration drift (ECE/Brier),
subgroup slice collapse (`--slice-by`), and pairwise A/B order-swap / position bias (`--swap`).
Fails closed (`passed: false`, exit 1) so downstream scripts refuse to select training data
from an unreliable scorer.

Standard library only; visual sheets come from `look`.
"""

import collections
import datetime
from fractions import Fraction
import hashlib
import json
import math
import random
import re
import unicodedata
from pathlib import Path

from . import gold, report, scorer_metrics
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

RESAMPLES = report.RESAMPLES
FEW = report.FEW
MIN_CATEGORICAL_N = 8
MIN_ORDINAL_N = 6
MIN_CLASS_SUPPORT = 5
MIN_SLICE_MINORITY = 6
MIN_ORDINAL_SLICE_NON_MODAL = 4
MIN_SLICE_CAL_N = 50
MIN_COVERAGE = 0.90
MIN_POSITION_BIAS = 0.05
MAX_OOV_SWAP_RATE = 0.05
DEFAULT_MAX_FLIP_RATE = 0.20
FIELDS = ("human_label", "scorer_value", "scorer_disagreement", "scorer_reason")
SWAP_FIELDS = ("swap_value", "order_flip")
PROB_FIELD = "scorer_prob"
SUPPORTED_QUESTION_KINDS = ("choice", "scale", "number")
REASON_FIELDS = ("reason", "explanation", "eval_reply")


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _no_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


MAX_JSON_DEPTH = 100


def _check_surrogates(root_obj):
    stack = [(root_obj, 0)]
    while stack:
        obj, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            raise ValueError(f"JSON nesting exceeds maximum depth ({MAX_JSON_DEPTH})")
        if isinstance(obj, str):
            try:
                obj.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError("string contains lone UTF-16 surrogate") from None
        elif isinstance(obj, list):
            nxt = depth + 1
            for item in obj:
                stack.append((item, nxt))
        elif isinstance(obj, dict):
            nxt = depth + 1
            for k, v in obj.items():
                stack.append((k, nxt))
                stack.append((v, nxt))


def _fmt_threshold_pair(actual, limit, *, min_digits=3):
    for digits in tuple(d for d in (min_digits, 3, 6, 9, 12) if d >= min_digits):
        a, b = f"{actual:.{digits}f}", f"{limit:.{digits}f}"
        if a != b:
            return a, b
    return repr(actual), repr(limit)


def _fmt_ece_pair(actual, limit):
    return _fmt_threshold_pair(actual, limit, min_digits=3)


def _fmt_pct_below(actual_rate, limit_rate):
    pct, lim = actual_rate * 100.0, limit_rate * 100.0
    for digits in (1, 2, 3, 4, 6):
        a_s = f"{pct:.{digits}f}%"
        if a_s != f"{lim:.{digits}f}%":
            return a_s
    return f"{pct:.8f}%"


def _exact_mean(values):
    if len(values) == 1:
        return values[0]
    mean_f = sum((Fraction(v) for v in values), Fraction(0)) / len(values)
    if mean_f.denominator == 1:
        return mean_f.numerator
    fval = float(mean_f)
    if Fraction(fval) == mean_f or abs(mean_f) < (1 << 52):
        return fval
    return mean_f


def _integer_like(value):
    return (isinstance(value, int) and not isinstance(value, bool)) or (
        isinstance(value, Fraction) and value.denominator == 1
    ) or (
        isinstance(value, float) and math.isfinite(value) and value.is_integer()
    )


_INT_DECIMAL_RE = re.compile(r"^[+-]?\d+\.0+$")


def _strip_int_decimal(text):
    if not _INT_DECIMAL_RE.fullmatch(text):
        return text
    head = text.split(".", 1)[0]
    sign = "-" if head.startswith("-") else ""
    digits = head.lstrip("+-").lstrip("0") or "0"
    return "0" if digits == "0" else (sign + digits)


def _raw_category_key(value):
    if isinstance(value, (dict, list)) or value is None:
        raise SystemExit(f"Categorical label {value!r} must be a scalar (string, number, or boolean)")
    if isinstance(value, float) and not math.isfinite(value):
        raise SystemExit(f"Categorical label {value!r} is not finite")
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = unicodedata.normalize("NFC", str(value)).strip()
    return _strip_int_decimal(text)


def _normal_category(value):
    cur = _raw_category_key(value).lower()
    if not cur:
        return ""
    while True:
        nxt = cur
        if len(nxt) >= 2 and nxt[0] == nxt[-1] and nxt[0] in ("'", '"'):
            nxt = nxt[1:-1].strip()
        stripped = nxt.rstrip(".!?,;:").strip()
        nxt = stripped if stripped else nxt
        nxt = _strip_int_decimal(nxt)
        if nxt == cur:
            return cur
        cur = nxt


def _check_human_label_collisions(raw_values):
    raw_by_norm = collections.defaultdict(set)
    for val in raw_values:
        if isinstance(val, (dict, list)) or val is None:
            raise SystemExit(f"Categorical label {val!r} must be a scalar (string, number, or boolean)")
        if isinstance(val, float) and not math.isfinite(val):
            raise SystemExit(f"Categorical label {val!r} is not finite")
        # Distinguish distinct raw forms (including "1" vs "01.0" and True vs "True"); unify only int(1) with float(1.0).
        if isinstance(val, bool):
            raw_sig = f"bool:{val}"
        elif isinstance(val, int):
            raw_sig = str(val)
        elif isinstance(val, float) and val.is_integer():
            raw_sig = str(int(val))
        else:
            raw_sig = unicodedata.normalize("NFC", str(val)).strip()
        raw_by_norm[_normal_category(val)].add(raw_sig)
    if collisions := {k: sorted(v) for k, v in raw_by_norm.items() if len(v) > 1}:
        detail = ", ".join(f"{v} -> {k!r}" for k, v in sorted(collisions.items()))
        raise SystemExit(
            f"Distinct human labels collide under categorical normalization ({detail}); "
            "clean or disambiguate labels before running scorer check"
        )


def _median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return float((Fraction(ordered[mid - 1]) + Fraction(ordered[mid])) / 2)


def _derived_seed(base_seed, *parts):
    key = "|".join([str(base_seed), *(str(p) for p in parts)]).encode("utf-8", errors="surrogatepass")
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


def _validated_labels(path):
    path = Path(path)
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except (UnicodeDecodeError, OSError) as error:
        raise SystemExit(f"{path}: {error}") from None
    records, seen_revs = [], {}
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line, object_pairs_hook=_no_duplicate_keys)
            _check_surrogates(record)
        except (ValueError, RecursionError) as error:
            raise SystemExit(f"{path}:{index}: invalid JSON ({error})") from None
        skip_val = record.get("skip") if isinstance(record, dict) else None
        ans_val = record.get("answers") if isinstance(record, dict) else None
        valid_skip = skip_val is None or isinstance(skip_val, bool)
        valid_answers = (ans_val is None or isinstance(ans_val, dict)) if skip_val is True else isinstance(ans_val, dict)
        if (not isinstance(record, dict)
                or not isinstance(record.get("item"), str)
                or not isinstance(record.get("labeller"), str)
                or not isinstance(record.get("revision"), int)
                or isinstance(record.get("revision"), bool)
                or record["revision"] < 1
                or not valid_skip
                or not valid_answers):
            raise SystemExit(f"{path}:{index}: malformed label record")
        rev_key = (record["item"], record["labeller"], record["revision"])
        sig = (bool(record.get("skip")), record.get("answers"))
        if rev_key in seen_revs and seen_revs[rev_key] != sig:
            raise SystemExit(f"{path}:{index}: conflicting duplicate revision {rev_key}")
        seen_revs[rev_key] = sig
        records.append(record)
    return records


def load_human_labels(files, task, items, spec, *, labeller=None, requested_kind="auto"):
    """Extract {item_id: value}, (source_desc, hinted_kind, events) from labels.jsonl or items.jsonl."""
    files = Path(files)
    explicit = None
    target = spec
    if spec.startswith("labels:"):
        explicit, target = "labels", spec[len("labels:"):]
    elif spec.startswith("item:"):
        explicit, target = "item", spec[len("item:"):]

    questions_by_id = {q["id"]: q for q in task["questions"]}
    qid, _, pane = target.partition(":")
    in_questions = qid in questions_by_id
    in_items = any(target in item for item in items)

    if explicit == "labels" and not in_questions:
        raise SystemExit(f"No question {qid!r} in task.toml; questions: {sorted(questions_by_id)}")
    if explicit == "item" and not in_items:
        raise SystemExit(f"No item field {target!r} in items.jsonl")
    records = None
    if explicit is None:
        if in_questions and in_items:
            records = _validated_labels(files / "labels.jsonl")
            has_q = any(qid in r.get("answers", {}) for r in records if not r.get("skip"))
            if has_q:
                raise SystemExit(f"{spec!r} matches both a task.toml question and an items.jsonl field; "
                                 f"use --human labels:{spec} or --human item:{spec}")
            explicit = "item"
        elif in_questions:
            explicit = "labels"
        elif in_items:
            explicit = "item"
        else:
            raise SystemExit(f"{spec!r} is neither a task.toml question ({sorted(questions_by_id)}) "
                             f"nor an items.jsonl field")

    events = []
    if explicit == "item":
        if labeller is not None:
            raise SystemExit("--labeller applies only when reading human labels from labels.jsonl")
        found = {}
        for item in items:
            if target not in item or item[target] is None:
                events.append({"id": item["id"], "status": "missing_human"})
                continue
            val = item[target]
            if isinstance(val, str) and not val.strip():
                events.append({"id": item["id"], "status": "missing_human"})
                continue
            if not isinstance(val, (str, int, float, bool)):
                raise SystemExit(
                    f"item {item['id']}: human label in {target!r} must be a scalar "
                    f"(string, number, or boolean), got {type(val).__name__}"
                )
            if isinstance(val, float) and math.isnan(val):
                events.append({"id": item["id"], "status": "invalid_human"})
                continue
            if isinstance(val, float) and not math.isfinite(val):
                raise SystemExit(f"item {item['id']}: human label in {target!r} is infinite")
            found[item["id"]] = val
        return found, f"item:{target}", None, events

    question = questions_by_id[qid]
    qkind = question["kind"]
    if qkind not in SUPPORTED_QUESTION_KINDS:
        raise SystemExit(f"Question {qid!r} has kind {qkind!r}; scorer check supports "
                         f"{', '.join(SUPPORTED_QUESTION_KINDS)}")
    if gold.per_pane(question):
        if not pane:
            if len(question["panes"]) == 1:
                pane = question["panes"][0]
            else:
                raise SystemExit(f"Question {qid!r} is asked per pane ({', '.join(question['panes'])}); "
                                 f"name one, e.g. --human {qid}:{question['panes'][0]}")
        elif pane not in question["panes"]:
            raise SystemExit(f"Question {qid!r} is not asked about pane {pane!r}; "
                             f"panes: {', '.join(question['panes'])}")
    elif pane:
        raise SystemExit(f"Question {qid!r} is an item-level question, not per-pane")

    if qkind == "choice":
        norm_opts = collections.defaultdict(list)
        for opt in question.get("options", ()):
            opt_val = opt["value"] if isinstance(opt, dict) else opt
            norm_opts[_normal_category(opt_val)].append(opt_val)
        collisions = {k: v for k, v in norm_opts.items() if len(v) > 1}
        if collisions:
            detail = ", ".join(f"{v} -> {k!r}" for k, v in sorted(collisions.items()))
            raise SystemExit(
                f"Question {qid!r} has options that collide under categorical normalization ({detail}); "
                "use distinct option labels before running scorer check"
            )

    hinted_kind = "categorical" if qkind == "choice" else "ordinal"
    if records is None:
        records = _validated_labels(files / "labels.jsonl")
    known_ids = {item["id"] for item in items}
    latest = gold.latest(records)
    by_item = collections.defaultdict(list)
    bad_by_item = collections.defaultdict(list)
    for (item_id, who), record in sorted(latest.items()):
        if labeller is not None and who != labeller:
            continue
        if item_id not in known_ids:
            events.append({"id": item_id, "status": "invalid_human", "reason": f"{who}: label for unknown item {item_id!r}"})
            continue
        if record.get("skip"):
            continue
        answers = record.get("answers", {})
        is_asked = gold.asked(question, answers, pane or None)
        if qid not in answers:
            if is_asked and question.get("required"):
                bad_by_item[item_id].append(f"{who}=<missing> (required)")
            continue
        value = answers[qid]
        if pane:
            if value is None:
                if is_asked and question.get("required"):
                    bad_by_item[item_id].append(f"{who}=None (required)")
                continue
            if not isinstance(value, dict):
                bad_by_item[item_id].append(f"{who}={value!r} (expected per-pane dict)")
                continue
            if pane not in value or value[pane] is None:
                if is_asked and question.get("required"):
                    bad_by_item[item_id].append(f"{who}=None (required for pane {pane!r})")
                continue
            value = value[pane]
        elif value is None:
            if is_asked and question.get("required"):
                bad_by_item[item_id].append(f"{who}=None (required)")
            continue
        if not is_asked:
            bad_by_item[item_id].append(f"{who}={value!r} (not asked given earlier answers)")
            continue
        by_item[item_id].append((who, value))

    found = {}
    for item in items:
        item_id = item["id"]
        bad_reasons = list(bad_by_item.get(item_id, ()))
        entries = by_item.get(item_id, [])
        if not entries and not bad_reasons:
            events.append({"id": item_id, "status": "missing_human"})
            continue
        values = [val for _, val in entries]
        for who, val in entries:
            try:
                problem = gold._check_value(question, val)
            except (TypeError, ValueError, OverflowError) as error:
                problem = str(error)
            if problem is not None:
                bad_reasons.append(f"{who}={val!r} ({problem})")
        if bad_reasons:
            events.append({"id": item_id, "status": "invalid_human", "reason": "; ".join(bad_reasons)})
            continue
        effective_kind = requested_kind if requested_kind in ("categorical", "ordinal") else hinted_kind
        if effective_kind == "ordinal":
            if question["kind"] == "choice":
                parsed_vals = []
                for val in values:
                    if _finite_number(val):
                        parsed_vals.append(val)
                    elif isinstance(val, str) and (sv := val.strip()):
                        try:
                            fv = float(sv)
                            parsed_vals.append(int(sv) if re.fullmatch(r"[+-]?\d+", sv) else fv) if math.isfinite(fv) else parsed_vals.append(None)
                        except ValueError:
                            parsed_vals.append(None)
                    else:
                        parsed_vals.append(None)
                values = parsed_vals
            if not all(_finite_number(val) for val in values):
                events.append({"id": item_id, "status": "invalid_human"})
                continue
            found[item_id] = _exact_mean(values)
        else:
            if any(isinstance(val, (dict, list)) or (isinstance(val, float) and not math.isfinite(val)) for val in values):
                events.append({"id": item_id, "status": "invalid_human"})
                continue
            normed = collections.Counter(_normal_category(val) for val in values)
            top_label, top_count = normed.most_common(1)[0]
            if top_count <= len(entries) / 2:
                events.append({"id": item_id, "status": "human_tie",
                               "reason": ", ".join(f"{who}={val}" for who, val in entries)})
                continue
            found[item_id] = top_label

    source_desc = f"labels:{qid}" + (f":{pane}" if pane else "") + (f" ({labeller})" if labeller else "")
    return found, source_desc, hinted_kind, events


def load_jsonl_scores(path, *, field=None, reason_field=None, prob_field=None, ignore_fields=()):
    """Read scorer outputs from JSONL as ({item_id: (value, reason)}, source_desc, events)
    or with probabilities when `prob_field` is provided."""
    found, probs, src, events = _read_jsonl_scores(
        path, field=field, reason_field=reason_field, prob_field=prob_field, ignore_fields=ignore_fields)
    if prob_field is not None:
        return found, probs, src, events
    return found, src, events


def _read_jsonl_scores(path, *, field=None, reason_field=None, prob_field=None, ignore_fields=()):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Scorer outputs file not found: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise SystemExit(f"{path}: file is not valid UTF-8 text") from None
    except OSError as error:
        raise SystemExit(f"{path}: {error}") from None
    rows = []
    for line_no, line in enumerate(raw_text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, object_pairs_hook=_no_duplicate_keys)
            _check_surrogates(row)
        except (ValueError, RecursionError) as error:
            raise SystemExit(f"{path}:{line_no}: invalid JSON ({error})") from None
        if not isinstance(row, dict) or "id" not in row:
            raise SystemExit(f"{path}:{line_no}: each line must be a JSON object with an 'id'")
        rows.append((line_no, row))
    if not rows:
        raise SystemExit(f"{path} holds no rows")

    all_keys = {key for _, row in rows for key in row if key != "id"}
    if prob_field is not None:
        if prob_field == "id":
            raise SystemExit("--prob-field cannot be 'id'")
        if prob_field not in all_keys:
            raise SystemExit(f"{path}: no row has probability field {prob_field!r} (found: {', '.join(sorted(all_keys)) or 'none'})")
    excluded_for_auto = (
        ({prob_field} if prob_field else set())
        | ({reason_field} if reason_field else set())
        | set(ignore_fields)
    )
    candidate_keys = all_keys - excluded_for_auto
    if field is None:
        if "score" in candidate_keys:
            field = "score"
        elif "answer" in candidate_keys:
            field = "answer"
        else:
            ignored = set(REASON_FIELDS) | set(ignore_fields) | excluded_for_auto
            non_reason = sorted(all_keys - ignored)
            if len(non_reason) == 1:
                field = non_reason[0]
            else:
                raise SystemExit(f"{path}: pass --field NAME to select the scorer column "
                                 f"(found: {', '.join(sorted(all_keys)) or 'none'})")
    else:
        if field == "id":
            raise SystemExit("--field cannot be 'id'")
        if prob_field is not None and field == prob_field:
            raise SystemExit("--field and --prob-field must name different columns")
        if field not in all_keys:
            raise SystemExit(f"{path}: no row has field {field!r} (found: {', '.join(sorted(all_keys)) or 'none'})")
    if reason_field is not None and reason_field not in all_keys:
        raise SystemExit(f"{path}: no row has reason field {reason_field!r} (found: {', '.join(sorted(all_keys)) or 'none'})")

    found, probs, seen, events = {}, {}, set(), []
    for line_no, row in rows:
        raw_id = row["id"]
        if not isinstance(raw_id, (str, int)) or isinstance(raw_id, bool) or not str(raw_id):
            raise SystemExit(f"{path}:{line_no}: 'id' must be a non-empty string or integer")
        item_id = str(raw_id)
        if item_id in seen:
            raise SystemExit(f"{path}:{line_no}: duplicate item id {item_id!r}")
        seen.add(item_id)
        if field not in row or row[field] is None or (isinstance(row[field], str) and not row[field].strip()):
            events.append({"id": item_id, "status": "missing_scorer"})
            continue
        value = row[field]
        if isinstance(value, float) and math.isnan(value):
            events.append({"id": item_id, "status": "unscored"})
            continue
        if isinstance(value, float) and not math.isfinite(value):
            raise SystemExit(f"{path}:{line_no}: item {item_id!r} has an infinite scorer value")
        if prob_field is not None:
            if prob_field not in row or row[prob_field] is None:
                events.append({"id": item_id, "status": "missing_prob"})
            else:
                p = row[prob_field]
                if isinstance(p, float) and math.isnan(p):
                    events.append({"id": item_id, "status": "invalid_prob"})
                elif not _finite_number(p) or not (0.0 <= float(p) <= 1.0):
                    raise SystemExit(f"{path}:{line_no}: item {item_id!r} has invalid probability {p!r} in {prob_field!r} (must be in [0, 1])")
                else:
                    probs[item_id] = float(p)
        reason = None
        if reason_field:
            raw_reason = row.get(reason_field)
            reason = None if raw_reason is None else str(raw_reason)
        else:
            for candidate in REASON_FIELDS:
                if candidate != field and candidate != prob_field and row.get(candidate) is not None:
                    reason = str(row[candidate])
                    break
        found[item_id] = (value, reason)
    return found, probs, f"{path.name}:{field}", events


_VALID_INSPECT_STR_GRADES = frozenset({
    "c", "i", "p", "n",
    "correct", "incorrect", "partial", "noanswer",
    "true", "false", "yes", "no",
})


def _valid_numeric_raw(raw_val):
    if raw_val is None or isinstance(raw_val, (int, float, bool)):
        return True
    if isinstance(raw_val, str):
        s = raw_val.strip()
        if not s:
            return False
        if s.lower() in _VALID_INSPECT_STR_GRADES:
            return True
        try:
            return math.isfinite(float(s))
        except ValueError:
            return False
    return False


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
    grouped = collections.defaultdict(list)
    seen_epochs = set()
    events = []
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
            num_val = score["values"][key]
            raw_val = num_val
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
            num_val = score["value"]
            raw_val = score.get("raw")

        if isinstance(num_val, float) and math.isnan(num_val):
            events.append({**event, "status": "unscored"})
            continue
        if isinstance(num_val, float) and not math.isfinite(num_val):
            raise SystemExit(f"item {item_id}, epoch {row['epoch']}: {chosen!r} gives an infinite score")

        answer = None if key else score.get("answer")
        explanation = score.get("explanation") or row.get("reply") or None
        grouped[item_id].append((row["epoch"], num_val, raw_val, answer, explanation))

    if not grouped:
        raise SystemExit(f"No item of {log.get('path', 'log')} has a usable score for {chosen!r}")

    def _parse_num_ans(val):
        if isinstance(val, bool) or val is None:
            return None
        if isinstance(val, (int, float)):
            return val if math.isfinite(val) else None
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return None
            try:
                f = float(s)
                if not math.isfinite(f):
                    return None
                return int(s) if re.fullmatch(r"[+-]?\d+", s) else f
            except ValueError:
                return None
        return None

    if human_labels is not None and human_vocab is None:
        human_vocab = set(human_labels.values())

    all_raws_native_num = bool(grouped) and all(
        _finite_number(r[2]) for runs in grouped.values() for r in runs if r[2] not in (None, "")
    )
    any_frac_native_raw = any(
        _finite_number(r[2]) and not _integer_like(r[2]) for runs in grouped.values() for r in runs
    )
    human_nums = [int(v) if isinstance(v, bool) else v for v in (human_vocab or ()) if isinstance(v, bool) or _finite_number(v)]
    human_is_non_numeric = bool(human_vocab) and any(
        not isinstance(v, bool) and not _finite_number(v) for v in human_vocab
    )
    if human_is_non_numeric and hinted_kind != "categorical" and human_vocab:
        str_parsed_h = [_parse_num_ans(v) for v in human_vocab]
        if all(x is not None for x in str_parsed_h):
            if hinted_kind == "ordinal" or any(not _integer_like(x) for x in str_parsed_h) or any_frac_native_raw or (len(set(str_parsed_h)) > 2 and all_raws_native_num):
                human_nums = str_parsed_h
                human_is_non_numeric = False
    human_is_numeric = bool(human_vocab) and not human_is_non_numeric and bool(human_nums)
    human_is_ordinal_like = human_is_numeric and (len(set(human_nums)) > 2 or any(not _integer_like(v) for v in human_nums))
    eff_ordinal = (hinted_kind == "ordinal") or (hinted_kind is None and human_is_ordinal_like)

    all_nums = [r[1] for runs in grouped.values() for r in runs if _valid_numeric_raw(r[2])]
    has_letter_grades = any(
        isinstance(r[2], str) and r[2].strip().lower() in _VALID_INSPECT_STR_GRADES
        for runs in grouped.values() for r in runs
    )
    all_raws = [_normal_category(r[2]) for runs in grouped.values() for r in runs if r[2] not in (None, "")]
    all_ans = [_normal_category(r[3]) for runs in grouped.values() for r in runs if r[3] not in (None, "")]
    raw_vocab = set(all_raws)
    ans_vocab = set(all_ans)
    norm_hv = {_normal_category(v) for v in human_vocab} if human_vocab is not None else None
    all_targets = [
        _normal_category(t)
        for row in log.get("rows", [])
        for t in (row.get("targets") if isinstance(row.get("targets"), list) else ([row["target"]] if row.get("target") is not None else []))
        if isinstance(t, (str, int, float, bool)) and str(t).strip() != ""
    ]
    target_vocab = set(all_targets)
    ans_in_target_rate = (sum(a in target_vocab for a in all_ans) / len(all_ans)) if (all_ans and target_vocab) else 0.0
    target_match_rate = (sum(t in norm_hv for t in all_targets) / len(all_targets)) if (all_targets and norm_hv) else 0.0
    target_matches_human_vocab = target_match_rate > 0.50
    _EXPLICIT_GRADE_VOCAB = {"c", "i", "p", "n", "correct", "incorrect", "partial", "noanswer"}
    human_is_explicit_grade = bool(norm_hv) and norm_hv <= _EXPLICIT_GRADE_VOCAB
    target_is_explicit_grade = bool(target_vocab) and (target_matches_human_vocab or target_vocab <= _EXPLICIT_GRADE_VOCAB)

    th_pairs = []
    if human_labels:
        seen_th_ids = set()
        for row in log.get("rows", []):
            iid = str(row["id"])
            if iid not in human_labels or iid in seen_th_ids:
                continue
            ts = row.get("targets") if isinstance(row.get("targets"), list) else ([row["target"]] if row.get("target") is not None else [])
            ts = [_normal_category(t) for t in ts if isinstance(t, (str, int, float, bool)) and str(t).strip() != ""]
            if ts:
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
            denom = min(rc - 1.0, cc - 1.0)
            if denom > 0:
                target_dep = math.sqrt(phi2 / denom)

    _BIN_VOCABS = ({"yes", "no"}, {"true", "false"}, {"0", "1"}, {"y", "n"}, {"pass", "fail"}, {"correct", "incorrect"}, {"c", "i"})
    target_is_bin_vocab = bool(target_vocab) and len(target_vocab) <= 2 and any(target_vocab <= bv for bv in _BIN_VOCABS)
    human_is_bin_vocab = bool(norm_hv) and len(norm_hv) <= 2 and any(norm_hv <= bv for bv in _BIN_VOCABS)

    is_discrete_binary_nums = (
        bool(all_nums)
        and all(_integer_like(v) for v in all_nums)
        and (
            set(all_nums) <= {0, 1}
            or (
                human_is_numeric
                and all(_integer_like(h) for h in human_nums)
                and len(set(human_nums)) <= 2
                and len({int(h) for h in human_nums} | {int(v) for v in all_nums}) <= 3
            )
        )
    )
    is_letter_grade_only = bool(raw_vocab) and raw_vocab <= {"c", "i", "p", "n"}
    is_bin_score_only = bool(raw_vocab) and raw_vocab <= {"0", "1", "0.5", "true", "false"}
    is_unit_score_only = bool(all_nums) and len(all_nums) == len(all_raws) and not has_letter_grades and all(0.0 <= v <= 1.0 for v in all_nums)
    is_correctness_raw = is_letter_grade_only or is_bin_score_only or is_unit_score_only

    ans_match_rate = (sum(a in norm_hv for a in all_ans) / len(all_ans)) if (all_ans and norm_hv) else 0.0
    # Decide log-wide graded mode once under auto/unhinted; never let partial-credit scores override matching/target answers
    # and never treat binary integer classes (0/1 or 1/2) as graded.
    log_is_graded = (
        bool(all_nums)
        and not has_letter_grades
        and not human_is_non_numeric
        and not is_discrete_binary_nums
        and not (bool(all_ans) and (ans_match_rate >= 0.25 or ans_in_target_rate >= 0.50 or target_matches_human_vocab))
        and all(v is not None for v in all_nums)
        and any(v not in (0.0, 1.0) for v in all_nums)
    )

    def _ci_grade_map(hv):
        if hv <= {"c", "i", "p", "n"}:
            return {"1": "c", "true": "c", "correct": "c", "0": "i", "false": "i", "incorrect": "i",
                    "0.5": "p", "partial": "p", "noanswer": "n"}
        if hv <= {"correct", "incorrect", "partial", "noanswer"}:
            return {"c": "correct", "i": "incorrect", "p": "partial", "n": "noanswer",
                    "true": "correct", "false": "incorrect", "1": "correct", "0": "incorrect", "0.5": "partial"}
        if hv <= {"true", "false"}:
            return {"c": "true", "i": "false", "n": "false", "1": "true", "0": "false"}
        if hv <= {"yes", "no"}:
            return {"c": "yes", "i": "no", "n": "no", "true": "yes", "false": "no", "1": "yes", "0": "no"}
        if hv <= {"y", "n"}:
            return {"c": "y", "i": "n", "n": "n", "true": "y", "false": "n", "1": "y", "0": "n"}
        if hv <= {"pass", "fail"}:
            return {"c": "pass", "i": "fail", "n": "fail", "true": "pass", "false": "fail", "1": "pass", "0": "fail"}
        if hv <= {"good", "bad"}:
            return {"c": "good", "i": "bad", "n": "bad", "true": "good", "false": "bad", "1": "good", "0": "bad"}
        if hv <= {"acceptable", "unacceptable"}:
            return {"c": "acceptable", "i": "unacceptable", "n": "unacceptable",
                    "true": "acceptable", "false": "unacceptable", "1": "acceptable", "0": "unacceptable"}
        if hv <= {"1", "0", "0.5"}:
            return {"c": 1, "i": 0, "p": 0.5, "n": 0, "true": 1, "false": 0,
                    "correct": 1, "incorrect": 0, "partial": 0.5, "noanswer": 0, "yes": 1, "no": 0}
        return {}

    targets_could_be_human = (
        target_matches_human_vocab
        or (target_is_bin_vocab and human_is_bin_vocab)
        or target_dep >= 0.25
    )
    is_model_graded = bool(re.fullmatch(r"model_graded_(?:qa|fact)\d*", name.strip().lower()))
    is_grade_or_bin = is_letter_grade_only or is_bin_score_only
    human_is_neutral_bin = bool(norm_hv) and (
        norm_hv <= {"0", "1"} or norm_hv <= {"yes", "no"} or norm_hv <= {"y", "n"} or norm_hv <= {"true", "false"}
    )
    parsed_ans_all = [_parse_num_ans(r[3]) for runs in grouped.values() for r in runs if r[3] not in (None, "")]
    parsed_ok_all = sum(1 for v in parsed_ans_all if v is not None)
    ans_in_human_range_early = (
        bool(human_nums) and parsed_ok_all > 0
        and sum(1 for v in parsed_ans_all if v is not None and min(human_nums) <= v <= max(human_nums)) >= 0.50 * parsed_ok_all
    )
    if use == "auto" and eff_ordinal and is_model_graded and is_grade_or_bin and parsed_ans_all and parsed_ok_all >= 0.50 * len(parsed_ans_all) and (not human_nums or ans_in_human_range_early):
        raise SystemExit(
            f"Ambiguous .eval log for {chosen!r} under --use auto: {name!r} stores the model completion in answer "
            "and the grader verdict in score, and both parse as numeric values in the human rating range; "
            "pass --use score (to validate the grader) or --use answer (to validate the model completion)"
        )

    grade_map = {}
    prefer_grade = False
    if use == "auto" and not eff_ordinal and raw_vocab:
        if norm_hv is not None:
            bool_compat = {"true", "false"}
            bin_compat = {"0", "1"}
            raw_hits = sum(
                1 for rv in all_raws
                if rv in norm_hv
                or (rv in bool_compat and norm_hv <= bin_compat)
                or (rv in bin_compat and norm_hv <= bool_compat)
            )
            raw_match_rate = (raw_hits / len(all_raws)) if all_raws else 0.0
            ci_map = _ci_grade_map(norm_hv) if is_grade_or_bin else {}
            if is_model_graded and is_grade_or_bin and (ans_match_rate >= 0.50 or (not human_is_explicit_grade and ans_match_rate >= 0.25)) and (raw_match_rate >= 0.25 or ci_map):
                raise SystemExit(
                    f"Ambiguous .eval log for {chosen!r} under --use auto: {name!r} stores the model completion in answer "
                    "and the grader verdict in score, and both match the human label vocabulary; "
                    "pass --use score (to validate the grader) or --use answer (to validate the model completion)"
                )
            # Semantic ambiguity check independent of scorer name: if C/I grades AND parsed answers both match human labels,
            # reject when C/I grades contradict target equality (or disagree with parsed answers when targets are absent).
            if not is_model_graded and is_letter_grade_only and ans_match_rate >= 0.50 and ci_map:
                if all_targets:
                    grade_contradicts_target = (not target_matches_human_vocab) or (len(target_vocab) < len(norm_hv))
                    if not grade_contradicts_target:
                        for row in log.get("rows", []):
                            sc_r = row["scores"].get(name) if isinstance(row.get("scores"), dict) else None
                            if not sc_r:
                                continue
                            rv_n = _normal_category(sc_r.get("raw")) if sc_r.get("raw") not in (None, "") else ""
                            av_n = _normal_category(sc_r.get("answer")) if sc_r.get("answer") not in (None, "") else ""
                            ts_r = row.get("targets") if isinstance(row.get("targets"), list) else ([row["target"]] if row.get("target") is not None else [])
                            ts_n = {_normal_category(t) for t in ts_r if isinstance(t, (str, int, float, bool)) and str(t).strip() != ""}
                            if rv_n == "c" and av_n and ts_n and av_n not in ts_n:
                                grade_contradicts_target = True
                                break
                else:
                    grade_contradicts_target = False
                    for row in log.get("rows", []):
                        sc_r = row["scores"].get(name) if isinstance(row.get("scores"), dict) else None
                        if not sc_r:
                            continue
                        rv_n = _normal_category(sc_r.get("raw")) if sc_r.get("raw") not in (None, "") else ""
                        av_n = _normal_category(sc_r.get("answer")) if sc_r.get("answer") not in (None, "") else ""
                        mapped_g = _normal_category(ci_map[rv_n]) if rv_n in ci_map else ""
                        if mapped_g and av_n and mapped_g != av_n:
                            grade_contradicts_target = True
                            break
                if grade_contradicts_target:
                    raise SystemExit(
                        f"Ambiguous .eval log for {chosen!r} under --use auto: both parsed answers and C/I score grades "
                        "match the human label vocabulary while disagreeing; "
                        "pass --use score (to validate the grader) or --use answer (to validate predictions)"
                    )
            if is_correctness_raw and human_is_explicit_grade:
                eff_raw_match = 1.0 if ci_map else raw_match_rate
                # Refuse when Inspect targets themselves encode the human correctness labels (e.g. target="correct"/"incorrect").
                if target_is_explicit_grade:
                    if ans_match_rate < 0.25 or not all_ans:
                        raise SystemExit(
                            f"Ambiguous .eval log for {chosen!r} under --use auto: Inspect targets encode or match "
                            "the human correctness labels; pass --use score (to validate the grader) or --use answer (to validate predictions)"
                        )
                elif raw_match_rate >= 0.25 and raw_match_rate > ans_match_rate:
                    prefer_grade = True
                elif ci_map and eff_raw_match > ans_match_rate:
                    prefer_grade = True
                    grade_map = ci_map
            elif ans_match_rate < 0.25:
                if not is_correctness_raw:
                    if raw_match_rate >= 0.25 and raw_match_rate > ans_match_rate:
                        prefer_grade = True
                    elif not all_ans and not targets_could_be_human and (eff_ci := _ci_grade_map(norm_hv)) and raw_vocab <= set(eff_ci):
                        prefer_grade = True
                        grade_map = eff_ci
                    elif all_nums and human_is_non_numeric and all_ans:
                        raise SystemExit(
                            f"Ambiguous .eval log for {chosen!r} under --use auto: scores are numeric while human labels "
                            f"are categorical ({sorted(norm_hv)[:4]}) and parsed answers do not match human labels; "
                            "threshold scores into class labels, use numeric human labels, or pass --use score / --use answer"
                        )
                elif all_ans:
                    # Non-grade human labels (0/1, true/false, yes/no, pass/fail, good/bad): refuse to guess
                    # when answers match targets or targets depend on/encode human labels (even across differing vocabularies).
                    if ans_in_target_rate >= 0.50:
                        raise SystemExit(
                            f"Ambiguous .eval log for {chosen!r} under --use auto: parsed answers match Inspect targets "
                            "while scores are correctness grades against non-grade human labels; "
                            "pass --use score (to validate the grader) or --use answer (to validate predictions)"
                        )
                    model_graded_ok = (
                        is_model_graded
                        and not target_matches_human_vocab
                        and not (human_is_neutral_bin and len(th_pairs) >= 4 and target_dep >= 0.25)
                    )
                    safe_prose_grader = (
                        model_graded_ok
                        or (len(ans_vocab) > 1 and (target_dep < 0.25 if len(th_pairs) >= 4 else not target_matches_human_vocab))
                    )
                    if safe_prose_grader:
                        if ci_map and raw_vocab <= set(ci_map) and not (raw_vocab <= norm_hv):
                            prefer_grade = True
                            grade_map = ci_map
                        elif raw_match_rate >= 0.25 and raw_match_rate > ans_match_rate:
                            prefer_grade = True
                            if raw_vocab <= bool_compat and norm_hv <= bin_compat:
                                grade_map = {"true": 1, "false": 0}
                            elif raw_vocab <= bin_compat and norm_hv <= bool_compat:
                                grade_map = {"1": "true", "0": "false"}
                        elif ci_map:
                            prefer_grade = True
                            grade_map = ci_map
                    if not prefer_grade and (((len(ans_vocab) > 1 or is_model_graded) and is_grade_or_bin) or (all_nums and not has_letter_grades and human_is_non_numeric)):
                        raise SystemExit(
                            f"Ambiguous .eval log for {chosen!r} under --use auto: scores are numeric/correctness grades "
                            "while parsed answers do not match human labels; "
                            "pass --use score (to validate the grader) or --use answer (to validate predictions)"
                        )
                elif not targets_could_be_human:
                    # Answerless custom Inspect judge (Score.answer=None) with unrelated reference targets.
                    eff_ci_map = ci_map or (_ci_grade_map(norm_hv) if raw_vocab <= set(_ci_grade_map(norm_hv)) else {})
                    if eff_ci_map and raw_vocab <= set(eff_ci_map) and not (raw_vocab <= norm_hv):
                        prefer_grade = True
                        grade_map = eff_ci_map
                    elif raw_match_rate >= 0.25:
                        prefer_grade = True
                        if raw_vocab <= bool_compat and norm_hv <= bin_compat:
                            grade_map = {"true": 1, "false": 0}
                        elif raw_vocab <= bin_compat and norm_hv <= bool_compat:
                            grade_map = {"1": "true", "0": "false"}
                    elif eff_ci_map:
                        prefer_grade = True
                        grade_map = eff_ci_map
        elif has_letter_grades and ans_vocab and all(r in _VALID_INSPECT_STR_GRADES for r in raw_vocab):
            t_in_raw = (sum(t in raw_vocab for t in all_targets) / len(all_targets)) if all_targets else 0.0
            prose_ans = sum(1 for a in all_ans if " " in a or len(a) > 15)
            if t_in_raw <= 0.50 and prose_ans > len(all_ans) / 2:
                prefer_grade = True

    if use == "auto" and not eff_ordinal and not prefer_grade and not all_ans and is_correctness_raw:
        # When no parsed answers exist and targets could represent the human labels, block all correctness/partial-credit scores.
        if targets_could_be_human:
            raise SystemExit(
                f"{chosen!r} records correctness grades/scores against targets that match or encode the human labels "
                "and has no parsed answer values; pass --use score to explicitly grade score values or populate answer"
            )

    ans_has_non_int_floats = any(v is not None and not _integer_like(v) for v in parsed_ans_all)
    human_str_numeric = bool(human_vocab) and all(isinstance(v, bool) or _parse_num_ans(v) is not None for v in human_vocab)
    # Parse numeric answers when ordinal, OR when --use answer against numeric/stringified-numeric human labels gives continuous float probabilities.
    ordinal_use_answer = (use == "answer" and (eff_ordinal or (hinted_kind is None and (human_is_numeric or human_str_numeric) and parsed_ans_all and parsed_ok_all >= 0.50 * len(parsed_ans_all) and ans_has_non_int_floats)))
    if use == "auto" and eff_ordinal:
        binary_nums = bool(all_nums) and set(all_nums) <= {0.0, 1.0}
        ans_differs_from_num = any(
            (pa := _parse_num_ans(r[3])) is not None and r[1] is not None and pa != r[1]
            for runs in grouped.values() for r in runs
        )
        human_is_binary = bool(human_nums) and set(human_nums) <= {0, 1}
        ans_in_human_range = (
            bool(human_nums) and parsed_ok_all > 0
            and sum(1 for v in parsed_ans_all if v is not None and min(human_nums) <= v <= max(human_nums)) >= 0.50 * parsed_ok_all
        )
        target_nums = [_parse_num_ans(t) for t in all_targets]
        target_nums = [t for t in target_nums if t is not None]
        target_in_human_range = (
            bool(human_nums) and bool(target_nums)
            and sum(1 for t in target_nums if min(human_nums) <= t <= max(human_nums)) >= 0.50 * len(target_nums)
        )
        ord_target_is_human = target_matches_human_vocab or (target_in_human_range and (ans_in_human_range or target_dep >= 0.25)) or (target_is_bin_vocab and human_is_binary and len(th_pairs) < 4)
        native_ratings = (
            all_raws_native_num and bool(human_nums)
            and any(v not in (0, 1) for v in all_nums)
            and all(min(human_nums) <= v <= max(human_nums) for v in all_nums)
        )
        if native_ratings and ord_target_is_human and ans_differs_from_num and parsed_ok_all and ans_in_human_range:
            raise SystemExit(
                f"Ambiguous .eval log for {chosen!r} under --use auto: numeric scores and answers both fit the human range; "
                "pass --use score or --use answer"
            )
        if ord_target_is_human and parsed_ans_all and parsed_ok_all >= 0.50 * len(parsed_ans_all) and (not human_nums or ans_in_human_range):
            ordinal_use_answer = True
        elif has_letter_grades:
            if parsed_ans_all and parsed_ok_all >= 0.50 * len(parsed_ans_all) and (not human_nums or ans_in_human_range):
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
        elif parsed_ans_all and parsed_ok_all >= 0.50 * len(parsed_ans_all) and (not human_nums or ans_in_human_range) and (
            (binary_nums and ans_differs_from_num)
            or (hinted_kind is None and not log_is_graded and not any(v not in (0.0, 1.0) for v in all_nums))
        ):
            ordinal_use_answer = True

    score_raw_map = {}
    score_keep_raw_str = False
    if use == "score" and not eff_ordinal and norm_hv is not None and raw_vocab:
        all_raw_non_num_str = all(
            isinstance(r[2], str) and _parse_num_ans(r[2]) is None
            for runs in grouped.values() for r in runs if r[2] not in (None, "")
        )
        any_raw_non_num_str = any(
            isinstance(r[2], str) and _parse_num_ans(r[2]) is None
            for runs in grouped.values() for r in runs if r[2] not in (None, "")
        )
        if raw_vocab <= norm_hv and (all_raw_non_num_str or any_raw_non_num_str):
            score_keep_raw_str = True
        elif is_grade_or_bin and (gmap := _ci_grade_map(norm_hv)) and all(isinstance(v, str) for v in gmap.values()):
            score_keep_raw_str = True
            score_raw_map = gmap
        elif any_raw_non_num_str and (raw_vocab & norm_hv):
            score_keep_raw_str = True
            score_raw_map = _ci_grade_map(norm_hv)
    score_binary_majority = (not eff_ordinal) and (
        hinted_kind == "categorical"
        or (hinted_kind is None and is_discrete_binary_nums)
        or (
            hinted_kind is None
            and bool(all_nums)
            and all(_integer_like(v) for v in all_nums)
            and norm_hv is not None
            and len(norm_hv) == 2
            and all(_normal_category(v) in norm_hv for v in all_nums)
        )
    )
    log_uses_answer = bool(all_ans) and not prefer_grade
    used_cols = set()
    found = {}
    for item_id, runs in grouped.items():
        runs.sort(key=lambda r: (0 if isinstance(r[0], int) else 1, r[0]))
        explanation = next((r[4] for r in runs if r[4]), None)
        if ordinal_use_answer:
            used_cols.add("answer")
            nums = []
            for r in runs:
                nv = _parse_num_ans(r[3])
                if nv is None:
                    events.append({"id": item_id, "epoch": r[0], "status": "missing_scorer"})
                else:
                    nums.append(nv)
            if nums:
                found[item_id] = (_exact_mean(nums), explanation)
            continue
        if score_keep_raw_str:
            used_cols.add("score")
            val_pairs = []
            for r in runs:
                if r[2] in (None, ""):
                    events.append({"id": item_id, "epoch": r[0], "status": "unscored"})
                else:
                    mapped_r = score_raw_map.get(_normal_category(r[2]), r[2])
                    val_pairs.append((mapped_r, r[4]))
            if not val_pairs:
                continue
            if len(val_pairs) == 1:
                found[item_id] = (val_pairs[0][0], val_pairs[0][1] or explanation)
            else:
                normed = collections.Counter(_normal_category(v) for v, _ in val_pairs)
                top_val, top_count = normed.most_common(1)[0]
                if top_count <= len(val_pairs) / 2:
                    events.append({"id": item_id, "status": "scorer_tie"})
                    continue
                win_exp = next((exp for v, exp in val_pairs if _normal_category(v) == top_val and exp), None)
                found[item_id] = (top_val, win_exp)
            continue
        if use == "score" or (use == "auto" and eff_ordinal):
            used_cols.add("score")
            _str_grade_num = {
                "c": 1.0, "correct": 1.0, "true": 1.0, "yes": 1.0,
                "p": 0.5, "partial": 0.5,
                "i": 0.0, "incorrect": 0.0, "false": 0.0, "no": 0.0, "n": 0.0, "noanswer": 0.0,
            }
            num_pairs = []
            for r in runs:
                if not _valid_numeric_raw(r[2]):
                    events.append({"id": item_id, "epoch": r[0], "status": "unscored",
                                   "reason": f"unparseable numeric score {r[2]!r}"})
                    continue
                if isinstance(r[2], str) and (gs := r[2].strip().lower()) in _str_grade_num:
                    num_pairs.append((_str_grade_num[gs], r[4]))
                    continue
                if r[1] is None:
                    raise SystemExit(f"{chosen!r} gives item {item_id} a non-numeric score {r[2]!r}")
                num_pairs.append((r[1], r[4]))
            if not num_pairs:
                continue
            nums = [v for v, _ in num_pairs]
            if score_binary_majority and len(nums) > 1:
                normed = collections.Counter(_normal_category(v) for v in nums)
                top_val, top_count = normed.most_common(1)[0]
                if top_count <= len(nums) / 2:
                    events.append({"id": item_id, "status": "scorer_tie"})
                    continue
                win_val = top_val if hinted_kind == "categorical" else next(v for v in nums if _normal_category(v) == top_val)
                win_exp = next((exp for v, exp in num_pairs if _normal_category(v) == top_val and exp), None)
                found[item_id] = (win_val, win_exp)
            else:
                found[item_id] = (_exact_mean(nums), explanation)
            continue

        def _pick_categorical(run, *, strict_answer=False):
            _, num_val, raw_val, ans, _ = run
            if prefer_grade and not strict_answer and raw_val not in (None, ""):
                used_cols.add("score")
                norm_r = _normal_category(raw_val)
                return grade_map.get(norm_r, raw_val)
            if ans not in (None, ""):
                used_cols.add("answer")
                return ans
            if strict_answer:
                return None
            # When the log populates parsed answers, never fall back from a missing answer to a numeric/grade correctness score (0/1/C/I).
            if log_uses_answer and (_valid_numeric_raw(raw_val) or raw_val in (None, "")):
                return None
            used_cols.add("score")
            if raw_val not in (None, ""):
                return raw_val
            return num_val

        if use == "answer" or (use == "auto" and hinted_kind == "categorical"):
            strict_ans = use == "answer"
            val_pairs = []
            for r in runs:
                picked = _pick_categorical(r, strict_answer=strict_ans)
                if picked is None:
                    events.append({"id": item_id, "epoch": r[0], "status": "missing_scorer"})
                else:
                    val_pairs.append((picked, r[4]))
            if not val_pairs:
                continue
            if len(val_pairs) == 1:
                found[item_id] = (val_pairs[0][0], val_pairs[0][1] or explanation)
            else:
                normed = collections.Counter(_normal_category(v) for v, _ in val_pairs)
                top_val, top_count = normed.most_common(1)[0]
                if top_count <= len(val_pairs) / 2:
                    events.append({"id": item_id, "status": "scorer_tie"})
                    continue
                win_exp = next((exp for v, exp in val_pairs if _normal_category(v) == top_val and exp), None)
                found[item_id] = (top_val, win_exp)
            continue

        if log_is_graded:
            used_cols.add("score")
            nums = []
            for r in runs:
                if not _valid_numeric_raw(r[2]):
                    events.append({"id": item_id, "epoch": r[0], "status": "unscored",
                                   "reason": f"unparseable numeric score {r[2]!r}"})
                    continue
                if r[1] is None:
                    events.append({"id": item_id, "epoch": r[0], "status": "unscored"})
                    continue
                nums.append(r[1])
            if not nums:
                continue
            found[item_id] = (_exact_mean(nums), explanation)
        else:
            val_pairs = []
            for r in runs:
                picked = _pick_categorical(r)
                if picked is None:
                    events.append({"id": item_id, "epoch": r[0], "status": "missing_scorer"})
                else:
                    val_pairs.append((picked, r[4]))
            if not val_pairs:
                continue
            if len(val_pairs) == 1:
                found[item_id] = (val_pairs[0][0], val_pairs[0][1] or explanation)
            else:
                normed = collections.Counter(_normal_category(v) for v, _ in val_pairs)
                top_val, top_count = normed.most_common(1)[0]
                if top_count <= len(val_pairs) / 2:
                    events.append({"id": item_id, "status": "scorer_tie"})
                    continue
                win_exp = next((exp for v, exp in val_pairs if _normal_category(v) == top_val and exp), None)
                found[item_id] = (top_val, win_exp)

    used_col = (
        next(iter(used_cols)) if len(used_cols) == 1
        else ("answer+score" if len(used_cols) > 1 else ("answer" if use == "answer" else "score"))
    )
    return found, f"{log_name}:{chosen} ({used_col})", events


def infer_kind(pairs, requested="auto", hinted_kind=None):
    """Resolve 'categorical' or 'ordinal' from explicit flag, question kind, and paired values."""
    if requested in ("categorical", "ordinal"):
        return requested
    if hinted_kind in ("categorical", "ordinal"):
        return hinted_kind
    humans = [h for h, _ in pairs]
    scorers = [s for _, s in pairs]
    # Boolean human labels paired with continuous numeric scores (e.g. reward model 0.05..0.95) are ordinal/probabilistic.
    if all(isinstance(v, bool) for v in humans) and all(_finite_number(v) for v in scorers):
        if any(not _integer_like(v) or v not in (0, 1) for v in scorers):
            return "ordinal"
        return "categorical"
    if all(_finite_number(v) for v in humans) and all(_finite_number(v) for v in scorers):
        human_set = set(humans)
        if (len(human_set) <= 2 and all(_integer_like(v) for v in humans)
                and all(_integer_like(v) for v in scorers)
                and len(human_set | set(scorers)) <= 3):
            return "categorical"
        return "ordinal"
    return "categorical"


def evaluate(matched, *, kind="auto", hinted_kind=None, seed=1,
             min_class_recall=None, max_ece=None,
             slices_spec=None, items_by_id=None,
             swap_scores=None, swap_mode="auto", max_flip_rate=DEFAULT_MAX_FLIP_RATE,
             attempted_count=None, attempted_ids=None, allow_subset=False, total_human_count=None,
             prob_requested=False, epoch_coverage=None, swap_epoch_coverage=None,
             all_human_ids=None, all_human_labels=None,
             invalid_human_count=0, human_tie_count=0, missing_human_count=0):
    """Score agreement between human labels and scorer outputs, with paired 95% bootstrap CI,
    per-class recall collapse, calibration, stratified subgroup slices, and pairwise swap bias.

    matched: list of {"id", "human", "scorer", "reason", optional "prob"}.
    Returns (evaluated_items, summary_dict).
    """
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

    # Coerce stringified numeric human labels (e.g. CSV-imported "1".."5" or "0"/"1") and scorer ratings
    # when categorical mode was not requested and labels are ordinal or paired with continuous scores.
    def _parse_num_str(val):
        if isinstance(val, bool) or val is None:
            return None
        if _finite_number(val):
            return val
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return None
            try:
                fv = float(s)
                if not math.isfinite(fv):
                    return None
                return int(s) if re.fullmatch(r"[+-]?\d+", s) else fv
            except ValueError:
                return None
        return None

    if kind == "ordinal" or (kind == "auto" and hinted_kind != "categorical"):
        h_parsed = [_parse_num_str(m["human"]) for m in matched]
        s_parsed = [_parse_num_str(m["scorer"]) for m in matched]
        if (kind == "auto" and hinted_kind is None
                and all(x is not None for x in h_parsed) and len(set(h_parsed)) > 2
                and any(x is None for x in s_parsed)):
            bad_rows = [(m["id"], m["scorer"]) for m, sv in zip(matched, s_parsed) if sv is None]
            if len(bad_rows) < 0.5 * len(matched):
                sample_bad = ", ".join(f"{iid}={val!r}" for iid, val in bad_rows[:5])
                raise SystemExit(
                    f"Non-numeric scorer value(s) on numeric human scale ({len(bad_rows)}/{len(matched)} rows: {sample_bad}): "
                    "emit null for missing predictions or pass --kind categorical/ordinal explicitly"
                )
        if all(x is not None for x in h_parsed) and all(x is not None for x in s_parsed):
            h_has_str = any(isinstance(m["human"], str) for m in matched)
            s_has_str = any(isinstance(m["scorer"], str) for m in matched)
            if h_has_str or s_has_str:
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
        items, summary = _evaluate_ordinal(matched, seed, max_ece=max_ece)
    else:
        if all_human_labels is not None:
            _check_human_label_collisions(list(all_human_labels.values()) + [m["human"] for m in matched])
        expected_human_counts = (
            collections.Counter(_normal_category(v) for v in all_human_labels.values())
            if all_human_labels is not None else None
        )
        attempted_human_counts = (
            collections.Counter(
                _normal_category(all_human_labels[iid])
                for iid in attempted_ids if iid in all_human_labels
            )
            if (allow_subset and attempted_ids is not None and all_human_labels is not None) else None
        )
        items, summary = _evaluate_categorical(
            matched, seed, min_class_recall=min_class_recall, max_ece=max_ece, prob_requested=prob_requested,
            expected_human_counts=expected_human_counts, allow_subset=allow_subset,
            attempted_human_counts=attempted_human_counts,
        )

    extra_failures = []
    unchecked = list(summary.get("unchecked", []))

    if (kind == "auto" and hinted_kind is None and resolved_kind == "ordinal"
            and all(_integer_like(m["human"]) for m in matched)):
        unchecked.append(
            "mode auto-inferred as ordinal from integer labels; per-class recall collapse was not checked "
            "(pass --kind categorical if these are unordered class IDs)"
        )

    if invalid_human_count > 0:
        extra_failures.append(
            f"{invalid_human_count} human label(s) failed task schema validation; fix labels.jsonl before certifying a scorer"
        )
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
        coverage = len(matched) / attempted_count
        summary["attempted"] = attempted_count
        summary["coverage"] = round(coverage, 4)
        if coverage < MIN_COVERAGE:
            scope = "attempted human-labeled items" if allow_subset else "human-labeled items"
            extra_failures.append(
                f"primary scorer coverage incomplete: {len(matched)}/{attempted_count} ({_fmt_pct_below(coverage, MIN_COVERAGE)}) "
                f"{scope} produced usable scores (need at least {int(MIN_COVERAGE * 100)}%)"
            )
    if allow_subset and total_human_count is not None and len(matched) < total_human_count:
        omitted = total_human_count - len(matched)
        summary["subset_mode"] = True
        summary["total_human_items"] = total_human_count
        unchecked.append(
            f"subset mode (--allow-subset): {omitted}/{total_human_count} human-labeled items were not evaluated"
        )
    if epoch_coverage is not None:
        usable_ep, total_ep = epoch_coverage
        if total_ep > 0:
            ep_rate = usable_ep / total_ep
            summary["epoch_coverage"] = round(ep_rate, 4)
            if ep_rate < MIN_COVERAGE:
                extra_failures.append(
                    f"epoch coverage incomplete: {usable_ep}/{total_ep} ({_fmt_pct_below(ep_rate, MIN_COVERAGE)}) "
                    f"epochs on matched human-labeled items produced usable scores (need at least {int(MIN_COVERAGE * 100)}%)"
                )
    if swap_epoch_coverage is not None:
        usable_sw, total_sw = swap_epoch_coverage
        if total_sw > 0:
            sw_ep_rate = usable_sw / total_sw
            summary["swap_epoch_coverage"] = round(sw_ep_rate, 4)
            if sw_ep_rate < MIN_COVERAGE:
                extra_failures.append(
                    f"swap epoch coverage incomplete: {usable_sw}/{total_sw} ({_fmt_pct_below(sw_ep_rate, MIN_COVERAGE)}) "
                    f"epochs on swapped items produced usable scores (need at least {int(MIN_COVERAGE * 100)}%)"
                )

    if slices_spec:
        if items_by_id is None:
            raise SystemExit("items_by_id is required when slices_spec is given")
        slice_results, slice_failures, slice_unchecked = _evaluate_slices(
            matched, items_by_id, list(dict.fromkeys(slices_spec)), resolved_kind, seed,
            min_class_recall=min_class_recall, max_ece=max_ece, prob_requested=prob_requested,
            all_human_ids=all_human_ids, all_human_labels=all_human_labels, allow_subset=allow_subset,
            attempted_ids=attempted_ids, attempted_count=attempted_count, total_human_count=total_human_count,
        )
        summary["slices"] = slice_results
        extra_failures.extend(slice_failures)
        unchecked.extend(slice_unchecked)

    if swap_scores is not None:
        if resolved_kind != "categorical":
            raise SystemExit("--swap applies to categorical / pairwise A/B judges, not ordinal scorers")
        swap_summary, swap_failures, swap_by_id, swap_unchecked = _evaluate_swap(
            matched, swap_scores, seed, swap_mode=swap_mode, max_flip_rate=max_flip_rate,
            min_class_recall=min_class_recall,
        )
        summary["swap"] = swap_summary
        extra_failures.extend(swap_failures)
        unchecked.extend(swap_unchecked)
        for item in items:
            sw = swap_by_id.get(item["id"])
            if sw is not None:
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


def _align_bool_binary(humans, scorers):
    """Align normalized boolean true/false tokens with binary 1/0 tokens when human labels are strictly boolean or binary."""
    hset, sset = set(humans), set(scorers)
    if hset <= {"true", "false"} and (sset & {"0", "1"}):
        return [("true" if s == "1" else ("false" if s == "0" else s)) for s in scorers]
    if hset <= {"0", "1"} and (sset & {"true", "false"}):
        return [("1" if s == "true" else ("0" if s == "false" else s)) for s in scorers]
    return scorers


def _evaluate_categorical(matched, seed, *, min_class_recall=None, max_ece=None, prob_requested=False,
                          expected_human_counts=None, allow_subset=False, attempted_human_counts=None):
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

    rng = random.Random(seed)
    acc_draws, kappa_draws, bal_draws = [], [], []
    gaps = {cls: [] for cls in best}
    for _ in range(RESAMPLES):
        draw = [rng.randrange(n) for _ in range(n)]
        dh = [humans[i] for i in draw]
        ds = [scorers[i] for i in draw]
        acc_draws.append(sum(h == s for h, s in zip(dh, ds)) / n)
        kappa_draws.append(cohen_kappa(dh, ds))
        bal_draws.append(balanced_accuracy(dh, ds, classes=human_classes))
        for cls in best:
            gaps[cls].append(sum((s == h) - (h == cls) for h, s in zip(dh, ds)) / n)

    acc_ci = report._interval(acc_draws)
    kappa_ci = report._interval(kappa_draws)
    bal_ci = report._interval(bal_draws)
    diff_intervals = [report._interval(gap) for gap in gaps.values()]
    difference = min(diff_intervals)

    # Confidence calibration if probabilities were supplied
    prob_pairs = [(1.0 if h == s else 0.0, m["prob"])
                  for m, h, s in zip(matched, humans, scorers) if m.get("prob") is not None]
    calibration = None
    if prob_pairs:
        calibration = calibration_metrics([y for y, _ in prob_pairs], [p for _, p in prob_pairs])

    # Per-class recall collapse and per-class coverage check
    collapsed = []
    class_cov_failures = []
    unchecked = []
    all_eval_classes = sorted(set(per_cls) | (set(expected_human_counts) if expected_human_counts else set()))
    for cls in all_eval_classes:
        stats = per_cls.get(cls, {"tp": 0, "support": 0, "predicted": 0, "recall": 0.0, "precision": 0.0, "f1": 0.0})
        exp_sup = expected_human_counts.get(cls, stats["support"]) if expected_human_counts is not None else stats["support"]
        if exp_sup == 0:
            continue
        matched_sup = stats["support"]
        gate_sup = (
            attempted_human_counts.get(cls, 0)
            if (allow_subset and attempted_human_counts is not None)
            else (exp_sup if (not allow_subset and expected_human_counts is not None) else None)
        )
        gate_label = "attempted items" if (allow_subset and attempted_human_counts is not None) else "human-labeled items"
        if gate_sup is not None and gate_sup > 0 and matched_sup < gate_sup:
            if gate_sup < MIN_CLASS_SUPPORT:
                if matched_sup == 0:
                    unchecked.append(
                        f"per-class recall for {cls!r}: unchecked (0/{gate_sup} {gate_label} scored; support < {MIN_CLASS_SUPPORT})"
                    )
                else:
                    unchecked.append(
                        f"per-class recall for {cls!r}: unchecked (support={matched_sup}/{gate_sup} < {MIN_CLASS_SUPPORT})"
                    )
                continue
            per_cls.setdefault(cls, stats)
            if matched_sup == 0:
                collapsed.append(cls)
                class_cov_failures.append(
                    f"per-class coverage/recall collapse: human class {cls!r} has 0/{gate_sup} {gate_label} scored"
                )
                continue
            if matched_sup / gate_sup < MIN_COVERAGE:
                class_cov_failures.append(
                    f"per-class coverage incomplete for {cls!r}: {matched_sup}/{gate_sup} "
                    f"({_fmt_pct_below(matched_sup / gate_sup, MIN_COVERAGE)}) {gate_label} scored (need at least {int(MIN_COVERAGE * 100)}%)"
                )
            eff_recall = stats["tp"] / gate_sup
            if min_class_recall is None:
                if eff_recall <= 0.0:
                    collapsed.append(cls)
            elif eff_recall < min_class_recall:
                collapsed.append(cls)
            continue
        if matched_sup == 0:
            if allow_subset and exp_sup > 0:
                unchecked.append(
                    f"per-class recall for {cls!r}: unchecked (0/{exp_sup} human-labeled items evaluated in subset mode)"
                )
            continue
        if matched_sup < MIN_CLASS_SUPPORT:
            unchecked.append(
                f"per-class recall for {cls!r}: unchecked (support={matched_sup} < {MIN_CLASS_SUPPORT})"
            )
            continue
        if min_class_recall is None:
            if stats["recall"] <= 0.0:
                collapsed.append(cls)
        elif stats["recall"] < min_class_recall:
            collapsed.append(cls)

    chance_bal = 1.0 / len(human_counts) if human_counts else 1.0
    # Constant scorers always have kappa <= 0 and balanced accuracy <= 1/K, and random scorers
    # fail the 95% lower-bound intervals at 95% confidence without falsely rejecting high-recall
    # judges on heavily skewed datasets (e.g. 90/10 defect detection).
    better_than_trivial = (
        len(human_counts) >= 2
        and n >= MIN_CATEGORICAL_N
        and kappa_ci[0] > 0
        and bal_ci[0] > chance_bal
    )

    reasons = []
    if "" in human_counts or "" in scorer_counts:
        reasons.append("blank/empty categorical labels cannot be evaluated as a class")
    if len(human_counts) < 2:
        reasons.append("human labels have only one class; cannot distinguish a scorer from a constant")
    elif n < MIN_CATEGORICAL_N:
        reasons.append(f"fewer than {MIN_CATEGORICAL_N} items; cannot establish agreement above trivial")
    elif not better_than_trivial:
        if set(human_counts).isdisjoint(set(scorer_counts)):
            reasons.append(
                f"label vocabulary mismatch: human labels {sorted(human_counts)[:6]} and scorer outputs "
                f"{sorted(scorer_counts)[:6]} share no values"
            )
        else:
            reasons.append("no better than trivial: 95% interval of Cohen's kappa (or balanced accuracy over 1/K) "
                           "does not lie above chance")

    if class_cov_failures:
        reasons.extend(class_cov_failures)
    non_zero_omitted_collapsed = [
        cls for cls in collapsed if per_cls[cls]["support"] > 0
    ]
    if non_zero_omitted_collapsed:
        gate_counts_detail = attempted_human_counts if allow_subset else expected_human_counts
        gate_lbl = "attempted" if allow_subset else "expected"
        def _cls_detail(cls):
            st = per_cls[cls]
            exp = gate_counts_detail.get(cls, st["support"]) if gate_counts_detail else st["support"]
            eff = st["tp"] / exp if exp else 0.0
            if min_class_recall is not None:
                eff_s, _ = _fmt_threshold_pair(eff, min_class_recall, min_digits=2)
            else:
                eff_s = f"{eff:.2f}"
            if exp != st["support"]:
                return f"{cls!r} ({st['tp']}/{exp} = {eff_s} over {gate_lbl}, {st['tp']}/{st['support']} scored)"
            return f"{cls!r} ({st['tp']}/{st['support']} = {eff_s})"
        detail = ", ".join(_cls_detail(cls) for cls in non_zero_omitted_collapsed)
        if min_class_recall is None:
            reasons.append(f"per-class recall collapse (0.00 recall): {detail}")
        else:
            worst = max(
                per_cls[cls]["tp"] / (gate_counts_detail.get(cls, per_cls[cls]["support"]) if gate_counts_detail else per_cls[cls]["support"])
                for cls in non_zero_omitted_collapsed
            )
            _, lim_s = _fmt_threshold_pair(worst, min_class_recall, min_digits=2)
            reasons.append(f"per-class recall collapse (below {lim_s}): {detail}")

    if calibration is not None and calibration["n"] < n:
        missing_p_err = sum(1 for m, h, s in zip(matched, humans, scorers) if m.get("prob") is None and h != s)
        err_note = f" (including {missing_p_err} disagreement(s))" if missing_p_err else ""
        unchecked.append(
            f"calibration: {n - calibration['n']}/{n} matched item(s) lacked valid probabilities{err_note} "
            f"and were excluded from ECE/Brier"
        )

    if prob_requested or max_ece is not None:
        if calibration is None:
            flag = "--max-ece" if max_ece is not None else "--prob-field"
            reasons.append(f"{flag} requested but no valid scorer probabilities were provided")
        elif calibration["n"] / n < MIN_COVERAGE:
            flag = "--max-ece" if max_ece is not None else "--prob-field"
            reasons.append(
                f"{flag} requires valid probabilities on at least {int(MIN_COVERAGE * 100)}% of matched items "
                f"(got {calibration['n']}/{n})"
            )
        elif max_ece is not None and calibration["ece"] > max_ece + (0.0 if max_ece == 0.0 else 1e-12):
            ece_s, lim_s = _fmt_ece_pair(calibration["ece"], max_ece)
            reasons.append(f"calibration ECE {ece_s} exceeds --max-ece {lim_s}")

    passed = len(reasons) == 0
    if passed:
        if difference[0] > 0:
            reason = ("better than trivial: paired 95% intervals of Cohen's kappa, balanced accuracy over 1/K, "
                      "and agreement over the best constant scorer all lie above chance")
        else:
            reason = ("better than trivial: 95% intervals of Cohen's kappa (> 0) and balanced accuracy (> 1/K) "
                      "both lie above chance (skewed dataset; raw agreement interval vs constant includes <= 0)")
    else:
        reason = "; ".join(reasons)

    items = []
    for entry, h, s in zip(matched, humans, scorers):
        row = {
            "id": entry["id"],
            "human": h,
            "scorer": s,
            "disagreement": 0.0 if h == s else 1.0,
            "reason": entry.get("reason"),
        }
        if entry.get("prob") is not None:
            row["prob"] = entry["prob"]
        items.append(row)
    disagreements = sum(item["disagreement"] > 0 for item in items)
    metrics = {
        "agreement": agreement,
        "agreement_interval": acc_ci,
        "balanced_accuracy": bal_acc,
        "balanced_accuracy_interval": bal_ci,
        "macro_f1": macro_f1,
        "cohen_kappa": kappa,
        "cohen_kappa_interval": kappa_ci,
        "krippendorff_alpha": k_alpha,
        "baselines": baselines,
        "difference_vs_trivial": difference,
    }
    if calibration is not None:
        metrics["calibration"] = calibration
    summary = {
        "passed": passed,
        "better_than_trivial": better_than_trivial,
        "kind": "categorical",
        "n": n,
        "disagreements": disagreements,
        "seed": seed,
        "reason": reason,
        "metrics": metrics,
        "human_counts": dict(human_counts),
        "scorer_counts": dict(scorer_counts),
        "confusion": confusion,
        "per_class": per_cls,
        "collapsed_classes": collapsed,
        "class_coverage_failures": class_cov_failures,
        "unchecked": unchecked,
    }
    if reasons:
        summary["failure_reasons"] = reasons
    return items, summary


def _evaluate_ordinal(matched, seed, *, max_ece=None):
    all_bool_human = all(isinstance(m["human"], bool) for m in matched)
    for entry in matched:
        if not (all_bool_human or _finite_number(entry["human"])):
            raise SystemExit(f"item {entry['id']}: human label {entry['human']!r} is not a finite number for ordinal check")
        if not _finite_number(entry["scorer"]):
            raise SystemExit(f"item {entry['id']}: scorer value {entry['scorer']!r} is not a finite number for ordinal check")

    n = len(matched)
    # Preserve exact Python ints and Fractions (avoid float64 rounding above 2**53) for ranks, tau, and MAE.
    humans = [(1 if m["human"] else 0) if all_bool_human else (m["human"] if isinstance(m["human"], (int, Fraction)) else float(m["human"])) for m in matched]
    scorers = [m["scorer"] if isinstance(m["scorer"], (int, Fraction)) else float(m["scorer"]) for m in matched]
    rho = spearman(humans, scorers)
    tau = kendall_tau_b(humans, scorers)
    w_kappa = weighted_kappa(humans, scorers)
    k_alpha_ord = krippendorff_alpha_ordinal(humans, scorers)
    k_alpha_int = krippendorff_alpha_interval(humans, scorers)
    try:
        hf = [Fraction(h) for h in humans]
        sf = [Fraction(s) for s in scorers]
        mae = float(sum((abs(h - s) for h, s in zip(hf, sf)), Fraction(0)) / n)
        ordered = sorted(hf)
        mid = n // 2
        med_f = ordered[mid] if (n % 2) else (ordered[mid - 1] + ordered[mid]) / 2
        median_mae = float(sum((abs(h - med_f) for h in hf), Fraction(0)) / n)
    except OverflowError:
        raise SystemExit("Ordinal values overflow finite arithmetic when computing MAE") from None
    if not (math.isfinite(mae) and math.isfinite(median_mae)):
        raise SystemExit("Ordinal values overflow finite arithmetic when computing MAE")

    # Automatic calibration when human and scorer values are both on [0, 1] (probabilistic / normalized)
    calibration = None
    if all(0.0 <= h <= 1.0 for h in humans) and all(0.0 <= s <= 1.0 for s in scorers):
        calibration = calibration_metrics(humans, scorers)

    rng = random.Random(seed)
    rho_draws = []
    for _ in range(RESAMPLES):
        draw = [rng.randrange(n) for _ in range(n)]
        rho_draws.append(spearman([humans[i] for i in draw], [scorers[i] for i in draw]))
    rho_ci = report._interval(rho_draws)

    human_constant = len(set(humans)) < 2
    scorer_constant = len(set(scorers)) < 2
    better_than_trivial = (
        not human_constant and not scorer_constant and n >= MIN_ORDINAL_N and rho_ci[0] > 0 and tau > 0
    )

    reasons = []
    if human_constant:
        reasons.append("human labels are constant; cannot distinguish a scorer from a trivial constant")
    elif scorer_constant:
        reasons.append("no better than trivial: scorer outputs are constant")
    elif n < MIN_ORDINAL_N:
        reasons.append(f"fewer than {MIN_ORDINAL_N} items; cannot establish rank agreement above trivial")
    elif not better_than_trivial:
        if rho_ci[0] > 0 and tau <= 0:
            reasons.append(f"no better than trivial: Kendall tau-b ({tau:.3f}) does not lie above zero")
        else:
            reasons.append("no better than trivial: 95% interval of Spearman rho against a constant scorer does not lie above zero")

    if max_ece is not None:
        if calibration is None:
            reasons.append("--max-ece requires human and scorer values in [0, 1]")
        elif calibration["ece"] > max_ece + (0.0 if max_ece == 0.0 else 1e-12):
            ece_s, lim_s = _fmt_ece_pair(calibration["ece"], max_ece)
            reasons.append(f"calibration ECE {ece_s} exceeds --max-ece {lim_s}")

    passed = len(reasons) == 0
    reason = ("better than trivial: paired 95% interval of Spearman rho lies above zero (constant scorer = 0)"
              if passed else "; ".join(reasons))

    h_ranks = scorer_metrics.rank_average(humans)
    s_ranks = scorer_metrics.rank_average(scorers)
    span = max(n - 1, 1)
    items = []
    disagreements = 0
    for entry, h, s, hr, sr in zip(matched, humans, scorers, h_ranks, s_ranks):
        raw_gap = abs((hr - 1.0) / span - (sr - 1.0) / span)
        if raw_gap > 0:
            disagreements += 1
        items.append({
            "id": entry["id"],
            "human": h,
            "scorer": s,
            "disagreement": round(raw_gap, 6),
            "reason": entry.get("reason"),
        })
    metrics = {
        "spearman": rho,
        "spearman_interval": rho_ci,
        "kendall_tau_b": tau,
        "weighted_kappa": w_kappa,
        "krippendorff_alpha": k_alpha_ord,
        "krippendorff_alpha_interval": k_alpha_int,
        "mae": mae,
        "median_baseline_mae": median_mae,
        "trivial_spearman": 0.0,
    }
    if calibration is not None:
        metrics["calibration"] = calibration
    summary = {
        "passed": passed,
        "better_than_trivial": better_than_trivial,
        "kind": "ordinal",
        "n": n,
        "disagreements": disagreements,
        "seed": seed,
        "reason": reason,
        "metrics": metrics,
        "unchecked": [],
    }
    if reasons:
        summary["failure_reasons"] = reasons
    return items, summary


def _slice_key_map(item_ids, items_by_id, field):
    def _slice_tag(val):
        if val is None:
            return "none"
        if isinstance(val, bool):
            return "bool"
        if isinstance(val, (int, float)):
            return "num"
        return type(val).__name__

    def _slice_str(val):
        if isinstance(val, float) and math.isfinite(val) and val.is_integer():
            return str(int(val))
        if isinstance(val, (dict, list)):
            return json.dumps(val, sort_keys=True, ensure_ascii=False)
        return str(val)

    raw_by_str = collections.defaultdict(set)
    for iid in item_ids:
        raw_val = items_by_id.get(iid, {}).get(field)
        base = "<missing>" if raw_val is None else _slice_str(raw_val)
        raw_by_str[base].add(_slice_tag(raw_val))

    has_type_collision = any(len(tags) > 1 for tags in raw_by_str.values())
    key_for_id = {}
    for iid in item_ids:
        raw_val = items_by_id.get(iid, {}).get(field)
        if raw_val is None:
            key = "<missing>"
        elif has_type_collision:
            key = f"{_slice_tag(raw_val)}:{_slice_str(raw_val)}"
        else:
            key = _slice_str(raw_val)
        key_for_id[iid] = key
    return key_for_id


def _evaluate_slices(matched, items_by_id, slice_fields, resolved_kind, seed, *,
                     min_class_recall=None, max_ece=None, prob_requested=False,
                     all_human_ids=None, all_human_labels=None, allow_subset=False,
                     attempted_ids=None, attempted_count=None, total_human_count=None):
    results = {}
    failures = []
    unchecked = []
    min_n = MIN_CATEGORICAL_N if resolved_kind == "categorical" else MIN_ORDINAL_N
    matched_ids = [m["id"] for m in matched]
    enum_ids = list(dict.fromkeys(list(all_human_ids) + matched_ids)) if all_human_ids is not None else matched_ids

    for field in slice_fields:
        has_any = any(field in items_by_id.get(iid, {}) and items_by_id[iid][field] is not None for iid in enum_ids)
        if not has_any:
            sample_keys = sorted({k for iid in enum_ids for k in items_by_id.get(iid, {}) if k != "id"})
            raise SystemExit(f"--slice-by {field!r}: no item has field {field!r} "
                             f"(available: {', '.join(sample_keys[:12]) or 'none'})")

        key_for_id = _slice_key_map(enum_ids, items_by_id, field)
        expected_counts = collections.Counter(key_for_id[iid] for iid in enum_ids)
        expected_ids_by_val = collections.defaultdict(list)
        for iid in enum_ids:
            expected_ids_by_val[key_for_id[iid]].append(iid)
        groups = collections.defaultdict(list)
        for entry in matched:
            groups[key_for_id[entry["id"]]].append(entry)

        field_report = {}
        sized_slices = 0
        full_tested_slices = 0
        for val in sorted(expected_counts):
            sub = groups.get(val, [])
            expected_n = expected_counts[val]
            slice_cov = (len(sub) / expected_n) if expected_n else 1.0
            if not allow_subset:
                slice_attempted = expected_n
            elif attempted_ids is not None:
                slice_attempted = len(set(expected_ids_by_val[val]) & attempted_ids)
            elif attempted_count is not None and total_human_count is not None and attempted_count >= total_human_count:
                slice_attempted = expected_n
            else:
                slice_attempted = len(sub)
            att_cov = (len(sub) / slice_attempted) if slice_attempted else 1.0
            cov_fail = slice_attempted > 0 and att_cov < MIN_COVERAGE
            cov_label = "attempted items" if (allow_subset and attempted_ids is not None) else "human-labeled items"
            cov_note = (
                f"coverage incomplete: {len(sub)}/{slice_attempted} ({_fmt_pct_below(att_cov, MIN_COVERAGE)}) "
                f"{cov_label} scored (need at least {int(MIN_COVERAGE * 100)}%)"
                if cov_fail else None
            )
            if not sub:
                if cov_fail:
                    sized_slices += 1
                    full_tested_slices += 1
                    status, passed_v = "fail", False
                    note = cov_note
                    failures.append(f"subgroup slice {field}={val} failed: {note}")
                else:
                    status, passed_v = "missing", None
                    note = f"0/{expected_n} human-labeled items scored (subset mode)"
                    unchecked.append(f"subgroup slice {field}={val}: unchecked ({note})")
                field_report[val] = {
                    "n": 0, "expected_n": expected_n, "coverage": 0.0, "disagreements": 0,
                    "status": status, "passed": passed_v, "reason": note, "metrics": {},
                }
                continue

            sub_seed = _derived_seed(seed, field, val)
            slice_max_ece = max_ece if len(sub) >= MIN_SLICE_CAL_N else None
            if resolved_kind == "ordinal":
                _, sub_sum = _evaluate_ordinal(sub, sub_seed, max_ece=slice_max_ece)
                val_counts = collections.Counter(m["human"] for m in sub)
                single_class = len(val_counts) < 2
                non_modal = len(sub) - max(val_counts.values())
            else:
                slice_exp_counts = (
                    collections.Counter(
                        _normal_category(all_human_labels[iid])
                        for iid in expected_ids_by_val[val] if iid in all_human_labels
                    )
                    if all_human_labels is not None else None
                )
                slice_att_counts = (
                    collections.Counter(
                        _normal_category(all_human_labels[iid])
                        for iid in expected_ids_by_val[val] if iid in attempted_ids and iid in all_human_labels
                    )
                    if (allow_subset and attempted_ids is not None and all_human_labels is not None) else None
                )
                _, sub_sum = _evaluate_categorical(
                    sub, sub_seed, min_class_recall=min_class_recall, max_ece=slice_max_ece, prob_requested=prob_requested,
                    expected_human_counts=slice_exp_counts, allow_subset=allow_subset,
                    attempted_human_counts=slice_att_counts,
                )
                single_class = len(sub_sum["human_counts"]) < 2
                non_modal = len(sub) - max(sub_sum["human_counts"].values())

            if max_ece is not None and len(sub) < MIN_SLICE_CAL_N:
                unchecked.append(
                    f"subgroup slice {field}={val}: calibration ECE unchecked on small slice (n={len(sub)} < {MIN_SLICE_CAL_N})"
                )
            for inner_u in sub_sum.get("unchecked", ()):
                unchecked.append(f"subgroup slice {field}={val}: {inner_u}")

            if cov_fail:
                sized_slices += 1
                full_tested_slices += 1
                status = "fail"
                note = cov_note if sub_sum["passed"] else f"{cov_note}; {sub_sum['reason']}"
                failures.append(f"subgroup slice {field}={val} failed: {note}")
            elif len(sub) < min_n:
                status = "insufficient"
                note = f"only {len(sub)} items (need {min_n} to gate)"
                unchecked.append(f"subgroup slice {field}={val}: unchecked ({note})")
            elif single_class or non_modal < (MIN_SLICE_MINORITY if resolved_kind == "categorical" else MIN_ORDINAL_SLICE_NON_MODAL):
                sized_slices += 1
                min_non_modal = MIN_SLICE_MINORITY if resolved_kind == "categorical" else MIN_ORDINAL_SLICE_NON_MODAL
                # Skewed slices with too few non-majority items cannot pass a 95% bootstrap
                # even for a 100% oracle because P(all-majority draw) > 2.5%. Gate collapse, chance-level
                # performance, per-class coverage/recall, and calibration; mark non-failing slices unchecked.
                sub_reasons = []
                if resolved_kind == "categorical":
                    recall_floor = min_class_recall if min_class_recall is not None else 0.5
                    if sub_sum["metrics"]["agreement"] < recall_floor:
                        agg_s, flr_s = _fmt_threshold_pair(sub_sum["metrics"]["agreement"], recall_floor, min_digits=2)
                        sub_reasons.append(
                            f"collapsed on skewed/single-class slice ({agg_s} < {flr_s})"
                        )
                    if sub_sum.get("class_coverage_failures"):
                        sub_reasons.extend(sub_sum["class_coverage_failures"])
                    if sub_sum.get("collapsed_classes"):
                        sub_reasons.append(f"per-class recall collapse: {', '.join(sub_sum['collapsed_classes'])}")
                    if not single_class and non_modal >= 3:
                        chance_bal = 1.0 / len(sub_sum["human_counts"])
                        if sub_sum["metrics"]["cohen_kappa"] <= 0.0 or sub_sum["metrics"]["balanced_accuracy"] <= chance_bal:
                            sub_reasons.append(
                                f"at or below chance on skewed slice (kappa={sub_sum['metrics']['cohen_kappa']:.3f}, "
                                f"balanced_accuracy={sub_sum['metrics']['balanced_accuracy']:.3f})"
                            )
                else:
                    if not single_class and non_modal >= 3 and sub_sum["metrics"]["spearman"] <= 0.0:
                        sub_reasons.append(
                            f"non-positive rank correlation on skewed slice (Spearman={sub_sum['metrics']['spearman']:.3f})"
                        )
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
                    status = "fail"
                    note = "; ".join(sub_reasons)
                    failures.append(f"subgroup slice {field}={val} failed: {note}")
                elif single_class:
                    status = "single_class"
                    note = "single human class in slice; cannot separate from constant"
                    unchecked.append(f"subgroup slice {field}={val}: unchecked (single human class; collapse check only)")
                else:
                    status = "underpowered"
                    note = f"only {non_modal} non-majority items (need {min_non_modal} for bootstrap); no collapse detected"
                    unchecked.append(f"subgroup slice {field}={val}: unchecked (underpowered, {non_modal} non-majority items)")
            elif sub_sum["passed"]:
                sized_slices += 1
                full_tested_slices += 1
                status = "pass"
                note = sub_sum["reason"]
            else:
                sized_slices += 1
                full_tested_slices += 1
                status = "fail"
                note = sub_sum["reason"]
                failures.append(f"subgroup slice {field}={val} failed (n={len(sub)}): {note}")

            compact_metrics = (
                {
                    "agreement": sub_sum["metrics"]["agreement"],
                    "balanced_accuracy": sub_sum["metrics"]["balanced_accuracy"],
                    "cohen_kappa": sub_sum["metrics"]["cohen_kappa"],
                    "cohen_kappa_interval": sub_sum["metrics"]["cohen_kappa_interval"],
                    "krippendorff_alpha": sub_sum["metrics"]["krippendorff_alpha"],
                    "difference_vs_trivial": sub_sum["metrics"]["difference_vs_trivial"],
                }
                if resolved_kind == "categorical"
                else {
                    "spearman": sub_sum["metrics"]["spearman"],
                    "spearman_interval": sub_sum["metrics"]["spearman_interval"],
                    "kendall_tau_b": sub_sum["metrics"]["kendall_tau_b"],
                    "weighted_kappa": sub_sum["metrics"]["weighted_kappa"],
                }
            )
            if "calibration" in sub_sum["metrics"]:
                compact_metrics["calibration"] = {
                    "n": sub_sum["metrics"]["calibration"]["n"],
                    "ece": sub_sum["metrics"]["calibration"]["ece"],
                    "brier": sub_sum["metrics"]["calibration"]["brier"],
                }
            entry_report = {
                "n": len(sub),
                "expected_n": expected_n,
                "coverage": round(slice_cov, 4),
                "disagreements": sub_sum["disagreements"],
                "status": status,
                "passed": True if status == "pass" else (False if status == "fail" else None),
                "reason": note,
                "metrics": compact_metrics,
            }
            if resolved_kind == "categorical" and sub_sum.get("collapsed_classes"):
                entry_report["collapsed_classes"] = sub_sum["collapsed_classes"]
            field_report[val] = entry_report
        if sized_slices == 0:
            failures.append(f"subgroup slice {field}: no slice has at least {min_n} items to test")
        elif full_tested_slices == 0:
            failures.append(
                f"subgroup slice {field}: no slice had enough class diversity and sample size for full agreement testing"
            )
        results[field] = field_report
    return results, failures, unchecked


def _evaluate_swap(matched, swap_scores, seed, *, swap_mode="auto", max_flip_rate=DEFAULT_MAX_FLIP_RATE, min_class_recall=None):
    paired = []
    missing_swap = 0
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
    human_pair = human_pairs[0] if human_pairs else None
    scorer_pair = scorer_pairs[0] if scorer_pairs else None
    overlap_pairs = scorer_metrics.overlapping_position_pairs(all_scorer_labels)
    overlap_pair = overlap_pairs[0] if overlap_pairs else None
    overlap_extends_human = bool(human_pairs) and len(overlap_pairs) > len(human_pairs) and set(human_pairs) <= set(overlap_pairs)

    unexpected_tokens = []
    human_allowed = set(all_human_labels)
    mirror_pairs = []
    if swap_mode == "position":
        scorer_non_ties = {t for t in all_scorer_labels if t not in scorer_metrics.TIE_LABELS}
        human_zo_pairs = scorer_metrics.detect_position_pairs(all_human_labels, allow_zero_one=True)
        if len(scorer_non_ties) <= 1 and (human_pairs or human_zo_pairs):
            mirror_pairs = human_pairs or human_zo_pairs
        else:
            mirror_pairs = (
                scorer_pairs
                or (overlap_pairs if overlap_extends_human else human_pairs)
                or overlap_pairs
                or scorer_metrics.detect_position_pairs(all_scorer_labels, allow_zero_one=True)
                or human_zo_pairs
            )
        pair = mirror_pairs[0] if mirror_pairs else None
        if pair is None:
            raise SystemExit(f"--swap-mode position expects position labels such as A/B, 1/2, 0/1, left/right, or first/second "
                             f"(found: {sorted(set(all_scorer_labels))[:8]})")
        resolved_mode = "position"
        allowed = {t for p in mirror_pairs for t in p} | scorer_metrics.TIE_LABELS | human_allowed
        unexpected_tokens = sorted({tok for tok in all_scorer_labels if tok not in allowed})
    elif swap_mode == "canonical":
        resolved_mode, pair = "canonical", None
    else:
        all_swap_toks = set(all_scorer_labels) | human_allowed
        non_tie_toks = all_swap_toks - scorer_metrics.TIE_LABELS
        human_multiclass = (
            ({"a", "b", "c"} <= human_allowed or {"1", "2", "3"} <= human_allowed)
            and len(human_allowed - scorer_metrics.TIE_LABELS) >= 4
        )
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
        elif scorer_pairs:
            resolved_mode, mirror_pairs, pair = "position", scorer_pairs, scorer_pairs[0]
        elif overlap_extends_human:
            resolved_mode, mirror_pairs, pair = "position", overlap_pairs, overlap_pairs[0]
            allowed = {t for p in mirror_pairs for t in p} | scorer_metrics.TIE_LABELS | human_allowed
            unexpected_tokens = sorted({tok for tok in all_scorer_labels if tok not in allowed})
        elif human_pairs:
            resolved_mode, mirror_pairs, pair = "position", human_pairs, human_pairs[0]
            allowed = {t for p in mirror_pairs for t in p} | scorer_metrics.TIE_LABELS | human_allowed
            unexpected_tokens = sorted({tok for tok in all_scorer_labels if tok not in allowed})
        elif overlap_pairs:
            resolved_mode, mirror_pairs, pair = "position", overlap_pairs, overlap_pairs[0]
            allowed = {t for p in mirror_pairs for t in p} | scorer_metrics.TIE_LABELS | human_allowed
            unexpected_tokens = sorted({tok for tok in all_scorer_labels if tok not in allowed})
        else:
            zo_pair = scorer_metrics.detect_position_pair(all_scorer_labels, allow_zero_one=True) or scorer_metrics.detect_position_pair(all_human_labels, allow_zero_one=True)
            if zo_pair is not None:
                raise SystemExit(
                    f"Ambiguous --swap labels {sorted(all_swap_toks)[:6]} under --swap-mode auto: "
                    "pass --swap-mode position (if 0/1 are slot positions) or --swap-mode canonical (if labels are content/binary classes)"
                )
            resolved_mode, pair = "canonical", None

    n = len(paired)
    humans = all_human_labels
    fwds = _align_bool_binary(humans, [f for _, _, f, _ in paired])
    swps_raw = _align_bool_binary(humans, [s for _, _, _, s in paired])
    # Align mirror pairs into the same bool/0-1 vocabulary as fwds/swps_raw before unswapping and computing position bias.
    if mirror_pairs:
        mirror_pairs = [tuple(_align_bool_binary(humans, list(p))) for p in mirror_pairs]
        pair = mirror_pairs[0]
    def _unswap_multi(lbl):
        for mp in mirror_pairs:
            res = scorer_metrics.unswap_label(lbl, mp)
            if res != lbl:
                return res
        return lbl
    swps_canon = [_unswap_multi(s) for s in swps_raw] if mirror_pairs else list(swps_raw)

    flips = [1.0 if f != sc else 0.0 for f, sc in zip(fwds, swps_canon)]
    fwd_hits = [1.0 if f == h else 0.0 for h, f in zip(humans, fwds)]
    swp_hits = [1.0 if sc == h else 0.0 for h, sc in zip(humans, swps_canon)]
    both_hits = [1.0 if (f == h and sc == h) else 0.0 for h, f, sc in zip(humans, fwds, swps_canon)]

    flip_rate = sum(flips) / n
    fwd_acc = sum(fwd_hits) / n
    swp_acc = sum(swp_hits) / n
    consistent_acc = sum(both_hits) / n
    acc_shift = fwd_acc - swp_acc

    bias_items = None
    pos_bias = None
    pos_bias_p = None
    first_pick_rate = None
    second_pick_rate = None
    if mirror_pairs:
        first_toks = {p[0] for p in mirror_pairs}
        second_toks = {p[1] for p in mirror_pairs}
        bias_items = [
            0.5 * ((f in first_toks) + (s in first_toks)) - 0.5 * ((f in second_toks) + (s in second_toks))
            for f, s in zip(fwds, swps_raw)
        ]
        pos_bias = sum(bias_items) / n
        pos_count = sum(b > 0 for b in bias_items)
        neg_count = sum(b < 0 for b in bias_items)
        pos_bias_p = scorer_metrics.two_sided_sign_test_p(pos_count, neg_count)
        first_pick_rate = sum((f in first_toks) + (s in first_toks) for f, s in zip(fwds, swps_raw)) / (2 * n)
        second_pick_rate = sum((f in second_toks) + (s in second_toks) for f, s in zip(fwds, swps_raw)) / (2 * n)

    rng = random.Random(_derived_seed(seed, "swap"))
    flip_draws, shift_draws, cons_draws, bias_draws = [], [], [], []
    for _ in range(RESAMPLES):
        draw = [rng.randrange(n) for _ in range(n)]
        flip_draws.append(sum(flips[i] for i in draw) / n)
        shift_draws.append(sum(fwd_hits[i] - swp_hits[i] for i in draw) / n)
        cons_draws.append(sum(both_hits[i] for i in draw) / n)
        if bias_items is not None:
            bias_draws.append(sum(bias_items[i] for i in draw) / n)

    flip_ci = report._interval(flip_draws)
    shift_ci = report._interval(shift_draws)
    cons_ci = report._interval(cons_draws)
    bias_ci = report._interval(bias_draws) if bias_items is not None else None

    swapped_matched = [{"id": entry["id"], "human": h, "scorer": sc, "reason": None}
                       for (entry, h, _, _), sc in zip(paired, swps_canon)]
    expected_swap_counts = collections.Counter(_normal_category(m["human"]) for m in matched)
    _, swapped_eval = _evaluate_categorical(
        swapped_matched, _derived_seed(seed, "swap_eval"),
        min_class_recall=min_class_recall, expected_human_counts=expected_swap_counts, allow_subset=False,
    )

    failures = []
    unchecked = [f"swap: {u}" for u in swapped_eval.get("unchecked", ())]
    if resolved_mode == "canonical":
        unchecked.append(
            "position_bias: unchecked (canonical swap mode — labels were not recognized as position slots; "
            "pass --swap-mode position if they are)"
        )
        if n >= MIN_CATEGORICAL_N and fwds == swps_raw:
            unchecked.append(
                "order-swap outputs are 100% identical to forward outputs in canonical mode; "
                "confirm the swap file was run with swapped presentation order"
            )
    unexpected_item_count = 0
    if unexpected_tokens:
        allowed = {t for p in mirror_pairs for t in p} | scorer_metrics.TIE_LABELS | human_allowed
        unexpected_item_count = sum((f not in allowed or s not in allowed) for f, s in zip(fwds, swps_raw))
        if unexpected_item_count / n >= MAX_OOV_SWAP_RATE:
            failures.append(
                f"unexpected non-position scorer outputs on {unexpected_item_count}/{n} paired items: {unexpected_tokens[:6]}"
            )
    swap_coverage = n / len(matched)
    if swap_coverage < MIN_COVERAGE:
        failures.append(
            f"order-swap coverage incomplete: {n}/{len(matched)} ({_fmt_pct_below(swap_coverage, MIN_COVERAGE)}) matched items paired "
            f"(need at least {int(MIN_COVERAGE * 100)}%)"
        )
    if n < MIN_CATEGORICAL_N:
        failures.append(f"order-swap check has only {n} paired items (need at least {MIN_CATEGORICAL_N})")
    else:
        if (bias_ci is not None and abs(pos_bias) >= MIN_POSITION_BIAS
                and (bias_ci[0] > 0.0 or bias_ci[1] < 0.0) and pos_bias_p < 0.05):
            side = pair[0] if pos_bias > 0 else pair[1]
            failures.append(
                f"position bias detected toward slot {side!r}: signed bias {pos_bias:+.3f} "
                f"(95% CI {bias_ci[0]:+.3f} to {bias_ci[1]:+.3f}, sign-test p={pos_bias_p:.4f})"
            )
        if flip_rate > max_flip_rate:
            flip_s, lim_s = _fmt_threshold_pair(flip_rate, max_flip_rate, min_digits=3)
            failures.append(
                f"order-swap flip rate {flip_s} (95% CI {flip_ci[0]:.3f} to {flip_ci[1]:.3f}) "
                f"exceeds limit {lim_s}"
            )
        if not swapped_eval["passed"]:
            failures.append(f"swapped-order evaluation failed: {swapped_eval['reason']}")

    by_id = {
        entry["id"]: {"swap_raw": s_raw, "swap_canon": s_can, "flipped": bool(fl)}
        for (entry, _, _, _), s_raw, s_can, fl in zip(paired, swps_raw, swps_canon, flips)
    }
    swap_summary = {
        "passed": len(failures) == 0,
        "mode": resolved_mode,
        "position_pair": list(pair) if pair else None,
        "n_paired": n,
        "missing_swap": missing_swap,
        "coverage": round(swap_coverage, 4),
        "unexpected_tokens": unexpected_tokens,
        "unexpected_items": unexpected_item_count,
        "flips": int(sum(flips)),
        "flip_rate": flip_rate,
        "flip_rate_interval": flip_ci,
        "max_flip_rate": max_flip_rate,
        "forward_agreement": fwd_acc,
        "swapped_agreement": swp_acc,
        "accuracy_shift": acc_shift,
        "accuracy_shift_interval": shift_ci,
        "consistent_agreement": consistent_acc,
        "consistent_agreement_interval": cons_ci,
        "position_bias": pos_bias,
        "position_bias_interval": bias_ci,
        "position_bias_p": pos_bias_p,
        "first_position_rate": first_pick_rate,
        "second_position_rate": second_pick_rate,
        "swapped_passed": swapped_eval["passed"],
        "swapped_cohen_kappa": swapped_eval["metrics"]["cohen_kappa"],
        "reasons": failures,
    }
    return swap_summary, failures, by_id, unchecked


def outputs(path, items):
    """Write outputs.jsonl for `modellab look`."""
    path = Path(path)
    lines = []
    for item in items:
        row = {
            "id": item["id"],
            "human_label": float(item["human"]) if isinstance(item["human"], Fraction) else item["human"],
            "scorer_value": float(item["scorer"]) if isinstance(item["scorer"], Fraction) else item["scorer"],
            "scorer_disagreement": item.get("sheet_disagreement", item["disagreement"]),
        }
        if item.get("reason") is not None:
            row["scorer_reason"] = item["reason"]
        if item.get("prob") is not None:
            row[PROB_FIELD] = item["prob"]
        if "swap_value" in item:
            row["swap_value"] = item["swap_value"]
            row["order_flip"] = item["order_flip"]
        lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    path.write_text("".join(lines), encoding="utf-8", errors="replace")
    return path


def write(folder, meta, summary, events, sheets):
    """Write report.md and machine-readable verdict.json into folder."""
    folder = Path(folder)
    norm_sheets = [(entry[0], entry[1], entry[2] if len(entry) > 2 else True) for entry in sheets]
    verdict_data = {
        "passed": summary["passed"],
        "better_than_trivial": summary["better_than_trivial"],
        "kind": summary["kind"],
        "n": summary["n"],
        "disagreements": summary["disagreements"],
        "seed": summary["seed"],
        "human_source": meta["human_source"],
        "scorer_source": meta["scorer_source"],
        "set": meta["set"],
        "reason": summary["reason"],
        "unchecked": summary.get("unchecked", []),
        "metrics": summary["metrics"],
        "sheets": {name: f"{name}/sheets.md" for name, _, _ in norm_sheets},
        "events": events,
    }
    if meta.get("swap_source"):
        verdict_data["swap_source"] = meta["swap_source"]
    for key in ("attempted", "coverage", "subset_mode", "total_human_items", "epoch_coverage",
                "swap_epoch_coverage", "failure_reasons", "human_counts", "scorer_counts", "confusion",
                "per_class", "collapsed_classes", "slices", "swap"):
        if key in summary:
            verdict_data[key] = summary[key]
    (folder / "verdict.json").write_text(
        json.dumps(verdict_data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8", errors="replace",
    )

    fmt = lambda v: f"{v:.3f}"
    if summary["passed"]:
        verdict_line = "**PASS — better than trivial**"
    elif not summary["better_than_trivial"]:
        verdict_line = "**SCORER FAILED — no better than trivial**: do not let this scorer select training data"
    else:
        verdict_line = "**SCORER FAILED — diagnostic gate failed**: do not let this scorer select training data"

    lines = [
        f"# Scorer check: {meta['scorer_source']} vs {meta['human_source']}",
        "",
        f"- Verdict: {verdict_line}",
        f"- Reason: {summary['reason']}",
        f"- Gold set: `{meta['set']}`",
        f"- Mode: {summary['kind']}",
        f"- Items compared: {summary['n']} ({summary['disagreements']} with disagreement)",
    ]
    if "attempted" in summary and "coverage" in summary:
        cov_line = f"- Coverage: {summary['n']}/{summary['attempted']} ({summary['coverage'] * 100:.1f}%)"
        if summary.get("subset_mode") and "total_human_items" in summary:
            cov_line += f" — subset mode (--allow-subset; {summary['total_human_items']} total human-labeled items)"
        lines.append(cov_line)
    if "epoch_coverage" in summary:
        lines.append(f"- Epoch coverage: {summary['epoch_coverage'] * 100:.1f}%")
    if meta.get("swap_source"):
        lines.append(f"- Swap source: `{meta['swap_source']}`")
    lines += [
        f"- Made: {datetime.datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Look first",
        "",
    ]
    if norm_sheets:
        for name, how, has_images in norm_sheets:
            tail = f"see `{name}/sheets.md` and its sheets." if has_images else f"see `{name}/sheets.md`."
            lines.append(f"- `{name}/`: {how}; {tail}")
    else:
        lines.append("- No sheets rendered.")
    if summary["disagreements"] == 0:
        if summary["kind"] == "ordinal":
            lines.append("- No rank-order disagreements found between human labels and scorer outputs "
                         "(ordinal disagreement tracks rank order; check MAE for scale shift).")
        elif summary.get("swap", {}).get("flips", 0) > 0:
            lines.append("- No forward human-vs-scorer disagreements found (`disagreements/` sheet shows order-swap flips).")
        else:
            lines.append("- No disagreements found between human labels and scorer outputs.")

    lines += ["", "## Numbers", ""]
    metrics = summary["metrics"]
    if summary["kind"] == "categorical":
        low, high = metrics["agreement_interval"]
        k_low, k_high = metrics["cohen_kappa_interval"]
        b_low, b_high = metrics["balanced_accuracy_interval"]
        d_low, d_high = metrics["difference_vs_trivial"]
        lines += [
            f"- Exact agreement: {fmt(metrics['agreement'])} (95% interval {fmt(low)} to {fmt(high)}, "
            f"{summary['n']} items, bootstrap seed {summary['seed']})",
            f"- Balanced accuracy: {fmt(metrics['balanced_accuracy'])} (95% interval {fmt(b_low)} to {fmt(b_high)}); "
            f"macro F1: {fmt(metrics['macro_f1'])}",
            f"- Cohen's kappa: {fmt(metrics['cohen_kappa'])} (95% interval {fmt(k_low)} to {fmt(k_high)}); "
            f"Krippendorff's alpha (nominal): {fmt(metrics['krippendorff_alpha'])}",
            "- Trivial constant-scorer accuracy: "
            + ", ".join(f'"{k}" {fmt(v)}' for k, v in metrics["baselines"].items()),
            f"- Against best constant scorer: paired 95% interval {d_low:+.3f} to {d_high:+.3f}",
            f"- Human labels: {report._counts(summary['human_counts'])}",
            f"- Scorer outputs: {report._counts(summary['scorer_counts'])}",
        ]
        if summary.get("per_class"):
            lines += ["", "### Per-class recall and confusion", "",
                      "| Class | Support | Predicted | Recall | Precision | F1 |",
                      "|---|---:|---:|---:|---:|---:|"]
            for cls, stats in summary["per_class"].items():
                flag = " (collapsed)" if cls in summary.get("collapsed_classes", []) else ""
                lines.append(
                    f"| `{cls}`{flag} | {stats['support']} | {stats['predicted']} | "
                    f"{fmt(stats['recall'])} | {fmt(stats['precision'])} | {fmt(stats['f1'])} |"
                )
    else:
        r_low, r_high = metrics["spearman_interval"]
        lines += [
            f"- Spearman rho: {fmt(metrics['spearman'])} (95% interval {fmt(r_low)} to {fmt(r_high)}, "
            f"{summary['n']} items, bootstrap seed {summary['seed']}; constant scorer = 0.000)",
            f"- Kendall tau-b: {fmt(metrics['kendall_tau_b'])}",
            f"- Quadratic weighted kappa: {fmt(metrics['weighted_kappa'])}; "
            f"Krippendorff's alpha (ordinal): {fmt(metrics['krippendorff_alpha'])}, "
            f"(interval): {fmt(metrics['krippendorff_alpha_interval'])}",
            f"- Mean absolute error: {fmt(metrics['mae'])} (constant-median baseline MAE {fmt(metrics['median_baseline_mae'])}; comparable only on matching scales)",
        ]

    if cal := metrics.get("calibration"):
        bss = f"{cal['brier_skill']:+.3f}" if cal["brier_skill"] is not None else "n/a"
        lines += [
            "",
            "### Calibration",
            "",
            f"- Items with probabilities: {cal['n']}/{summary['n']}",
            f"- ECE ({cal['n_bins']} bins): {fmt(cal['ece'])} (MCE {fmt(cal['mce'])}, overconfidence {cal['overconfidence']:+.3f})",
            f"- Brier score: {fmt(cal['brier'])} (constant base-rate Brier {fmt(cal['baseline_brier'])}, skill {bss})",
        ]

    if swap := summary.get("swap"):
        f_lo, f_hi = swap["flip_rate_interval"]
        c_lo, c_hi = swap["consistent_agreement_interval"]
        s_lo, s_hi = swap["accuracy_shift_interval"]
        flip_s, lim_s = (
            _fmt_threshold_pair(swap["flip_rate"], swap["max_flip_rate"], min_digits=3)
            if swap["flip_rate"] > swap["max_flip_rate"]
            else (fmt(swap["flip_rate"]), fmt(swap["max_flip_rate"]))
        )
        lines += [
            "",
            "### Order-swap and position bias",
            "",
            f"- Verdict: {'PASS' if swap['passed'] else 'FAIL'} ({swap['n_paired']} paired items, "
            f"{swap['missing_swap']} missing from swap, mode: {swap['mode']})",
            f"- Flip rate: {flip_s} ({swap['flips']}/{swap['n_paired']}, 95% CI {fmt(f_lo)} to {fmt(f_hi)}; limit {lim_s})",
            f"- Order-consistent agreement: {fmt(swap['consistent_agreement'])} (95% CI {fmt(c_lo)} to {fmt(c_hi)})",
            f"- Forward vs swapped agreement: {fmt(swap['forward_agreement'])} vs {fmt(swap['swapped_agreement'])} "
            f"(shift {swap['accuracy_shift']:+.3f}, 95% CI {s_lo:+.3f} to {s_hi:+.3f})",
        ]
        if swap.get("unexpected_tokens"):
            lines.append(
                f"- Unexpected non-position outputs: {swap['unexpected_items']}/{swap['n_paired']} items "
                f"({', '.join(swap['unexpected_tokens'][:6])})"
            )
        if swap["position_bias"] is not None:
            b_lo, b_hi = swap["position_bias_interval"]
            p0, p1 = swap["position_pair"]
            p_txt = f", sign-test p={swap['position_bias_p']:.4f}" if swap.get("position_bias_p") is not None else ""
            lines.append(
                f"- Signed position bias ({p0} vs {p1}): {swap['position_bias']:+.3f} "
                f"(95% CI {b_lo:+.3f} to {b_hi:+.3f}{p_txt}; pick rates {p0}={fmt(swap['first_position_rate'])}, {p1}={fmt(swap['second_position_rate'])})"
            )
        else:
            lines.append("- Position bias: unchecked (canonical mode; pass `--swap-mode position` for position-slot labels)")

    if slices := summary.get("slices"):
        esc = lambda text: str(text).replace("|", "\\|").replace("\n", " ")
        lines += ["", "### Subgroup slices", ""]
        for field, groups in slices.items():
            lines += [f"#### `{esc(field)}`", "",
                      "| Slice | n | Status | Metric | Note |",
                      "|---|---:|---|---|---|"]
            for val, info in groups.items():
                m = info["metrics"]
                if not m:
                    score_txt = "n/a"
                else:
                    score_txt = (f"acc={fmt(m['agreement'])}, κ={fmt(m['cohen_kappa'])}"
                                 if summary["kind"] == "categorical"
                                 else f"ρ={fmt(m['spearman'])}, τ={fmt(m['kendall_tau_b'])}")
                lines.append(f"| `{esc(val)}` | {info['n']} | {info['status']} | {score_txt} | {esc(info['reason'])} |")
            lines.append("")

    if summary.get("unchecked"):
        lines += ["", "### Unchecked", ""]
        for note in summary["unchecked"]:
            lines.append(f"- {note}")

    if summary["n"] < FEW:
        lines.append(f"- With fewer than {FEW} items the bootstrap interval is rough; read the sheets.")
    if events:
        counts = collections.Counter(event["status"] for event in events)
        lines.append("- Omitted / noted items: " + ", ".join(f"{status}: {count}" for status, count in sorted(counts.items())))
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", errors="replace")
    return verdict_data
