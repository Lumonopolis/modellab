"""Constants, scalar/JSON/category helpers, and human/JSONL loaders for `modellab scorer check`."""

import collections
from fractions import Fraction
import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path

from . import gold, report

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
MAX_JSON_DEPTH = 100

_INT_DECIMAL_RE = re.compile(r"^[+-]?\d+\.0+$")
_INT_STR_RE = re.compile(r"[+-]?\d+")
_VALID_INSPECT_STR_GRADES = frozenset({
    "c", "i", "p", "n",
    "correct", "incorrect", "partial", "noanswer",
    "true", "false", "yes", "no",
})


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _parse_num_str(val, *, allow_fraction=True):
    if isinstance(val, bool) or val is None:
        return None
    if allow_fraction and _finite_number(val):
        return val
    if not allow_fraction and isinstance(val, (int, float)):
        return val if math.isfinite(val) else None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            fv = float(s)
            return (int(s) if _INT_STR_RE.fullmatch(s) else fv) if math.isfinite(fv) else None
        except ValueError:
            return None
    return None


def _no_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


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
            stack.extend((item, nxt) for item in obj)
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
    return fval if (Fraction(fval) == mean_f or abs(mean_f) < (1 << 52)) else mean_f


def _integer_like(value):
    return (isinstance(value, int) and not isinstance(value, bool)) or (
        isinstance(value, Fraction) and value.denominator == 1
    ) or (isinstance(value, float) and math.isfinite(value) and value.is_integer())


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
    return _strip_int_decimal(unicodedata.normalize("NFC", str(value)).strip())


def _normal_category(value):
    cur = _raw_category_key(value).lower()
    if not cur:
        return ""
    while True:
        nxt = cur
        if len(nxt) >= 2 and nxt[0] == nxt[-1] and nxt[0] in ("'", '"'):
            nxt = nxt[1:-1].strip()
        stripped = nxt.rstrip(".!?,;:").strip()
        nxt = _strip_int_decimal(stripped if stripped else nxt)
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
        if (not isinstance(record, dict) or not isinstance(record.get("item"), str)
                or not isinstance(record.get("labeller"), str) or not isinstance(record.get("revision"), int)
                or isinstance(record.get("revision"), bool) or record["revision"] < 1
                or not valid_skip or not valid_answers):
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
    explicit, target = None, spec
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
            if any(qid in r.get("answers", {}) for r in records if not r.get("skip")):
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
            if target not in item or item[target] is None or (isinstance(item[target], str) and not item[target].strip()):
                events.append({"id": item["id"], "status": "missing_human"})
                continue
            val = item[target]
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
        if collisions := {k: v for k, v in norm_opts.items() if len(v) > 1}:
            detail = ", ".join(f"{v} -> {k!r}" for k, v in sorted(collisions.items()))
            raise SystemExit(
                f"Question {qid!r} has options that collide under categorical normalization ({detail}); "
                "use distinct option labels before running scorer check"
            )

    hinted_kind = "categorical" if qkind == "choice" else "ordinal"
    if records is None:
        records = _validated_labels(files / "labels.jsonl")
    known_ids = {item["id"] for item in items}
    by_item = collections.defaultdict(list)
    bad_by_item = collections.defaultdict(list)
    for (item_id, who), record in sorted(gold.latest(records).items()):
        if labeller is not None and who != labeller:
            continue
        if item_id not in known_ids:
            events.append({"id": item_id, "status": "invalid_human", "reason": f"{who}: label for unknown item {item_id!r}"})
            continue
        if record.get("skip"):
            continue
        answers = record.get("answers", {})
        is_asked = gold.asked(question, answers, pane or None)
        need_req = is_asked and question.get("required")
        if qid not in answers:
            if need_req:
                bad_by_item[item_id].append(f"{who}=<missing> (required)")
            continue
        value = answers[qid]
        if pane:
            if value is None:
                if need_req:
                    bad_by_item[item_id].append(f"{who}=None (required)")
                continue
            if not isinstance(value, dict):
                bad_by_item[item_id].append(f"{who}={value!r} (expected per-pane dict)")
                continue
            if pane not in value or value[pane] is None:
                if need_req:
                    bad_by_item[item_id].append(f"{who}=None (required for pane {pane!r})")
                continue
            value = value[pane]
        elif value is None:
            if need_req:
                bad_by_item[item_id].append(f"{who}=None (required)")
            continue
        if not is_asked:
            bad_by_item[item_id].append(f"{who}={value!r} (not asked given earlier answers)")
            continue
        by_item[item_id].append((who, value))

    found = {}
    effective_kind = requested_kind if requested_kind in ("categorical", "ordinal") else hinted_kind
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
        if effective_kind == "ordinal":
            if question["kind"] == "choice":
                values = [_parse_num_str(val) for val in values]
            if not all(_finite_number(val) for val in values):
                events.append({"id": item_id, "status": "invalid_human"})
                continue
            found[item_id] = _exact_mean(values)
        else:
            if any(isinstance(val, (dict, list)) or (isinstance(val, float) and not math.isfinite(val)) for val in values):
                events.append({"id": item_id, "status": "invalid_human"})
                continue
            top_label, top_count = collections.Counter(_normal_category(val) for val in values).most_common(1)[0]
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
    return (found, probs, src, events) if prob_field is not None else (found, src, events)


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
    keys_txt = ", ".join(sorted(all_keys)) or "none"
    if prob_field is not None:
        if prob_field == "id":
            raise SystemExit("--prob-field cannot be 'id'")
        if prob_field not in all_keys:
            raise SystemExit(f"{path}: no row has probability field {prob_field!r} (found: {keys_txt})")
    excluded = ({prob_field} if prob_field else set()) | ({reason_field} if reason_field else set()) | set(ignore_fields)
    candidate_keys = all_keys - excluded
    if field is None:
        if "score" in candidate_keys:
            field = "score"
        elif "answer" in candidate_keys:
            field = "answer"
        else:
            non_reason = sorted(all_keys - (set(REASON_FIELDS) | excluded))
            if len(non_reason) == 1:
                field = non_reason[0]
            else:
                raise SystemExit(f"{path}: pass --field NAME to select the scorer column (found: {keys_txt})")
    else:
        if field == "id":
            raise SystemExit("--field cannot be 'id'")
        if prob_field is not None and field == prob_field:
            raise SystemExit("--field and --prob-field must name different columns")
        if field not in all_keys:
            raise SystemExit(f"{path}: no row has field {field!r} (found: {keys_txt})")
    if reason_field is not None and reason_field not in all_keys:
        raise SystemExit(f"{path}: no row has reason field {reason_field!r} (found: {keys_txt})")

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
            p = row.get(prob_field)
            if p is None:
                events.append({"id": item_id, "status": "missing_prob"})
            elif isinstance(p, float) and math.isnan(p):
                events.append({"id": item_id, "status": "invalid_prob"})
            elif not _finite_number(p) or not (0.0 <= float(p) <= 1.0):
                raise SystemExit(f"{path}:{line_no}: item {item_id!r} has invalid probability {p!r} in {prob_field!r} (must be in [0, 1])")
            else:
                probs[item_id] = float(p)
        if reason_field:
            raw_reason = row.get(reason_field)
            reason = None if raw_reason is None else str(raw_reason)
        else:
            reason = next(
                (str(row[c]) for c in REASON_FIELDS if c != field and c != prob_field and row.get(c) is not None),
                None,
            )
        found[item_id] = (value, reason)
    return found, probs, f"{path.name}:{field}", events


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
