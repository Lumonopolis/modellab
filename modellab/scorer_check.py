"""Scorer check: measure how well a model or agent scorer agrees with human gold labels.

Compares a scorer's outputs (JSONL or Inspect AI .eval log) against human labels (from a gold
set's labels.jsonl or an item field) and renders a `disagreements/` sheet beside a random
`sample/` via `modellab look`.

Fails closed: when the scorer's paired 95% bootstrap interval over the best trivial constant
scorer does not lie strictly above zero, the verdict marks the scorer failed (`passed: false`)
so downstream scripts refuse to select training data from it.

Standard library only; visual sheets come from `look`.
"""

import collections
import datetime
import json
import math
import random
from pathlib import Path

from . import gold, report

RESAMPLES = report.RESAMPLES
FEW = report.FEW
MIN_CATEGORICAL_N = 8
MIN_ORDINAL_N = 6
FIELDS = ("human_label", "scorer_value", "scorer_disagreement", "scorer_reason")
SUPPORTED_QUESTION_KINDS = ("choice", "scale", "number")
REASON_FIELDS = ("reason", "explanation", "eval_reply")


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _integer_like(value):
    return (isinstance(value, int) and not isinstance(value, bool)) or (
        isinstance(value, float) and math.isfinite(value) and value.is_integer()
    )


def _normal_category(value):
    if isinstance(value, (dict, list)) or value is None:
        raise SystemExit(f"Categorical label {value!r} must be a scalar (string, number, or boolean)")
    if isinstance(value, float) and not math.isfinite(value):
        raise SystemExit(f"Categorical label {value!r} is not finite")
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    raw = str(value).strip()
    normed = report.normal(value)
    return normed if normed or not raw else raw.lower()


def _rank_average(values):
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
    return _pearson(_rank_average(xs), _rank_average(ys))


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
    """Cohen's kappa; 0.0 when expected agreement is 1.0 (degenerate single class)."""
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


def balanced_accuracy(humans, scorers):
    """Macro recall across human classes present in `humans`."""
    classes = sorted(set(humans))
    if not classes:
        return 0.0
    recalls = []
    for cls in classes:
        total = sum(h == cls for h in humans)
        hits = sum(h == cls and s == cls for h, s in zip(humans, scorers))
        recalls.append(hits / total)
    return sum(recalls) / len(recalls)


def _median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _validated_labels(path):
    records = gold.read_labels(path)
    for index, record in enumerate(records, 1):
        if (not isinstance(record, dict)
                or not isinstance(record.get("item"), str)
                or not isinstance(record.get("labeller"), str)
                or not isinstance(record.get("revision"), int)
                or isinstance(record.get("revision"), bool)
                or not isinstance(record.get("answers", {}), dict)):
            raise SystemExit(f"{path}:{index}: malformed label record")
    return records


def load_human_labels(files, task, items, spec, *, labeller=None):
    """Extract {item_id: value}, (source_desc, hinted_kind, events) from labels.jsonl or items.jsonl.

    spec may be prefixed with 'labels:' or 'item:' to disambiguate when a question id matches an item field.
    For per-pane questions in labels.jsonl, use 'question_id:pane_field' (or 'labels:question_id:pane_field').
    """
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

    hinted_kind = "categorical" if qkind == "choice" else "ordinal"
    if records is None:
        records = _validated_labels(files / "labels.jsonl")
    latest = gold.latest(records)
    by_item = collections.defaultdict(list)
    for (item_id, who), record in sorted(latest.items()):
        if labeller is not None and who != labeller:
            continue
        if record.get("skip"):
            continue
        answers = record.get("answers", {})
        if qid not in answers:
            continue
        value = answers[qid]
        if pane:
            if not isinstance(value, dict) or pane not in value:
                continue
            value = value[pane]
        if value is not None:
            by_item[item_id].append((who, value))

    found = {}
    for item in items:
        item_id = item["id"]
        entries = by_item.get(item_id, [])
        if not entries:
            events.append({"id": item_id, "status": "missing_human"})
            continue
        values = [val for _, val in entries]
        if hinted_kind == "ordinal":
            if not all(_finite_number(val) for val in values):
                events.append({"id": item_id, "status": "invalid_human"})
                continue
            found[item_id] = sum(values) / len(values)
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


def load_jsonl_scores(path, *, field=None, reason_field=None):
    """Read scorer outputs from JSONL as ({item_id: (value, reason)}, source_desc, events)."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"Scorer outputs file not found: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise SystemExit(f"{path}: file is not valid UTF-8 text") from None
    rows = []
    for line_no, line in enumerate(raw_text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as error:
            raise SystemExit(f"{path}:{line_no}: invalid JSON ({error})") from None
        if not isinstance(row, dict) or "id" not in row:
            raise SystemExit(f"{path}:{line_no}: each line must be a JSON object with an 'id'")
        rows.append((line_no, row))
    if not rows:
        raise SystemExit(f"{path} holds no rows")

    all_keys = {key for _, row in rows for key in row if key != "id"}
    if field is None:
        if "score" in all_keys:
            field = "score"
        elif "answer" in all_keys:
            field = "answer"
        else:
            non_reason = sorted(all_keys - set(REASON_FIELDS))
            if len(non_reason) == 1:
                field = non_reason[0]
            else:
                raise SystemExit(f"{path}: pass --field NAME to select the scorer column "
                                 f"(found: {', '.join(sorted(all_keys)) or 'none'})")
    else:
        if field == "id":
            raise SystemExit("--field cannot be 'id'")
        if field not in all_keys:
            raise SystemExit(f"{path}: no row has field {field!r} (found: {', '.join(sorted(all_keys)) or 'none'})")
    if reason_field is not None and reason_field not in all_keys:
        raise SystemExit(f"{path}: no row has reason field {reason_field!r} (found: {', '.join(sorted(all_keys)) or 'none'})")

    found, seen, events = {}, set(), []
    for line_no, row in rows:
        raw_id = row["id"]
        if not isinstance(raw_id, (str, int)) or isinstance(raw_id, bool) or not str(raw_id):
            raise SystemExit(f"{path}:{line_no}: 'id' must be a non-empty string or integer")
        item_id = str(raw_id)
        if item_id in seen:
            raise SystemExit(f"{path}:{line_no}: duplicate item id {item_id!r}")
        seen.add(item_id)
        if field not in row or row[field] is None:
            events.append({"id": item_id, "status": "missing_scorer"})
            continue
        value = row[field]
        if isinstance(value, float) and math.isnan(value):
            events.append({"id": item_id, "status": "unscored"})
            continue
        if isinstance(value, float) and not math.isfinite(value):
            raise SystemExit(f"{path}:{line_no}: item {item_id!r} has an infinite scorer value")
        reason = None
        if reason_field:
            raw_reason = row.get(reason_field)
            reason = None if raw_reason is None else str(raw_reason)
        else:
            for candidate in REASON_FIELDS:
                if candidate != field and row.get(candidate) is not None:
                    reason = str(row[candidate])
                    break
        found[item_id] = (value, reason)
    return found, f"{path.name}:{field}", events


def load_eval_scores(log, *, scorer=None, use="auto", hinted_kind=None):
    """Extract ({item_id: (value, reason)}, source_desc, events) from a parsed Inspect AI log."""
    log_name = Path(log.get("path", "log")).name
    if not log["rows"]:
        raise SystemExit(f"{log.get('path', 'log')} holds no items (was it saved with --no-log-samples?)")
    chosen = scorer or next(iter(log["scorers"]), None)
    if chosen is None:
        raise SystemExit(f"{log.get('path', 'log')} has no scores")

    name, _, key = chosen.partition(":")
    grouped = collections.defaultdict(list)
    events = []
    for row in log["rows"]:
        item_id = str(row["id"])
        score = row["scores"].get(name)
        reason = score.get("reason") if score else None
        event = {"id": item_id, "epoch": row["epoch"], "reason": reason}
        root_nan = score is not None and isinstance(score["value"], float) and math.isnan(score["value"])
        if root_nan and reason == "excluded":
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
        elif score["values"] is not None:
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

        answer = score.get("answer")
        explanation = score.get("explanation") or row.get("reply") or None
        grouped[item_id].append((row["epoch"], num_val, raw_val, answer, explanation))

    if not grouped:
        raise SystemExit(f"No item of {log.get('path', 'log')} has a usable score for {chosen!r}")

    found = {}
    for item_id, runs in grouped.items():
        runs.sort(key=lambda r: r[0])
        explanation = next((r[4] for r in runs if r[4]), None)
        if use == "score" or (use == "auto" and hinted_kind == "ordinal"):
            nums = [r[1] for r in runs]
            if any(v is None for v in nums):
                raise SystemExit(f"{chosen!r} gives item {item_id} a non-numeric score {runs[0][2]!r}")
            found[item_id] = (sum(nums) / len(nums), explanation)
            continue

        def _pick_categorical(run):
            _, num_val, raw_val, ans, _ = run
            if ans not in (None, ""):
                return ans
            if raw_val not in (None, ""):
                return raw_val
            return num_val

        if use == "answer" or (use == "auto" and hinted_kind == "categorical"):
            vals = [_pick_categorical(r) for r in runs]
            if any(v is None for v in vals):
                events.append({"id": item_id, "status": "missing_scorer"})
                continue
            if len(vals) == 1:
                found[item_id] = (vals[0], explanation)
            else:
                normed = collections.Counter(_normal_category(v) for v in vals)
                top_val, top_count = normed.most_common(1)[0]
                if top_count <= len(vals) / 2:
                    events.append({"id": item_id, "status": "scorer_tie"})
                    continue
                found[item_id] = (top_val, explanation)
            continue

        # use == "auto" and hinted_kind is None
        nums = [r[1] for r in runs]
        is_graded = all(v is not None for v in nums) and any(v not in (0.0, 1.0) for v in nums)
        if is_graded:
            found[item_id] = (sum(nums) / len(nums), explanation)
        else:
            vals = [_pick_categorical(r) for r in runs]
            if len(vals) == 1:
                found[item_id] = (vals[0], explanation)
            else:
                normed = collections.Counter(_normal_category(v) for v in vals)
                top_val, top_count = normed.most_common(1)[0]
                if top_count <= len(vals) / 2:
                    events.append({"id": item_id, "status": "scorer_tie"})
                    continue
                found[item_id] = (top_val, explanation)

    return found, f"{log_name}:{chosen}", events


def infer_kind(pairs, requested="auto", hinted_kind=None):
    """Resolve 'categorical' or 'ordinal' from explicit flag, question kind, and paired values."""
    if requested in ("categorical", "ordinal"):
        return requested
    if hinted_kind in ("categorical", "ordinal"):
        return hinted_kind
    humans = [h for h, _ in pairs]
    scorers = [s for _, s in pairs]
    if all(_finite_number(v) for v in humans) and all(_finite_number(v) for v in scorers):
        human_set = set(humans)
        if (len(human_set) <= 2 and all(_integer_like(v) for v in humans)
                and all(_integer_like(v) for v in scorers)
                and len(human_set | set(scorers)) <= 3):
            return "categorical"
        return "ordinal"
    return "categorical"


def evaluate(matched, *, kind="auto", hinted_kind=None, seed=1):
    """Score agreement between human labels and scorer outputs, with paired 95% bootstrap CI.

    matched: list of {"id", "human", "scorer", "reason"}.
    Returns (evaluated_items, summary_dict).
    """
    if not matched:
        raise SystemExit("No items have both a human label and a scorer value")
    resolved_kind = infer_kind([(m["human"], m["scorer"]) for m in matched], requested=kind, hinted_kind=hinted_kind)
    if resolved_kind == "ordinal":
        return _evaluate_ordinal(matched, seed)
    return _evaluate_categorical(matched, seed)


def _evaluate_categorical(matched, seed):
    n = len(matched)
    humans = [_normal_category(m["human"]) for m in matched]
    scorers = [_normal_category(m["scorer"]) for m in matched]
    agreement = sum(h == s for h, s in zip(humans, scorers)) / n
    bal_acc = balanced_accuracy(humans, scorers)
    kappa = cohen_kappa(humans, scorers)

    human_counts = collections.Counter(humans)
    scorer_counts = collections.Counter(scorers)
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
        bal_draws.append(balanced_accuracy(dh, ds))
        for cls in best:
            gaps[cls].append(sum((s == h) - (h == cls) for h, s in zip(dh, ds)) / n)

    acc_ci = report._interval(acc_draws)
    kappa_ci = report._interval(kappa_draws)
    bal_ci = report._interval(bal_draws)
    diff_intervals = [report._interval(gap) for gap in gaps.values()]
    difference = min(diff_intervals)

    if len(human_counts) < 2:
        passed = False
        reason = "human labels have only one class; cannot distinguish a scorer from a constant"
    elif n < MIN_CATEGORICAL_N:
        passed = False
        reason = f"fewer than {MIN_CATEGORICAL_N} items; cannot establish agreement above trivial"
    elif all(low > 0 for low, _ in diff_intervals) and kappa_ci[0] > 0:
        passed = True
        reason = "better than trivial: paired 95% interval over the best constant scorer and Cohen's kappa both lie above zero"
    else:
        passed = False
        reason = ("no better than trivial: paired 95% interval against the best constant scorer "
                  "(or Cohen's kappa) does not lie above zero")

    items = []
    for entry, h, s in zip(matched, humans, scorers):
        items.append({
            "id": entry["id"],
            "human": h,
            "scorer": s,
            "disagreement": 0.0 if h == s else 1.0,
            "reason": entry.get("reason"),
        })
    disagreements = sum(item["disagreement"] > 0 for item in items)
    summary = {
        "passed": passed,
        "better_than_trivial": passed,
        "kind": "categorical",
        "n": n,
        "disagreements": disagreements,
        "seed": seed,
        "reason": reason,
        "metrics": {
            "agreement": agreement,
            "agreement_interval": acc_ci,
            "balanced_accuracy": bal_acc,
            "balanced_accuracy_interval": bal_ci,
            "cohen_kappa": kappa,
            "cohen_kappa_interval": kappa_ci,
            "baselines": baselines,
            "difference_vs_trivial": difference,
        },
        "human_counts": dict(human_counts),
        "scorer_counts": dict(scorer_counts),
        "confusion": confusion,
    }
    return items, summary


def _evaluate_ordinal(matched, seed):
    for entry in matched:
        if not _finite_number(entry["human"]):
            raise SystemExit(f"item {entry['id']}: human label {entry['human']!r} is not a finite number for ordinal check")
        if not _finite_number(entry["scorer"]):
            raise SystemExit(f"item {entry['id']}: scorer value {entry['scorer']!r} is not a finite number for ordinal check")

    n = len(matched)
    humans = [float(m["human"]) for m in matched]
    scorers = [float(m["scorer"]) for m in matched]
    rho = spearman(humans, scorers)
    tau = kendall_tau_b(humans, scorers)
    mae = sum(abs(h - s) / n for h, s in zip(humans, scorers))
    med = _median(humans)
    median_mae = sum(abs(h - med) / n for h in humans)
    if not (math.isfinite(mae) and math.isfinite(median_mae)):
        raise SystemExit("Ordinal values overflow finite arithmetic when computing MAE")

    rng = random.Random(seed)
    rho_draws = []
    for _ in range(RESAMPLES):
        draw = [rng.randrange(n) for _ in range(n)]
        rho_draws.append(spearman([humans[i] for i in draw], [scorers[i] for i in draw]))
    rho_ci = report._interval(rho_draws)

    human_constant = len(set(humans)) < 2
    scorer_constant = len(set(scorers)) < 2
    if human_constant:
        passed = False
        reason = "human labels are constant; cannot distinguish a scorer from a trivial constant"
    elif scorer_constant:
        passed = False
        reason = "no better than trivial: scorer outputs are constant"
    elif n < MIN_ORDINAL_N:
        passed = False
        reason = f"fewer than {MIN_ORDINAL_N} items; cannot establish rank agreement above trivial"
    elif rho_ci[0] > 0 and tau > 0:
        passed = True
        reason = "better than trivial: paired 95% interval of Spearman rho lies above zero (constant scorer = 0)"
    else:
        passed = False
        reason = "no better than trivial: 95% interval of Spearman rho against a constant scorer does not lie above zero"

    h_ranks = _rank_average(humans)
    s_ranks = _rank_average(scorers)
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
    summary = {
        "passed": passed,
        "better_than_trivial": passed,
        "kind": "ordinal",
        "n": n,
        "disagreements": disagreements,
        "seed": seed,
        "reason": reason,
        "metrics": {
            "spearman": rho,
            "spearman_interval": rho_ci,
            "kendall_tau_b": tau,
            "mae": mae,
            "median_baseline_mae": median_mae,
            "trivial_spearman": 0.0,
        },
    }
    return items, summary


def outputs(path, items):
    """Write outputs.jsonl for `modellab look`."""
    path = Path(path)
    lines = []
    for item in items:
        row = {
            "id": item["id"],
            "human_label": item["human"],
            "scorer_value": item["scorer"],
            "scorer_disagreement": item["disagreement"],
        }
        if item.get("reason") is not None:
            row["scorer_reason"] = item["reason"]
        lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    path.write_text("".join(lines))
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
        "metrics": summary["metrics"],
        "sheets": {name: f"{name}/sheets.md" for name, _, _ in norm_sheets},
        "events": events,
    }
    if "confusion" in summary:
        verdict_data["human_counts"] = summary["human_counts"]
        verdict_data["scorer_counts"] = summary["scorer_counts"]
        verdict_data["confusion"] = summary["confusion"]
    (folder / "verdict.json").write_text(json.dumps(verdict_data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

    fmt = lambda v: f"{v:.3f}"
    verdict_line = ("**PASS — better than trivial**" if summary["passed"]
                    else "**SCORER FAILED — no better than trivial**: do not let this scorer select training data")
    lines = [
        f"# Scorer check: {meta['scorer_source']} vs {meta['human_source']}",
        "",
        f"- Verdict: {verdict_line}",
        f"- Reason: {summary['reason']}",
        f"- Gold set: `{meta['set']}`",
        f"- Mode: {summary['kind']}",
        f"- Items compared: {summary['n']} ({summary['disagreements']} with disagreement)",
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
            f"- Balanced accuracy: {fmt(metrics['balanced_accuracy'])} (95% interval {fmt(b_low)} to {fmt(b_high)})",
            f"- Cohen's kappa: {fmt(metrics['cohen_kappa'])} (95% interval {fmt(k_low)} to {fmt(k_high)})",
            "- Trivial constant-scorer accuracy: "
            + ", ".join(f'"{k}" {fmt(v)}' for k, v in metrics["baselines"].items()),
            f"- Against best constant scorer: paired 95% interval {d_low:+.3f} to {d_high:+.3f}",
            f"- Human labels: {report._counts(summary['human_counts'])}",
            f"- Scorer outputs: {report._counts(summary['scorer_counts'])}",
        ]
    else:
        r_low, r_high = metrics["spearman_interval"]
        lines += [
            f"- Spearman rho: {fmt(metrics['spearman'])} (95% interval {fmt(r_low)} to {fmt(r_high)}, "
            f"{summary['n']} items, bootstrap seed {summary['seed']}; constant scorer = 0.000)",
            f"- Kendall tau-b: {fmt(metrics['kendall_tau_b'])}",
            f"- Mean absolute error: {fmt(metrics['mae'])} (constant-median baseline MAE {fmt(metrics['median_baseline_mae'])}; comparable only on matching scales)",
        ]
    if summary["n"] < FEW:
        lines.append(f"- With fewer than {FEW} items the bootstrap interval is rough; read the sheets.")
    if events:
        counts = collections.Counter(event["status"] for event in events)
        lines.append("- Omitted / noted items: " + ", ".join(f"{status}: {count}" for status, count in sorted(counts.items())))
    (folder / "report.md").write_text("\n".join(lines) + "\n")
    return verdict_data
