"""Gold-set preflight audit: leakage, duplicates, media integrity, and label skew.

Pure standard library, zero format-guessing heuristics. Media checks verify only provable
facts (exists, readable, non-empty, and SHA-256 against frozen manifest/media names) so
valid vendor files never false-positive.
"""

import collections
import hashlib
import json
import math
import os
from pathlib import Path

from . import gold

SEVERE_MAJORITY_SHARE = 0.90
SEVERE_IMBALANCE_RATIO = 10.0
MEDIA_CHECKS = ("exists", "readable", "non_empty", "sha256_manifest")
MEDIA_SHOWS = frozenset({"image", "video", "audio"})


def _issue(kind, detail, **extra):
    return {"kind": kind, "detail": detail, **extra}


def _valid_split(val):
    return (isinstance(val, str) and bool(val)) or (isinstance(val, int) and not isinstance(val, bool))


def _hash_json(obj):
    if not obj:
        return None
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _inspect_media(path, cache, expected_sha=None):
    if not path.is_file():
        return None, None, "missing_media", f"missing media file {path}"
    key = os.path.realpath(path)
    if key not in cache:
        try:
            if os.path.getsize(key) == 0:
                cache[key] = (None, "corrupt_media", f"empty media file (0 bytes): {path}")
            else:
                with open(key, "rb") as handle:
                    cache[key] = (hashlib.file_digest(handle, "sha256").hexdigest(), None, None)
        except OSError as error:
            cache[key] = (None, "corrupt_media", f"cannot read media file {path}: {error}")
    digest, err_kind, err_detail = cache[key]
    if err_kind is None and expected_sha and digest != expected_sha:
        err_kind = "corrupt_media"
        err_detail = f"{path.name}: content hash mismatch (expected {expected_sha[:12]}, got {digest[:12]})"
    return key, digest, err_kind, err_detail


def _walk_media(val, field, iid, folder, root, frozen, strict, cache, mkeys, mshas, fails, warns):
    if isinstance(val, dict) and len(val) == 1 and next(iter(val)) in ("media", "file") and isinstance(next(iter(val.values())), str) and next(iter(val.values())):
        expected_sha = None
        if "media" in val:
            raw = val["media"]
            if not gold.MEDIA.fullmatch(raw):
                if strict:
                    fails.append(_issue("corrupt_media", f"item {iid}: {field} has invalid media name {raw!r}", id=iid, field=field))
                return val
            path, expected_sha = folder / "media" / raw, raw.split(".", 1)[0]
        else:
            raw, p = val["file"], Path(val["file"])
            path = p if p.is_absolute() else folder / p
            if not strict:
                try:
                    if not (path.is_file() and path.resolve().is_relative_to(root)):
                        return val
                except OSError:
                    return val
            else:
                if frozen:
                    fails.append(_issue("corrupt_media", f"item {iid} ({field}): frozen version contains unfrozen file reference {raw!r}", id=iid, field=field))
                if not p.is_absolute() and not path.resolve().is_relative_to(root):
                    warns.append(_issue("external_media_path", f"item {iid} ({field}): relative path {raw!r} resolves outside set folder", id=iid, field=field))
        key, digest, err_kind, err_detail = _inspect_media(path, cache, expected_sha)
        if key:
            mkeys.add(key)
        if err_kind:
            fails.append(_issue(err_kind, f"item {iid} ({field}): {err_detail}", id=iid, field=field))
        if digest:
            mshas.append((field, digest))
            return {"__media_sha256__": digest}
        return val
    if isinstance(val, dict):
        return {k: _walk_media(v, field, iid, folder, root, frozen, False, cache, mkeys, mshas, fails, warns) for k, v in val.items()}
    if isinstance(val, list):
        return [_walk_media(v, field, iid, folder, root, frozen, False, cache, mkeys, mshas, fails, warns) for v in val]
    return val


def _scan_items(path):
    items, fails, seen = [], [], {}
    if not path.is_file():
        return items, [_issue("missing_items", f"missing {path}")]
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (UnicodeDecodeError, OSError) as error:
        return items, [_issue("malformed_item", f"{path}: {error}")]
    for no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            fails.append(_issue("malformed_item", f"{path.name}:{no}: {error}", line=no))
            continue
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not gold.ID.fullmatch(item["id"]):
            fails.append(_issue("malformed_item", f"{path.name}:{no}: invalid or missing item id", line=no))
        elif item["id"] in seen:
            fails.append(_issue("duplicate_id", f"{path.name}:{no}: duplicate item id {item['id']!r} (first on line {seen[item['id']]})", id=item["id"], line=no))
        else:
            seen[item["id"]] = no
            items.append((no, item))
    return items, fails


def _verify_manifest(files, fails):
    try:
        manifest = json.loads((files / "manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, UnicodeDecodeError, OSError) as error:
        fails.append(_issue("corrupt_manifest", f"invalid or missing manifest.json: {error}"))
        return
    fmap = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(fmap, dict) or not ({"task.toml", "items.jsonl"} <= set(fmap)):
        fails.append(_issue("corrupt_manifest", "manifest.json missing required task.toml/items.jsonl hashes"))
        return
    for name, expected in fmap.items():
        try:
            with open(files / name, "rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError as error:
            fails.append(_issue("corrupt_manifest", f"frozen file {name}: {error}"))
            continue
        if actual != expected:
            fails.append(_issue("corrupt_manifest", f"frozen file {name} hash mismatch (expected {str(expected)[:12]}, got {actual[:12]})"))


def _load_set(spec, cache, *, split_field=None, key_fields=None):
    fails, warns = [], []
    try:
        folder, files = gold.open_set(spec)
    except gold.Invalid as error:
        return {"files": None, "task": None, "split_field": None, "hash_fields": [],
                "records": [], "media_keys": set(), "failures": [_issue("invalid_set", str(error))], "warnings": []}
    frozen = files != folder
    if frozen:
        _verify_manifest(files, fails)
    task = None
    try:
        task = gold.load_task(files)
    except (gold.Invalid, FileNotFoundError, UnicodeDecodeError, OSError) as error:
        fails.append(_issue("invalid_task", str(error)))
    scanned, item_fails = _scan_items(files / "items.jsonl")
    fails.extend(item_fails)
    active_split = split_field or ("split" if any(_valid_split(it.get("split")) for _, it in scanned) else None)
    pane_fields, media_panes = [], set()
    for pane in (task["panes"] if task else ()):
        pane_fields.append(pane["field"])
        if pane["show"] in MEDIA_SHOWS or pane["show"] not in gold.DISPLAYS:
            media_panes.add(pane["field"])
        if pane["show"] == "diff":
            pane_fields.append(pane["against"])
    pane_fields = list(dict.fromkeys(pane_fields))
    hash_fields = list(dict.fromkeys(key_fields)) if key_fields else pane_fields
    ignore = {"id"} | ({active_split} if active_split else set())
    root, mkeys, records = folder.resolve(), set(), []
    for no, item in scanned:
        iid = item["id"]
        for field in pane_fields:
            if field not in item:
                fails.append(_issue("missing_field", f"item {iid}: missing pane field {field!r}", id=iid, field=field))
        norm, mshas = {}, []
        for field, val in item.items():
            norm[field] = _walk_media(val, field, iid, folder, root, frozen, (task is None) or (field in media_panes), cache, mkeys, mshas, fails, warns)
        payload = {k: norm[k] for k in hash_fields if k in norm and k not in ignore} if hash_fields else {k: v for k, v in norm.items() if k not in ignore}
        pvals = sorted(json.dumps(norm[k], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=True) for k in pane_fields if k in norm and k not in ignore)
        sval = item.get(active_split) if active_split else None
        records.append({"id": iid, "line": no, "item": item, "split": str(sval) if _valid_split(sval) else None,
                        "content_hash": _hash_json(payload), "value_hash": _hash_json(pvals), "media_shas": list(dict.fromkeys(mshas))})
    return {"files": files, "task": task, "split_field": active_split, "hash_fields": hash_fields,
            "records": records, "media_keys": mkeys, "failures": fails, "warnings": warns}


def _skew_entry(name, values, total_items, *, defined_count=0, labeled_items=None):
    counts = collections.Counter(values)
    total_labels, n_items = sum(counts.values()), (sum(counts.values()) if labeled_items is None else labeled_items)
    if total_labels == 0:
        return {"name": name, "total_items": total_items, "labeled_items": 0, "total_labels": 0, "coverage": 0.0,
                "counts": {}, "shares": {}, "majority_class": None, "majority_share": None, "minority_class": None,
                "minority_share": None, "imbalance_ratio": None, "normalized_entropy": None}
    ordered = counts.most_common()
    (maj_c, maj_n), (min_c, min_n), k = ordered[0], ordered[-1], max(len(counts), defined_count)
    ent = -sum((c / total_labels) * math.log2(c / total_labels) for c in counts.values() if c > 0) if k >= 2 else 0.0
    return {"name": name, "total_items": total_items, "labeled_items": n_items, "total_labels": total_labels,
            "coverage": round(n_items / total_items, 4) if total_items else 0.0,
            "counts": dict(sorted(counts.items())), "shares": {c: round(n / total_labels, 4) for c, n in sorted(counts.items())},
            "majority_class": maj_c, "majority_share": round(maj_n / total_labels, 4),
            "minority_class": min_c, "minority_share": round(min_n / total_labels, 4),
            "imbalance_ratio": round(maj_n / min_n, 2) if len(counts) >= 2 and min_n > 0 else None,
            "normalized_entropy": round(ent / math.log2(k), 4) if k >= 2 else 0.0}


def _audit_labels(files, task, records, label_field=None):
    fails, warns, skew, valid = [], [], [], []
    by_id, total, lpath = {r["id"]: r["item"] for r in records}, len(records), files / "labels.jsonl"
    if lpath.is_file():
        try:
            label_records = gold.read_labels(lpath)
        except (gold.Invalid, UnicodeDecodeError, OSError) as error:
            fails.append(_issue("invalid_label", str(error)))
            label_records = []
        for no, rec in enumerate(label_records, 1):
            if not gold._record_shape(rec):
                fails.append(_issue("invalid_label", f"labels.jsonl:{no}: malformed label record", line=no))
            elif rec["item"] not in by_id:
                fails.append(_issue("invalid_label", f"labels.jsonl:{no}: answer for unknown item {rec['item']!r}", id=rec["item"], line=no))
            else:
                if task is not None and not rec.get("skip"):
                    fails.extend(_issue("invalid_label", f"labels: {rec['item']} by {rec['labeller']} r{rec['revision']}: {p}", id=rec["item"], line=no)
                                 for p in gold.check_answers(task, rec.get("answers", {}), by_id[rec["item"]]))
                valid.append(rec)

    def _add(entry):
        skew.append(entry)
        n = entry["labeled_items"]
        if n == 0:
            return
        if len(entry["counts"]) == 1:
            warns.append(_issue("single_class_labels", f"{entry['name']}: all {n} labeled items have class {entry['majority_class']!r}", target=entry["name"]))
        elif entry["total_labels"] >= 10 and (entry["majority_share"] >= SEVERE_MAJORITY_SHARE or (entry["imbalance_ratio"] or 0) >= SEVERE_IMBALANCE_RATIO):
            warns.append(_issue("severe_label_skew", f"{entry['name']}: severe label skew — {entry['majority_class']!r} is {entry['majority_share'] * 100:.1f}% vs {entry['minority_class']!r} {entry['minority_share'] * 100:.1f}% (ratio {entry['imbalance_ratio']}x)", target=entry["name"]))
        if 0 < n < entry["total_items"]:
            warns.append(_issue("unlabeled_items", f"{entry['name']}: {entry['total_items'] - n} of {entry['total_items']} items have no label", target=entry["name"]))

    latest = gold.latest(valid)
    for q in (task["questions"] if task else ()):
        if q["kind"] not in ("choice", "scale"):
            continue
        qid, dcount = q["id"], (len(q.get("options", [])) if q["kind"] == "choice" else q["range"][1] - q["range"][0] + 1)
        for pane in (q["panes"] if gold.per_pane(q) else [None]):
            vals, lids = [], set()
            for (iid, _), rec in sorted(latest.items()):
                if rec.get("skip") or qid not in rec.get("answers", {}):
                    continue
                ans = rec["answers"][qid]
                ans = ans.get(pane) if pane is not None and isinstance(ans, dict) else (None if pane is not None else ans)
                if ans is not None:
                    vals.append(str(ans))
                    lids.add(iid)
            _add(_skew_entry(f"labels:{qid}" + (f":{pane}" if pane else ""), vals, total, defined_count=dcount, labeled_items=len(lids)))
    if label_field is not None:
        vals = [str(r["item"][label_field]) for r in records if r["item"].get(label_field) is not None]
        if not vals and records:
            warns.append(_issue("missing_label_field", f"no items carry label field {label_field!r}", field=label_field))
        _add(_skew_entry(f"item:{label_field}", vals, total))
    return fails, warns, skew


def audit(spec, *, against=(), split_field=None, label_field=None, key_fields=(), shared_media_fields=()):
    """Audit a gold set for split/cross-set leakage, duplicates, media integrity, and label skew."""
    norm_keys = list(dict.fromkeys(p.strip() for raw in (key_fields or ()) for p in str(raw).split(",") if p.strip()))
    shared_media = set(p.strip() for raw in (shared_media_fields or ()) for p in str(raw).split(",") if p.strip())
    cache = {}
    primary = _load_set(spec, cache, split_field=split_field, key_fields=norm_keys or None)
    fails, warns = list(primary["failures"]), list(primary["warnings"])
    if primary["files"] is None:
        return {"passed": False, "set": str(spec), "media_checks": list(MEDIA_CHECKS),
                "summary": {"items": 0, "splits": {}, "media_files": 0, "failures": len(fails), "warnings": len(warns)},
                "failures": fails, "warnings": warns, "label_skew": []}

    records, active_split = primary["records"], primary["split_field"]
    if key_fields and not norm_keys:
        fails.append(_issue("missing_key_fields", "--key-fields cannot be empty"))
    if active_split and active_split in norm_keys:
        fails.append(_issue("invalid_key_fields", f"--key-fields cannot include split field {active_split!r}"))
    if split_field is not None and records and all(r["split"] is None for r in records):
        fails.append(_issue("missing_split_field", f"no item has split field {split_field!r}", field=split_field))
    if norm_keys and records and (miss := [k for k in norm_keys if not any(k in r["item"] for r in records)]):
        fails.append(_issue("missing_key_fields", f"--key-fields not present in any item: {', '.join(miss)}", fields=miss))

    by_content, by_val, by_media = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    split_counts, missing_split = collections.Counter(), 0
    for rec in records:
        if active_split:
            missing_split += rec["split"] is None
            if rec["split"] is not None:
                split_counts[rec["split"]] += 1
        if rec["content_hash"]:
            by_content[rec["content_hash"]].append(rec)
        if rec["value_hash"]:
            by_val[rec["value_hash"]].append(rec["id"])
        for field, sha in rec["media_shas"]:
            if field not in shared_media:
                by_media[sha].append((rec, field))
    if missing_split:
        warns.append(_issue("missing_split", f"{missing_split} items have no value for split field {active_split!r}", field=active_split))

    leaked = set()
    for ch, group in by_content.items():
        if len(group) < 2:
            continue
        splits, ids = {r["split"] for r in group if r["split"] is not None}, [r["id"] for r in group]
        if active_split and len(splits) > 1:
            leaked.add(ch)
            fails.append(_issue("split_content_leakage", f"content hash {ch[:12]} leaks across splits {sorted(splits)}: " + ", ".join(f"{r['id']} ({r['split']})" for r in group[:6]), ids=ids, splits=sorted(splits), content_hash=ch[:16]))
        else:
            warns.append(_issue("duplicate_content", f"exact duplicate content ({ch[:12]}) in items: {', '.join(ids[:6])}", ids=ids, content_hash=ch[:16]))
    if active_split and len(split_counts) > 1:
        for sha, entries in by_media.items():
            splits = {r["split"] for r, _ in entries if r["split"] is not None}
            if len(splits) <= 1 or (len({r["content_hash"] for r, _ in entries}) == 1 and entries[0][0]["content_hash"] in leaked):
                continue
            ids, fields = sorted({r["id"] for r, _ in entries}), sorted({f for _, f in entries})
            fails.append(_issue("split_media_leakage", f"media {sha[:12]} ({', '.join(fields)}) leaks across splits {sorted(splits)}: {', '.join(ids[:6])} (pass --shared-media-fields if intentional shared reference)", ids=ids, fields=fields, splits=sorted(splits), media_sha256=sha[:16]))

    primary_ids = {r["id"] for r in records}
    for other_spec in against:
        other, oname = _load_set(other_spec, cache, split_field=active_split, key_fields=norm_keys or None), str(other_spec)
        if other["files"] is None or not other["files"].is_dir() or not (other["files"] / "items.jsonl").is_file() or other["failures"]:
            fails.append(_issue("invalid_against_set", f"--against {oname}: {other['failures'][0]['detail'] if other['failures'] else 'missing set or items.jsonl'}", set=oname))
            if not other["records"]:
                continue
        if shared := sorted(primary_ids & {r["id"] for r in other["records"]}):
            fails.append(_issue("split_id_leakage", f"{len(shared)} item id(s) shared with {oname}: {', '.join(shared[:6])}", against=oname, ids=shared))
        same_schema = set(primary["hash_fields"]) == set(other["hash_fields"])
        if not norm_keys and not same_schema and primary["hash_fields"] and other["hash_fields"]:
            warns.append(_issue("against_schema_mismatch", f"--against {oname} pane fields {other['hash_fields']} differ from {primary['hash_fields']}; comparing pane values", against=oname))
        cross, rep_media = set(), set()
        for rec in other["records"]:
            if same_schema and rec["content_hash"] in by_content:
                h, pids, label = rec["content_hash"], [r["id"] for r in by_content[rec["content_hash"]]], "content hash"
            elif not same_schema and not norm_keys and rec["value_hash"] in by_val:
                h, pids, label = rec["value_hash"], by_val[rec["value_hash"]], "pane values"
            else:
                h = None
            if h is not None:
                if h not in cross:
                    cross.add(h)
                    fails.append(_issue("split_content_leakage", f"{label} ({h[:12]}) leaks into {oname} ({', '.join(pids[:4])} <-> {rec['id']})", against=oname, ids=pids, other_id=rec["id"], content_hash=h[:16]))
                continue
            for field, sha in rec["media_shas"]:
                if field not in shared_media and sha in by_media and sha not in rep_media:
                    rep_media.add(sha)
                    pids = sorted({r["id"] for r, _ in by_media[sha]})
                    fails.append(_issue("split_media_leakage", f"media {sha[:12]} ({field}) leaks into {oname} ({', '.join(pids[:4])} <-> {rec['id']})", against=oname, ids=pids, other_id=rec["id"], media_sha256=sha[:16]))

    lfails, lwarns, skew = _audit_labels(primary["files"], primary["task"], records, label_field=label_field)
    fails.extend(lfails)
    warns.extend(lwarns)
    return {"passed": not fails, "set": str(spec), "split_field": active_split, "hash_fields": primary["hash_fields"],
            "shared_media_fields": sorted(shared_media), "media_checks": list(MEDIA_CHECKS), "against": [str(a) for a in against],
            "summary": {"items": len(records), "splits": dict(sorted(split_counts.items())),
                        "media_files": len(primary["media_keys"]), "failures": len(fails), "warnings": len(warns)},
            "failures": fails, "warnings": warns, "label_skew": skew}


def format_report(result):
    s = result["summary"]
    lines = [f"{result['set']}: {'PASS' if result['passed'] else 'FAIL'} ({s['items']} items, {s['media_files']} media files, {s['failures']} failures, {s['warnings']} warnings)",
             f"  media checks: {', '.join(result.get('media_checks', MEDIA_CHECKS))} (format decoding not run)"]
    if s["splits"]:
        lines.append(f"  splits ({result['split_field']}): " + ", ".join(f"{k}={v}" for k, v in s["splits"].items()))
    for e in result["label_skew"]:
        if e["labeled_items"] == 0:
            lines.append(f"  labels {e['name']}: 0/{e['total_items']} labeled")
        else:
            dist = ", ".join(f"{k}={v}" for k, v in e["counts"].items())
            ratio = f", ratio {e['imbalance_ratio']}x" if e["imbalance_ratio"] is not None else ""
            lines.append(f"  labels {e['name']}: {e['labeled_items']}/{e['total_items']} labeled ({dist}; H={e['normalized_entropy']:.2f}{ratio})")
    return "\n".join(lines + [f"  FAIL [{f['kind']}]: {f['detail']}" for f in result["failures"]] + [f"  WARN [{w['kind']}]: {w['detail']}" for w in result["warnings"]])
