"""Gold-set preflight audit: leakage, duplicates, media integrity, and label skew.

Pure standard library, zero format-guessing heuristics. Media checks verify only provable
facts (exists, readable, non-empty, and SHA-256 against frozen manifest/media names) so
valid vendor files never false-positive, and report unchecked dimensions explicitly.
"""

import collections
import hashlib
import json
import math
import os
import unicodedata
from pathlib import Path

from . import gold

SEVERE_MAJORITY_SHARE = 0.90
SEVERE_IMBALANCE_RATIO = 10.0
MEDIA_CHECKS_BASE = ("exists", "readable", "non_empty")
MEDIA_SHOWS = frozenset({"image", "video", "audio"})


def _issue(kind, detail, **extra):
    return {"kind": kind, "detail": detail, **extra}


def _reject_constant(token):
    raise ValueError(f"non-standard JSON constant {token!r}")


def _valid_split(val):
    if isinstance(val, str):
        return bool(val.strip())
    return isinstance(val, int) and not isinstance(val, bool)


def _norm_split(val):
    return val.strip() if isinstance(val, str) else str(val)


def _norm_for_hash(obj):
    if isinstance(obj, str):
        return unicodedata.normalize("NFC", obj)
    if isinstance(obj, dict):
        return {unicodedata.normalize("NFC", str(k)): _norm_for_hash(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_norm_for_hash(v) for v in obj]
    return obj


def _hash_json(obj):
    if not obj:
        return None
    raw = json.dumps(_norm_for_hash(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _inspect_media(path, cache, expected_sha=None):
    if not path.is_file():
        return None, None, "missing_media", f"missing media file {path}"
    key = os.path.realpath(path)
    if key not in cache:
        try:
            if os.path.getsize(key) == 0:
                cache[key] = (None, "corrupt_media", "empty media file (0 bytes)")
            else:
                with open(key, "rb") as handle:
                    cache[key] = (hashlib.file_digest(handle, "sha256").hexdigest(), None, None)
        except OSError as error:
            cache[key] = (None, "corrupt_media", f"cannot read media file ({error})")
    digest, err_kind, err_msg = cache[key]
    err_detail = f"{err_msg}: {path}" if err_kind else None
    if err_kind is None and expected_sha and digest != expected_sha:
        err_kind = "corrupt_media"
        err_detail = f"{path.name}: content hash mismatch (expected {expected_sha[:12]}, got {digest[:12]})"
    return key, digest, err_kind, err_detail


def _walk_media(val, field, iid, folder, media_root, root, frozen, strict, cache, mkeys, mshas, fails, warns, *, top_level=True):
    if isinstance(val, dict) and ("media" in val or "file" in val):
        expected_sha = None
        if "media" in val:
            raw = val["media"]
            if not isinstance(raw, str) or not raw or not gold.MEDIA.fullmatch(raw):
                if strict:
                    fails.append(_issue("corrupt_media", f"item {iid} ({field}): invalid media name {raw!r}", id=iid, field=field))
                return val
            path, expected_sha = media_root / raw, raw.split(".", 1)[0]
            try:
                if not path.resolve().is_relative_to(root):
                    warns.append(_issue("external_media_path", f"item {iid} ({field}): media {raw!r} resolves outside set folder", id=iid, field=field))
            except OSError:
                pass
        else:
            raw = val["file"]
            if not isinstance(raw, str) or not raw:
                if strict:
                    fails.append(_issue("corrupt_media", f"item {iid} ({field}): invalid media file path {raw!r}", id=iid, field=field))
                return {k: _walk_media(v, field, iid, folder, media_root, root, frozen, False, cache, mkeys, mshas, fails, warns, top_level=False) for k, v in val.items()}
            p = Path(raw)
            path = p if p.is_absolute() else folder / p
            if not strict:
                try:
                    if not (path.is_file() and path.resolve().is_relative_to(root)):
                        return {k: _walk_media(v, field, iid, folder, media_root, root, frozen, False, cache, mkeys, mshas, fails, warns, top_level=False) for k, v in val.items()}
                except OSError:
                    return val
            if frozen and strict:
                fails.append(_issue("corrupt_media", f"item {iid} ({field}): frozen version contains unfrozen file reference {raw!r}", id=iid, field=field))
            try:
                if not path.resolve().is_relative_to(root):
                    warns.append(_issue("external_media_path", f"item {iid} ({field}): path {raw!r} resolves outside set folder", id=iid, field=field))
            except OSError:
                pass
        key, digest, err_kind, err_detail = _inspect_media(path, cache, expected_sha)
        if key:
            mkeys.add(key)
        if err_kind:
            fails.append(_issue(err_kind, f"item {iid} ({field}): {err_detail}", id=iid, field=field))
        if digest:
            mshas.append((field, digest))
            extras = {k: _walk_media(v, field, iid, folder, media_root, root, frozen, False, cache, mkeys, mshas, fails, warns, top_level=False)
                      for k, v in val.items() if k not in ("media", "file")}
            return {"__media_sha256__": digest, **extras}
        return val
    if isinstance(val, list):
        if strict and top_level and not val:
            fails.append(_issue("corrupt_media", f"item {iid} ({field}): empty media list", id=iid, field=field))
        return [_walk_media(v, field, iid, folder, media_root, root, frozen, strict, cache, mkeys, mshas, fails, warns, top_level=False) for v in val]
    if isinstance(val, dict):
        if strict and top_level:
            fails.append(_issue("corrupt_media", f"item {iid} ({field}): media dict missing 'file' or 'media' key", id=iid, field=field))
            return val
        return {k: _walk_media(v, field, iid, folder, media_root, root, frozen, strict, cache, mkeys, mshas, fails, warns, top_level=False) for k, v in val.items()}
    if strict:
        fails.append(_issue("corrupt_media", f"item {iid} ({field}): expected media reference dict {{'file'|'media': ...}}, got {type(val).__name__}", id=iid, field=field))
    return val


def _scan_items(path):
    items, fails, seen = [], [], {}
    if not path.is_file():
        return items, [_issue("missing_items", f"missing {path}")]
    try:
        lines = path.read_text(encoding="utf-8").split("\n")
    except (UnicodeDecodeError, OSError) as error:
        return items, [_issue("malformed_item", f"{path}: {error}")]
    for no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line, parse_constant=_reject_constant)
        except ValueError as error:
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


def _verify_manifest(files, media_root, cache, fails):
    files_root = files.resolve()
    try:
        manifest = json.loads((files / "manifest.json").read_text(encoding="utf-8"), parse_constant=_reject_constant)
    except (FileNotFoundError, ValueError, UnicodeDecodeError, OSError) as error:
        fails.append(_issue("corrupt_manifest", f"invalid or missing manifest.json: {error}"))
        return
    if not isinstance(manifest, dict):
        fails.append(_issue("corrupt_manifest", "manifest.json must be a JSON object"))
        return
    fmap = manifest.get("files")
    media_list = manifest.get("media")
    if (manifest.get("format") != 1 or not isinstance(fmap, dict)
            or not ({"task.toml", "items.jsonl"} <= set(fmap))
            or not isinstance(media_list, list) or not all(isinstance(m, str) for m in media_list)):
        fails.append(_issue("corrupt_manifest", "manifest.json missing valid format/files/media fields"))
        return
    content = {"format": manifest["format"], "files": fmap, "media": media_list}
    expected_id = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]
    if manifest.get("id") != expected_id:
        fails.append(_issue("corrupt_manifest", f"manifest id {manifest.get('id')!r} does not match content hash {expected_id!r}"))
    if files.parent.name == "versions" and files.name != expected_id:
        fails.append(_issue("corrupt_manifest", f"frozen directory {files.name!r} does not match manifest hash {expected_id!r}"))
    listed_resolved = set()
    for name, expected in fmap.items():
        if not isinstance(name, str) or not name or Path(name).is_absolute():
            fails.append(_issue("corrupt_manifest", f"invalid manifest file path {name!r}"))
            continue
        target = (files / name).resolve()
        if not target.is_relative_to(files_root):
            fails.append(_issue("corrupt_manifest", f"manifest file path {name!r} escapes frozen version folder"))
            continue
        listed_resolved.add(target)
        try:
            with open(target, "rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError as error:
            fails.append(_issue("corrupt_manifest", f"frozen file {name}: {error}"))
            continue
        if actual != expected:
            fails.append(_issue("corrupt_manifest", f"frozen file {name} hash mismatch (expected {str(expected)[:12]}, got {actual[:12]})"))
    for actual_path in sorted(files.rglob("*")):
        if actual_path.is_file() and actual_path.name != "manifest.json":
            if actual_path.resolve() not in listed_resolved:
                rel = actual_path.relative_to(files)
                fails.append(_issue("corrupt_manifest", f"unlisted file in frozen version: {rel}"))
    for mname in media_list:
        if not gold.MEDIA.fullmatch(mname):
            fails.append(_issue("corrupt_manifest", f"invalid media entry in manifest: {mname!r}"))
            continue
        _, _, err_kind, err_detail = _inspect_media(media_root / mname, cache, mname.split(".", 1)[0])
        if err_kind:
            fails.append(_issue("corrupt_manifest", f"manifest media {mname}: {err_detail}"))


def _load_set(spec, cache, *, split_field=None, key_fields=None, allow_auto_split=True):
    fails, warns = [], []
    try:
        folder, files = gold.open_set(spec)
    except gold.Invalid as error:
        return {"files": None, "task": None, "frozen": False, "split_field": None, "hash_fields": [], "pane_fields": [],
                "records": [], "media_keys": set(), "failures": [_issue("invalid_set", str(error))], "warnings": []}
    frozen = (files != folder) or (files / "manifest.json").is_file()
    base_folder = files.parent.parent if (files == folder and files.parent.name == "versions" and (files / "manifest.json").is_file()) else folder
    media_root = base_folder / "media"
    if frozen:
        _verify_manifest(files, media_root, cache, fails)
    task = None
    try:
        task = gold.load_task(files)
    except (gold.Invalid, FileNotFoundError, UnicodeDecodeError, OSError) as error:
        fails.append(_issue("invalid_task", str(error)))
    scanned, item_fails = _scan_items(files / "items.jsonl")
    fails.extend(item_fails)
    if split_field is not None:
        active_split = split_field
    elif allow_auto_split and any("split" in it for _, it in scanned):
        active_split = "split"
        if scanned and not any(_valid_split(it.get("split")) for _, it in scanned):
            fails.append(_issue("invalid_split_field", "column 'split' exists but contains no valid non-empty string or integer values", field="split"))
    else:
        active_split = None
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
    root, mkeys, records = base_folder.resolve(), set(), []
    for no, item in scanned:
        iid = item["id"]
        for field in pane_fields:
            if field not in item:
                fails.append(_issue("missing_field", f"item {iid}: missing pane field {field!r}", id=iid, field=field))
        norm, mshas = {}, []
        for field, val in item.items():
            strict = (field in media_panes) or (task is None and isinstance(val, dict) and ("media" in val or "file" in val))
            norm[field] = _walk_media(val, field, iid, base_folder, media_root, root, frozen, strict, cache, mkeys, mshas, fails, warns)
        payload = {k: norm[k] for k in hash_fields if k in norm and k not in ignore} if hash_fields else {k: v for k, v in norm.items() if k not in ignore}
        sval = item.get(active_split) if active_split else None
        records.append({"id": iid, "line": no, "item": item, "norm": norm,
                        "split": _norm_split(sval) if _valid_split(sval) else None,
                        "content_hash": _hash_json(payload), "media_shas": list(dict.fromkeys(mshas))})
    return {"files": files, "task": task, "frozen": frozen, "split_field": active_split, "hash_fields": hash_fields,
            "pane_fields": pane_fields, "records": records, "media_keys": mkeys, "failures": fails, "warnings": warns}


def _skew_entry(name, values, total_items, *, defined_classes=(), labeled_items=None):
    counts = collections.Counter(values)
    total_labels, n_items = sum(counts.values()), (sum(counts.values()) if labeled_items is None else labeled_items)
    for cls in defined_classes:
        counts.setdefault(str(cls), 0)
    if total_labels == 0:
        return {"name": name, "total_items": total_items, "labeled_items": 0, "total_labels": 0, "coverage": 0.0,
                "counts": dict(sorted(counts.items())), "shares": {}, "majority_class": None, "majority_share": None,
                "minority_class": None, "minority_share": None, "imbalance_ratio": None, "normalized_entropy": None,
                "missing_classes": sorted(c for c, n in counts.items() if n == 0)}
    nonzero = [(c, n) for c, n in counts.most_common() if n > 0]
    (maj_c, maj_n), (min_c, min_n) = nonzero[0], nonzero[-1]
    k = max(len(counts), len(defined_classes))
    ent = -sum((c / total_labels) * math.log2(c / total_labels) for c in counts.values() if c > 0) if k >= 2 else 0.0
    missing_cls = sorted(c for c, n in counts.items() if n == 0)
    return {"name": name, "total_items": total_items, "labeled_items": n_items, "total_labels": total_labels,
            "coverage": round(n_items / total_items, 4) if total_items else 0.0,
            "counts": dict(sorted(counts.items())), "shares": {c: round(n / total_labels, 4) for c, n in sorted(counts.items())},
            "majority_class": maj_c, "majority_share": round(maj_n / total_labels, 4), "_raw_majority_share": maj_n / total_labels,
            "minority_class": min_c, "minority_share": round(min_n / total_labels, 4),
            "imbalance_ratio": round(maj_n / min_n, 2) if len(nonzero) >= 2 and min_n > 0 else None,
            "_raw_imbalance_ratio": (maj_n / min_n) if len(nonzero) >= 2 and min_n > 0 else None,
            "normalized_entropy": round(ent / math.log2(k), 4) if k >= 2 else 0.0, "missing_classes": missing_cls}


def _valid_label_shape(rec):
    return (isinstance(rec, dict) and isinstance(rec.get("item"), str) and isinstance(rec.get("labeller"), str)
            and isinstance(rec.get("revision"), int) and not isinstance(rec.get("revision"), bool) and rec["revision"] >= 1
            and rec.get("skip") in (None, False, True) and (rec.get("skip") is True or isinstance(rec.get("answers"), dict)))


def _audit_labels(files, task, records, label_field=None):
    fails, warns, skew, valid, unchecked = [], [], [], [], []
    by_id, total, lpath = {r["id"]: r["item"] for r in records}, len(records), files / "labels.jsonl"
    if lpath.is_file():
        try:
            label_records = gold.read_labels(lpath)
        except (gold.Invalid, UnicodeDecodeError, OSError) as error:
            fails.append(_issue("invalid_label", str(error)))
            label_records = []
        for no, rec in enumerate(label_records, 1):
            if not _valid_label_shape(rec):
                fails.append(_issue("invalid_label", f"labels.jsonl:{no}: malformed label record", line=no))
            elif rec["item"] not in by_id:
                fails.append(_issue("invalid_label", f"labels.jsonl:{no}: answer for unknown item {rec['item']!r}", id=rec["item"], line=no))
            else:
                if task is not None and rec.get("skip") is not True:
                    fails.extend(_issue("invalid_label", f"labels: {rec['item']} by {rec['labeller']} r{rec['revision']}: {p}", id=rec["item"], line=no)
                                 for p in gold.check_answers(task, rec.get("answers", {}), by_id[rec["item"]]))
                valid.append(rec)

    def _add(entry):
        raw_maj = entry.pop("_raw_majority_share", entry["majority_share"])
        raw_ratio = entry.pop("_raw_imbalance_ratio", entry["imbalance_ratio"])
        skew.append(entry)
        n = entry["labeled_items"]
        if n == 0:
            return
        nonzero_cnt = sum(1 for v in entry["counts"].values() if v > 0)
        if nonzero_cnt == 1:
            warns.append(_issue("single_class_labels", f"{entry['name']}: all {n} labeled items have class {entry['majority_class']!r}", target=entry["name"]))
        elif entry["total_labels"] >= 10 and (raw_maj >= SEVERE_MAJORITY_SHARE or (raw_ratio or 0) >= SEVERE_IMBALANCE_RATIO):
            warns.append(_issue("severe_label_skew", f"{entry['name']}: severe label skew — {entry['majority_class']!r} is {entry['majority_share'] * 100:.1f}% vs {entry['minority_class']!r} {entry['minority_share'] * 100:.1f}% (ratio {entry['imbalance_ratio']}x)", target=entry["name"]))
        if entry["missing_classes"] and nonzero_cnt >= 2:
            warns.append(_issue("absent_label_classes", f"{entry['name']}: configured class(es) absent from labels: {', '.join(entry['missing_classes'])}", target=entry["name"], classes=entry["missing_classes"]))
        if 0 < n < entry["total_items"]:
            warns.append(_issue("unlabeled_items", f"{entry['name']}: {entry['total_items'] - n} of {entry['total_items']} items have no label", target=entry["name"]))

    latest = gold.latest(valid)
    for q in (task["questions"] if task else ()):
        if q["kind"] not in ("choice", "scale"):
            unchecked.append(f"label_skew({q['id']}): skipped (question kind {q['kind']!r} is not discrete choice/scale)")
            continue
        qid = q["id"]
        dclasses = (
            [opt["value"] if isinstance(opt, dict) else opt for opt in q.get("options", [])]
            if q["kind"] == "choice"
            else list(range(q["range"][0], q["range"][1] + 1))
        )
        for pane in (q["panes"] if gold.per_pane(q) else [None]):
            vals, lids = [], set()
            for (iid, _), rec in sorted(latest.items()):
                if rec.get("skip") is True or qid not in rec.get("answers", {}):
                    continue
                ans = rec["answers"][qid]
                ans = ans.get(pane) if pane is not None and isinstance(ans, dict) else (None if pane is not None else ans)
                if ans is not None:
                    vals.append(str(ans))
                    lids.add(iid)
            _add(_skew_entry(f"labels:{qid}" + (f":{pane}" if pane else ""), vals, total, defined_classes=dclasses, labeled_items=len(lids)))
    if label_field is not None:
        vals = [json.dumps(v, sort_keys=True, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
                for r in records if (v := r["item"].get(label_field)) is not None and v != ""]
        if not vals and records:
            warns.append(_issue("missing_label_field", f"no items carry label field {label_field!r}", field=label_field))
        _add(_skew_entry(f"item:{label_field}", vals, total))
    return fails, warns, skew, unchecked


def audit(spec, *, against=(), split_field=None, label_field=None, key_fields=(), shared_media_fields=()):
    """Audit a gold set for split/cross-set leakage, duplicates, media integrity, and label skew."""
    norm_keys = list(dict.fromkeys(p.strip() for raw in (key_fields or ()) for p in str(raw).split(",") if p.strip()))
    shared_media = set(p.strip() for raw in (shared_media_fields or ()) for p in str(raw).split(",") if p.strip())
    cache = {}
    if split_field is not None and not str(split_field).strip():
        split_field_err = _issue("invalid_split_field", "--split-field cannot be empty")
        split_arg = None
    else:
        split_field_err = None
        split_arg = split_field.strip() if isinstance(split_field, str) else split_field
    primary = _load_set(spec, cache, split_field=split_arg, key_fields=norm_keys or None, allow_auto_split=(split_field_err is None))
    fails, warns, unchecked = list(primary["failures"]), list(primary["warnings"]), []
    if split_field_err:
        fails.append(split_field_err)
    if primary["files"] is None:
        return {"passed": False, "set": str(spec), "split_field": None, "hash_fields": [], "shared_media_fields": sorted(shared_media),
                "media_checks": [], "against": [str(a) for a in against], "unchecked": ["all checks skipped (invalid gold set)"],
                "summary": {"items": 0, "splits": {}, "media_files": 0, "failures": len(fails), "warnings": len(warns)},
                "failures": fails, "warnings": warns, "label_skew": []}

    records, active_split = primary["records"], primary["split_field"]
    if not records and not any(f["kind"] in ("missing_items", "malformed_item") for f in fails):
        fails.append(_issue("empty_set", f"{spec}: items.jsonl contains 0 items"))
    if key_fields and not norm_keys:
        fails.append(_issue("missing_key_fields", "--key-fields cannot be empty"))
    if "id" in norm_keys:
        fails.append(_issue("invalid_key_fields", "--key-fields cannot include 'id' (item ids are checked separately)"))
    if active_split and active_split in norm_keys:
        fails.append(_issue("invalid_key_fields", f"--key-fields cannot include split field {active_split!r}"))
    if split_arg is not None and records and all(r["split"] is None for r in records):
        fails.append(_issue("missing_split_field", f"no item has valid split field {split_arg!r}", field=split_arg))
    if norm_keys and records:
        if miss := [k for k in norm_keys if not any(k in r["item"] for r in records)]:
            fails.append(_issue("missing_key_fields", f"--key-fields not present in any item: {', '.join(miss)}", fields=miss))
        elif unhashed := [r["id"] for r in records if r["content_hash"] is None]:
            fails.append(_issue("missing_key_fields", f"{len(unhashed)} item(s) lack all --key-fields {norm_keys}: {', '.join(unhashed[:6])}", ids=unhashed[:10]))
    if shared_media and records:
        known_fields = set(primary["pane_fields"]) | {k for r in records for k in r["item"]}
        if unknown_sm := sorted(shared_media - known_fields):
            warns.append(_issue("unknown_shared_media_fields", f"--shared-media-fields not found in set: {', '.join(unknown_sm)}", fields=unknown_sm))

    by_content, by_media = collections.defaultdict(list), collections.defaultdict(list)
    split_counts, missing_split = collections.Counter(), 0
    for rec in records:
        if active_split:
            missing_split += rec["split"] is None
            if rec["split"] is not None:
                split_counts[rec["split"]] += 1
        if rec["content_hash"]:
            by_content[rec["content_hash"]].append(rec)
        for field, sha in rec["media_shas"]:
            by_media[sha].append((rec, field))
    if missing_split:
        warns.append(_issue("missing_split", f"{missing_split} items have no valid value for split field {active_split!r}", field=active_split))
    if not active_split or len(split_counts) < 2:
        unchecked.append(f"split_leakage: unchecked ({'no split column' if not active_split else f'only {len(split_counts)} split'})")

    leaked = set()
    for ch, group in by_content.items():
        if len(group) < 2:
            continue
        splits = {r["split"] for r in group if r["split"] is not None}
        has_none = any(r["split"] is None for r in group)
        ids = [r["id"] for r in group]
        if active_split and (len(splits) > 1 or (len(splits) >= 1 and has_none)):
            leaked.add(ch)
            sp_list = sorted(splits) + (["<missing>"] if has_none else [])
            fails.append(_issue("split_content_leakage", f"content hash {ch[:12]} leaks across splits {sp_list}: " + ", ".join(f"{r['id']} ({r['split'] or '<missing>'})" for r in group[:6]), ids=ids, splits=sp_list, content_hash=ch[:16]))
        else:
            warns.append(_issue("duplicate_content", f"exact duplicate content ({ch[:12]}) in items: {', '.join(ids[:6])}", ids=ids, content_hash=ch[:16]))
    if active_split and (len(split_counts) > 1 or (len(split_counts) >= 1 and missing_split)):
        for sha, entries in by_media.items():
            if all(f in shared_media for _, f in entries):
                continue
            splits = {r["split"] for r, _ in entries if r["split"] is not None}
            has_none = any(r["split"] is None for r, _ in entries)
            if not (len(splits) > 1 or (len(splits) >= 1 and has_none)):
                continue
            if len({r["content_hash"] for r, _ in entries}) == 1 and entries[0][0]["content_hash"] in leaked:
                continue
            ids, fields = sorted({r["id"] for r, _ in entries}), sorted({f for _, f in entries})
            sp_list = sorted(splits) + (["<missing>"] if has_none else [])
            fails.append(_issue("split_media_leakage", f"media {sha[:12]} ({', '.join(fields)}) leaks across splits {sp_list}: {', '.join(ids[:6])} (pass --shared-media-fields if intentional shared reference)", ids=ids, fields=fields, splits=sp_list, media_sha256=sha[:16]))

    primary_ids = {r["id"] for r in records}
    for other_spec in against:
        other, oname = _load_set(other_spec, cache, split_field=active_split, key_fields=norm_keys or None, allow_auto_split=False), str(other_spec)
        if other["files"] is None or not other["files"].is_dir() or not (other["files"] / "items.jsonl").is_file() or other["failures"] or not other["records"]:
            detail = other["failures"][0]["detail"] if other["failures"] else ("0 items in items.jsonl" if other["files"] else "missing set or items.jsonl")
            fails.append(_issue("invalid_against_set", f"--against {oname}: {detail}", set=oname))
            if not other["records"]:
                continue
        if norm_keys and (omiss := [k for k in norm_keys if any(k not in r["item"] for r in other["records"])]):
            fails.append(_issue("missing_key_fields", f"--against {oname}: some items missing --key-fields {', '.join(omiss)}", set=oname, fields=omiss))
        if shared := sorted(primary_ids & {r["id"] for r in other["records"]}):
            fails.append(_issue("split_id_leakage", f"{len(shared)} item id(s) shared with {oname}: {', '.join(shared[:6])}", against=oname, ids=shared))
        same_schema = set(primary["hash_fields"]) == set(other["hash_fields"])
        single_renamed = (not norm_keys and not same_schema and len(primary["hash_fields"]) == 1 and len(other["hash_fields"]) == 1)
        common_fields = [k for k in primary["hash_fields"] if k in set(other["hash_fields"])] if (not norm_keys and not same_schema) else []
        if not norm_keys and not same_schema and primary["hash_fields"] and other["hash_fields"]:
            mode_note = "comparing sole pane value" if single_renamed else (f"comparing shared fields {common_fields}" if common_fields else "skipping text content hash (pass --key-fields to align)")
            warns.append(_issue("against_schema_mismatch", f"--against {oname} pane fields {other['hash_fields']} differ from {primary['hash_fields']}; {mode_note}", against=oname))
            if not single_renamed:
                unchecked.append(f"against({oname}): schema mismatch ({primary['hash_fields']} vs {other['hash_fields']}); {mode_note}")
        single_map = collections.defaultdict(list)
        if single_renamed:
            for r in records:
                if primary["hash_fields"][0] in r["norm"]:
                    single_map[_hash_json([r["norm"][primary["hash_fields"][0]]])].append(r["id"])
        common_map = collections.defaultdict(list)
        if common_fields:
            for r in records:
                if (ch := _hash_json({k: r["norm"][k] for k in common_fields if k in r["norm"]})):
                    common_map[ch].append(r["id"])
        cross, rep_media = set(), set()
        for rec in other["records"]:
            h, pids, label = None, [], "content hash"
            if same_schema and rec["content_hash"] in by_content:
                h, pids = rec["content_hash"], [r["id"] for r in by_content[rec["content_hash"]]]
            elif single_renamed and other["hash_fields"][0] in rec["norm"]:
                sh = _hash_json([rec["norm"][other["hash_fields"][0]]])
                if sh in single_map:
                    h, pids, label = sh, single_map[sh], "pane value"
            elif common_fields:
                ch = _hash_json({k: rec["norm"][k] for k in common_fields if k in rec["norm"]})
                if ch in common_map:
                    h, pids, label = ch, common_map[ch], f"shared fields ({','.join(common_fields)})"
            if h is not None and (h, rec["id"]) not in cross:
                cross.add((h, rec["id"]))
                fails.append(_issue("split_content_leakage", f"{label} ({h[:12]}) leaks into {oname} ({', '.join(pids[:4])} <-> {rec['id']})", against=oname, ids=pids, other_id=rec["id"], content_hash=h[:16]))
            for field, sha in rec["media_shas"]:
                if sha in by_media and sha not in rep_media and not (field in shared_media and all(pf in shared_media for _, pf in by_media[sha])):
                    rep_media.add(sha)
                    pids = sorted({r["id"] for r, _ in by_media[sha]})
                    fails.append(_issue("split_media_leakage", f"media {sha[:12]} ({field}) leaks into {oname} ({', '.join(pids[:4])} <-> {rec['id']})", against=oname, ids=pids, other_id=rec["id"], media_sha256=sha[:16]))

    lfails, lwarns, skew, lunchecked = _audit_labels(primary["files"], primary["task"], records, label_field=label_field)
    fails.extend(lfails)
    warns.extend(lwarns)
    unchecked.extend(lunchecked)
    media_checks = (list(MEDIA_CHECKS_BASE) + (["sha256_manifest"] if primary["frozen"] else [])) if primary["media_keys"] or primary["frozen"] else []
    if not primary["media_keys"]:
        unchecked.append("media: 0 media files found")
    return {"passed": not fails, "set": str(spec), "split_field": active_split, "hash_fields": primary["hash_fields"],
            "shared_media_fields": sorted(shared_media), "media_checks": media_checks, "against": [str(a) for a in against],
            "unchecked": unchecked,
            "summary": {"items": len(records), "splits": dict(sorted(split_counts.items())),
                        "media_files": len(primary["media_keys"]), "failures": len(fails), "warnings": len(warns)},
            "failures": fails, "warnings": warns, "label_skew": skew}


def format_report(result):
    s = result["summary"]
    mc = ", ".join(result.get("media_checks", [])) or "none"
    lines = [f"{result['set']}: {'PASS' if result['passed'] else 'FAIL'} ({s['items']} items, {s['media_files']} media files, {s['failures']} failures, {s['warnings']} warnings)",
             f"  media checks: {mc} (format decoding not run)"]
    if s["splits"]:
        lines.append(f"  splits ({result['split_field']}): " + ", ".join(f"{k}={v}" for k, v in s["splits"].items()))
    for note in result.get("unchecked", []):
        lines.append(f"  UNCHECKED: {note}")
    for e in result["label_skew"]:
        if e["labeled_items"] == 0:
            lines.append(f"  labels {e['name']}: 0/{e['total_items']} labeled")
        else:
            dist = ", ".join(f"{k}={v}" for k, v in e["counts"].items())
            ratio = f", ratio {e['imbalance_ratio']}x" if e["imbalance_ratio"] is not None else ""
            lines.append(f"  labels {e['name']}: {e['labeled_items']}/{e['total_items']} labeled ({dist}; H={e['normalized_entropy']:.2f}{ratio})")
    return "\n".join(lines + [f"  FAIL [{f['kind']}]: {f['detail']}" for f in result["failures"]] + [f"  WARN [{w['kind']}]: {w['detail']}" for w in result["warnings"]])
