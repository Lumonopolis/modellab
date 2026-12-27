"""Gold-set preflight audit: leakage, duplicates, media integrity, and label skew.

Pure standard library (no Pillow/OpenCV) so `modellab gold audit` runs in milliseconds
before any GPU step burns. Fails closed when any structural, leakage, duplicate, or
media-integrity failure is found.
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
_CHUNK_READ = 65536


def _validate_png(handle, size):
    if size < 33:
        return "invalid PNG header"
    handle.seek(0)
    head = handle.read(24)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        return "invalid PNG header"
    ihdr_len = int.from_bytes(head[8:12], "big")
    if head[12:16] != b"IHDR" or ihdr_len != 13:
        return "corrupt PNG IHDR chunk"
    width = int.from_bytes(head[16:20], "big")
    height = int.from_bytes(head[20:24], "big")
    if width == 0 or height == 0:
        return "PNG has zero dimensions"

    pos = 8
    saw_idat = False
    while pos + 12 <= size:
        handle.seek(pos)
        hdr = handle.read(8)
        if len(hdr) < 8:
            return "truncated PNG chunk"
        chunk_len = int.from_bytes(hdr[:4], "big")
        chunk_type = hdr[4:8]
        end = pos + 12 + chunk_len
        if end > size:
            return "truncated PNG chunk"
        if chunk_type == b"IDAT":
            saw_idat = True
        elif chunk_type == b"IEND":
            if chunk_len != 0:
                return "corrupt PNG IEND chunk"
            return None if saw_idat else "corrupt PNG (missing IDAT)"
        pos = end
    return "truncated PNG (missing IEND)"


def _validate_jpeg(handle, size):
    if size < 4:
        return "invalid JPEG header"
    handle.seek(0)
    head = handle.read(3)
    if head != b"\xff\xd8\xff":
        return "invalid JPEG header"
    # Fast path: standard JPEG ending with EOI
    tail_len = min(64, size)
    handle.seek(size - tail_len)
    if handle.read(tail_len).rstrip(b"\x00\r\n ").endswith(b"\xff\xd9"):
        return None
    # Walk segments to SOS (FF DA) to support appended trailers (Motion Photos, Ultra HDR, MPF)
    # without falsely matching EXIF thumbnail EOIs before SOS.
    pos = 2
    sos_end = None
    while pos + 2 <= size:
        handle.seek(pos)
        b = handle.read(2)
        if len(b) < 2 or b[0] != 0xFF:
            break
        marker = b[1]
        while marker == 0xFF and pos + 2 <= size:
            pos += 1
            nxt = handle.read(1)
            if not nxt:
                break
            marker = nxt[0]
        if marker == 0xD9:  # EOI before SOS -> malformed
            return "corrupt JPEG (EOI before SOS)"
        if marker in (0x01,) or (0xD0 <= marker <= 0xD8):
            pos += 2
            continue
        seg_len_bytes = handle.read(2)
        if len(seg_len_bytes) < 2:
            return "truncated JPEG segment"
        seg_len = int.from_bytes(seg_len_bytes, "big")
        if seg_len < 2 or pos + 2 + seg_len > size:
            return "truncated JPEG segment"
        pos += 2 + seg_len
        if marker == 0xDA:  # Start of Scan
            sos_end = pos
            break
    if sos_end is None:
        return "truncated JPEG (missing SOS/EOI)"
    # Scan entropy data + trailer after SOS for EOI (FF D9) in chunks
    handle.seek(sos_end)
    prev = b""
    while True:
        chunk = handle.read(_CHUNK_READ)
        if not chunk:
            return "truncated JPEG (missing EOI marker)"
        if b"\xff\xd9" in (prev + chunk):
            return None
        prev = chunk[-1:]


def _validate_webp(handle, size):
    if size < 12:
        return "invalid WebP header"
    handle.seek(0)
    head = handle.read(12)
    if head[:4] != b"RIFF" or head[8:12] != b"WEBP":
        return "invalid WebP header"
    riff_size = int.from_bytes(head[4:8], "little")
    if riff_size + 8 > size:
        return "truncated WebP file"
    return None


def _validate_gif(handle, size):
    if size < 14:
        return "invalid GIF header"
    handle.seek(0)
    head = handle.read(10)
    if head[:6] not in (b"GIF87a", b"GIF89a"):
        return "invalid GIF header"
    width = int.from_bytes(head[6:8], "little")
    height = int.from_bytes(head[8:10], "little")
    if width == 0 or height == 0:
        return "GIF has zero dimensions"
    tail_len = min(64, size)
    handle.seek(size - tail_len)
    if not handle.read(tail_len).rstrip(b"\x00\r\n ").endswith(b"\x3b"):
        return "truncated GIF (missing trailer)"
    return None


def _validate_bmp(handle, size):
    if size < 26:
        return "invalid BMP header"
    handle.seek(0)
    head = handle.read(6)
    if head[:2] != b"BM":
        return "invalid BMP header"
    declared = int.from_bytes(head[2:6], "little")
    if declared > size:
        return "truncated BMP file"
    return None


def _validate_wav(handle, size):
    if size < 12:
        return "invalid WAV header"
    handle.seek(0)
    head = handle.read(12)
    if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return "invalid WAV header"
    return None


def _validate_bmff(handle, size):
    if size < 12:
        return "invalid MP4/MOV header"
    handle.seek(0)
    head = handle.read(12)
    if head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free"):
        return None
    return "invalid MP4/MOV header (missing ftyp/atom box)"


def _validate_mp3(handle, size):
    if size < 4:
        return "truncated MP3 file"
    handle.seek(0)
    head = handle.read(4)
    if head[:3] == b"ID3" or (head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return None
    return "invalid MP3 header"


def _validate_flac(handle, size):
    if size < 8:
        return "invalid FLAC header"
    handle.seek(0)
    return None if handle.read(4) == b"fLaC" else "invalid FLAC header"


def _validate_ogg(handle, size):
    if size < 8:
        return "invalid Ogg header"
    handle.seek(0)
    return None if handle.read(4) == b"OggS" else "invalid Ogg header"


def _validate_pdf(handle, size):
    if size < 8:
        return "invalid PDF header"
    handle.seek(0)
    if b"%PDF-" not in handle.read(min(1024, size)):
        return "invalid PDF header"
    tail_len = min(1024, size)
    handle.seek(size - tail_len)
    if b"%%EOF" not in handle.read(tail_len):
        return "truncated PDF (missing %%EOF)"
    return None


_FORMAT_CHECKERS = {
    ".png": _validate_png,
    ".jpg": _validate_jpeg,
    ".jpeg": _validate_jpeg,
    ".webp": _validate_webp,
    ".gif": _validate_gif,
    ".bmp": _validate_bmp,
    ".wav": _validate_wav,
    ".mp4": _validate_bmff,
    ".mov": _validate_bmff,
    ".m4a": _validate_bmff,
    ".m4v": _validate_bmff,
    ".mp3": _validate_mp3,
    ".flac": _validate_flac,
    ".ogg": _validate_ogg,
    ".pdf": _validate_pdf,
}


def _inspect_media_file(path, cache, expected_sha=None):
    """Stream-hash and structurally validate a media file. Returns (real_key_or_none, sha, err_kind, err_detail)."""
    if not path.is_file():
        return None, None, "missing_media", f"missing media file {path}"
    real_key = os.path.realpath(path)
    if real_key in cache:
        digest, err_kind, err_detail = cache[real_key]
    else:
        try:
            size = os.path.getsize(real_key)
            if size == 0:
                result = (None, "corrupt_media", f"empty media file (0 bytes): {path}")
                cache[real_key] = result
                return real_key, *result
            with open(real_key, "rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
                checker = _FORMAT_CHECKERS.get(path.suffix.lower())
                problem = checker(handle, size) if checker else None
        except OSError as error:
            result = (None, "corrupt_media", f"cannot read media file {path}: {error}")
            cache[real_key] = result
            return real_key, *result
        if problem:
            result = (digest, "corrupt_media", f"{path.name}: {problem}")
        else:
            result = (digest, None, None)
        cache[real_key] = result
        err_kind, err_detail = result[1], result[2]

    if err_kind is not None:
        return real_key, digest, err_kind, err_detail
    if expected_sha and digest != expected_sha:
        return real_key, digest, "corrupt_media", (
            f"{path.name}: content hash mismatch (expected {expected_sha[:12]}, got {digest[:12]})"
        )
    return real_key, digest, None, None


def _scan_items(items_path):
    """Read items.jsonl collecting all parse/id/duplicate-id issues instead of stopping on the first."""
    items = []
    failures = []
    seen_ids = {}
    if not items_path.is_file():
        failures.append({"kind": "missing_items", "detail": f"missing {items_path}"})
        return items, failures
    try:
        text = items_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        failures.append({"kind": "malformed_item", "detail": f"{items_path}: file is not valid UTF-8"})
        return items, failures

    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            failures.append({"kind": "malformed_item", "line": line_no, "detail": f"{items_path.name}:{line_no}: {error}"})
            continue
        if not isinstance(item, dict):
            failures.append({"kind": "malformed_item", "line": line_no,
                             "detail": f"{items_path.name}:{line_no}: item must be a JSON object"})
            continue
        item_id = item.get("id")
        if not isinstance(item_id, str) or not gold.ID.fullmatch(item_id):
            failures.append({"kind": "malformed_item", "line": line_no,
                             "detail": f"{items_path.name}:{line_no}: invalid or missing item id {item_id!r}"})
            continue
        if item_id in seen_ids:
            failures.append({"kind": "duplicate_id", "id": item_id, "line": line_no,
                             "detail": f"{items_path.name}:{line_no}: duplicate item id {item_id!r} (first on line {seen_ids[item_id]})"})
            continue
        seen_ids[item_id] = line_no
        items.append((line_no, item))
    return items, failures


def _is_media_ref(value):
    return isinstance(value, dict) and ("media" in value or "file" in value) and set(value) <= {"media", "file"}


def _is_valid_split_val(val):
    return (isinstance(val, str) and bool(val)) or (isinstance(val, int) and not isinstance(val, bool))


def _content_hash(item, media_shas, ignore_fields):
    payload = {}
    for key, value in item.items():
        if key in ignore_fields:
            continue
        if key in media_shas:
            payload[key] = {"__media_sha256__": media_shas[key]}
        else:
            payload[key] = value
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _verify_frozen_manifest(files, failures):
    manifest_path = files / "manifest.json"
    if not manifest_path.is_file():
        failures.append({"kind": "corrupt_manifest", "detail": f"frozen version missing {manifest_path.name}"})
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as error:
        failures.append({"kind": "corrupt_manifest", "detail": f"invalid {manifest_path.name}: {error}"})
        return
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        failures.append({"kind": "corrupt_manifest", "detail": f"{manifest_path.name}: missing files hash table"})
        return
    for name, expected in manifest["files"].items():
        target = files / name
        if not target.is_file():
            failures.append({"kind": "corrupt_manifest", "detail": f"frozen file missing: {name}"})
            continue
        with open(target, "rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            failures.append({"kind": "corrupt_manifest",
                             "detail": f"frozen file {name} hash mismatch (expected {str(expected)[:12]}, got {actual[:12]})"})


def _load_set_index(spec, cache, split_field=None):
    """Load one gold set and extract its items, media hashes, content hashes, and structural failures."""
    failures = []
    warnings = []
    try:
        folder, files = gold.open_set(spec)
    except gold.Invalid as error:
        return {"spec": str(spec), "folder": None, "files": None, "task": None, "records": [],
                "media_keys": set(), "failures": [{"kind": "invalid_set", "detail": str(error)}], "warnings": []}

    frozen = files != folder
    if frozen:
        _verify_frozen_manifest(files, failures)

    task = None
    try:
        task = gold.load_task(files)
    except (gold.Invalid, FileNotFoundError) as error:
        failures.append({"kind": "invalid_task", "detail": str(error)})

    scanned, item_failures = _scan_items(files / "items.jsonl")
    failures.extend(item_failures)

    active_split = split_field
    if active_split is None and any(_is_valid_split_val(item.get("split")) for _, item in scanned):
        active_split = "split"

    ignore = {"id"} | ({active_split} if active_split else set())
    pane_fields = []
    if task is not None:
        for pane in task["panes"]:
            pane_fields.append(pane["field"])
            if pane["show"] == "diff":
                pane_fields.append(pane["against"])

    folder_root = folder.resolve()
    media_keys = set()
    records = []
    for line_no, item in scanned:
        item_id = item["id"]
        for field in pane_fields:
            if field not in item:
                failures.append({"kind": "missing_field", "id": item_id, "field": field,
                                 "detail": f"item {item_id}: missing pane field {field!r}"})
        media_shas = {}
        for field, value in item.items():
            if not _is_media_ref(value):
                continue
            expected_sha = None
            if frozen and "file" in value:
                failures.append({"kind": "corrupt_media", "id": item_id, "field": field,
                                 "detail": f"item {item_id} ({field}): frozen version contains unfrozen file reference {value['file']!r}"})
            if "media" in value:
                raw_media = str(value["media"])
                if not gold.MEDIA.fullmatch(raw_media):
                    failures.append({"kind": "corrupt_media", "id": item_id, "field": field,
                                     "detail": f"item {item_id}: {field} has invalid media name {raw_media!r}"})
                    continue
                expected_sha = raw_media.split(".", 1)[0]
            try:
                path = gold.media_path(folder, value)
            except gold.Invalid as error:
                failures.append({"kind": "corrupt_media", "id": item_id, "field": field,
                                 "detail": f"item {item_id}: {field}: {error}"})
                continue
            if path is None:
                continue
            if "file" in value and not Path(value["file"]).is_absolute():
                resolved_target = path.resolve()
                if not resolved_target.is_relative_to(folder_root):
                    warnings.append({"kind": "external_media_path", "id": item_id, "field": field,
                                     "detail": f"item {item_id} ({field}): relative path {value['file']!r} resolves outside set folder"})
            real_key, digest, err_kind, err_detail = _inspect_media_file(path, cache, expected_sha=expected_sha)
            if real_key is not None:
                media_keys.add(real_key)
            if err_kind is not None:
                failures.append({"kind": err_kind, "id": item_id, "field": field,
                                 "detail": f"item {item_id} ({field}): {err_detail}"})
            if digest is not None:
                media_shas[field] = digest

        c_hash = _content_hash(item, media_shas, ignore)
        split_val = item.get(active_split) if active_split else None
        records.append({
            "id": item_id,
            "line": line_no,
            "item": item,
            "split": None if split_val is None else str(split_val),
            "content_hash": c_hash,
            "media_shas": media_shas,
        })

    return {
        "spec": str(spec),
        "folder": folder,
        "files": files,
        "task": task,
        "split_field": active_split,
        "records": records,
        "media_keys": media_keys,
        "failures": failures,
        "warnings": warnings,
    }


def _skew_summary(name, values, total_items, *, defined_count=0, labeled_items=None):
    counts = collections.Counter(values)
    total_labels = sum(counts.values())
    n_items = total_labels if labeled_items is None else labeled_items
    if total_labels == 0:
        return {
            "name": name,
            "total_items": total_items,
            "labeled_items": 0,
            "total_labels": 0,
            "coverage": 0.0,
            "counts": {},
            "shares": {},
            "majority_class": None,
            "majority_share": None,
            "minority_class": None,
            "minority_share": None,
            "imbalance_ratio": None,
            "normalized_entropy": None,
        }
    ordered = counts.most_common()
    maj_cls, maj_cnt = ordered[0]
    min_cls, min_cnt = ordered[-1]
    shares = {cls: round(cnt / total_labels, 4) for cls, cnt in sorted(counts.items())}
    k = max(len(counts), defined_count)
    if k >= 2:
        entropy = -sum((cnt / total_labels) * math.log2(cnt / total_labels) for cnt in counts.values() if cnt > 0)
        norm_entropy = round(entropy / math.log2(k), 4)
    else:
        norm_entropy = 0.0
    ratio = round(maj_cnt / min_cnt, 2) if len(counts) >= 2 and min_cnt > 0 else None
    return {
        "name": name,
        "total_items": total_items,
        "labeled_items": n_items,
        "total_labels": total_labels,
        "coverage": round(n_items / total_items, 4) if total_items else 0.0,
        "counts": dict(sorted(counts.items())),
        "shares": shares,
        "majority_class": maj_cls,
        "majority_share": round(maj_cnt / total_labels, 4),
        "minority_class": min_cls,
        "minority_share": round(min_cnt / total_labels, 4),
        "imbalance_ratio": ratio,
        "normalized_entropy": norm_entropy,
    }


def _audit_labels(files, task, records, label_field=None):
    failures = []
    warnings = []
    skew = []
    by_id = {rec["id"]: rec["item"] for rec in records}
    total = len(records)

    label_records = []
    labels_path = files / "labels.jsonl"
    if labels_path.is_file():
        try:
            label_records = gold.read_labels(labels_path)
        except gold.Invalid as error:
            failures.append({"kind": "invalid_label", "detail": str(error)})

    valid_records = []
    for line_no, record in enumerate(label_records, 1):
        if not gold._record_shape(record):
            failures.append({"kind": "invalid_label", "line": line_no,
                             "detail": f"labels.jsonl:{line_no}: malformed label record"})
            continue
        if record["item"] not in by_id:
            failures.append({"kind": "invalid_label", "id": record["item"], "line": line_no,
                             "detail": f"labels.jsonl:{line_no}: answer for unknown item {record['item']!r}"})
            continue
        if task is not None and not record.get("skip"):
            for problem in gold.check_answers(task, record.get("answers", {}), by_id[record["item"]]):
                failures.append({"kind": "invalid_label", "id": record["item"], "line": line_no,
                                 "detail": f"labels: {record['item']} by {record['labeller']} r{record['revision']}: {problem}"})
        valid_records.append(record)

    latest = gold.latest(valid_records)
    if task is not None:
        for question in task["questions"]:
            if question["kind"] not in ("choice", "scale"):
                continue
            qid = question["id"]
            defined_count = (len(question.get("options", []))
                             if question["kind"] == "choice"
                             else (question["range"][1] - question["range"][0] + 1))
            targets = question["panes"] if gold.per_pane(question) else [None]
            for pane in targets:
                values = []
                labeled_ids = set()
                for (item_id, _who), rec in sorted(latest.items()):
                    if rec.get("skip") or qid not in rec.get("answers", {}):
                        continue
                    ans = rec["answers"][qid]
                    if pane is not None:
                        if not isinstance(ans, dict) or pane not in ans:
                            continue
                        ans = ans[pane]
                    if ans is not None:
                        values.append(str(ans))
                        labeled_ids.add(item_id)
                name = f"labels:{qid}" + (f":{pane}" if pane else "")
                entry = _skew_summary(name, values, total, defined_count=defined_count, labeled_items=len(labeled_ids))
                skew.append(entry)
                _collect_skew_warnings(entry, warnings)

    if label_field is not None:
        values = [str(rec["item"][label_field]) for rec in records
                  if label_field in rec["item"] and rec["item"][label_field] is not None]
        if not values and records:
            warnings.append({"kind": "missing_label_field", "field": label_field,
                             "detail": f"no items carry label field {label_field!r}"})
        entry = _skew_summary(f"item:{label_field}", values, total)
        skew.append(entry)
        _collect_skew_warnings(entry, warnings)

    return failures, warnings, skew


def _collect_skew_warnings(entry, warnings):
    labeled = entry["labeled_items"]
    if labeled == 0:
        return
    if len(entry["counts"]) == 1:
        warnings.append({"kind": "single_class_labels", "target": entry["name"],
                         "detail": f"{entry['name']}: all {labeled} labeled items have class {entry['majority_class']!r}"})
    elif entry["total_labels"] >= 10 and (
        entry["majority_share"] >= SEVERE_MAJORITY_SHARE
        or (entry["imbalance_ratio"] is not None and entry["imbalance_ratio"] >= SEVERE_IMBALANCE_RATIO)
    ):
        warnings.append({
            "kind": "severe_label_skew",
            "target": entry["name"],
            "detail": (f"{entry['name']}: severe label skew — {entry['majority_class']!r} is "
                       f"{entry['majority_share'] * 100:.1f}% vs {entry['minority_class']!r} "
                       f"{entry['minority_share'] * 100:.1f}% (ratio {entry['imbalance_ratio']}x)"),
        })
    if 0 < labeled < entry["total_items"]:
        missing = entry["total_items"] - labeled
        warnings.append({"kind": "unlabeled_items", "target": entry["name"],
                         "detail": f"{entry['name']}: {missing} of {entry['total_items']} items have no label"})


def audit(spec, *, against=(), split_field=None, label_field=None):
    """Audit a gold set for duplicates, split/cross-set leakage, corrupt/missing media, and label skew."""
    cache = {}
    primary = _load_set_index(spec, cache, split_field=split_field)
    failures = list(primary["failures"])
    warnings = list(primary["warnings"])

    if primary["files"] is None:
        return {
            "passed": False,
            "set": str(spec),
            "summary": {"items": 0, "splits": {}, "media_files": 0, "failures": len(failures), "warnings": len(warnings)},
            "failures": failures,
            "warnings": warnings,
            "label_skew": [],
        }

    records = primary["records"]
    primary_media_count = len(primary["media_keys"])
    active_split = primary["split_field"]
    if split_field is not None and records and all(rec["split"] is None for rec in records):
        failures.append({"kind": "missing_split_field", "field": split_field,
                         "detail": f"no item has split field {split_field!r}"})

    by_content = collections.defaultdict(list)
    by_media = collections.defaultdict(list)
    split_counts = collections.Counter()
    missing_split = 0
    for rec in records:
        if active_split:
            if rec["split"] is None:
                missing_split += 1
            else:
                split_counts[rec["split"]] += 1
        by_content[rec["content_hash"]].append(rec)
        for field, sha in rec["media_shas"].items():
            by_media[sha].append((rec, field))

    if missing_split:
        warnings.append({"kind": "missing_split", "field": active_split,
                         "detail": f"{missing_split} items have no value for split field {active_split!r}"})

    leaked_content_hashes = set()
    for c_hash, group in by_content.items():
        if len(group) < 2:
            continue
        splits = {rec["split"] for rec in group if rec["split"] is not None}
        ids = [rec["id"] for rec in group]
        if active_split and len(splits) > 1:
            leaked_content_hashes.add(c_hash)
            pairs = ", ".join(f"{rec['id']} ({rec['split']})" for rec in group[:6])
            failures.append({
                "kind": "split_content_leakage",
                "ids": ids,
                "splits": sorted(splits),
                "content_hash": c_hash[:16],
                "detail": f"content hash {c_hash[:12]} leaks across splits {sorted(splits)}: {pairs}",
            })
        else:
            failures.append({
                "kind": "duplicate_content",
                "ids": ids,
                "content_hash": c_hash[:16],
                "detail": f"exact duplicate content ({c_hash[:12]}) in items: {', '.join(ids[:6])}",
            })

    if active_split and len(split_counts) > 1:
        for sha, entries in by_media.items():
            splits = {rec["split"] for rec, _ in entries if rec["split"] is not None}
            if len(splits) <= 1:
                continue
            if len({rec["content_hash"] for rec, _ in entries}) == 1 and entries[0][0]["content_hash"] in leaked_content_hashes:
                continue
            ids = sorted({rec["id"] for rec, _ in entries})
            fields = sorted({field for _, field in entries})
            failures.append({
                "kind": "split_media_leakage",
                "ids": ids,
                "fields": fields,
                "splits": sorted(splits),
                "media_sha256": sha[:16],
                "detail": f"media {sha[:12]} ({', '.join(fields)}) leaks across splits {sorted(splits)}: {', '.join(ids[:6])}",
            })

    primary_ids = {rec["id"] for rec in records}
    primary_contents = collections.defaultdict(list)
    primary_media = collections.defaultdict(list)
    for rec in records:
        primary_contents[rec["content_hash"]].append(rec["id"])
        for field, sha in rec["media_shas"].items():
            primary_media[sha].append((rec["id"], field))

    for other_spec in against:
        other = _load_set_index(other_spec, cache, split_field=active_split)
        if other["files"] is None or not other["files"].is_dir() or not (other["files"] / "items.jsonl").is_file():
            detail = other["failures"][0]["detail"] if other["failures"] else "missing set or items.jsonl"
            failures.append({"kind": "invalid_against_set", "set": str(other_spec),
                             "detail": f"--against {other_spec}: {detail}"})
            continue
        other_name = str(other_spec)
        other_ids = {rec["id"] for rec in other["records"]}
        shared_ids = sorted(primary_ids & other_ids)
        if shared_ids:
            failures.append({
                "kind": "split_id_leakage",
                "against": other_name,
                "ids": shared_ids,
                "detail": f"{len(shared_ids)} item id(s) shared with {other_name}: {', '.join(shared_ids[:6])}",
            })
        cross_content_hashes = set()
        for rec in other["records"]:
            c_hash = rec["content_hash"]
            if c_hash in primary_contents and c_hash not in cross_content_hashes:
                cross_content_hashes.add(c_hash)
                failures.append({
                    "kind": "split_content_leakage",
                    "against": other_name,
                    "ids": primary_contents[c_hash],
                    "other_id": rec["id"],
                    "content_hash": c_hash[:16],
                    "detail": (f"content hash {c_hash[:12]} leaks into {other_name} "
                               f"({', '.join(primary_contents[c_hash][:4])} <-> {rec['id']})"),
                })
        reported_media = set()
        for rec in other["records"]:
            if rec["content_hash"] in cross_content_hashes:
                continue
            for field, sha in rec["media_shas"].items():
                if sha in primary_media and sha not in reported_media:
                    reported_media.add(sha)
                    p_ids = sorted({item_id for item_id, _ in primary_media[sha]})
                    failures.append({
                        "kind": "split_media_leakage",
                        "against": other_name,
                        "ids": p_ids,
                        "other_id": rec["id"],
                        "media_sha256": sha[:16],
                        "detail": (f"media {sha[:12]} ({field}) leaks into {other_name} "
                                   f"({', '.join(p_ids[:4])} <-> {rec['id']})"),
                    })

    label_failures, label_warnings, skew = _audit_labels(
        primary["files"], primary["task"], records, label_field=label_field,
    )
    failures.extend(label_failures)
    warnings.extend(label_warnings)

    return {
        "passed": len(failures) == 0,
        "set": str(spec),
        "split_field": active_split,
        "against": [str(a) for a in against],
        "summary": {
            "items": len(records),
            "splits": dict(sorted(split_counts.items())),
            "media_files": primary_media_count,
            "failures": len(failures),
            "warnings": len(warnings),
        },
        "failures": failures,
        "warnings": warnings,
        "label_skew": skew,
    }


def format_report(result):
    """Human-readable audit summary."""
    summary = result["summary"]
    verdict = "PASS" if result["passed"] else "FAIL"
    lines = [
        f"{result['set']}: {verdict} "
        f"({summary['items']} items, {summary['media_files']} media files, "
        f"{summary['failures']} failures, {summary['warnings']} warnings)",
    ]
    if summary["splits"]:
        split_text = ", ".join(f"{name}={count}" for name, count in summary["splits"].items())
        lines.append(f"  splits ({result['split_field']}): {split_text}")
    for entry in result["label_skew"]:
        if entry["labeled_items"] == 0:
            lines.append(f"  labels {entry['name']}: 0/{entry['total_items']} labeled")
            continue
        dist = ", ".join(f"{cls}={cnt}" for cls, cnt in entry["counts"].items())
        ratio = f", ratio {entry['imbalance_ratio']}x" if entry["imbalance_ratio"] is not None else ""
        lines.append(
            f"  labels {entry['name']}: {entry['labeled_items']}/{entry['total_items']} labeled "
            f"({dist}; H={entry['normalized_entropy']:.2f}{ratio})"
        )
    for failure in result["failures"]:
        lines.append(f"  FAIL [{failure['kind']}]: {failure['detail']}")
    for warning in result["warnings"]:
        lines.append(f"  WARN [{warning['kind']}]: {warning['detail']}")
    return "\n".join(lines)
