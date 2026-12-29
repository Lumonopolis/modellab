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
import re
import sys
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


def _no_duplicate_keys(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


MAX_JSON_DEPTH = 100


def _validate_json_values(root_obj):
    stack = [(root_obj, 0)]
    while stack:
        obj, depth = stack.pop()
        if depth > MAX_JSON_DEPTH:
            raise ValueError(f"JSON nesting exceeds maximum depth ({MAX_JSON_DEPTH})")
        if isinstance(obj, float):
            if not math.isfinite(obj):
                raise ValueError(f"non-finite JSON float {obj!r}")
        elif isinstance(obj, str):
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


class _MediaDigest:
    __slots__ = ("digest", "extras")

    def __init__(self, digest, extras):
        self.digest = digest
        self.extras = extras


def _loads_strict(text):
    try:
        obj = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
    except RecursionError:
        raise ValueError("JSON nesting exceeds maximum recursion depth") from None
    _validate_json_values(obj)
    return obj


def _valid_split(val):
    if isinstance(val, str):
        return bool(val.strip())
    return isinstance(val, int) and not isinstance(val, bool)


def _norm_split(val):
    return val.strip() if isinstance(val, str) else str(val)


def _norm_for_hash(obj):
    if obj is None:
        return ["null"]
    if isinstance(obj, bool):
        return ["b", obj]
    if isinstance(obj, _MediaDigest):
        return ["m", obj.digest, _norm_for_hash(obj.extras)]
    if isinstance(obj, int):
        return ["n", obj]
    if isinstance(obj, float):
        if obj == 0.0:
            return ["n", 0]
        return ["n", int(obj) if obj.is_integer() else obj]
    if isinstance(obj, str):
        return ["s", unicodedata.normalize("NFC", obj)]
    if isinstance(obj, dict):
        seen_nfc = {}
        collision = False
        for k in obj:
            raw_k = str(k)
            nk = unicodedata.normalize("NFC", raw_k)
            if nk in seen_nfc:
                collision = True
            seen_nfc[nk] = raw_k
        if collision:
            return ["dc", sorted([unicodedata.normalize("NFC", str(k)), str(k), _norm_for_hash(v)] for k, v in obj.items())]
        return ["d", sorted([unicodedata.normalize("NFC", str(k)), _norm_for_hash(v)] for k, v in obj.items())]
    if isinstance(obj, list):
        return ["l", [_norm_for_hash(v) for v in obj]]
    return ["o", str(obj)]


def _hash_json(obj):
    if not obj:
        return None
    raw = json.dumps(_norm_for_hash(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _inspect_media(path, cache, expected_sha=None):
    try:
        if not path.is_file():
            return None, None, "missing_media", f"missing media file {path}"
        key = os.path.realpath(path)
    except (OSError, ValueError) as error:
        return None, None, "corrupt_media", f"invalid media path ({error}): {path!r}"
    if key not in cache:
        try:
            if os.path.getsize(key) == 0:
                cache[key] = (None, "corrupt_media", "empty media file (0 bytes)")
            else:
                with open(key, "rb") as handle:
                    cache[key] = (hashlib.file_digest(handle, "sha256").hexdigest(), None, None)
        except (OSError, ValueError) as error:
            cache[key] = (None, "corrupt_media", f"cannot read media file ({error})")
    digest, err_kind, err_msg = cache[key]
    err_detail = f"{err_msg}: {path}" if err_kind else None
    if err_kind is None and expected_sha and digest != expected_sha:
        err_kind = "corrupt_media"
        err_detail = f"{path.name}: content hash mismatch (expected {expected_sha[:12]}, got {digest[:12]})"
    return key, digest, err_kind, err_detail


_TOOL_ARG_KEYS = frozenset({"tool_calls", "function_call", "functionCall", "tool_use", "arguments", "args"})
_SET_META_FILES = frozenset({"task.toml", "items.jsonl", "labels.jsonl", "manifest.json"})
_MEDIA_DICT_KEYS = frozenset({"file", "media", "alt", "caption", "label", "title", "type", "mime", "mime_type", "role", "width", "height", "detail", "filename"})
_TYPED_MEDIA_TYPES = frozenset({"image", "audio", "video", "media", "file", "document"})
_MEDIA_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".svg",
    ".mp3", ".wav", ".flac", ".ogg", ".m4a", ".mp4", ".mov", ".webm", ".mkv", ".pdf",
})


def _walk_media(val, field, iid, folder, media_root, root, frozen, strict, pane_show, cache,
                mkeys, mshas, seen_media, fails, warns, unchecked, *, top_level=True, depth=0, in_tool_arg=False):
    if isinstance(val, dict) and str(val.get("type") or "").lower() == "tool_use":
        in_tool_arg = True
    if isinstance(val, dict) and ("media" in val or "file" in val):
        # Chat messages may carry "media": null (no attachment); nested tool args at depth >= 2 stay non-strict.
        if pane_show == "chat" and ("media" in val and val["media"] is None and "file" not in val):
            return {k: _walk_media(v, field, iid, folder, media_root, root, frozen, False, pane_show, cache,
                                   mkeys, mshas, seen_media, fails, warns, unchecked, top_level=False, depth=depth + 1,
                                   in_tool_arg=in_tool_arg or (k in _TOOL_ARG_KEYS))
                    for k, v in val.items()}
        if pane_show == "chat" and ("file" in val and val["file"] is None and "media" not in val):
            return {k: _walk_media(v, field, iid, folder, media_root, root, frozen, False, pane_show, cache,
                                   mkeys, mshas, seen_media, fails, warns, unchecked, top_level=False, depth=depth + 1,
                                   in_tool_arg=in_tool_arg or (k in _TOOL_ARG_KEYS))
                    for k, v in val.items()}
        # Top-level declared pane dicts (matching gold.media_path), direct chat message dicts, typed media blocks (e.g. {"type": "image", "file": ...}), and top-level bare refs are checked strictly.
        bare_ref = set(val) <= {"file", "media"} and isinstance(val.get("file", val.get("media")), str)
        top_pane_media = top_level and depth == 0 and pane_show is not None and isinstance(val.get("file", val.get("media")), str)
        typed_media = (not in_tool_arg) and str(val.get("type") or "").strip().lower() in _TYPED_MEDIA_TYPES and isinstance(val.get("file", val.get("media")), str)
        eff_strict = strict or (pane_show == "chat" and depth <= 1) or top_pane_media or typed_media or (top_level and (pane_show not in (None, "fields", "chat") or (pane_show != "chat" and bare_ref)))
        if in_tool_arg and not eff_strict:
            raw_arg = val.get("file") if isinstance(val.get("file"), str) else None
            if raw_arg and "\x00" not in raw_arg:
                try:
                    ap = Path(raw_arg)
                    if (ap if ap.is_absolute() else folder / ap).is_file():
                        unchecked.append(f"tool_arg_file({iid}.{field}): skipped {raw_arg!r} inside tool call arguments")
                except (OSError, ValueError, RuntimeError):
                    pass
            return {k: _walk_media(v, field, iid, folder, media_root, root, frozen, False, pane_show, cache,
                                   mkeys, mshas, seen_media, fails, warns, unchecked, top_level=False, depth=depth + 1,
                                   in_tool_arg=True)
                    for k, v in val.items()}
        if "media" in val and "file" in val and eff_strict:
            fails.append(_issue("corrupt_media", f"item {iid} ({field}): media dict cannot contain both 'file' and 'media'", id=iid, field=field))
            return val
        expected_sha = None
        if "media" in val:
            raw = val["media"]
            if not isinstance(raw, str) or not raw or not gold.MEDIA.fullmatch(raw):
                if eff_strict:
                    fails.append(_issue("corrupt_media", f"item {iid} ({field}): invalid media name {raw!r}", id=iid, field=field))
                    return val
                return {k: _walk_media(v, field, iid, folder, media_root, root, frozen, False, pane_show, cache,
                                       mkeys, mshas, seen_media, fails, warns, unchecked, top_level=False, depth=depth + 1,
                                       in_tool_arg=in_tool_arg or (k in _TOOL_ARG_KEYS))
                        for k, v in val.items()}
            seen_media.add(raw)
            path, expected_sha = media_root / raw, raw.split(".", 1)[0]
            try:
                if not path.resolve().is_relative_to(root):
                    warns.append(_issue("external_media_path", f"item {iid} ({field}): media {raw!r} resolves outside set folder", id=iid, field=field))
            except (OSError, ValueError, RuntimeError):
                pass
        else:
            raw = val["file"]
            if not isinstance(raw, str) or not raw or "\x00" in raw:
                if eff_strict:
                    fails.append(_issue("corrupt_media", f"item {iid} ({field}): invalid media file path {raw!r}", id=iid, field=field))
                return {k: _walk_media(v, field, iid, folder, media_root, root, frozen, False, pane_show, cache,
                                       mkeys, mshas, seen_media, fails, warns, unchecked, top_level=False, depth=depth + 1,
                                       in_tool_arg=in_tool_arg or (k in _TOOL_ARG_KEYS))
                        for k, v in val.items()}
            p = Path(raw)
            path = p if p.is_absolute() else folder / p
            if not eff_strict:
                # Undeclared provenance dicts (e.g. source={"file": "raw/c.csv", "line": 12}) with non-media keys are metadata, not attached media.
                is_provenance_meta = (pane_show is None and not (set(val) <= _MEDIA_DICT_KEYS))
                try:
                    exists = path.is_file()
                    is_meta_file = exists and path.resolve().parent == root and path.name in _SET_META_FILES
                except (OSError, ValueError, RuntimeError):
                    return val
                if is_provenance_meta or is_meta_file:
                    if is_provenance_meta and exists:
                        unchecked.append(f"provenance_file({iid}.{field}): skipped metadata file reference {raw!r} in undeclared field")
                    return {k: _walk_media(v, field, iid, folder, media_root, root, frozen, False, pane_show, cache,
                                           mkeys, mshas, seen_media, fails, warns, unchecked, top_level=False, depth=depth + 1,
                                           in_tool_arg=in_tool_arg or (k in _TOOL_ARG_KEYS))
                            for k, v in val.items()}
                if not exists:
                    # Pure nested media dicts naming a recognized media extension (e.g. tool_result={"file": "missing-img.png"}) fail closed.
                    if set(val) <= _MEDIA_DICT_KEYS and p.suffix.lower() in _MEDIA_EXTS:
                        fails.append(_issue("missing_media", f"item {iid} ({field}): missing file {raw}", id=iid, field=field))
                        return val
                    return {k: _walk_media(v, field, iid, folder, media_root, root, frozen, False, pane_show, cache,
                                           mkeys, mshas, seen_media, fails, warns, unchecked, top_level=False, depth=depth + 1,
                                           in_tool_arg=in_tool_arg or (k in _TOOL_ARG_KEYS))
                            for k, v in val.items()}
                if frozen:
                    unchecked.append(f"frozen_nested_file({iid}.{field}): {raw!r} is outside manifest.json media inventory")
            if frozen and eff_strict:
                fails.append(_issue("corrupt_media", f"item {iid} ({field}): frozen version contains unfrozen file reference {raw!r}", id=iid, field=field))
            try:
                if not path.resolve().is_relative_to(root):
                    warns.append(_issue("external_media_path", f"item {iid} ({field}): path {raw!r} resolves outside set folder", id=iid, field=field))
            except (OSError, ValueError, RuntimeError):
                pass
        key, digest, err_kind, err_detail = _inspect_media(path, cache, expected_sha)
        if key:
            mkeys.add(key)
        if err_kind:
            fails.append(_issue(err_kind, f"item {iid} ({field}): {err_detail}", id=iid, field=field))
        if digest:
            mshas.append((field, digest))
            extras = {k: _walk_media(v, field, iid, folder, media_root, root, frozen, False, pane_show, cache,
                                     mkeys, mshas, seen_media, fails, warns, unchecked, top_level=False, depth=depth + 1,
                                     in_tool_arg=in_tool_arg or (k in _TOOL_ARG_KEYS))
                      for k, v in val.items() if k not in ("media", "file")}
            return _MediaDigest(digest, extras)
        return val
    if isinstance(val, list):
        if strict and top_level:
            fails.append(_issue("corrupt_media", f"item {iid} ({field}): expected media reference dict {{'file'|'media': ...}}, got list", id=iid, field=field))
        elif strict and not val:
            fails.append(_issue("corrupt_media", f"item {iid} ({field}): empty media list", id=iid, field=field))
        return [_walk_media(v, field, iid, folder, media_root, root, frozen, strict, pane_show, cache,
                            mkeys, mshas, seen_media, fails, warns, unchecked, top_level=False, depth=depth + 1,
                            in_tool_arg=in_tool_arg) for v in val]
    if isinstance(val, dict):
        if strict:
            fails.append(_issue("corrupt_media", f"item {iid} ({field}): media dict missing 'file' or 'media' key", id=iid, field=field))
            return val
        return {k: _walk_media(v, field, iid, folder, media_root, root, frozen, strict, pane_show, cache,
                               mkeys, mshas, seen_media, fails, warns, unchecked, top_level=False, depth=depth + 1,
                               in_tool_arg=in_tool_arg or (k in _TOOL_ARG_KEYS)) for k, v in val.items()}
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
        if len(line.splitlines()) > 1:
            fails.append(_issue("malformed_item", f"{path.name}:{no}: raw Unicode line separator breaks JSONL line splitting; escape it in JSON", line=no))
            continue
        try:
            item = _loads_strict(line)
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
        manifest = _loads_strict((files / "manifest.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, UnicodeDecodeError, OSError) as error:
        fails.append(_issue("corrupt_manifest", f"invalid or missing manifest.json: {error}"))
        return None
    if not isinstance(manifest, dict):
        fails.append(_issue("corrupt_manifest", "manifest.json must be a JSON object"))
        return None
    fmap = manifest.get("files")
    media_list = manifest.get("media")
    if (type(manifest.get("format")) is not int or manifest.get("format") != 1 or not isinstance(fmap, dict)
            or not ({"task.toml", "items.jsonl"} <= set(fmap))
            or not isinstance(media_list, list) or not all(isinstance(m, str) for m in media_list)):
        fails.append(_issue("corrupt_manifest", "manifest.json missing valid format/files/media fields"))
        return None
    content = {"format": manifest["format"], "files": fmap, "media": media_list}
    expected_id = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:16]
    if manifest.get("id") != expected_id:
        fails.append(_issue("corrupt_manifest", f"manifest id {manifest.get('id')!r} does not match content hash {expected_id!r}"))
    if files.parent.name == "versions" and files.name != expected_id:
        fails.append(_issue("corrupt_manifest", f"frozen directory {files.name!r} does not match manifest hash {expected_id!r}"))
    listed_resolved = set()
    for name, expected in fmap.items():
        if not isinstance(name, str) or not name or "\x00" in name or Path(name).is_absolute():
            fails.append(_issue("corrupt_manifest", f"invalid manifest file path {name!r}"))
            continue
        try:
            target = (files / name).resolve()
            inside = target.is_relative_to(files_root)
        except (OSError, ValueError, RuntimeError) as error:
            fails.append(_issue("corrupt_manifest", f"invalid manifest file path {name!r}: {error}"))
            continue
        if not inside:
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
    manifest_resolved = (files / "manifest.json").resolve()
    media_root_resolved = media_root.resolve()
    listed_media_resolved = {
        (media_root_resolved / mname).resolve()
        for mname in media_list
        if gold.MEDIA.fullmatch(mname)
    }
    for actual_path in sorted(files.rglob("*")):
        if actual_path.name == ".DS_Store":
            continue
        if actual_path.is_file():
            resolved_p = actual_path.resolve()
            if resolved_p == manifest_resolved or resolved_p in listed_resolved or resolved_p in listed_media_resolved:
                continue
            rel = actual_path.relative_to(files)
            fails.append(_issue("corrupt_manifest", f"unlisted file in frozen version: {rel}"))
    for mname in media_list:
        if not gold.MEDIA.fullmatch(mname):
            fails.append(_issue("corrupt_manifest", f"invalid media entry in manifest: {mname!r}"))
            continue
        _, _, err_kind, err_detail = _inspect_media(media_root / mname, cache, mname.split(".", 1)[0])
        if err_kind:
            fails.append(_issue("corrupt_manifest", f"manifest media {mname}: {err_detail}"))
    return set(media_list)


def _is_blank_val(v):
    return v is None or (isinstance(v, str) and not v.strip()) or v == [] or v == {}


def _load_set(spec, cache, *, split_field=None, key_fields=None, allow_auto_split=True):
    fails, warns, unchecked = [], [], []
    try:
        folder, files = gold.open_set(spec)
    except (gold.Invalid, ValueError) as error:
        return {"files": None, "task": None, "frozen": False, "split_field": None, "hash_fields": [], "pane_fields": [],
                "records": [], "media_keys": set(), "failures": [_issue("invalid_set", str(error))], "warnings": [], "unchecked": []}
    files_res = files.resolve()
    folder_res = folder.resolve()
    is_version_dir = files_res == folder_res and files_res.parent.name == "versions"
    frozen = (files_res != folder_res) or (files / "manifest.json").is_file() or is_version_dir
    base_folder = files_res.parent.parent if is_version_dir else folder_res
    media_root = base_folder / "media"
    manifest_media = _verify_manifest(files, media_root, cache, fails) if frozen else None
    task = None
    try:
        task = gold.load_task(files)
    except (gold.Invalid, FileNotFoundError, UnicodeDecodeError, OSError, TypeError, AttributeError, ValueError, RecursionError) as error:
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
    pane_fields, media_panes, pane_shows, diff_against = [], set(), {}, set()
    for pane in (task["panes"] if task else ()):
        pane_fields.append(pane["field"])
        pane_shows[pane["field"]] = pane["show"]
        if pane["show"] in MEDIA_SHOWS:
            media_panes.add(pane["field"])
        if pane["show"] == "diff":
            pane_fields.append(pane["against"])
            diff_against.add(pane["against"])
    pane_fields = list(dict.fromkeys(pane_fields))
    hash_fields = list(dict.fromkeys(key_fields)) if key_fields else pane_fields
    ignore = {"id"} | ({active_split} if active_split else set())
    root, mkeys, seen_media, records, empty_key_n = base_folder.resolve(), set(), set(), [], 0
    for no, item in scanned:
        iid = item["id"]
        for field in pane_fields:
            if field not in item:
                fails.append(_issue("missing_field", f"item {iid}: missing pane field {field!r}", id=iid, field=field))
            elif item[field] is None and (pane_shows.get(field) in ("text", "markdown", "diff") or field in diff_against):
                fails.append(_issue("missing_field", f"item {iid}: pane field {field!r} is null", id=iid, field=field))
        norm, mshas = {}, []
        for field, val in item.items():
            pshow = pane_shows.get(field)
            strict = (field in media_panes) or (task is None and isinstance(val, dict) and ("media" in val or "file" in val))
            norm[field] = _walk_media(val, field, iid, base_folder, media_root, root, frozen, strict, pshow, cache,
                                      mkeys, mshas, seen_media, fails, warns, unchecked)
        payload = {k: norm[k] for k in hash_fields if k in norm and k not in ignore} if hash_fields else {k: v for k, v in norm.items() if k not in ignore}
        sval = item.get(active_split) if active_split else None
        if key_fields and (not payload or all(_is_blank_val(v) for v in payload.values())):
            content_hash = None
            empty_key_n += 1
        else:
            content_hash = _hash_json(payload)
        records.append({"id": iid, "line": no, "item": item, "norm": norm,
                        "split": _norm_split(sval) if _valid_split(sval) else None,
                        "content_hash": content_hash, "media_shas": list(dict.fromkeys(mshas))})
    if empty_key_n:
        unchecked.append(f"key_fields({','.join(key_fields)}): {empty_key_n} item(s) had null/blank key values and were skipped from content-leakage hashing")
    if frozen and manifest_media is not None:
        if unlisted_media := sorted(seen_media - manifest_media):
            fails.append(_issue("corrupt_manifest", f"referenced media omitted from manifest.json: {', '.join(unlisted_media[:6])}", media=unlisted_media[:10]))
    return {"files": files, "task": task, "frozen": frozen, "split_field": active_split, "hash_fields": hash_fields,
            "pane_fields": pane_fields, "records": records, "media_keys": mkeys,
            "failures": fails, "warnings": warns, "unchecked": unchecked}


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
    if not isinstance(rec, dict):
        return False
    skip = rec.get("skip")
    answers = rec.get("answers")
    valid_skip = skip is None or isinstance(skip, bool)
    valid_answers = (answers is None or isinstance(answers, dict)) if skip is True else isinstance(answers, dict)
    return (isinstance(rec.get("item"), str) and isinstance(rec.get("labeller"), str)
            and isinstance(rec.get("revision"), int) and not isinstance(rec.get("revision"), bool) and rec["revision"] >= 1
            and valid_skip and valid_answers)


def _audit_labels(files, task, records, label_field=None):
    fails, warns, skew, valid, unchecked = [], [], [], [], []
    by_id, total, lpath = {r["id"]: r["item"] for r in records}, len(records), files / "labels.jsonl"
    has_labels_file = lpath.is_file()
    if has_labels_file:
        seen_revs = {}
        try:
            lines = lpath.read_text(encoding="utf-8").split("\n")
        except (UnicodeDecodeError, OSError) as error:
            fails.append(_issue("invalid_label", str(error)))
            lines = []
        for no, line in enumerate(lines, 1):
            if not line.strip():
                continue
            if len(line.splitlines()) > 1:
                fails.append(_issue("invalid_label", f"labels.jsonl:{no}: raw Unicode line separator breaks JSONL line splitting", line=no))
                continue
            try:
                rec = _loads_strict(line)
            except ValueError as error:
                fails.append(_issue("invalid_label", f"labels.jsonl:{no}: {error}", line=no))
                continue
            if not _valid_label_shape(rec):
                fails.append(_issue("invalid_label", f"labels.jsonl:{no}: malformed label record", line=no))
                continue
            if rec["item"] not in by_id:
                fails.append(_issue("invalid_label", f"labels.jsonl:{no}: answer for unknown item {rec['item']!r}", id=rec["item"], line=no))
                continue
            rev_key = (rec["item"], rec["labeller"], rec["revision"])
            sig = (bool(rec.get("skip")), rec.get("answers"))
            if rev_key in seen_revs and seen_revs[rev_key] != sig:
                fails.append(_issue("invalid_label", f"labels.jsonl:{no}: conflicting duplicate revision {rev_key}", id=rec["item"], line=no))
                continue
            seen_revs[rev_key] = sig
            valid.append(rec)
        if task is not None:
            prev_bytecode = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            try:
                for rec in gold.latest(valid).values():
                    if rec.get("skip") is True:
                        continue
                    try:
                        ans_problems = gold.check_answers(task, rec.get("answers", {}), by_id[rec["item"]])
                    except (TypeError, ValueError, OverflowError, AttributeError) as error:
                        ans_problems = [f"invalid answer value ({error})"]
                    fails.extend(_issue("invalid_label", f"labels: {rec['item']} by {rec['labeller']} r{rec['revision']}: {p}", id=rec["item"])
                                 for p in ans_problems)
            finally:
                sys.dont_write_bytecode = prev_bytecode

    def _add(entry, *, warn_on_empty=False):
        raw_maj = entry.pop("_raw_majority_share", entry["majority_share"])
        raw_ratio = entry.pop("_raw_imbalance_ratio", entry["imbalance_ratio"])
        skew.append(entry)
        n = entry["labeled_items"]
        if n == 0:
            if warn_on_empty and entry["total_items"] > 0:
                warns.append(_issue("unlabeled_items", f"{entry['name']}: 0 of {entry['total_items']} items have a label", target=entry["name"]))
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
        if q["kind"] == "choice":
            dclasses = [opt["value"] if isinstance(opt, dict) else opt for opt in q.get("options", [])]
        else:
            lo, hi = q["range"][0], q["range"][1]
            if hi - lo <= 1000:
                dclasses = list(range(lo, hi + 1))
            else:
                dclasses = []
                unchecked.append(f"absent_label_classes({qid}): unchecked (scale range span {hi - lo} > 1000)")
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
            _add(_skew_entry(f"labels:{qid}" + (f":{pane}" if pane else ""), vals, total, defined_classes=dclasses, labeled_items=len(lids)),
                 warn_on_empty=has_labels_file)
    if label_field is not None:
        raw_vals = [v for r in records if (v := r["item"].get(label_field)) is not None and (not isinstance(v, str) or v.strip() != "")]

        def _lbl_type(v):
            if isinstance(v, bool):
                return "bool"
            if isinstance(v, (int, float)):
                return "num"
            return type(v).__name__

        def _lbl_str(v):
            if isinstance(v, float) and v.is_integer():
                return str(int(v))
            if isinstance(v, (dict, list)):
                return json.dumps(v, sort_keys=True, ensure_ascii=False)
            return str(v)
        by_str = collections.defaultdict(set)
        for v in raw_vals:
            by_str[_lbl_str(v)].add(_lbl_type(v))
        has_type_collision = any(len(tags) > 1 for tags in by_str.values())
        vals = [
            (f"{_lbl_type(v)}:" if has_type_collision else "") + _lbl_str(v)
            for v in raw_vals
        ]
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
    fails, warns, unchecked = list(primary["failures"]), list(primary["warnings"]), list(primary["unchecked"])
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
        if miss_all := [k for k in norm_keys if not any(k in r["item"] for r in records)]:
            fails.append(_issue("missing_key_fields", f"--key-fields not present in any item: {', '.join(miss_all)}", fields=miss_all))
        elif miss_some := [k for k in norm_keys if any(k not in r["item"] for r in records)]:
            ids = [r["id"] for r in records if any(k not in r["item"] for k in miss_some)]
            fails.append(_issue("missing_key_fields", f"{len(ids)} item(s) missing --key-fields {', '.join(miss_some)}: {', '.join(ids[:6])}", fields=miss_some, ids=ids[:10]))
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
    if records and all(r["content_hash"] is None for r in records):
        unchecked.append("content_leakage: unchecked (no non-split pane/key fields produced content hashes; pass --key-fields)")
    elif len(primary["hash_fields"]) > 1 and not norm_keys and ((active_split and len(split_counts) >= 2) or against):
        unchecked.append("per_pane_text_overlap: unchecked (multi-pane content hashed jointly; pass --key-fields FIELD to check one pane)")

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
        for ou in other["unchecked"]:
            unchecked.append(f"against({oname}): {ou}")
        if norm_keys and (omiss := [k for k in norm_keys if any(k not in r["item"] for r in other["records"])]):
            fails.append(_issue("missing_key_fields", f"--against {oname}: some items missing --key-fields {', '.join(omiss)}", set=oname, fields=omiss))
        if shared := sorted(primary_ids & {r["id"] for r in other["records"]}):
            fails.append(_issue("split_id_leakage", f"{len(shared)} item id(s) shared with {oname}: {', '.join(shared[:6])}", against=oname, ids=shared))
        p_hfields = [k for k in primary["hash_fields"] if k not in ({"id"} | ({active_split} if active_split else set()))]
        o_hfields = [k for k in other["hash_fields"] if k not in ({"id"} | ({active_split} if active_split else set()))]
        same_schema = set(p_hfields) == set(o_hfields)
        single_renamed = (not norm_keys and not same_schema and len(p_hfields) == 1 and len(o_hfields) == 1)
        subset_schema = (not norm_keys and not same_schema and bool(p_hfields) and bool(o_hfields)
                         and (set(p_hfields) < set(o_hfields) or set(o_hfields) < set(p_hfields)))
        all_shared = [k for k in p_hfields if k in set(o_hfields) and k not in shared_media] if (not norm_keys and not same_schema) else []
        # Gate shared-field text leakage only when one schema is a strict subset of the other;
        # divergent multi-pane schemas ([A, B] vs [A, C]) cannot distinguish shared templates/rubrics from leaked prompts without --key-fields.
        common_fields = all_shared if subset_schema else []
        single_map = collections.defaultdict(list)
        if single_renamed:
            for r in records:
                if p_hfields[0] in r["norm"] and not _is_blank_val(r["norm"][p_hfields[0]]):
                    single_map[_hash_json([r["norm"][p_hfields[0]]])].append(r["id"])
        common_map = collections.defaultdict(list)
        if common_fields:
            for r in records:
                sub_p = {k: r["norm"][k] for k in common_fields if k in r["norm"]}
                if sub_p and not all(_is_blank_val(v) for v in sub_p.values()):
                    if (ch := _hash_json(sub_p)):
                        common_map[ch].append(r["id"])
        divergent_overlap = 0
        if not norm_keys and not same_schema and not single_renamed and not subset_schema and all_shared:
            p_div = {
                ch for r in records
                if (sub_p := {k: r["norm"][k] for k in all_shared if k in r["norm"]})
                and not all(_is_blank_val(v) for v in sub_p.values())
                and (ch := _hash_json(sub_p))
            }
            o_div = {
                ch for rec in other["records"]
                if (sub_o := {k: rec["norm"][k] for k in all_shared if k in rec["norm"]})
                and not all(_is_blank_val(v) for v in sub_o.values())
                and (ch := _hash_json(sub_o))
            }
            divergent_overlap = len(p_div & o_div)
        if not norm_keys and not same_schema and p_hfields and o_hfields:
            mode_note = (
                "comparing sole pane value" if single_renamed else
                (f"comparing subset schema fields {common_fields}" if common_fields else
                 (f"divergent schemas; {divergent_overlap} shared-field value(s) overlap on {all_shared} (pass --key-fields to gate)"
                  if divergent_overlap else "skipping text content hash (pass --key-fields to align)"))
            )
            warns.append(_issue("against_schema_mismatch", f"--against {oname} pane fields {o_hfields} differ from {p_hfields}; {mode_note}", against=oname))
            if not single_renamed:
                unchecked.append(f"against({oname}): schema mismatch ({p_hfields} vs {o_hfields}); {mode_note}")
        cross, rep_media = set(), set()
        for rec in other["records"]:
            h, pids, label = None, [], "content hash"
            if (norm_keys or same_schema) and rec["content_hash"] and rec["content_hash"] in by_content:
                h, pids = rec["content_hash"], [r["id"] for r in by_content[rec["content_hash"]]]
            elif single_renamed and o_hfields[0] in rec["norm"] and not _is_blank_val(rec["norm"][o_hfields[0]]):
                vh = _hash_json([rec["norm"][o_hfields[0]]])
                if vh in single_map:
                    h, pids, label = vh, single_map[vh], "pane content"
            elif common_fields:
                sub_o = {k: rec["norm"][k] for k in common_fields if k in rec["norm"]}
                ch = _hash_json(sub_o) if (sub_o and not all(_is_blank_val(v) for v in sub_o.values())) else None
                if ch and ch in common_map:
                    h, pids, label = ch, common_map[ch], f"shared fields {common_fields}"
            if h and h not in cross:
                cross.add(h)
                fails.append(_issue("split_content_leakage", f"{label} {h[:12]} leaks against {oname}: {', '.join(pids[:4])} <-> {rec['id']}", against=oname, ids=pids + [rec["id"]], content_hash=h[:16]))
            for field, sha in rec["media_shas"]:
                if sha in by_media and sha not in rep_media:
                    if field in shared_media and all(f in shared_media for _, f in by_media[sha]):
                        continue
                    rep_media.add(sha)
                    pids = sorted({r["id"] for r, _ in by_media[sha]})
                    if not (h and h in cross and set(pids) <= {r["id"] for r in by_content.get(h, ())} and len(rec["media_shas"]) == 1):
                        fails.append(_issue("split_media_leakage", f"media {sha[:12]} ({field}) leaks against {oname}: {', '.join(pids[:4])} <-> {rec['id']}", against=oname, ids=pids + [rec["id"]], fields=[field], media_sha256=sha[:16]))

    lfails, lwarns, label_skew, lunchecked = _audit_labels(primary["files"], primary["task"], records, label_field=label_field)
    fails.extend(lfails)
    warns.extend(lwarns)
    unchecked.extend(lunchecked)
    media_checks = (list(MEDIA_CHECKS_BASE) + (["sha256_manifest"] if primary["frozen"] else [])) if (primary["media_keys"] or primary["frozen"]) else []
    if not primary["media_keys"] and not primary["frozen"]:
        unchecked.append("media: 0 media files found")
    return {"passed": not fails, "set": str(spec), "split_field": active_split, "hash_fields": primary["hash_fields"],
            "shared_media_fields": sorted(shared_media), "media_checks": media_checks,
            "against": [str(a) for a in against], "unchecked": unchecked,
            "summary": {"items": len(records), "splits": dict(sorted(split_counts.items())), "media_files": len(primary["media_keys"]), "failures": len(fails), "warnings": len(warns)},
            "failures": fails, "warnings": warns, "label_skew": label_skew}


def format_report(result):
    s = result["summary"]
    lines = [f"{result['set']}: {'PASS' if result['passed'] else 'FAIL'} ({s['items']} items, {s['media_files']} media files, {s['failures']} failures, {s['warnings']} warnings)",
             f"  media checks: {', '.join(result['media_checks']) or 'none'} (format decoding not run)"]
    if s["splits"]:
        lines.append(f"  splits ({result['split_field']}): " + ", ".join(f"{k}={v}" for k, v in s["splits"].items()))
    for entry in result["label_skew"]:
        if entry["total_labels"] == 0:
            lines.append(f"  labels {entry['name']}: 0/{entry['total_items']} labeled")
        else:
            ratio = f", ratio {entry['imbalance_ratio']}x" if entry["imbalance_ratio"] is not None else ""
            lines.append(f"  labels {entry['name']}: {entry['labeled_items']}/{entry['total_items']} items ({entry['coverage'] * 100:.1f}%), entropy {entry['normalized_entropy']:.2f}, majority {entry['majority_class']!r} ({entry['majority_share'] * 100:.1f}%{ratio})")
    lines += [f"  FAIL [{f['kind']}]: {f['detail']}" for f in result["failures"]]
    lines += [f"  WARN [{w['kind']}]: {w['detail']}" for w in result["warnings"]]
    lines += [f"  UNCHECKED: {u}" for u in result.get("unchecked", ())]
    return "\n".join(lines)
