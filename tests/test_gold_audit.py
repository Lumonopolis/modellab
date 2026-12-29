"""Gold-set preflight audit: leakage, duplicates, media integrity, label skew, and zero false positives."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import CLI
from modellab import cli, gold, gold_audit


def _make_set(folder, items, *, labels=None, task=None):
    folder = Path(folder)
    (folder / "src").mkdir(parents=True, exist_ok=True)
    (folder / "task.toml").write_text(task or (
        'title = "Audit test"\n'
        '[[pane]]\nfield = "image"\nshow = "image"\n'
        '[[pane]]\nfield = "text"\nshow = "text"\n'
        '[[question]]\nid = "verdict"\nkind = "choice"\noptions = ["good", "bad"]\n'
    ))
    (folder / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    if labels is not None:
        (folder / "labels.jsonl").write_text("".join(json.dumps(rec) + "\n" for rec in labels))
    return folder


def test_clean_set_with_vendor_media_and_splits_passes_zero_false_positives(tmp_path):
    folder = tmp_path / "clean"
    (folder / "src").mkdir(parents=True)
    items, labels = [], []
    # Include arbitrary non-empty vendor bytes (e.g. exotic trailers/containers) — must never false-positive!
    exts = ["png", "jpg", "pdf", "mov", "gif", "webp"]
    for i, ext in enumerate(exts):
        (folder / "src" / f"m{i}.{ext}").write_bytes(f"vendor-payload-{i}".encode() * 4)
        items.append({
            "id": f"i{i}",
            "split": "train" if i < 4 else "val",
            "image": {"file": f"src/m{i}.{ext}"},
            "text": f"unique prompt {i}",
        })
        labels.append({
            "item": f"i{i}", "labeller": "alice", "revision": 1,
            "at": "2026-10-01T00:00:00Z", "skip": False,
            "answers": {"verdict": "good" if i % 2 == 0 else "bad"},
        })
    _make_set(folder, items, labels=labels)

    res = gold_audit.audit(folder)
    assert res["passed"] is True
    assert res["failures"] == [] and res["warnings"] == []
    assert res["split_field"] == "split"
    assert res["hash_fields"] == ["image", "text"]
    assert res["media_checks"] == ["exists", "readable", "non_empty"]
    assert res["summary"] == {"items": 6, "splits": {"train": 4, "val": 2}, "media_files": 6, "failures": 0, "warnings": 0}
    assert "format decoding not run" in gold_audit.format_report(res)

    proc = subprocess.run([sys.executable, "-S", CLI, "gold", "audit", str(folder), "--json"],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["passed"] is True


def test_split_leakage_catches_metadata_drift_and_nested_media_refs(tmp_path):
    folder = tmp_path / "leaky"
    (folder / "src").mkdir(parents=True)
    same_img = b"identical-image-bytes"
    (folder / "src" / "tr_a.png").write_bytes(same_img)
    (folder / "src" / "va_a.png").write_bytes(same_img)
    (folder / "src" / "tr_b.png").write_bytes(b"shared-image-diff-text")
    (folder / "src" / "te_b.png").write_bytes(b"shared-image-diff-text")
    (folder / "src" / "nested_tr.png").write_bytes(b"nested-media-bytes")
    (folder / "src" / "nested_va.png").write_bytes(b"nested-media-bytes")

    task = (
        'title = "Nested"\n'
        '[[pane]]\nfield = "image"\nshow = "image"\n'
        '[[pane]]\nfield = "chat"\nshow = "chat"\n'
    )
    items = [
        # Same declared panes, DIFFERENT metadata (timestamp/source/notes) -> MUST still catch split_content_leakage!
        {"id": "tr-1", "split": "train", "image": {"file": "src/tr_a.png"}, "chat": [{"role": "user", "text": "hello"}],
         "timestamp": "2026-01-01", "source": "batch_a", "notes": "first"},
        {"id": "va-1", "split": "val", "image": {"file": "src/va_a.png"}, "chat": [{"role": "user", "text": "hello"}],
         "timestamp": "2026-02-02", "source": "batch_b", "notes": "copied"},
        # Same image bytes, different chat text -> split_media_leakage
        {"id": "tr-2", "split": "train", "image": {"file": "src/tr_b.png"}, "chat": [{"role": "user", "text": "t1"}]},
        {"id": "te-2", "split": "test", "image": {"file": "src/te_b.png"}, "chat": [{"role": "user", "text": "t2"}]},
        # Nested media ref inside chat list leaking across splits
        {"id": "tr-3", "split": "train", "image": {"file": "src/tr_b.png"},
         "chat": [{"role": "user", "attachment": {"file": "src/nested_tr.png"}}]},
        {"id": "va-3", "split": "val", "image": {"file": "src/va_a.png"},
         "chat": [{"role": "user", "attachment": {"file": "src/nested_va.png"}}]},
    ]
    _make_set(folder, items, task=task)

    res = gold_audit.audit(folder)
    assert res["passed"] is False
    kinds = {f["kind"] for f in res["failures"]}
    assert {"split_content_leakage", "split_media_leakage"} <= kinds
    assert any(f["kind"] == "split_content_leakage" and set(f["ids"]) == {"tr-1", "va-1"} for f in res["failures"])
    assert any(f["kind"] == "split_media_leakage" and "chat" in f.get("fields", []) for f in res["failures"])


def test_false_positive_and_silent_leakage_edge_cases(tmp_path):
    # 1. Arbitrary nested/metadata dicts with keys 'file'/'media' (and non-string values!) must NOT false-fail or crash
    fp = tmp_path / "meta-dicts"
    (fp / "src").mkdir(parents=True)
    (fp / "src" / "a.png").write_bytes(b"img-a")
    (fp / "src" / "b.png").write_bytes(b"img-b")
    task = (
        'title = "Meta"\n'
        '[[pane]]\nfield = "image"\nshow = "image"\n'
        '[[pane]]\nfield = "meta"\nshow = "fields"\n'
    )
    _make_set(fp, [
        {"id": "i0", "split": "train", "image": {"file": "src/a.png"},
         "meta": {"doc": {"file": "README.md"}, "origin": {"media": "twitter"}, "num": {"file": 123}}},
        {"id": "i1", "split": "val", "image": {"file": "src/b.png"},
         "meta": {"doc": {"file": "NOTES.md"}, "origin": {"media": "blog"}, "empty_split_check": {"file": None}}},
    ], task=task)
    ok = gold_audit.audit(fp)
    assert ok["passed"] is True and ok["failures"] == []
    # Freezing + auditing frozen set with nested real file ref does NOT self-contradict
    (fp / "src" / "nested.png").write_bytes(b"nested-ok")
    _make_set(fp, [
        {"id": "i0", "image": {"file": "src/a.png"}, "meta": {"att": {"file": "src/nested.png"}}},
    ], task=task)
    v = gold.freeze(fp)
    assert gold_audit.audit(f"{fp}@{v}")["passed"] is True

    # 2. Empty-string split treated as missing (not a fake '' split), and missing --key-fields fails closed!
    es = tmp_path / "empty-split"
    (es / "src").mkdir(parents=True)
    (es / "src" / "x.png").write_bytes(b"x")
    (es / "src" / "y.png").write_bytes(b"y")
    _make_set(es, [
        {"id": "i0", "split": "train", "image": {"file": "src/x.png"}, "text": "one", "doc_id": "d1"},
        {"id": "i1", "split": "", "image": {"file": "src/y.png"}, "text": "two"},
        {"id": "i2", "split": "val", "image": {"file": "src/y.png"}, "text": "three"},
    ])
    es_miss = gold_audit.audit(es, key_fields=["doc_id"], shared_media_fields=["image"])
    assert es_miss["passed"] is False and any(f["kind"] == "missing_key_fields" for f in es_miss["failures"])
    assert "" not in es_miss["summary"]["splits"]
    assert gold_audit.audit(es, key_fields=["split"])["passed"] is False
    # When all items carry doc_id and no content leaks, audit passes and "" is excluded from splits
    _make_set(es, [
        {"id": "i0", "split": "train", "image": {"file": "src/x.png"}, "text": "one", "doc_id": "d1"},
        {"id": "i1", "split": "", "image": {"file": "src/y.png"}, "text": "two", "doc_id": "d2"},
        {"id": "i2", "split": "val", "image": {"file": "src/y.png"}, "text": "three", "doc_id": "d3"},
    ])
    es_res = gold_audit.audit(es, key_fields=["doc_id"], shared_media_fields=["image"])
    assert es_res["passed"] is True and "" not in es_res["summary"]["splits"]

    # 3. --against with renamed pane ('text' vs 'prompt') STILL catches leaked content via value hash!
    s1, s2 = tmp_path / "s1", tmp_path / "s2"
    (s1 / "src").mkdir(parents=True)
    (s2 / "src").mkdir(parents=True)
    _make_set(s1, [{"id": "a1", "text": "secret leaked prompt"}], task='[[pane]]\nfield = "text"\nshow = "text"\n')
    _make_set(s2, [{"id": "b1", "prompt": "secret leaked prompt"}], task='[[pane]]\nfield = "prompt"\nshow = "text"\n')
    renamed = gold_audit.audit(s1, against=[s2])
    assert renamed["passed"] is False
    assert any(f["kind"] == "split_content_leakage" for f in renamed["failures"])
    assert any(w["kind"] == "against_schema_mismatch" for w in renamed["warnings"])

    # 4. --against broken set (malformed JSONL) fails closed as invalid_against_set
    broken = tmp_path / "broken-against"
    broken.mkdir()
    (broken / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n')
    (broken / "items.jsonl").write_text("{not json\n")
    br = gold_audit.audit(s1, against=[broken])
    assert br["passed"] is False and any(f["kind"] == "invalid_against_set" for f in br["failures"])


def test_within_split_duplicates_are_advisory_and_shared_media_fields_avoid_false_positives(tmp_path):
    folder = tmp_path / "calibration-and-ref"
    (folder / "src").mkdir(parents=True)
    ref_bytes = b"shared-style-reference-image"
    (folder / "src" / "ref.png").write_bytes(ref_bytes)
    for i in range(4):
        (folder / "src" / f"target_{i}.png").write_bytes(f"unique-target-{i}".encode())

    task = (
        'title = "Style transfer"\n'
        '[[pane]]\nfield = "style_ref"\nshow = "image"\n'
        '[[pane]]\nfield = "target"\nshow = "image"\n'
        '[[pane]]\nfield = "text"\nshow = "text"\n'
    )
    items = [
        # Intentional within-split calibration duplicate (tr-1 and tr-1-cal share identical content in train)
        {"id": "tr-1", "split": "train", "style_ref": {"file": "src/ref.png"}, "target": {"file": "src/target_0.png"}, "text": "a"},
        {"id": "tr-1-cal", "split": "train", "style_ref": {"file": "src/ref.png"}, "target": {"file": "src/target_0.png"}, "text": "a"},
        {"id": "tr-2", "split": "train", "style_ref": {"file": "src/ref.png"}, "target": {"file": "src/target_1.png"}, "text": "b"},
        # Val shares style_ref (intentional baseline) but has completely distinct target!
        {"id": "va-1", "split": "val", "style_ref": {"file": "src/ref.png"}, "target": {"file": "src/target_2.png"}, "text": "c"},
        {"id": "va-2", "split": "val", "style_ref": {"file": "src/ref.png"}, "target": {"file": "src/target_3.png"}, "text": "d"},
    ]
    _make_set(folder, items, task=task)

    # Without --shared-media-fields, shared style_ref across splits is flagged with a helpful hint
    flagged = gold_audit.audit(folder)
    assert flagged["passed"] is False
    assert [f["kind"] for f in flagged["failures"]] == ["split_media_leakage"]
    assert "--shared-media-fields" in flagged["failures"][0]["detail"]

    # With --shared-media-fields style_ref: passes cleanly! Within-split duplicate is an advisory warning only.
    proc = subprocess.run(
        [sys.executable, "-S", CLI, "gold", "audit", str(folder), "--shared-media-fields", "style_ref", "--json"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True and payload["failures"] == []
    assert payload["shared_media_fields"] == ["style_ref"]
    assert any(w["kind"] == "duplicate_content" and set(w["ids"]) == {"tr-1", "tr-1-cal"} for w in payload["warnings"])


def test_cross_set_against_and_key_fields_and_frozen_integrity(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    (train / "src").mkdir(parents=True)
    (val / "src").mkdir(parents=True)
    (train / "src" / "a.png").write_bytes(b"img-a")
    (train / "src" / "b.png").write_bytes(b"img-b")
    (train / "src" / "c.png").write_bytes(b"img-c")
    (val / "src" / "v1.png").write_bytes(b"img-v1")
    (val / "src" / "b_copy.png").write_bytes(b"img-b")
    (val / "src" / "c_copy.png").write_bytes(b"img-c")

    _make_set(train, [
        {"id": "shared-id", "image": {"file": "src/a.png"}, "text": "train text", "batch": 1},
        {"id": "tr-dup", "image": {"file": "src/b.png"}, "text": "identical payload", "batch": 1},
        {"id": "tr-media", "image": {"file": "src/c.png"}, "text": "train note", "batch": 1},
    ])
    _make_set(val, [
        {"id": "shared-id", "image": {"file": "src/v1.png"}, "text": "val text", "batch": 2},
        {"id": "val-dup", "image": {"file": "src/b_copy.png"}, "text": "identical payload", "batch": 2},
        {"id": "val-media", "image": {"file": "src/c_copy.png"}, "text": "val note", "batch": 2},
    ])
    frozen_train = f"{train}@{gold.freeze(train)}"

    proc = subprocess.run(
        [sys.executable, "-S", CLI, "gold", "audit", str(val), "--against", frozen_train, "--json"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 1
    kinds = {f["kind"] for f in json.loads(proc.stdout)["failures"]}
    assert {"split_id_leakage", "split_content_leakage", "split_media_leakage"} <= kinds

    # --key-fields narrows content hashing; missing --key-fields fails closed
    bad_kf = gold_audit.audit(val, key_fields=["nonexistent_col"])
    assert bad_kf["passed"] is False and bad_kf["failures"][0]["kind"] == "missing_key_fields"

    # Tampered frozen media & manifest fail closed
    version = gold.freeze(val)
    assert gold_audit.audit(f"{val}@{version}")["passed"] is True
    sha = hashlib.sha256(b"img-v1").hexdigest()
    (val / "media" / f"{sha}.png").write_bytes(b"tampered-bytes")
    (val / "versions" / version / "task.toml").write_text((val / "versions" / version / "task.toml").read_text() + "\n# edit\n")
    tampered = gold_audit.audit(f"{val}@{version}")
    assert tampered["passed"] is False
    t_kinds = {f["kind"] for f in tampered["failures"]}
    assert {"corrupt_media", "corrupt_manifest"} <= t_kinds


def test_malformed_items_duplicate_ids_empty_missing_media_and_skew_warnings(tmp_path):
    folder = tmp_path / "broken"
    (folder / "src").mkdir(parents=True)
    (folder / "src" / "ok.png").write_bytes(b"valid-bytes")
    (folder / "src" / "empty.png").write_bytes(b"")
    (folder / "task.toml").write_text(
        'title = "Broken"\n'
        '[[pane]]\nfield = "image"\nshow = "image"\n'
        '[[pane]]\nfield = "text"\nshow = "text"\n'
        '[[question]]\nid = "verdict"\nkind = "choice"\noptions = ["good", "bad"]\n'
    )
    lines = [
        json.dumps({"id": "dup1", "image": {"file": "src/ok.png"}, "text": "same"}),
        json.dumps({"id": "dup1", "image": {"file": "src/ok.png"}, "text": "diff"}),
        "{not valid json",
        json.dumps({"id": "miss", "image": {"file": "src/nope.png"}, "text": "missing"}),
        json.dumps({"id": "zero", "image": {"file": "src/empty.png"}, "text": "empty"}),
    ]
    (folder / "items.jsonl").write_text("\n".join(lines) + "\n")
    res = gold_audit.audit(folder)
    assert res["passed"] is False
    assert {"malformed_item", "duplicate_id", "missing_media", "corrupt_media"} <= {f["kind"] for f in res["failures"]}

    # Multi-labeller coverage, severe skew warnings, integer splits, and CLI fallbacks
    skew_dir = tmp_path / "skew"
    (skew_dir / "src").mkdir(parents=True)
    items, labels = [], []
    for i in range(20):
        (skew_dir / "src" / f"s{i}.png").write_bytes(f"skew-{i}".encode())
        items.append({"id": f"i{i}", "split": 0 if i < 15 else 1, "image": {"file": f"src/s{i}.png"},
                      "text": f"t{i}", "gold_cls": "only_one"})
        if i < 18:
            labels.append({"item": f"i{i}", "labeller": "a", "revision": 1, "at": "t", "skip": False,
                           "answers": {"verdict": "good" if i < 17 else "bad"}})
            labels.append({"item": f"i{i}", "labeller": "b", "revision": 1, "at": "t", "skip": False,
                           "answers": {"verdict": "good" if i < 17 else "bad"}})
    _make_set(skew_dir, items, labels=labels)
    s_res = gold_audit.audit(skew_dir, label_field="gold_cls")
    assert s_res["passed"] is True
    assert s_res["summary"]["splits"] == {"0": 15, "1": 5}
    by_name = {e["name"]: e for e in s_res["label_skew"]}
    assert by_name["labels:verdict"]["labeled_items"] == 18 and by_name["labels:verdict"]["total_labels"] == 36
    assert by_name["labels:verdict"]["coverage"] == pytest.approx(0.9)
    assert {"severe_label_skew", "single_class_labels", "unlabeled_items"} <= {w["kind"] for w in s_res["warnings"]}

    # Nonexistent --against and --split-field fail closed
    assert gold_audit.audit(skew_dir, against=[tmp_path / "nope"])["passed"] is False
    assert gold_audit.audit(skew_dir, split_field="nope")["passed"] is False

    # CLI fast-path = syntax, --help fallback, and bad args
    assert subprocess.run([sys.executable, "-S", CLI, "gold", "audit", "--help"], capture_output=True).returncode == 0
    eq = subprocess.run([sys.executable, "-S", CLI, "gold", "audit", str(skew_dir), "--key-fields=text", "--json"],
                        capture_output=True, text=True)
    assert eq.returncode == 0 and json.loads(eq.stdout)["hash_fields"] == ["text"]
    assert subprocess.run([sys.executable, "-S", CLI, "gold", "audit", str(skew_dir), "--against", "--json"],
                          capture_output=True).returncode == cli.USAGE


def test_adversarial_audit_traps_key_fields_media_manifest_and_unicode(tmp_path):
    # 1. --key-fields id, empty --split-field, all-invalid split column, and empty set all fail closed
    base = tmp_path / "base"
    (base / "src").mkdir(parents=True)
    (base / "src" / "a.png").write_bytes(b"img-a")
    _make_set(base, [{"id": "i0", "split": "", "image": {"file": "src/a.png"}, "text": "hello"}])
    r_bad_split = gold_audit.audit(base)
    assert r_bad_split["passed"] is False and any(f["kind"] == "invalid_split_field" for f in r_bad_split["failures"])
    assert gold_audit.audit(base, split_field="")["passed"] is False
    assert gold_audit.audit(base, key_fields=["id"])["passed"] is False

    empty_set = tmp_path / "empty"
    _make_set(empty_set, [])
    r_empty = gold_audit.audit(empty_set)
    assert r_empty["passed"] is False and any(f["kind"] == "empty_set" for f in r_empty["failures"])

    # 2. Multi-pane role swap across mismatched --against schemas does NOT false-match; emits explicit unchecked note
    p1, p2 = tmp_path / "p1", tmp_path / "p2"
    _make_set(p1, [{"id": "a1", "q": "alpha", "a": "beta"}],
              task='[[pane]]\nfield = "q"\nshow = "text"\n[[pane]]\nfield = "a"\nshow = "text"\n')
    _make_set(p2, [{"id": "b1", "prompt": "beta", "answer": "alpha"}],
              task='[[pane]]\nfield = "prompt"\nshow = "text"\n[[pane]]\nfield = "answer"\nshow = "text"\n')
    r_swap = gold_audit.audit(p1, against=[p2])
    assert r_swap["passed"] is True
    assert any("skipping text content hash" in u for u in r_swap["unchecked"])

    # 3. Media dict with extra keys, nested list in media pane, null media, shared->non-shared media leak,
    #    and --against secondary media leak when content also leaks
    mset = tmp_path / "media-traps"
    (mset / "src").mkdir(parents=True)
    (mset / "src" / "shared.png").write_bytes(b"shared-bytes")
    (mset / "src" / "ok.png").write_bytes(b"ok-bytes")
    mtask = (
        '[[pane]]\nfield = "style_ref"\nshow = "image"\n'
        '[[pane]]\nfield = "target"\nshow = "image"\n'
    )
    _make_set(mset, [
        {"id": "i0", "split": "train", "style_ref": {"file": "src/shared.png"}, "target": {"file": "src/ok.png"}},
        {"id": "i1", "split": "val", "style_ref": {"file": "src/ok.png"}, "target": {"file": "src/shared.png"}},
        {"id": "i2", "split": "val", "style_ref": {"file": "src/missing.png", "alt": "cap"}, "target": [{"file": "src/missing2.png"}]},
        {"id": "i3", "split": "val", "style_ref": None, "target": {"file": "src/ok.png"}},
    ], task=mtask)
    rm = gold_audit.audit(mset, shared_media_fields=["style_ref"])
    assert rm["passed"] is False
    kinds = [f["kind"] for f in rm["failures"]]
    # shared_ref in train leaked into non-shared target in val!
    assert "split_media_leakage" in kinds
    assert kinds.count("missing_media") == 2
    assert "corrupt_media" in kinds

    # 4. Frozen manifest hardening: direct versions/<id> path, unlisted file, bad manifest id, missing manifest media
    fset = tmp_path / "frozen-hard"
    (fset / "src").mkdir(parents=True)
    (fset / "src" / "a.png").write_bytes(b"bytes-a")
    _make_set(fset, [{"id": "i0", "image": {"file": "src/a.png"}, "text": "hello"}])
    ver = gold.freeze(fset)
    ver_dir = fset / "versions" / ver
    ok_frozen = gold_audit.audit(ver_dir)
    assert ok_frozen["passed"] is True and "sha256_manifest" in ok_frozen["media_checks"]
    (ver_dir / "extra.txt").write_text("unlisted")
    bad_unlisted = gold_audit.audit(ver_dir)
    assert bad_unlisted["passed"] is False and any("unlisted file" in f["detail"] for f in bad_unlisted["failures"])
    (ver_dir / "extra.txt").unlink()
    mpath = ver_dir / "manifest.json"
    mdata = json.loads(mpath.read_text())
    mdata["files"]["../escape.txt"] = "0" * 64
    mpath.write_text(json.dumps(mdata))
    bad_esc = gold_audit.audit(f"{fset}@{ver}")
    assert bad_esc["passed"] is False and any("escapes" in f["detail"] for f in bad_esc["failures"])

    # 5. Unicode NFC normalization, U+2028 in text, NaN rejection, missing-split duplicate leakage, and absent classes
    uset = tmp_path / "unicode-traps"
    (uset / "src").mkdir(parents=True)
    (uset / "src" / "a.png").write_bytes(b"u-a")
    (uset / "src" / "b.png").write_bytes(b"u-b")
    utask = (
        '[[pane]]\nfield = "text"\nshow = "text"\n'
        '[[question]]\nid = "cls"\nkind = "choice"\noptions = ["a", "b", "c"]\n'
    )
    _make_set(uset, [
        {"id": "t1", "split": "train", "text": "caf\u00e9\u2028line"},
        {"id": "v1", "split": "val", "text": "cafe\u0301\u2028line"},
        {"id": "u1", "text": "caf\u00e9\u2028line"},
    ], labels=[
        {"item": "t1", "labeller": "a", "revision": 1, "at": "t", "skip": False, "answers": {"cls": "a"}},
        {"item": "v1", "labeller": "a", "revision": 1, "at": "t", "skip": False, "answers": {"cls": "b"}},
    ], task=utask)
    ru = gold_audit.audit(uset)
    assert ru["passed"] is False
    assert any(f["kind"] == "split_content_leakage" and {"t1", "v1", "u1"} <= set(f["ids"]) for f in ru["failures"])
    assert any(w["kind"] == "absent_label_classes" and w["classes"] == ["c"] for w in ru["warnings"])
    with open(uset / "items.jsonl", "a") as handle:
        handle.write('{"id": "nan1", "split": "train", "text": "ok", "score": NaN}\n')
    rnan = gold_audit.audit(uset)
    assert any(f["kind"] == "malformed_item" for f in rnan["failures"])


def test_planted_defect_mutation_battery_gold_audit(tmp_path):
    # Systematic planted-defect mutations against a clean frozen + unfrozen baseline:
    # every single planted defect must fail closed or raise explicit unchecked/warning without crashing!
    # 1. Empty nested media objects ([{}], [[]]) inside strict image pane fail closed
    m_nested = tmp_path / "nested-empty"
    (m_nested / "src").mkdir(parents=True)
    (m_nested / "src" / "ok.png").write_bytes(b"png")
    _make_set(m_nested, [
        {"id": "a", "split": "train", "image": [{}], "text": "t1"},
        {"id": "b", "split": "val", "image": [[]], "text": "t2"},
    ])
    rn = gold_audit.audit(m_nested)
    assert rn["passed"] is False and sum(f["kind"] == "corrupt_media" for f in rn["failures"]) >= 2

    # 2. Incomplete composite --key-fields on primary set fails closed
    ck = tmp_path / "comp-key"
    _make_set(ck, [
        {"id": "a", "split": "train", "text": "same", "x": "same", "y": 1},
        {"id": "b", "split": "val", "text": "diff", "x": "same"},
    ], task='[[pane]]\nfield = "text"\nshow = "text"\n')
    rck = gold_audit.audit(ck, key_fields=["x,y"])
    assert rck["passed"] is False and any(f["kind"] == "missing_key_fields" for f in rck["failures"])

    # 3. Duplicate JSON keys, 1e999 overflow float, lone surrogate, embedded NUL media path, raw U+2028 -> fail closed (no crash!)
    bad_json = tmp_path / "bad-json"
    (bad_json / "src").mkdir(parents=True)
    (bad_json / "task.toml").write_text('[[pane]]\nfield = "image"\nshow = "image"\n[[pane]]\nfield = "text"\nshow = "text"\n')
    (bad_json / "items.jsonl").write_text(
        '{"id": "d1", "split": "train", "image": {"file": "src/a.png"}, "text": "same", "text": "other"}\n'
        '{"id": "d2", "split": "train", "image": {"file": "src/a.png"}, "text": "ok", "num": 1e999}\n'
        '{"id": "d3", "split": "train", "image": {"file": "src/a.png"}, "text": "\\ud800"}\n'
        '{"id": "d4", "split": "train", "image": {"file": "a\\u0000b"}, "text": "ok"}\n'
        + '{"id": "d5", "split": "train", "image": {"file": "src/a.png"}, "text": "raw\u2028sep"}\n'
    )
    rbj = gold_audit.audit(bad_json)
    assert rbj["passed"] is False
    assert sum(f["kind"] == "malformed_item" for f in rbj["failures"]) >= 3
    assert any(f["kind"] == "corrupt_media" for f in rbj["failures"])

    # 4. Frozen manifest omitting referenced media, deleted manifest.json under versions/<id>,
    #    and unfrozen file reference inside chat pane in frozen version -> ALL fail closed!
    fz = tmp_path / "frozen-mut"
    (fz / "src").mkdir(parents=True)
    (fz / "src" / "a.png").write_bytes(b"img-a")
    _make_set(fz, [{"id": "i0", "image": {"file": "src/a.png"}, "text": "ok"}])
    ver = gold.freeze(fz)
    vdir = fz / "versions" / ver
    # 4a. Omit referenced media from manifest.json (even with recomputed id!)
    mpath = vdir / "manifest.json"
    mdata = json.loads(mpath.read_text())
    mdata["media"] = []
    mdata["id"] = hashlib.sha256(json.dumps({"format": 1, "files": mdata["files"], "media": []}, sort_keys=True).encode()).hexdigest()[:16]
    mpath.write_text(json.dumps(mdata))
    rm_omit = gold_audit.audit(vdir)
    assert rm_omit["passed"] is False and any("omitted from manifest" in f["detail"] for f in rm_omit["failures"])
    # 4b. Delete manifest.json inside versions/<id> -> still treated as frozen and fails closed!
    mpath.unlink()
    rm_del = gold_audit.audit(vdir)
    assert rm_del["passed"] is False and any(f["kind"] == "corrupt_manifest" for f in rm_del["failures"])

    # 5. Text pane with missing {"file": "gone.png"}, conflicting duplicate label revision, 0-labeled warning,
    #    malformed task.toml (plugins=[]), and valid text plugin display (no false corrupt_media!)
    tp = tmp_path / "text-media-and-labels"
    _make_set(tp, [{"id": "i0", "text": {"file": "gone.png"}}],
              task='[[pane]]\nfield = "text"\nshow = "text"\n[[question]]\nid = "q"\nkind = "choice"\noptions = ["a", "b"]\n')
    (tp / "labels.jsonl").write_text(
        '{"item": "i0", "labeller": "u", "revision": 1, "at": "t", "skip": false, "answers": {"q": "a"}}\n'
        '{"item": "i0", "labeller": "u", "revision": 1, "at": "t", "skip": false, "answers": {"q": "b"}}\n'
    )
    rtp = gold_audit.audit(tp)
    assert rtp["passed"] is False
    assert any(f["kind"] == "missing_media" for f in rtp["failures"])
    assert any("conflicting duplicate revision" in f["detail"] for f in rtp["failures"])

    bad_task = tmp_path / "bad-task"
    bad_task.mkdir()
    (bad_task / "task.toml").write_text("plugins = []\n")
    (bad_task / "items.jsonl").write_text('{"id": "i0", "x": "ok"}\n')
    assert gold_audit.audit(bad_task)["passed"] is False

    # Symlink / hardlink cross-split media leak caught identically
    sym = tmp_path / "symlink-leak"
    (sym / "src").mkdir(parents=True)
    orig = sym / "src" / "orig.png"
    orig.write_bytes(b"real-bytes")
    link = sym / "src" / "link.png"
    link.symlink_to(orig)
    _make_set(sym, [
        {"id": "t0", "split": "train", "image": {"file": "src/orig.png"}, "text": "one"},
        {"id": "v0", "split": "val", "image": {"file": "src/link.png"}, "text": "two"},
    ])
    rsym = gold_audit.audit(sym)
    assert rsym["passed"] is False and any(f["kind"] == "split_media_leakage" for f in rsym["failures"])


def test_gold_audit_pass3_edge_hardening(tmp_path):
    # 1. Deeply nested JSON (no RecursionError crash), U+0085 line separator, null text pane, skip=1 label, huge scale range
    edge = tmp_path / "edge"
    edge.mkdir()
    (edge / "task.toml").write_text(
        '[[pane]]\nfield = "text"\nshow = "text"\n'
        '[[pane]]\nfield = "chat"\nshow = "chat"\n'
        '[[question]]\nid = "q"\nkind = "scale"\nrange = [0, 1000000]\n'
    )
    deep_nested = "[" * 1200 + "1" + "]" * 1200
    (edge / "items.jsonl").write_text(
        f'{{"id": "i0", "text": "ok", "chat": [{{"role": "user", "file": "missing.png"}}], "extra": {{"file": "/nonexistent/ext.png"}}}}\n'
        f'{{"id": "i1", "text": null, "chat": []}}\n'
        f'{{"id": "i2", "text": "a\x85b", "chat": []}}\n'
        f'{{"id": "i3", "text": "ok", "chat": [], "deep": {deep_nested}}}\n'
    )
    (edge / "labels.jsonl").write_text(
        '{"item": "i0", "labeller": "u1", "revision": 1, "skip": 1, "answers": {"q": 999999999}}\n'
    )
    res = gold_audit.audit(edge)
    assert res["passed"] is False
    kinds = [f["kind"] for f in res["failures"]]
    assert kinds.count("missing_media") >= 2  # chat file + bare non-pane external ref
    assert "missing_field" in kinds  # null text pane
    assert kinds.count("malformed_item") >= 1  # deep nesting RecursionError caught cleanly
    assert "invalid_label" in kinds  # skip: 1 rejected (bool required)
    assert any("scale range span" in u for u in res["unchecked"])

    # 2. Frozen manifest: format=true (bool) rejected, nested sub/manifest.json flagged as unlisted
    fz = tmp_path / "fz-edge"
    _make_set(fz, [{"id": "i0", "split": "train", "text": "a"}, {"id": "i1", "split": "val", "text": "b"}],
              task='[[pane]]\nfield = "text"\nshow = "text"\n')
    ver = gold.freeze(fz)
    vdir = fz / "versions" / ver
    (vdir / "sub").mkdir()
    (vdir / "sub" / "manifest.json").write_text("{}\n")
    r_sub = gold_audit.audit(vdir)
    assert r_sub["passed"] is False and any("unlisted file" in f["detail"] and "sub/manifest.json" in f["detail"] for f in r_sub["failures"])
    (vdir / "sub" / "manifest.json").unlink()
    mpath = vdir / "manifest.json"
    mdata = json.loads(mpath.read_text())
    mdata["format"] = True
    mpath.write_text(json.dumps(mdata))
    r_bool = gold_audit.audit(vdir)
    assert r_bool["passed"] is False and any(f["kind"] == "corrupt_manifest" for f in r_bool["failures"])

    # 3. All-None content hashes and multi-pane joint hashing emit explicit unchecked notes; ambiguous file+media dict fails
    mp = tmp_path / "multi-pane"
    _make_set(mp, [
        {"id": "i0", "split": "train", "p1": "shared", "p2": "one"},
        {"id": "i1", "split": "val", "p1": "shared", "p2": "two"},
    ], task='[[pane]]\nfield = "p1"\nshow = "text"\n[[pane]]\nfield = "p2"\nshow = "text"\n')
    rmp = gold_audit.audit(mp)
    assert rmp["passed"] is True and any("per_pane_text_overlap: unchecked" in u for u in rmp["unchecked"])

    amb = tmp_path / "amb-media"
    (amb / "src").mkdir(parents=True)
    (amb / "src" / "a.png").write_bytes(b"img")
    _make_set(amb, [{"id": "i0", "image": {"file": "src/a.png", "media": "0" * 64 + ".png"}, "text": "x"}])
    ramb = gold_audit.audit(amb)
    assert ramb["passed"] is False and any(f["kind"] == "corrupt_media" for f in ramb["failures"])


def test_gold_audit_pass4_convergence_regressions(tmp_path):
    # 1. NFC dict key collision preserves both keys regardless of insertion order (no missed leakage, no false leakage)
    nfc1 = tmp_path / "nfc-same"
    _make_set(nfc1, [
        {"id": "a", "split": "train", "x": {"\u00e9": 1, "e\u0301": 2}},
        {"id": "b", "split": "test", "x": {"e\u0301": 2, "\u00e9": 1}},
    ], task='[[pane]]\nfield = "x"\nshow = "fields"\n')
    r_nfc1 = gold_audit.audit(nfc1)
    assert r_nfc1["passed"] is False and any(f["kind"] == "split_content_leakage" for f in r_nfc1["failures"])

    nfc2 = tmp_path / "nfc-diff"
    _make_set(nfc2, [
        {"id": "a", "split": "train", "x": {"\u00e9": 1, "e\u0301": 2}},
        {"id": "b", "split": "test", "x": {"\u00e9": 2}},
    ], task='[[pane]]\nfield = "x"\nshow = "fields"\n')
    assert gold_audit.audit(nfc2)["passed"] is True

    # 2. Missing bare {"file": ...} in fields pane, null diff pane, symlink loop, deep task.toml, mixed JSON label types, consistent skip/answers shape
    fld = tmp_path / "fields-missing"
    _make_set(fld, [{"id": "a", "m": {"file": "nope.png"}}], task='[[pane]]\nfield = "m"\nshow = "fields"\n')
    assert gold_audit.audit(fld)["passed"] is False

    dff = tmp_path / "diff-null"
    _make_set(dff, [{"id": "a", "text": None, "ref": None}],
              task='[[pane]]\nfield = "text"\nshow = "diff"\nagainst = "ref"\n')
    rdff = gold_audit.audit(dff)
    assert rdff["passed"] is False and sum(f["kind"] == "missing_field" for f in rdff["failures"]) == 2

    sloop = tmp_path / "symlink-loop"
    sloop.mkdir()
    (sloop / "task.toml").write_text('[[pane]]\nfield = "image"\nshow = "image"\n')
    (sloop / "loop.png").symlink_to(sloop / "loop.png")
    (sloop / "items.jsonl").write_text('{"id": "a", "image": {"file": "loop.png"}}\n')
    assert gold_audit.audit(sloop)["passed"] is False

    dtoml = tmp_path / "deep-toml"
    dtoml.mkdir()
    (dtoml / "task.toml").write_text("a = " + "[" * 5000 + "]" * 5000 + "\n")
    (dtoml / "items.jsonl").write_text('{"id": "a", "x": "ok"}\n')
    rdt = gold_audit.audit(dtoml)
    assert rdt["passed"] is False and any(f["kind"] == "invalid_task" for f in rdt["failures"])

    mix_lbl = tmp_path / "mix-lbl"
    _make_set(mix_lbl, [
        {"id": "a", "x": "first", "y": 1},
        {"id": "b", "x": "second", "y": "1"},
    ], task='[[pane]]\nfield = "x"\nshow = "text"\n')
    rmix = gold_audit.audit(mix_lbl, label_field="y")
    assert len(rmix["label_skew"][0]["counts"]) == 2 and rmix["label_skew"][0]["normalized_entropy"] == pytest.approx(1.0)

    # Consistent label shape: skip=true with answers=[] rejected; skip=null/answers=dict and skip=true/answers=null accepted
    lbl_con = tmp_path / "lbl-shape"
    _make_set(lbl_con, [{"id": "a", "x": "ok"}],
              task='[[pane]]\nfield = "x"\nshow = "text"\n[[question]]\nid = "q"\nkind = "choice"\noptions = ["x", "y"]\n')
    (lbl_con / "labels.jsonl").write_text('{"item": "a", "labeller": "b", "revision": 1, "skip": true, "answers": []}\n')
    assert gold_audit.audit(lbl_con)["passed"] is False
    (lbl_con / "labels.jsonl").write_text(
        '{"item": "a", "labeller": "m1", "revision": 1, "skip": null, "answers": {"q": "x"}}\n'
        '{"item": "a", "labeller": "m2", "revision": 1, "skip": true, "answers": null}\n'
    )
    assert gold_audit.audit(lbl_con)["passed"] is True


def test_gold_audit_pass5_convergence_regressions(tmp_path, monkeypatch):
    # 1. User __media_sha256__ metadata cannot overwrite computed digest; 1 == 1.0 & 0.0 == -0.0 numeric leakage caught
    um = tmp_path / "user-meta-sha"
    (um / "src").mkdir(parents=True)
    (um / "src" / "a.png").write_bytes(b"aaa")
    (um / "src" / "b.png").write_bytes(b"bbb")
    _make_set(um, [
        {"id": "a", "split": "train", "image": {"file": "src/a.png", "__media_sha256__": "same"}, "text": "x"},
        {"id": "b", "split": "test", "image": {"file": "src/b.png", "__media_sha256__": "same"}, "text": "x"},
    ])
    assert gold_audit.audit(um)["passed"] is True

    num_eq = tmp_path / "num-eq"
    _make_set(num_eq, [
        {"id": "a", "split": "train", "text": "x", "n": 1},
        {"id": "b", "split": "test", "text": "y", "n": 1.0},
    ], task='[[pane]]\nfield = "text"\nshow = "text"\n')
    assert gold_audit.audit(num_eq, key_fields=["n"])["passed"] is False

    # 2. Missing bare {"file": ...} inside a list in fields pane fails closed
    flist = tmp_path / "fields-list"
    (flist / "src").mkdir(parents=True)
    (flist / "src" / "ok.png").write_bytes(b"img")
    _make_set(flist, [
        {"id": "a", "image": {"file": "src/ok.png"}, "meta": [{"file": "src/gone.png"}]},
    ], task='[[pane]]\nfield = "image"\nshow = "image"\n[[pane]]\nfield = "meta"\nshow = "fields"\n')
    assert gold_audit.audit(flist)["passed"] is False

    # 3. Relative frozen version path ("."), standalone copied frozen set with media/, and Finder .DS_Store all pass cleanly
    fz = tmp_path / "fz-rel"
    (fz / "src").mkdir(parents=True)
    (fz / "src" / "a.png").write_bytes(b"img-bytes")
    _make_set(fz, [{"id": "a", "image": {"file": "src/a.png"}, "text": "ok"}])
    ver = gold.freeze(fz)
    vdir = fz / "versions" / ver
    (vdir / ".DS_Store").write_bytes(b"finder")
    monkeypatch.chdir(vdir)
    assert gold_audit.audit(".")["passed"] is True

    import shutil
    exported = tmp_path / "exported"
    shutil.copytree(vdir, exported)
    shutil.copytree(fz / "media", exported / "media")
    assert gold_audit.audit(exported)["passed"] is True


def test_gold_audit_pass6_convergence_regressions(tmp_path):
    # 1. --against excludes active split pane from shared fields (no missed leak, no false leak on split value alone)
    p1 = tmp_path / "p1"
    q1 = tmp_path / "q1"
    _make_set(p1, [{"id": "a", "split": "train", "x": "same"}],
              task='[[pane]]\nfield = "split"\nshow = "text"\n[[pane]]\nfield = "x"\nshow = "text"\n')
    _make_set(q1, [{"id": "b", "split": "test", "x": "same", "y": "y"}],
              task='[[pane]]\nfield = "split"\nshow = "text"\n[[pane]]\nfield = "x"\nshow = "text"\n[[pane]]\nfield = "y"\nshow = "text"\n')
    assert gold_audit.audit(p1, against=[q1])["passed"] is False

    q2 = tmp_path / "q2"
    _make_set(q2, [{"id": "b", "split": "train", "y": "y"}],
              task='[[pane]]\nfield = "split"\nshow = "text"\n[[pane]]\nfield = "y"\nshow = "text"\n')
    assert gold_audit.audit(p1, against=[q2])["passed"] is True

    # 2. Top-level fields pane {"file": "missing.png", "caption": "x"} fails closed; chat tool args & media=null pass frozen audit!
    fc = tmp_path / "fields-cap"
    _make_set(fc, [{"id": "a", "t": {"file": "missing.png", "caption": "x"}}],
              task='[[pane]]\nfield = "t"\nshow = "fields"\n')
    assert gold_audit.audit(fc)["passed"] is False

    chat_ok = tmp_path / "chat-ok"
    _make_set(chat_ok, [
        {"id": "a", "t": [{"role": "tool", "text": "hi", "args": {"file": "src/main.py"}}]},
        {"id": "b", "t": [{"role": "user", "text": "hi", "media": None}]},
    ], task='[[pane]]\nfield = "t"\nshow = "chat"\n')
    ver = gold.freeze(chat_ok)
    assert gold_audit.audit(f"{chat_ok}@{ver}")["passed"] is True


def test_gold_audit_pass7_convergence_regressions(tmp_path):
    # 1. Clean standard JSON hashing (no Decimal heuristic): unrelated metadata never breaks 0.5 vs 0.50 cross-split leak;
    #    user __media_sha256__ / __decimal__ literals never collide with internal tags; 1 == 1.0 in --label-field skew while "1" stays distinct.
    p_meta = tmp_path / "p-meta"
    p_meta.mkdir()
    (p_meta / "task.toml").write_text('[[pane]]\nfield = "x"\nshow = "fields"\n')
    (p_meta / "items.jsonl").write_text(
        '{"id": "a", "split": "train", "x": 0.5, "meta": "123456789012345"}\n'
        '{"id": "b", "split": "test", "x": 0.50}\n'
    )
    assert gold_audit.audit(p_meta, key_fields=["x"])["passed"] is False

    p_lit = tmp_path / "p-lit"
    p_lit.mkdir()
    (p_lit / "task.toml").write_text('[[pane]]\nfield = "x"\nshow = "fields"\n')
    (p_lit / "items.jsonl").write_text(
        '{"id": "g", "split": "train", "x": {"__decimal__": "0.5"}}\n'
        '{"id": "h", "split": "test", "x": 0.5}\n'
        '{"id": "e", "split": "train", "x": 1e-99999999999999999999}\n'
    )
    assert gold_audit.audit(p_lit, key_fields=["x"])["passed"] is True

    p_lbl = tmp_path / "p-lbl"
    p_lbl.mkdir()
    (p_lbl / "task.toml").write_text('[[pane]]\nfield = "x"\nshow = "text"\n')
    (p_lbl / "items.jsonl").write_text(
        '{"id": "a", "x": "one", "y": 1}\n'
        '{"id": "b", "x": "two", "y": 1.0}\n'
        '{"id": "c", "x": "three", "y": "1"}\n'
    )
    r_lbl = gold_audit.audit(p_lbl, label_field="y")
    assert len(r_lbl["label_skew"][0]["counts"]) == 2

    # 2. Nested {"media": null, "image": {"file": "photo.jpg"}} still walks sibling fields to catch cross-split media leakage!
    p_sib = tmp_path / "p-sib"
    p_sib.mkdir()
    (p_sib / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"x" * 32)
    (p_sib / "task.toml").write_text('[[pane]]\nfield = "t"\nshow = "fields"\n')
    (p_sib / "items.jsonl").write_text(
        '{"id": "a", "split": "train", "t": {"prompt": "one", "payload": {"media": null, "image": {"file": "photo.jpg"}}}}\n'
        '{"id": "b", "split": "test", "t": {"prompt": "two", "payload": {"media": null, "image": {"file": "photo.jpg"}}}}\n'
    )
    r_sib = gold_audit.audit(p_sib)
    assert r_sib["passed"] is False and any(f["kind"] == "split_media_leakage" for f in r_sib["failures"])

    # 3. Nested {"media": [{"file": "shared.png"}]} array inside a fields pane still catches cross-split media leakage!
    p_arr = tmp_path / "p-arr"
    p_arr.mkdir()
    for nm, b in (("a.png", b"\x89PNGa" + b"x" * 32), ("b.png", b"\x89PNGb" + b"y" * 32), ("shared.png", b"\x89PNGs" + b"z" * 32)):
        (p_arr / nm).write_bytes(b)
    (p_arr / "task.toml").write_text('[[pane]]\nfield = "t"\nshow = "fields"\n')
    (p_arr / "items.jsonl").write_text(
        '{"id": "a", "split": "train", "t": {"prompt": "one", "thumb": {"file": "a.png"}, "payload": {"media": [{"file": "shared.png"}]}}}\n'
        '{"id": "b", "split": "test", "t": {"prompt": "two", "thumb": {"file": "b.png"}, "payload": {"media": [{"file": "shared.png"}]}}}\n'
    )
    r_arr = gold_audit.audit(p_arr)
    assert r_arr["passed"] is False and any(f["kind"] == "split_media_leakage" for f in r_arr["failures"])

    # 4. --against schema mismatch excludes --shared-media-fields; null/blank --key-fields values never collide as fake leakage!
    ref_tr, ref_te = tmp_path / "ref-tr", tmp_path / "ref-te"
    for d, iid, fld, txt in ((ref_tr, "a", "prompt", "Count cars"), (ref_te, "b", "question", "Read sign")):
        d.mkdir()
        (d / "ref.png").write_bytes(b"\x89PNGref" + b"0" * 32)
        (d / "task.toml").write_text(f'[[pane]]\nfield = "ref"\nshow = "image"\n[[pane]]\nfield = "{fld}"\nshow = "text"\n')
        (d / "items.jsonl").write_text(json.dumps({"id": iid, "ref": {"file": "ref.png"}, fld: txt}) + "\n")
    r_sh = gold_audit.audit(ref_tr, against=[ref_te], shared_media_fields=["ref"])
    assert r_sh["passed"] is True

    null_kf = tmp_path / "null-kf"
    null_kf.mkdir()
    (null_kf / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n')
    (null_kf / "items.jsonl").write_text(
        '{"id": "a0", "split": "train", "text": "one", "source_doc": null}\n'
        '{"id": "a1", "split": "test", "text": "two", "source_doc": ""}\n'
    )
    r_nkf = gold_audit.audit(null_kf, key_fields=["source_doc"])
    assert r_nkf["passed"] is True and any("null/blank key values" in u for u in r_nkf["unchecked"])

    # 5. --against propagates other set's unchecked notes (e.g. blank keys) and skips []/{}/"" in schema-mismatch fallback!
    ag_a, ag_b = tmp_path / "ag-a", tmp_path / "ag-b"
    for d, iid, doc in ((ag_a, "tr0", "abc"), (ag_b, "te0", None)):
        d.mkdir()
        (d / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n')
        (d / "items.jsonl").write_text(json.dumps({"id": iid, "text": "same question", "doc_id": doc}) + "\n")
    r_agu = gold_audit.audit(ag_a, against=[ag_b], key_fields=["doc_id"])
    assert any("null/blank key values" in u for u in r_agu["unchecked"])

    alp_a, alp_b = tmp_path / "alp-a", tmp_path / "alp-b"
    alp_a.mkdir(); alp_b.mkdir()
    (alp_a / "task.toml").write_text('[[pane]]\nfield = "instruction"\nshow = "text"\n[[pane]]\nfield = "input"\nshow = "text"\n')
    (alp_b / "task.toml").write_text('[[pane]]\nfield = "question"\nshow = "text"\n[[pane]]\nfield = "input"\nshow = "text"\n')
    (alp_a / "items.jsonl").write_text('{"id": "a0", "instruction": "Do X", "input": "", "images": []}\n')
    (alp_b / "items.jsonl").write_text('{"id": "b0", "question": "Do Y", "input": "", "images": []}\n')
    assert gold_audit.audit(alp_a, against=[alp_b])["passed"] is True
    assert gold_audit.audit(alp_a, against=[alp_b], key_fields=["images"])["passed"] is True

    # 6. --against divergent multi-pane schemas report overlap in unchecked (1-item or multi-template) and gate when --key-fields is passed
    tpl_a, tpl_b = tmp_path / "tpl-a", tmp_path / "tpl-b"
    tpl_a.mkdir(); tpl_b.mkdir()
    (tpl_a / "task.toml").write_text('[[pane]]\nfield = "instruction"\nshow = "text"\n[[pane]]\nfield = "article"\nshow = "text"\n')
    (tpl_b / "task.toml").write_text('[[pane]]\nfield = "instruction"\nshow = "text"\n[[pane]]\nfield = "text"\nshow = "text"\n')
    (tpl_a / "items.jsonl").write_text(
        '{"id": "a0", "instruction": "Summarize the article.", "article": "First doc"}\n'
        '{"id": "a1", "instruction": "Summarize the article.", "article": "Second doc"}\n'
    )
    (tpl_b / "items.jsonl").write_text(
        '{"id": "b0", "instruction": "Summarize the article.", "text": "Third doc"}\n'
    )
    r_tpl = gold_audit.audit(tpl_a, against=[tpl_b])
    assert r_tpl["passed"] is True and any("divergent schemas" in u and "overlap on ['instruction']" in u for u in r_tpl["unchecked"])

    # 7. Post-84001be regressions:
    #    (a) Divergent schemas with repeated questions report overlap explicitly and fail when --key-fields is passed;
    #    (b) Undeclared provenance metadata source={"file": "raw/c.csv", "line": 12} does NOT false-flag split_media_leakage;
    #    (c) Nested tool_calls[].arguments.file naming local README.md stays CLEAN with unchecked note,
    #        while tool_result screenshots STILL catch split_media_leakage!
    lk_a, lk_b = tmp_path / "lk-a", tmp_path / "lk-b"
    lk_a.mkdir(); lk_b.mkdir()
    (lk_a / "task.toml").write_text('[[pane]]\nfield = "prompt"\nshow = "text"\n[[pane]]\nfield = "response"\nshow = "text"\n')
    (lk_b / "task.toml").write_text('[[pane]]\nfield = "prompt"\nshow = "text"\n[[pane]]\nfield = "reference"\nshow = "text"\n')
    (lk_a / "items.jsonl").write_text(
        '{"id": "a0", "prompt": "Solve X", "response": "R1"}\n{"id": "a1", "prompt": "Solve X", "response": "R2"}\n'
    )
    (lk_b / "items.jsonl").write_text(
        '{"id": "b0", "prompt": "Solve X", "reference": "Ref1"}\n{"id": "b1", "prompt": "Solve Y", "reference": "Ref2"}\n'
    )
    r_lk_div = gold_audit.audit(lk_a, against=[lk_b])
    assert any("1 shared-field value(s) overlap on ['prompt']" in u for u in r_lk_div["unchecked"])
    r_lk_kf = gold_audit.audit(lk_a, against=[lk_b], key_fields=["prompt"])
    assert r_lk_kf["passed"] is False and any(f["kind"] == "split_content_leakage" for f in r_lk_kf["failures"])

    prov_dir = tmp_path / "prov-meta"
    (prov_dir / "raw").mkdir(parents=True)
    (prov_dir / "raw" / "c.csv").write_text("col\n1\n")
    (prov_dir / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n')
    (prov_dir / "items.jsonl").write_text(
        '{"id": "t0", "split": "train", "text": "one", "source": {"file": "raw/c.csv", "line": 1}}\n'
        '{"id": "v0", "split": "val", "text": "two", "source": {"file": "raw/c.csv", "line": 2}}\n'
    )
    r_prov = gold_audit.audit(prov_dir)
    assert r_prov["passed"] is True and any("provenance_file" in u for u in r_prov["unchecked"])

    # 8. Post-c62b59b regressions:
    #    (a) gold.freeze preserves undeclared provenance metadata without turning it into split_media_leakage;
    #    (b) auditing a frozen set with a Python plugin check never creates __pycache__ in the frozen folder;
    #    (c) missing nested chat media tool_result={"file": "missing-img.png"} fails closed with missing_media!
    ver_p = gold.freeze(prov_dir)
    assert gold_audit.audit(prov_dir / "versions" / ver_p)["passed"] is True
    assert gold_audit.audit(prov_dir)["passed"] is True

    plug_dir = tmp_path / "plug-fz"
    plug_dir.mkdir()
    (plug_dir / "p.js").write_text("")
    (plug_dir / "chk.py").write_text("def check(question, value):\n    return None\n")
    (plug_dir / "task.toml").write_text(
        '[[pane]]\nfield = "text"\nshow = "text"\n'
        '[plugins.kinds.custom]\npage = "p.js"\ncheck = "chk.py"\n'
        '[[question]]\nid = "q"\nkind = "custom"\n'
    )
    (plug_dir / "items.jsonl").write_text('{"id": "a0", "text": "hello"}\n')
    (plug_dir / "labels.jsonl").write_text('{"item": "a0", "labeller": "u", "revision": 1, "answers": {"q": "ok"}}\n')
    ver_pl = gold.freeze(plug_dir)
    assert gold_audit.audit(plug_dir / "versions" / ver_pl)["passed"] is True
    assert not (plug_dir / "versions" / ver_pl / "__pycache__").exists()
    assert gold_audit.audit(plug_dir / "versions" / ver_pl)["passed"] is True

    miss_tr = tmp_path / "miss-tr"
    miss_tr.mkdir()
    (miss_tr / "task.toml").write_text('[[pane]]\nfield = "chat"\nshow = "chat"\n')
    (miss_tr / "items.jsonl").write_text(
        '{"id": "t0", "split": "train", "chat": [{"role": "tool", "text": "a", "tool_result": {"file": "missing-img.png"}}]}\n'
    )
    r_mtr = gold_audit.audit(miss_tr)
    assert r_mtr["passed"] is False and any(f["kind"] == "missing_media" for f in r_mtr["failures"])


    tc_dir = tmp_path / "tc-media"
    tc_dir.mkdir()
    (tc_dir / "README.md").write_text("# readme\n")
    (tc_dir / "task.toml").write_text('[[pane]]\nfield = "chat"\nshow = "chat"\n')
    (tc_dir / "items.jsonl").write_text(
        '{"id": "t0", "split": "train", "chat": [{"role": "assistant", "text": "a", "tool_calls": [{"arguments": {"file": "README.md"}}]}]}\n'
        '{"id": "v0", "split": "val", "chat": [{"role": "assistant", "text": "b", "tool_calls": [{"arguments": {"file": "README.md"}}]}]}\n'
    )
    r_tc = gold_audit.audit(tc_dir)
    assert r_tc["passed"] is True and any("tool_arg_file" in u for u in r_tc["unchecked"])

    tr_dir = tmp_path / "tr-media"
    tr_dir.mkdir()
    (tr_dir / "a.png").write_bytes(b"\x89PNGshot" + b"1" * 32)
    (tr_dir / "b.png").write_bytes(b"\x89PNGshot" + b"1" * 32)
    (tr_dir / "task.toml").write_text('[[pane]]\nfield = "chat"\nshow = "chat"\n')
    (tr_dir / "items.jsonl").write_text(
        '{"id": "t0", "split": "train", "chat": [{"role": "tool", "text": "a", "tool_result": {"file": "a.png"}}]}\n'
        '{"id": "v0", "split": "val", "chat": [{"role": "tool", "text": "b", "tool_result": {"file": "b.png"}}]}\n'
    )
    r_tr = gold_audit.audit(tr_dir)
    assert r_tr["passed"] is False and any(f["kind"] == "split_media_leakage" for f in r_tr["failures"])

    # 9. Post-3e9fe00 freeze regressions (Codex + Claude):
    #    (a) freeze preserves extra media metadata (caption, width, height);
    #    (b) freeze recursively freezes nested media lists/chat refs and populates manifest;
    #    (c) freeze escapes U+2028/U+2029/U+0085 so items.jsonl stays readable;
    #    (d) plain metadata {"media": "newspaper", "year": 2020} does NOT enter manifest.media!
    fz_dir = tmp_path / "fz-hard"
    fz_dir.mkdir()
    (fz_dir / "front.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"a" * 32)
    (fz_dir / "back.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"b" * 32)
    (fz_dir / "task.toml").write_text(
        '[[pane]]\nfield = "image"\nshow = "image"\n'
        '[[pane]]\nfield = "images"\nshow = "fields"\n'
        '[[pane]]\nfield = "text"\nshow = "text"\n'
    )
    (fz_dir / "items.jsonl").write_text(
        json.dumps({
            "id": "x1",
            "image": {"file": "front.jpg", "caption": "Fracture visible", "width": 1024, "height": 768},
            "images": [{"file": "front.jpg", "label": "front"}, {"file": "back.jpg", "label": "back"}],
            "text": "first\u2028second\u2029third\u0085end",
            "source": {"media": "newspaper", "year": 2020},
        }) + "\n"
    )
    ver_fz = gold.freeze(fz_dir)
    fz_items = gold.read_items(fz_dir / "versions" / ver_fz / "items.jsonl")
    assert fz_items[0]["image"]["caption"] == "Fracture visible" and fz_items[0]["image"]["width"] == 1024
    assert "media" in fz_items[0]["images"][0] and fz_items[0]["images"][0]["label"] == "front"
    assert "media" in fz_items[0]["images"][1] and fz_items[0]["text"] == "first\u2028second\u2029third\u0085end"
    assert fz_items[0]["source"] == {"media": "newspaper", "year": 2020}
    manifest = json.loads((fz_dir / "versions" / ver_fz / "manifest.json").read_text())
    assert len(manifest["media"]) == 2 and "newspaper" not in manifest["media"]
    assert gold_audit.audit(fz_dir / "versions" / ver_fz)["passed"] is True
    assert gold_audit.audit(fz_dir)["passed"] is True

    # 10. Post-c5db645 freeze regressions (Codex + Claude):
    #     (a) freeze rejects duplicate JSON keys without overwriting items.jsonl;
    #     (b) freeze freezes direct chat message attachments {"role":"user","content":"...","file":"a.jpg"};
    #     (c) freeze leaves Anthropic {"type":"tool_use","name":"read_file","input":{"file":"..."}} untouched!
    dup_dir = tmp_path / "dup-k"
    dup_dir.mkdir()
    (dup_dir / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n')
    raw_dup = '{"id":"a","text":"Example","label":"bad","label":"good"}\n'
    (dup_dir / "items.jsonl").write_text(raw_dup)
    with pytest.raises(gold.Invalid, match="duplicate JSON key"):
        gold.freeze(dup_dir)
    assert (dup_dir / "items.jsonl").read_text() == raw_dup

    chat_fz = tmp_path / "chat-fz"
    chat_fz.mkdir()
    (chat_fz / "a.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"c" * 32)
    (chat_fz / "app.py").write_text("print('hi')\n")
    (chat_fz / "task.toml").write_text('[[pane]]\nfield = "messages"\nshow = "chat"\n')
    (chat_fz / "items.jsonl").write_text(
        json.dumps({
            "id": "c1",
            "messages": [
                {"role": "user", "content": "Describe this image", "file": "a.jpg"},
                {"role": "assistant", "content": [{"type": "tool_use", "name": "read_file", "input": {"file": "app.py"}}]},
            ],
        }) + "\n"
    )
    ver_cf = gold.freeze(chat_fz)
    cf_items = gold.read_items(chat_fz / "versions" / ver_cf / "items.jsonl")
    assert "media" in cf_items[0]["messages"][0] and cf_items[0]["messages"][0]["content"] == "Describe this image"
    assert cf_items[0]["messages"][1]["content"][0]["input"] == {"file": "app.py"}
    cf_man = json.loads((chat_fz / "versions" / ver_cf / "manifest.json").read_text())
    assert len(cf_man["media"]) == 1
    assert gold_audit.audit(chat_fz / "versions" / ver_cf)["passed"] is True
    assert gold_audit.audit(chat_fz)["passed"] is True

    # 11. Post-3832b19 freeze & plugin regressions (Codex + Claude):
    #     (a) typed media blocks with extra keys (filename, detail) are frozen and audited strictly;
    #     (b) non-MEDIA suffixes like .jpg_large normalize to .bin instead of breaking manifest;
    #     (c) gold.check on a frozen version with a Python plugin never creates __pycache__!
    tm_dir = tmp_path / "tm-fz"
    tm_dir.mkdir()
    (tm_dir / "scan.png").write_bytes(b"\x89PNGscan" + b"0" * 32)
    (tm_dir / "photo.jpg_large").write_bytes(b"\xff\xd8\xff\xe0" + b"1" * 32)
    (tm_dir / "task.toml").write_text('[[pane]]\nfield = "chat"\nshow = "chat"\n[[pane]]\nfield = "img"\nshow = "image"\n')
    (tm_dir / "items.jsonl").write_text(
        json.dumps({
            "id": "a",
            "chat": [{"role": "user", "content": [{"type": "image", "file": "scan.png", "filename": "scan.png", "detail": "high"}]}],
            "img": {"file": "photo.jpg_large"},
        }) + "\n"
    )
    ver_tm = gold.freeze(tm_dir)
    (tm_dir / "scan.png").unlink()
    (tm_dir / "photo.jpg_large").unlink()
    assert gold.check(f"{tm_dir}@{ver_tm}") == []
    assert gold_audit.audit(tm_dir / "versions" / ver_tm)["passed"] is True
    tm_man = json.loads((tm_dir / "versions" / ver_tm / "manifest.json").read_text())
    assert len(tm_man["media"]) == 2

    assert gold.check(f"{plug_dir}@{ver_pl}") == []
    assert not (plug_dir / "versions" / ver_pl / "__pycache__").exists()
    assert gold_audit.audit(plug_dir / "versions" / ver_pl)["passed"] is True

    # 12. Post-c3dc4b8 gold/gold_audit regressions (Codex + Claude):
    #     (a) Gemini functionCall.args.file in chat does NOT false-fail missing_media;
    #     (b) gold.check rejects plain-string image pane ref and conflicting {"file": ..., "media": ...};
    #     (c) gold.freeze rejects corrupt media/ or corrupt existing versions/<v>/ manifest/files!
    gem_dir = tmp_path / "gem-fc"
    gem_dir.mkdir()
    (gem_dir / "task.toml").write_text('[[pane]]\nfield = "chat"\nshow = "chat"\n')
    (gem_dir / "items.jsonl").write_text(
        '{"id": "g0", "chat": [{"role": "assistant", "parts": [{"functionCall": {"name": "read", "args": {"file": "src/main.py"}}}]}]}\n'
    )
    assert gold_audit.audit(gem_dir)["passed"] is True

    bad_img = tmp_path / "bad-img"
    bad_img.mkdir()
    (bad_img / "a.png").write_bytes(b"\x89PNG" + b"0" * 16)
    (bad_img / "task.toml").write_text('[[pane]]\nfield = "img"\nshow = "image"\n')
    (bad_img / "items.jsonl").write_text('{"id": "b0", "img": "a.png"}\n')
    assert any("image pane" in p for p in gold.check(bad_img))

    both_ref = tmp_path / "both-ref"
    both_ref.mkdir()
    (both_ref / "a.png").write_bytes(b"\x89PNG" + b"0" * 16)
    (both_ref / "task.toml").write_text('[[pane]]\nfield = "img"\nshow = "image"\n')
    (both_ref / "items.jsonl").write_text(
        json.dumps({"id": "b1", "img": {"file": "a.png", "media": ("0" * 64) + ".png"}}) + "\n"
    )
    assert any("both 'file' and 'media'" in p for p in gold.check(both_ref))
    with pytest.raises(gold.Invalid, match="both 'file' and 'media'"):
        gold.freeze(both_ref)

    corrupt_fz = tmp_path / "corrupt-fz"
    corrupt_fz.mkdir()
    (corrupt_fz / "a.png").write_bytes(b"\x89PNG" + b"1" * 16)
    (corrupt_fz / "task.toml").write_text('[[pane]]\nfield = "img"\nshow = "image"\n')
    (corrupt_fz / "items.jsonl").write_text('{"id": "c0", "img": {"file": "a.png"}}\n')
    ver_c = gold.freeze(corrupt_fz)
    v_items = corrupt_fz / "versions" / ver_c / "items.jsonl"
    v_items.write_text('{"id": "tampered"}\n')
    with pytest.raises(gold.Invalid, match="corrupt or missing"):
        gold.freeze(corrupt_fz)
    v_items.write_bytes((corrupt_fz / "items.jsonl").read_bytes())
    m_name = next((corrupt_fz / "media").iterdir())
    m_name.write_bytes(b"corrupted")
    with pytest.raises(gold.Invalid, match="corrupt or missing media"):
        gold.freeze(corrupt_fz)

    # 13. Post-2ec1573 gold/gold_audit regressions (Codex + Claude):
    #     (a) Re-freezing rejects unlisted files injected into existing versions/<id>/;
    #     (b) Superseded revision 1 missing a newly added required question does NOT block check/freeze/audit once revision 2 fixes it;
    #     (c) gold_audit rejects list value on top-level strict image pane (matching gold.check)!
    unlisted_fz = tmp_path / "unlisted-fz"
    unlisted_fz.mkdir()
    (unlisted_fz / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n')
    (unlisted_fz / "items.jsonl").write_text('{"id": "u0", "text": "hello"}\n')
    ver_u = gold.freeze(unlisted_fz)
    (unlisted_fz / "versions" / ver_u / "labels.jsonl").write_text('{"item": "u0", "labeller": "a", "revision": 1, "answers": {}}\n')
    with pytest.raises(gold.Invalid, match="unlisted file"):
        gold.freeze(unlisted_fz)

    rev_dir = tmp_path / "rev-fix"
    rev_dir.mkdir()
    (rev_dir / "task.toml").write_text(
        '[[pane]]\nfield = "text"\nshow = "text"\n'
        '[[question]]\nid = "q1"\nkind = "choice"\noptions = ["yes", "no"]\n'
        '[[question]]\nid = "sev"\nkind = "choice"\noptions = ["low", "high"]\n'
    )
    (rev_dir / "items.jsonl").write_text('{"id": "r0", "text": "hi"}\n')
    (rev_dir / "labels.jsonl").write_text(
        '{"item": "r0", "labeller": "a", "revision": 1, "answers": {"q1": "yes"}}\n'
        '{"item": "r0", "labeller": "a", "revision": 2, "answers": {"q1": "yes", "sev": "low"}}\n'
    )
    assert gold.check(rev_dir) == []
    assert gold_audit.audit(rev_dir)["passed"] is True
    assert gold.freeze(rev_dir)

    list_pane = tmp_path / "list-pane"
    list_pane.mkdir()
    (list_pane / "a.png").write_bytes(b"\x89PNG" + b"2" * 16)
    (list_pane / "task.toml").write_text('[[pane]]\nfield = "pic"\nshow = "image"\n')
    (list_pane / "items.jsonl").write_text('{"id": "l0", "pic": [{"file": "a.png"}]}\n')
    r_lp = gold_audit.audit(list_pane)
    assert r_lp["passed"] is False and any(f["kind"] == "corrupt_media" for f in r_lp["failures"])

    # 14. Post-7fa47ab gold regressions (Codex + Claude):
    #     (a) gold.check / gold.freeze reject conflicting duplicate label revisions;
    #     (b) gold.read_items / gold.check / gold.freeze reject NaN JSON constants!
    dup_rev = tmp_path / "dup-rev"
    dup_rev.mkdir()
    (dup_rev / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n[[question]]\nid = "q"\nkind = "choice"\noptions = ["a", "b"]\n')
    (dup_rev / "items.jsonl").write_text('{"id": "d0", "text": "hi"}\n')
    (dup_rev / "labels.jsonl").write_text(
        '{"item": "d0", "labeller": "u", "revision": 1, "answers": {"q": "a"}}\n'
        '{"item": "d0", "labeller": "u", "revision": 1, "answers": {"q": "b"}}\n'
    )
    assert any("conflicting duplicate revision" in p for p in gold.check(dup_rev))
    with pytest.raises(gold.Invalid, match="conflicting duplicate revision"):
        gold.freeze(dup_rev)

    nan_dir = tmp_path / "nan-item"
    nan_dir.mkdir()
    (nan_dir / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n')
    (nan_dir / "items.jsonl").write_text('{"id": "n0", "text": "hi", "score": NaN}\n')
    assert any("non-standard JSON constant" in p for p in gold.check(nan_dir))
    with pytest.raises(gold.Invalid, match="non-standard JSON constant"):
        gold.freeze(nan_dir)

    # 15. Post-a094cc5 gold regressions (Codex + Claude):
    #     (a) Absolute instructions path in task.toml rejected by load_task/freeze;
    #     (b) String "false" skip flag rejected by gold.check/freeze;
    #     (c) Zero-byte media file rejected by gold.check/freeze;
    #     (d) U+2028/U+2029/U+0085 in labels.jsonl escaped during freeze so gold_audit passes!
    abs_dir = tmp_path / "abs-inst"
    abs_dir.mkdir()
    guide = abs_dir / "guide.md"
    guide.write_text("# guide\n")
    (abs_dir / "task.toml").write_text(f'instructions = "{guide}"\n[[pane]]\nfield = "text"\nshow = "text"\n')
    (abs_dir / "items.jsonl").write_text('{"id": "a0", "text": "hi"}\n')
    assert any("relative path" in p for p in gold.check(abs_dir))
    with pytest.raises(gold.Invalid, match="relative path"):
        gold.freeze(abs_dir)

    str_skip = tmp_path / "str-skip"
    str_skip.mkdir()
    (str_skip / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n[[question]]\nid = "q"\nkind = "choice"\noptions = ["a", "b"]\n')
    (str_skip / "items.jsonl").write_text('{"id": "s0", "text": "hi"}\n')
    (str_skip / "labels.jsonl").write_text('{"item": "s0", "labeller": "u", "revision": 1, "skip": "false", "answers": {}}\n')
    assert gold.check(str_skip) != []

    zbyte = tmp_path / "zbyte"
    zbyte.mkdir()
    (zbyte / "empty.png").write_bytes(b"")
    (zbyte / "task.toml").write_text('[[pane]]\nfield = "img"\nshow = "image"\n')
    (zbyte / "items.jsonl").write_text('{"id": "z0", "img": {"file": "empty.png"}}\n')
    assert any("empty (0-byte)" in p for p in gold.check(zbyte))
    with pytest.raises(gold.Invalid, match="empty"):
        gold.freeze(zbyte)

    u2028_lbl = tmp_path / "u2028-lbl"
    u2028_lbl.mkdir()
    (u2028_lbl / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n[[question]]\nid = "note"\nkind = "text"\n')
    (u2028_lbl / "items.jsonl").write_text('{"id": "u0", "text": "hi"}\n')
    (u2028_lbl / "labels.jsonl").write_text('{"item": "u0", "labeller": "a", "revision": 1, "answers": {"note": "a\u2028b\u2029c\u0085d"}}\n')
    ver_u2 = gold.freeze(u2028_lbl)
    assert gold_audit.audit(u2028_lbl / "versions" / ver_u2)["passed"] is True

    # 16. Post-6890c76 gold/gold_audit regressions (Codex + Claude):
    #     (a) Invalid nested chat media {"type":"image","media":"photo.jpg"} rejected by gold.freeze;
    #     (b) Nested code/provenance metadata {"edits":[{"file":"src/foo.py","type":"modified"}]} freezes cleanly & passes audit;
    #     (c) Valid UTF-8 JSONL with literal U+2028 passes gold_audit cleanly!
    bad_chat_m = tmp_path / "bad-chat-m"
    bad_chat_m.mkdir()
    (bad_chat_m / "task.toml").write_text('[[pane]]\nfield = "chat"\nshow = "chat"\n')
    (bad_chat_m / "items.jsonl").write_text(
        '{"id": "c0", "chat": [{"role": "user", "content": [{"type": "image", "media": "photo.jpg"}]}]}\n'
    )
    with pytest.raises(gold.Invalid, match="not <sha256>"):
        gold.freeze(bad_chat_m)

    swe_dir = tmp_path / "swe-meta"
    swe_dir.mkdir()
    (swe_dir / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n[[pane]]\nfield = "meta"\nshow = "fields"\n')
    (swe_dir / "items.jsonl").write_text(
        '{"id": "i1", "text": "fix bug", "meta": {"expected": {"file": "src/foo.py"}}, "edits": [{"file": "src/foo.py", "type": "modified"}]}\n'
    )
    assert gold.check(swe_dir) == []
    assert gold_audit.audit(swe_dir)["passed"] is True
    ver_swe = gold.freeze(swe_dir)
    assert gold_audit.audit(swe_dir / "versions" / ver_swe)["passed"] is True

    u2028_ok = tmp_path / "u2028-ok"
    u2028_ok.mkdir()
    (u2028_ok / "task.toml").write_text('[[pane]]\nfield = "text"\nshow = "text"\n')
    (u2028_ok / "items.jsonl").write_text('{"id": "u0", "text": "a\u2028b"}\n', encoding="utf-8")
    assert gold_audit.audit(u2028_ok)["passed"] is True

    # 17. Post-98acc9d gold/gold_audit regressions (Codex + Claude):
    #     (a) Missing nested PDF attachment rejected by freeze (shared MEDIA_EXTS parity with audit);
    #     (b) Chat message with list-valued "media": [{"file": "a.png"}] freezes & passes gold_audit;
    #     (c) Optional per-pane question with empty dict {"q": {}} passes gold.check!
    pdf_dir = tmp_path / "miss-pdf"
    pdf_dir.mkdir()
    (pdf_dir / "task.toml").write_text('[[pane]]\nfield = "c"\nshow = "chat"\n')
    (pdf_dir / "items.jsonl").write_text('{"id": "1", "c": [{"role": "user", "content": "q", "attachments": [{"file": "docs/x.pdf"}]}]}\n')
    with pytest.raises(gold.Invalid, match="missing media file"):
        gold.freeze(pdf_dir)

    chat_ml = tmp_path / "chat-mlist"
    chat_ml.mkdir()
    (chat_ml / "a.png").write_bytes(b"\x89PNG" + b"3" * 16)
    (chat_ml / "task.toml").write_text('[[pane]]\nfield = "chat"\nshow = "chat"\n')
    (chat_ml / "items.jsonl").write_text('{"id": "1", "chat": [{"role": "user", "text": "q", "media": [{"file": "a.png"}]}, {"role": "assistant", "text": "ok", "media": []}]}\n')
    assert gold_audit.audit(chat_ml)["passed"] is True
    ver_cml = gold.freeze(chat_ml)
    assert gold_audit.audit(chat_ml / "versions" / ver_cml)["passed"] is True

    opt_pane = tmp_path / "opt-pane"
    opt_pane.mkdir()
    (opt_pane / "task.toml").write_text(
        '[[pane]]\nfield = "a"\nshow = "text"\n[[pane]]\nfield = "b"\nshow = "text"\n'
        '[[question]]\nid = "q"\nkind = "text"\npanes = ["a", "b"]\nrequired = false\n'
    )
    (opt_pane / "items.jsonl").write_text('{"id": "1", "a": "x", "b": "y"}\n')
    (opt_pane / "labels.jsonl").write_text('{"item": "1", "labeller": "u", "revision": 1, "answers": {"q": {}}}\n')
    assert gold.check(opt_pane) == []
    assert gold_audit.audit(opt_pane)["passed"] is True

    # 18. Post-336e0a1 gold/gold_audit regressions (Codex):
    #     (a) Chat media list entry with extra metadata {"file":"x.pdf","size":123} is frozen into manifest & audited strictly;
    #     (b) Re-freezing unchanged set with instructions = "./guide.md" succeeds cleanly!
    chat_sz = tmp_path / "chat-sz"
    chat_sz.mkdir()
    (chat_sz / "x.pdf").write_bytes(b"%PDF-1.4\nbody")
    (chat_sz / "guide.md").write_text("# guide\n")
    (chat_sz / "task.toml").write_text('instructions = "./guide.md"\n[[pane]]\nfield = "chat"\nshow = "chat"\n')
    (chat_sz / "items.jsonl").write_text('{"id": "x", "chat": [{"role": "user", "content": "Read", "media": [{"file": "x.pdf", "size": 123}]}]}\n')
    v1 = gold.freeze(chat_sz)
    assert gold.freeze(chat_sz) == v1
    man_sz = json.loads((chat_sz / "versions" / v1 / "manifest.json").read_text())
    assert len(man_sz["media"]) == 1
    assert gold_audit.audit(chat_sz / "versions" / v1)["passed"] is True
    (chat_sz / "x.pdf").unlink()
    assert gold_audit.audit(chat_sz)["passed"] is True
    chat_sz_miss = tmp_path / "chat-sz-miss"
    chat_sz_miss.mkdir()
    (chat_sz_miss / "task.toml").write_text('[[pane]]\nfield = "chat"\nshow = "chat"\n')
    (chat_sz_miss / "items.jsonl").write_text('{"id": "x", "chat": [{"role": "user", "content": "Read", "media": [{"file": "gone.pdf", "size": 123}]}]}\n')
    assert gold_audit.audit(chat_sz_miss)["passed"] is False

    # 19. Post-afcb5e5 P1 regressions (Codex):
    #     (a) Chat attachment with null file {"type": "image", "file": null} fails both gold_audit and gold.freeze
    #     (b) Null text pane fails gold.check/gold.freeze just like gold_audit
    chat_null = tmp_path / "chat-null"
    chat_null.mkdir()
    (chat_null / "task.toml").write_text('[[pane]]\nfield = "chat"\nshow = "chat"\n')
    (chat_null / "items.jsonl").write_text('{"id": "a", "chat": [{"role": "user", "content": "describe", "media": [{"type": "image", "file": null}]}]}\n')
    assert gold_audit.audit(chat_null)["passed"] is False
    with pytest.raises(gold.Invalid):
        gold.freeze(chat_null)

    null_txt = tmp_path / "null-txt"
    null_txt.mkdir()
    (null_txt / "task.toml").write_text('[[pane]]\nfield = "prompt"\nshow = "text"\n')
    (null_txt / "items.jsonl").write_text('{"id": "a", "prompt": null}\n')
    assert gold_audit.audit(null_txt)["passed"] is False
    assert gold.check(null_txt)
    with pytest.raises(gold.Invalid):
        gold.freeze(null_txt)

    # 20. Post-e774349 P1 regressions (Codex + Claude):
    #     (a) gold.check(folder, [outputs]) validates span labels against joined outputs, not stale base items
    #     (b) OpenAI-format chat file block {"type":"file","file":{"filename":...,"file_data":...}} passes audit and freeze
    span_out = tmp_path / "span-out"
    span_out.mkdir()
    (span_out / "task.toml").write_text('[[pane]]\nfield = "response"\nshow = "text"\n[[question]]\nid = "err"\nkind = "span"\npane = "response"\n')
    (span_out / "items.jsonl").write_text('{"id": "a", "prompt": "Q"}\n')
    (span_out / "out.jsonl").write_text('{"id": "a", "response": "London"}\n')
    (span_out / "labels.jsonl").write_text('{"item": "a", "labeller": "h", "revision": 1, "answers": {"err": {"response": [{"start": 0, "end": 6, "text": "London"}]}}}\n')
    assert gold.check(span_out, [span_out / "out.jsonl"]) == []
    (span_out / "items.jsonl").write_text('{"id": "a", "response": "London"}\n')
    (span_out / "out.jsonl").write_text('{"id": "a", "response": "Paris"}\n')
    assert gold.check(span_out, [span_out / "out.jsonl"])

    oai_chat = tmp_path / "oai-chat"
    oai_chat.mkdir()
    (oai_chat / "task.toml").write_text('[[pane]]\nfield = "chat"\nshow = "chat"\n')
    (oai_chat / "items.jsonl").write_text('{"id": "d1", "chat": [{"role": "user", "content": [{"type": "file", "file": {"filename": "doc.pdf", "file_data": "data:application/pdf;base64,JVBERi0="}}]}]}\n')
    assert gold_audit.audit(oai_chat)["passed"] is True
    v_oai = gold.freeze(oai_chat)
    assert gold_audit.audit(oai_chat / "versions" / v_oai)["passed"] is True


