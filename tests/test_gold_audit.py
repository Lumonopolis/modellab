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
    assert res["media_checks"] == ["exists", "readable", "non_empty", "sha256_manifest"]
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
         "meta": {"file": "README.md", "origin": {"media": "twitter"}, "num": {"file": 123}}},
        {"id": "i1", "split": "val", "image": {"file": "src/b.png"},
         "meta": {"file": "NOTES.md", "origin": {"media": "blog"}, "empty_split_check": {"file": None}}},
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

    # 2. Empty-string split treated as missing (not a fake '' split), and missing --key-fields never collide on {}
    es = tmp_path / "empty-split"
    (es / "src").mkdir(parents=True)
    (es / "src" / "x.png").write_bytes(b"x")
    (es / "src" / "y.png").write_bytes(b"y")
    _make_set(es, [
        {"id": "i0", "split": "train", "image": {"file": "src/x.png"}, "text": "one", "doc_id": "d1"},
        {"id": "i1", "split": "", "image": {"file": "src/y.png"}, "text": "two"},
        {"id": "i2", "split": "val", "image": {"file": "src/y.png"}, "text": "three"},
    ])
    es_res = gold_audit.audit(es, key_fields=["doc_id"], shared_media_fields=["image"])
    assert es_res["passed"] is True and "" not in es_res["summary"]["splits"]
    assert gold_audit.audit(es, key_fields=["split"])["passed"] is False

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
