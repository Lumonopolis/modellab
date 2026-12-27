"""Gold-set preflight audit: split/cross-set leakage, duplicates, media integrity, and label skew."""

import hashlib
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from conftest import CLI
from modellab import cli, gold, gold_audit


def _valid_png(tag=b"a", width=2, height=2):
    """Minimal valid PNG with IHDR + IDAT + IEND (pure stdlib, distinct bytes per tag)."""
    def chunk(kind, data):
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + (tag[:1] * (width * 3)) for _ in range(height))
    idat = zlib.compress(raw)
    t_ex = chunk(b"tEXt", b"tag\x00" + tag)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + t_ex + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _valid_jpeg(tag=b"a"):
    return b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xfe" + struct.pack(">H", len(tag) + 2) + tag + b"\xff\xd9"


def _make_clean_set(folder, items, *, labels=None, task_extra=""):
    folder = Path(folder)
    (folder / "src").mkdir(parents=True, exist_ok=True)
    (folder / "task.toml").write_text(
        'title = "Audit test"\n'
        '[[pane]]\nfield = "image"\nshow = "image"\n'
        '[[pane]]\nfield = "text"\nshow = "text"\n'
        '[[question]]\nid = "verdict"\nkind = "choice"\noptions = ["good", "bad"]\n'
        + task_extra
    )
    (folder / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    if labels is not None:
        (folder / "labels.jsonl").write_text("".join(json.dumps(rec) + "\n" for rec in labels))
    return folder


def test_clean_set_with_splits_and_valid_media_passes(tmp_path):
    folder = tmp_path / "clean"
    (folder / "src").mkdir(parents=True)
    items, labels = [], []
    for i in range(6):
        ext = "png" if i % 2 == 0 else "jpg"
        data = _valid_png(f"p{i}".encode()) if ext == "png" else _valid_jpeg(f"j{i}".encode())
        (folder / "src" / f"img-{i}.{ext}").write_bytes(data)
        items.append({
            "id": f"i{i}",
            "split": "train" if i < 4 else "val",
            "image": {"file": f"src/img-{i}.{ext}"},
            "text": f"unique prompt {i}",
        })
        labels.append({
            "item": f"i{i}", "labeller": "alice", "revision": 1,
            "at": "2026-10-01T00:00:00Z", "skip": False,
            "answers": {"verdict": "good" if i % 2 == 0 else "bad"},
        })
    _make_clean_set(folder, items, labels=labels)

    res = gold_audit.audit(folder)
    assert res["passed"] is True
    assert res["failures"] == [] and res["warnings"] == []
    assert res["split_field"] == "split"
    assert res["summary"] == {"items": 6, "splits": {"train": 4, "val": 2}, "media_files": 6, "failures": 0, "warnings": 0}
    skew = res["label_skew"][0]
    assert skew["counts"] == {"bad": 3, "good": 3}
    assert skew["normalized_entropy"] == pytest.approx(1.0)
    assert skew["imbalance_ratio"] == pytest.approx(1.0)

    # End-to-end CLI fast path + JSON output
    proc = subprocess.run([sys.executable, "-S", CLI, "gold", "audit", str(folder), "--json"],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["passed"] is True


def test_split_leakage_trap_catches_content_and_media_leakage(tmp_path):
    folder = tmp_path / "leaky"
    (folder / "src").mkdir(parents=True)
    same_img = _valid_png(b"leaked-photo")
    (folder / "src" / "train_a.png").write_bytes(same_img)
    (folder / "src" / "val_a_copy.png").write_bytes(same_img)  # different path, identical bytes!
    (folder / "src" / "test_b.png").write_bytes(_valid_png(b"shared-image-diff-text"))
    (folder / "src" / "train_b.png").write_bytes(_valid_png(b"shared-image-diff-text"))
    (folder / "src" / "clean.png").write_bytes(_valid_png(b"clean"))

    items = [
        {"id": "tr-1", "split": "train", "image": {"file": "src/train_a.png"}, "text": "same caption"},
        {"id": "va-1", "split": "val", "image": {"file": "src/val_a_copy.png"}, "text": "same caption"},
        {"id": "tr-2", "split": "train", "image": {"file": "src/train_b.png"}, "text": "train caption"},
        {"id": "te-2", "split": "test", "image": {"file": "src/test_b.png"}, "text": "different caption"},
        {"id": "tr-3", "split": "train", "image": {"file": "src/clean.png"}, "text": "unique"},
    ]
    _make_clean_set(folder, items)

    res = gold_audit.audit(folder)
    assert res["passed"] is False
    kinds = {f["kind"] for f in res["failures"]}
    assert "split_content_leakage" in kinds
    assert "split_media_leakage" in kinds

    # CLI exits 1 fail-closed
    proc = subprocess.run([sys.executable, "-S", CLI, "gold", "audit", str(folder)],
                          capture_output=True, text=True)
    assert proc.returncode == 1
    assert "split_content_leakage" in proc.stdout and "split_media_leakage" in proc.stdout


def test_cross_set_against_catches_id_content_and_media_leakage_including_frozen(tmp_path):
    train = tmp_path / "train"
    val = tmp_path / "val"
    (train / "src").mkdir(parents=True)
    (val / "src").mkdir(parents=True)
    (train / "src" / "a.png").write_bytes(_valid_png(b"a"))
    (train / "src" / "b.png").write_bytes(_valid_png(b"b"))
    (train / "src" / "c.png").write_bytes(_valid_png(b"c"))
    (val / "src" / "v1.png").write_bytes(_valid_png(b"v1"))
    (val / "src" / "b_copy.png").write_bytes(_valid_png(b"b"))
    (val / "src" / "c_copy.png").write_bytes(_valid_png(b"c"))

    _make_clean_set(train, [
        {"id": "shared-id", "image": {"file": "src/a.png"}, "text": "train text"},
        {"id": "tr-dup", "image": {"file": "src/b.png"}, "text": "identical payload"},
        {"id": "tr-media", "image": {"file": "src/c.png"}, "text": "train note"},
    ])
    _make_clean_set(val, [
        {"id": "shared-id", "image": {"file": "src/v1.png"}, "text": "val text"},
        {"id": "val-dup", "image": {"file": "src/b_copy.png"}, "text": "identical payload"},
        {"id": "val-media", "image": {"file": "src/c_copy.png"}, "text": "val note"},
    ])
    frozen_train = f"{train}@{gold.freeze(train)}"

    proc = subprocess.run(
        [sys.executable, "-S", CLI, "gold", "audit", str(val), "--against", frozen_train, "--json"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    kinds = {f["kind"] for f in payload["failures"]}
    assert {"split_id_leakage", "split_content_leakage", "split_media_leakage"} <= kinds


def test_duplicate_rows_malformed_lines_and_corrupt_missing_media(tmp_path):
    folder = tmp_path / "broken"
    (folder / "src").mkdir(parents=True)
    (folder / "src" / "ok.png").write_bytes(_valid_png(b"ok"))
    (folder / "src" / "empty.png").write_bytes(b"")
    (folder / "src" / "trunc.png").write_bytes(_valid_png(b"tr")[:-12])  # missing IEND
    (folder / "src" / "bad.jpg").write_bytes(b"not a jpeg at all")
    (folder / "src" / "trunc.jpg").write_bytes(b"\xff\xd8\xff\xe0truncated")  # missing EOI
    (folder / "task.toml").write_text(
        'title = "Broken"\n'
        '[[pane]]\nfield = "image"\nshow = "image"\n'
        '[[pane]]\nfield = "text"\nshow = "text"\n'
    )
    lines = [
        json.dumps({"id": "dup1", "image": {"file": "src/ok.png"}, "text": "same"}),
        json.dumps({"id": "dup2", "image": {"file": "src/ok.png"}, "text": "same"}),  # exact dup content
        json.dumps({"id": "dup1", "image": {"file": "src/ok.png"}, "text": "diff"}),  # duplicate id
        "{not valid json",
        json.dumps({"id": "miss", "image": {"file": "src/nope.png"}, "text": "missing file"}),
        json.dumps({"id": "zero", "image": {"file": "src/empty.png"}, "text": "empty"}),
        json.dumps({"id": "tpng", "image": {"file": "src/trunc.png"}, "text": "trunc png"}),
        json.dumps({"id": "bjpg", "image": {"file": "src/bad.jpg"}, "text": "bad jpg"}),
        json.dumps({"id": "tjpg", "image": {"file": "src/trunc.jpg"}, "text": "trunc jpg"}),
    ]
    (folder / "items.jsonl").write_text("\n".join(lines) + "\n")

    res = gold_audit.audit(folder)
    assert res["passed"] is False
    kinds = {f["kind"] for f in res["failures"]}
    assert {"malformed_item", "duplicate_id", "duplicate_content", "missing_media", "corrupt_media"} <= kinds
    # All 4 corrupt media files reported (didn't stop on first error)
    corrupt_ids = {f["id"] for f in res["failures"] if f["kind"] == "corrupt_media"}
    assert corrupt_ids == {"zero", "tpng", "bjpg", "tjpg"}


def test_frozen_media_hash_tampering_caught(tmp_path):
    folder = tmp_path / "tampered"
    (folder / "src").mkdir(parents=True)
    png_bytes = _valid_png(b"original")
    (folder / "src" / "a.png").write_bytes(png_bytes)
    _make_clean_set(folder, [{"id": "i0", "image": {"file": "src/a.png"}, "text": "hi"}])
    version = gold.freeze(folder)
    assert gold_audit.audit(f"{folder}@{version}")["passed"] is True

    # Tamper with the stored media file using a different valid PNG (magic bytes still valid, hash mismatches!)
    sha = hashlib.sha256(png_bytes).hexdigest()
    (folder / "media" / f"{sha}.png").write_bytes(_valid_png(b"tampered"))
    bad = gold_audit.audit(f"{folder}@{version}")
    assert bad["passed"] is False
    assert any(f["kind"] == "corrupt_media" and "hash mismatch" in f["detail"] for f in bad["failures"])


def test_label_skew_warnings_and_cli_options(tmp_path):
    folder = tmp_path / "skewed"
    (folder / "src").mkdir(parents=True)
    items, labels = [], []
    for i in range(20):
        (folder / "src" / f"i{i}.png").write_bytes(_valid_png(f"s{i}".encode()))
        items.append({
            "id": f"i{i}", "image": {"file": f"src/i{i}.png"}, "text": f"t{i}",
            "gold_cls": "only_one",
        })
        if i < 20:
            labels.append({
                "item": f"i{i}", "labeller": "alice", "revision": 1,
                "at": "2026-10-01T00:00:00Z", "skip": False,
                "answers": {"verdict": "good" if i < 19 else "bad"},  # 95% / 5% -> 19x skew
            })
    _make_clean_set(folder, items, labels=labels)

    res = gold_audit.audit(folder, label_field="gold_cls")
    assert res["passed"] is True  # skew is a warning, not structural failure
    warn_kinds = {w["kind"] for w in res["warnings"]}
    assert "severe_label_skew" in warn_kinds
    assert "single_class_labels" in warn_kinds
    by_name = {entry["name"]: entry for entry in res["label_skew"]}
    assert by_name["labels:verdict"]["imbalance_ratio"] == pytest.approx(19.0)
    assert by_name["labels:verdict"]["majority_share"] == pytest.approx(0.95)
    assert by_name["item:gold_cls"]["counts"] == {"only_one": 20}

    # Explicit --split-field that doesn't exist fails closed
    bad_split = gold_audit.audit(folder, split_field="nonexistent")
    assert bad_split["passed"] is False and bad_split["failures"][0]["kind"] == "missing_split_field"

    # CLI help fallback, = syntax, & bad flag handling
    help_res = subprocess.run([sys.executable, "-S", CLI, "gold", "audit", "--help"], capture_output=True, text=True)
    assert help_res.returncode == 0 and "--against" in help_res.stdout and "--split-field" in help_res.stdout
    eq_res = subprocess.run(
        [sys.executable, "-S", CLI, "gold", "audit", str(folder), "--label-field=gold_cls", "--json"],
        capture_output=True, text=True,
    )
    assert eq_res.returncode == 0 and any(e["name"] == "item:gold_cls" for e in json.loads(eq_res.stdout)["label_skew"])
    bad_flag = subprocess.run([sys.executable, "-S", CLI, "gold", "audit", str(folder), "--bogus"], capture_output=True, text=True)
    assert bad_flag.returncode == cli.USAGE
    missing_val = subprocess.run([sys.executable, "-S", CLI, "gold", "audit", str(folder), "--against", "--json"], capture_output=True, text=True)
    assert missing_val.returncode == cli.USAGE and "expected one argument" in missing_val.stderr

    # Nonexistent --against directory fails closed (does not silently pass with 0 records)
    bad_against = gold_audit.audit(folder, against=[tmp_path / "does-not-exist"])
    assert bad_against["passed"] is False
    assert any(f["kind"] == "invalid_against_set" for f in bad_against["failures"])

    # Multi-labeller coverage counts distinct labeled items (never > 1.0) and still catches unlabeled items
    ml = tmp_path / "multi-labeller"
    (ml / "src").mkdir(parents=True)
    for i in range(4):
        (ml / "src" / f"m{i}.png").write_bytes(_valid_png(f"ml{i}".encode()))
    _make_clean_set(
        ml,
        [{"id": f"m{i}", "image": {"file": f"src/m{i}.png"}, "text": f"t{i}"} for i in range(4)],
        labels=[
            {"item": "m0", "labeller": "a", "revision": 1, "at": "t", "skip": False, "answers": {"verdict": "good"}},
            {"item": "m0", "labeller": "b", "revision": 1, "at": "t", "skip": False, "answers": {"verdict": "good"}},
            {"item": "m1", "labeller": "a", "revision": 1, "at": "t", "skip": False, "answers": {"verdict": "bad"}},
            {"item": "m1", "labeller": "b", "revision": 1, "at": "t", "skip": False, "answers": {"verdict": "bad"}},
        ],
    )
    ml_res = gold_audit.audit(ml)
    assert ml_res["passed"] is True
    assert ml_res["label_skew"][0]["labeled_items"] == 2
    assert ml_res["label_skew"][0]["total_labels"] == 4
    assert ml_res["label_skew"][0]["coverage"] == pytest.approx(0.5)
    assert any(w["kind"] == "unlabeled_items" for w in ml_res["warnings"])


def test_jpeg_motion_photo_trailer_passes_and_exif_thumbnail_eoi_before_sos_fails(tmp_path):
    folder = tmp_path / "jpeg-edge"
    (folder / "src").mkdir(parents=True)
    # Valid JPEG with APP0 + SOS + entropy + EOI + 2 KB appended Motion Photo / Gain Map trailer
    sos = b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00"
    motion_jpg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + sos + b"\x11\x22\xff\xd9" + (b"MP4TRAILER" * 200)
    (folder / "src" / "motion.jpg").write_bytes(motion_jpg)
    # Truncated JPEG whose EXIF APP1 segment contains a thumbnail EOI (FF D9), but has NO SOS/main EOI
    exif_payload = b"Exif\x00\x00\xff\xd8thumb\xff\xd9"
    app1 = b"\xff\xe1" + struct.pack(">H", len(exif_payload) + 2) + exif_payload
    trunc_with_exif = b"\xff\xd8" + app1 + b"\xff\xc0\x00\x08\x08\x00\x01\x00\x01\x01"  # truncated before SOS
    (folder / "src" / "trunc_exif.jpg").write_bytes(trunc_with_exif)

    _make_clean_set(folder, [
        {"id": "ok-motion", "image": {"file": "src/motion.jpg"}, "text": "motion photo"},
        {"id": "bad-exif", "image": {"file": "src/trunc_exif.jpg"}, "text": "truncated"},
    ])
    res = gold_audit.audit(folder)
    assert res["passed"] is False
    corrupt_ids = [f["id"] for f in res["failures"] if f["kind"] == "corrupt_media"]
    assert corrupt_ids == ["bad-exif"]  # motion.jpg passed cleanly!


def test_frozen_manifest_tampering_and_integer_splits(tmp_path):
    folder = tmp_path / "int-splits"
    (folder / "src").mkdir(parents=True)
    for i in range(4):
        (folder / "src" / f"p{i}.png").write_bytes(_valid_png(f"is{i}".encode()))
    _make_clean_set(folder, [
        {"id": "i0", "split": 0, "image": {"file": "src/p0.png"}, "text": "t0"},
        {"id": "i1", "split": 0, "image": {"file": "src/p1.png"}, "text": "t1"},
        {"id": "i2", "split": 1, "image": {"file": "src/p2.png"}, "text": "t2"},
        {"id": "i3", "split": 1, "image": {"file": "src/p3.png"}, "text": "t3"},
    ])
    version = gold.freeze(folder)
    ok = gold_audit.audit(f"{folder}@{version}")
    assert ok["passed"] is True and ok["split_field"] == "split" and ok["summary"]["splits"] == {"0": 2, "1": 2}
    assert ok["summary"]["media_files"] == 4

    # Tamper with frozen task.toml -> caught via manifest.json hash verification
    (folder / "versions" / version / "task.toml").write_text(
        (folder / "versions" / version / "task.toml").read_text() + "\n# tampered\n"
    )
    tampered = gold_audit.audit(f"{folder}@{version}")
    assert tampered["passed"] is False
    assert any(f["kind"] == "corrupt_manifest" for f in tampered["failures"])
