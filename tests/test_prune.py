"""Tests for `modellab prune`: fail-closed safety, hard-linked work dirs, dry-run parity and CLI wiring."""

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import CLI
from modellab import cli, config, prune, remote, runs

DAY = 86400
NOW = 1_800_000_000.0


def make_run(root, run_id, *, state="exited", ended=NOW - 20 * DAY, created=NOW - 21 * DAY,
             cwd="/tmp/job", command=None, files=None, write_run=True, write_status=True,
             extra_status=None, extra_run=None):
    path = Path(root) / "runs" / run_id
    (path / "out").mkdir(parents=True, exist_ok=True)
    if write_run:
        spec = {"id": run_id, "name": "job", "created": created, "cwd": str(cwd),
                "command": command or ["python", "train.py"], "budget": 256 * 2**20}
        if extra_run:
            spec.update(extra_run)
        (path / "run.json").write_text(json.dumps(spec))
    if write_status:
        status = {"state": state}
        if ended is not None:
            status["ended"] = ended
        if extra_status:
            status.update(extra_status)
        (path / "status.json").write_text(json.dumps(status))
    for rel, content in (files or {}).items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content if isinstance(content, bytes) else content.encode())
    return path


def make_work(root, tag, *, mtime=NOW - 20 * DAY, files=None):
    path = Path(root) / "work" / tag
    path.mkdir(parents=True, exist_ok=True)
    for rel, content in (files or {}).items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content if isinstance(content, bytes) else content.encode())
    os.utime(path, (mtime, mtime))
    return path


def snapshot_tree(root):
    """Exact relative paths and sizes under root, to prove dry-run mutates nothing."""
    entries = {}
    root = Path(root)
    if not root.exists():
        return entries
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        for name in sorted(dirnames) + sorted(filenames):
            full = Path(dirpath) / name
            rel = str(full.relative_to(root))
            st = full.lstat()
            entries[rel] = (st.st_mode, st.st_size)
    return entries


# Duration parsing


def test_parse_duration_valid_forms():
    assert prune.parse_duration("0s") == 0
    assert prune.parse_duration("0d") == 0
    assert prune.parse_duration("45s") == 45
    assert prune.parse_duration("30m") == 1800
    assert prune.parse_duration("12h") == 12 * 3600
    assert prune.parse_duration("14d") == 14 * DAY
    assert prune.parse_duration("2w") == 14 * DAY
    assert prune.parse_duration("1.5d") == 1.5 * DAY
    assert prune.parse_duration("1d12h30m") == DAY + 12 * 3600 + 30 * 60
    assert prune.parse_duration("  7d ") == 7 * DAY


@pytest.mark.parametrize("bad", ["", " ", "14", "-1d", "30M", "7D", "1y", "1d2d", "14days", "abc", "d", "-0d"])
def test_parse_duration_rejects_invalid_and_ambiguous(bad):
    with pytest.raises(ValueError, match="Not a duration"):
        prune.parse_duration(bad)


# Finished runs and active-run protection


def test_prunes_all_finished_states_older_than_cutoff_and_keeps_newer(tmp_path):
    root = tmp_path / "root"
    old = {}
    for index, state in enumerate(runs.FINISHED):
        run_id = f"2026010{index + 1}-000000-000{index}"
        old[state] = make_run(root, run_id, state=state, ended=NOW - 15 * DAY,
                              files={"out/data.bin": b"x" * 1000})
    boundary = make_run(root, "20260105-000000-0005", state="exited", ended=NOW - 14 * DAY,
                        files={"out/b.bin": b"b" * 500})
    newer = make_run(root, "20260106-000000-0006", state="exited", ended=NOW - 14 * DAY + 1,
                     files={"out/n.bin": b"n" * 500})

    dry = prune.prune(root, 14 * DAY, dry_run=True, now=NOW)
    assert len(dry.candidate_runs) == 5
    assert dry.removed_runs == []
    assert dry.kept.newer_runs == 1
    assert dry.reclaimable_bytes > 4500
    assert all(p.exists() for p in [*old.values(), boundary, newer])

    real = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert [p.name for p in real.removed_runs] == [p.name for p in dry.candidate_runs]
    assert real.reclaimed_bytes == dry.reclaimable_bytes
    assert not any(p.exists() for p in [*old.values(), boundary])
    assert newer.exists()


def test_never_touches_queued_running_unguarded_or_locked_runs(tmp_path):
    root = tmp_path / "root"
    queued_unlocked = make_run(root, "20260101-000000-aaaa", state="queued", ended=None)
    running_unlocked = make_run(root, "20260101-000001-bbbb", state="running", ended=None)
    unguarded = make_run(root, "20260101-000002-cccc", state="running", ended=None,
                         extra_status={"supervisor_pid": 999999, "supervisor_start": 1})
    finishing = make_run(root, "20260101-000003-dddd", state="exited", ended=NOW - 30 * DAY,
                         files={"out/a.bin": b"a" * 2048})
    old_done = make_run(root, "20260101-000004-eeee", state="exited", ended=NOW - 30 * DAY,
                        files={"out/b.bin": b"b" * 1024})

    lock_unguarded = open(unguarded / "lock", "w")
    lock_finishing = open(finishing / "lock", "w")
    try:
        fcntl.flock(lock_unguarded, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock_finishing, fcntl.LOCK_EX | fcntl.LOCK_NB)

        report = prune.prune(root, 0, dry_run=False, now=NOW)
        assert [p.name for p in report.removed_runs] == [old_done.name]
        assert report.kept.active_runs == 4
        assert queued_unlocked.exists() and not (queued_unlocked / "lock").exists()
        assert running_unlocked.exists() and not (running_unlocked / "lock").exists()
        assert unguarded.exists()
        assert finishing.exists()
    finally:
        fcntl.flock(lock_unguarded, fcntl.LOCK_UN)
        fcntl.flock(lock_finishing, fcntl.LOCK_UN)
        lock_unguarded.close()
        lock_finishing.close()

    after = prune.prune(root, 0, dry_run=False, now=NOW)
    assert [p.name for p in after.removed_runs] == [finishing.name]
    assert not finishing.exists()
    assert queued_unlocked.exists() and running_unlocked.exists() and unguarded.exists()


# Work folder references and hard-link accounting


def test_work_dir_protection_for_active_nested_cwd_command_and_symlinked_root(tmp_path):
    real_root = tmp_path / "real-root"
    link_root = tmp_path / "link-root"
    real_root.mkdir()
    link_root.symlink_to(real_root)

    w_active_direct = make_work(real_root, "20260101-000000-0001", files={"a.bin": b"1" * 100})
    w_active_nested = make_work(real_root, "20260101-000000-0002", files={"sub/b.bin": b"2" * 100})
    w_active_cmd = make_work(real_root, "20260101-000000-0003", files={"c.bin": b"3" * 100})
    w_recent_fin = make_work(real_root, "20260101-000000-0004", files={"d.bin": b"4" * 100})
    w_old_fin = make_work(real_root, "20260101-000000-0005", mtime=NOW, files={"e.bin": b"5" * 100})
    w_orphan_old = make_work(real_root, "20260101-000000-0006", mtime=NOW - 20 * DAY, files={"f.bin": b"6" * 100})
    w_orphan_new = make_work(real_root, "20260101-000000-0007", mtime=NOW - 60, files={"g.bin": b"7" * 100})

    make_run(real_root, "20260101-000001-0001", state="running", ended=None, cwd=w_active_direct.resolve())
    make_run(real_root, "20260101-000001-0002", state="queued", ended=None, cwd=w_active_nested.resolve() / "sub")
    make_run(real_root, "20260101-000001-0003", state="running", ended=None, cwd="/tmp/other",
             command=["python", str(w_active_cmd.resolve() / "c.bin")])
    # Shared by an old finished run and a recent finished run: work folder must stay.
    make_run(real_root, "20260101-000001-0004", state="exited", ended=NOW - 20 * DAY, cwd=w_recent_fin)
    make_run(real_root, "20260101-000001-0005", state="exited", ended=NOW - 2 * DAY, cwd=w_recent_fin)
    make_run(real_root, "20260101-000001-0006", state="exited", ended=NOW - 20 * DAY, cwd=w_old_fin)

    report = prune.prune(link_root, 14 * DAY, dry_run=False, now=NOW)
    assert sorted(p.name for p in report.removed_work) == ["20260101-000000-0005", "20260101-000000-0006"]
    assert sorted(p.name for p in report.removed_runs) == ["20260101-000001-0004", "20260101-000001-0006"]
    assert w_active_direct.exists()
    assert w_active_nested.exists()
    assert w_active_cmd.exists()
    assert w_recent_fin.exists()
    assert w_orphan_new.exists()
    assert not w_old_fin.exists()
    assert not w_orphan_old.exists()
    assert report.kept.active_work == 3
    assert report.kept.newer_work == 2


def test_hard_linked_work_dirs_preserve_active_files_and_count_reclaimable_bytes_accurately(tmp_path):
    root = tmp_path / "root"
    w_old1 = make_work(root, "20260101-000000-0001", mtime=NOW - 20 * DAY)
    w_old2 = make_work(root, "20260102-000000-0002", mtime=NOW - 19 * DAY)
    w_active = make_work(root, "20260103-000000-0003", mtime=NOW - 18 * DAY)

    # Shared across all 3 (nlink=3): active keeps a link, so 0 bytes reclaimed when pruning old1+old2.
    (w_old1 / "shared_with_active.bin").write_bytes(b"A" * 10_000)
    os.link(w_old1 / "shared_with_active.bin", w_old2 / "shared_with_active.bin")
    os.link(w_old1 / "shared_with_active.bin", w_active / "shared_with_active.bin")

    # Shared ONLY between old1 and old2 (nlink=2): both pruned -> reclaimed ONCE (7_000, not 14_000).
    (w_old1 / "shared_pruned_only.bin").write_bytes(b"P" * 7_000)
    os.link(w_old1 / "shared_pruned_only.bin", w_old2 / "shared_pruned_only.bin")

    # Unique files in old1 (2_000) and old2 (3_000).
    (w_old1 / "unique1.bin").write_bytes(b"1" * 2_000)
    (w_old2 / "unique2.bin").write_bytes(b"2" * 3_000)
    (w_active / "active_only.bin").write_bytes(b"Z" * 5_000)

    make_run(root, "20260103-000001-0003", state="running", ended=None, cwd=w_active)

    expected_reclaimable = 7_000 + 2_000 + 3_000
    dry = prune.prune(root, 14 * DAY, dry_run=True, now=NOW)
    assert len(dry.candidate_work) == 2
    assert dry.candidate_runs == []
    assert dry.reclaimable_bytes == expected_reclaimable

    real = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert len(real.removed_work) == 2
    assert real.reclaimed_bytes == expected_reclaimable
    assert not w_old1.exists() and not w_old2.exists()
    assert w_active.exists()
    surviving = w_active / "shared_with_active.bin"
    assert surviving.read_bytes() == b"A" * 10_000
    assert surviving.lstat().st_nlink == 1
    assert (w_active / "active_only.bin").read_bytes() == b"Z" * 5_000


# Fail-closed corrupt, unrecognized, symlink, and error cases


def test_corrupt_and_unrecognized_runs_fail_closed_and_protect_work(tmp_path):
    root = tmp_path / "root"
    w_bad_state = make_work(root, "20260101-000000-0001", mtime=NOW - 30 * DAY, files={"x": b"1"})
    w_bad_status_json = make_work(root, "20260101-000000-0002", mtime=NOW - 30 * DAY, files={"x": b"1"})
    w_bad_ended = make_work(root, "20260101-000000-0003", mtime=NOW - 30 * DAY, files={"x": b"1"})
    w_missing_status = make_work(root, "20260101-000000-0004", mtime=NOW - 30 * DAY, files={"x": b"1"})
    w_orphan = make_work(root, "20260101-000000-0005", mtime=NOW - 30 * DAY, files={"x": b"1" * 50})

    r_bad_state = make_run(root, "20260101-000001-0001", state="paused", ended=NOW - 30 * DAY, cwd=w_bad_state)
    r_bad_status = make_run(root, "20260101-000001-0002", cwd=w_bad_status_json)
    (r_bad_status / "status.json").write_text("{corrupt json")
    r_list_status = make_run(root, "20260101-000001-0003", cwd="/tmp/x")
    (r_list_status / "status.json").write_text('["exited"]')
    r_bad_ended = make_run(root, "20260101-000001-0004", state="exited", ended=True, cwd=w_bad_ended)
    r_no_ended = make_run(root, "20260101-000001-0005", state="exited", ended=None, cwd=w_bad_ended)
    r_no_status = make_run(root, "20260101-000001-0006", write_status=False, cwd=w_missing_status)
    stray_file = root / "runs" / "README.txt"
    stray_file.write_text("keep me")

    report = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert report.removed_runs == []
    assert [p.name for p in report.removed_work] == [w_orphan.name]
    assert not report.kept.work_fail_closed
    assert report.kept.unrecognized_runs == 7
    for kept in (r_bad_state, r_bad_status, r_list_status, r_bad_ended, r_no_ended, r_no_status, stray_file,
                 w_bad_state, w_bad_status_json, w_bad_ended, w_missing_status):
        assert kept.exists()
    assert not w_orphan.exists()


def test_unreadable_run_json_on_active_or_corrupt_run_protects_all_work_dirs(tmp_path):
    root = tmp_path / "root"
    w_old = make_work(root, "20260101-000000-0001", mtime=NOW - 30 * DAY, files={"a.bin": b"x" * 100})
    r_corrupt = make_run(root, "20260101-000001-0001", state="running", ended=None, write_run=False)
    (r_corrupt / "run.json").write_text("{broken")
    r_finished = make_run(root, "20260101-000001-0002", state="exited", ended=NOW - 30 * DAY,
                          files={"out/o.bin": b"y" * 200})

    report = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert report.kept.work_fail_closed is True
    assert report.removed_work == []
    assert w_old.exists()
    assert r_corrupt.exists()
    assert [p.name for p in report.removed_runs] == [r_finished.name]


def test_symlinks_in_runs_work_and_inside_pruned_run_never_touch_external_targets(tmp_path):
    root = tmp_path / "root"
    external_dir = tmp_path / "important-external"
    external_dir.mkdir()
    (external_dir / "precious.txt").write_bytes(b"keep" * 1000)

    (root / "runs").mkdir(parents=True)
    (root / "work").mkdir(parents=True)
    run_link = root / "runs" / "20260101-000000-link"
    run_link.symlink_to(external_dir)
    work_link = root / "work" / "20260101-000000-wlnk"
    work_link.symlink_to(external_dir)

    prunable = make_run(root, "20260101-000000-dead", state="exited", ended=NOW - 20 * DAY,
                        files={"out/local.bin": b"L" * 300})
    (prunable / "out" / "ext_ref").symlink_to(external_dir / "precious.txt")

    dry = prune.prune(root, 14 * DAY, dry_run=True, now=NOW)
    assert dry.reclaimable_bytes < 4000  # did not count external 4000-byte target
    assert [p.name for p in dry.candidate_runs] == [prunable.name]
    assert dry.candidate_work == []

    real = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert real.reclaimed_bytes == dry.reclaimable_bytes
    assert not prunable.exists()
    assert run_link.is_symlink() and work_link.is_symlink()
    assert (external_dir / "precious.txt").read_bytes() == b"keep" * 1000
    assert real.kept.unrecognized_runs == 1
    assert real.kept.unrecognized_work == 1


def test_dry_run_is_strictly_read_only_and_matches_real_run_exactly(tmp_path):
    root = tmp_path / "root"
    w1 = make_work(root, "20260101-000000-0001", mtime=NOW - 20 * DAY, files={"f.bin": b"1" * 4096})
    make_run(root, "20260101-000001-0001", state="exited", ended=NOW - 20 * DAY, cwd=w1,
             files={"out/r.bin": b"2" * 8192})
    make_run(root, "20260101-000001-0002", state="queued", ended=None)

    before = snapshot_tree(root)
    dry = prune.prune(root, 14 * DAY, dry_run=True, now=NOW)
    assert snapshot_tree(root) == before

    real = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert [p.name for p in real.removed_runs] == [p.name for p in dry.candidate_runs]
    assert [p.name for p in real.removed_work] == [p.name for p in dry.candidate_work]
    assert real.reclaimed_bytes == dry.reclaimable_bytes
    assert real.kept == dry.kept

    second = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert second.removed_runs == [] and second.removed_work == [] and second.reclaimed_bytes == 0


def test_missing_root_succeeds_without_creating_folders(tmp_path):
    root = tmp_path / "nonexistent"
    report = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert not root.exists()
    assert report.removed_runs == [] and report.removed_work == []
    assert report.reclaimable_bytes == 0 and report.reclaimed_bytes == 0 and report.errors == []


def test_deletion_error_is_reported_and_only_removed_bytes_counted(tmp_path, monkeypatch):
    root = tmp_path / "root"
    r1 = make_run(root, "20260101-000000-0001", state="exited", ended=NOW - 20 * DAY,
                  files={"out/a.bin": b"a" * 1000})
    r2 = make_run(root, "20260101-000000-0002", state="exited", ended=NOW - 20 * DAY,
                  files={"out/b.bin": b"b" * 4000})

    real_rmtree = prune.shutil.rmtree

    def flaky_rmtree(path):
        if Path(path).name.endswith(r2.name):
            raise PermissionError("simulated permission denied")
        return real_rmtree(path)

    monkeypatch.setattr(prune.shutil, "rmtree", flaky_rmtree)
    report = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert [p.name for p in report.removed_runs] == [r1.name]
    assert len(report.errors) == 1 and "simulated permission denied" in report.errors[0]
    assert not r1.exists()
    assert 1000 <= report.reclaimed_bytes < report.reclaimable_bytes


def test_partial_deletion_failure_does_not_count_still_linked_shared_bytes(tmp_path, monkeypatch):
    root = tmp_path / "root"
    w1 = make_work(root, "20260101-000000-0001", mtime=NOW - 20 * DAY)
    w2 = make_work(root, "20260102-000000-0002", mtime=NOW - 20 * DAY)
    (w1 / "shared.bin").write_bytes(b"S" * 10_000)
    os.link(w1 / "shared.bin", w2 / "shared.bin")
    (w1 / "u1.bin").write_bytes(b"1" * 1_500)
    (w2 / "u2.bin").write_bytes(b"2" * 2_500)

    real_rmtree = prune.shutil.rmtree

    def fail_w2(path):
        if Path(path).name.endswith(w2.name):
            raise PermissionError("cannot delete w2")
        return real_rmtree(path)

    monkeypatch.setattr(prune.shutil, "rmtree", fail_w2)
    report = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert [p.name for p in report.removed_work] == [w1.name]
    assert report.reclaimable_bytes == 10_000 + 1_500 + 2_500
    # Only w1 was deleted, so shared.bin (nlink=2) still has its link in w2 and must NOT be counted.
    assert report.reclaimed_bytes == 1_500
    assert len(report.errors) == 1


def test_malformed_run_json_on_finished_run_and_work_root_refs_fail_closed(tmp_path):
    root = tmp_path / "root"
    w_old = make_work(root, "20260101-000000-0001", mtime=NOW - 30 * DAY, files={"a.bin": b"1" * 100})
    r_empty_spec = make_run(root, "20260101-000001-0001", state="exited", ended=NOW - 30 * DAY)
    (r_empty_spec / "run.json").write_text("{}")
    r_rel_cwd = make_run(root, "20260101-000001-0002", state="exited", ended=NOW - 30 * DAY, cwd="relative/path")
    r_bad_cmd = make_run(root, "20260101-000001-0003", state="exited", ended=NOW - 30 * DAY,
                         extra_run={"command": "not-a-list"})

    report = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert report.removed_runs == [] and report.removed_work == []
    assert report.kept.unrecognized_runs == 3
    assert report.kept.work_fail_closed is True
    assert r_empty_spec.exists() and r_rel_cwd.exists() and r_bad_cmd.exists() and w_old.exists()

    # A kept newer finished run whose cwd is <root>/work itself also protects all work folders.
    root2 = tmp_path / "root2"
    w2 = make_work(root2, "20260101-000000-0001", mtime=NOW - 30 * DAY, files={"a.bin": b"1" * 100})
    make_run(root2, "20260101-000001-0001", state="exited", ended=NOW - 1 * DAY, cwd=root2 / "work")
    report2 = prune.prune(root2, 14 * DAY, dry_run=False, now=NOW)
    assert report2.removed_work == [] and report2.kept.work_fail_closed is True and w2.exists()


def test_flag_equals_work_ref_symlinked_root_external_target_and_non_tag_work_dir(tmp_path):
    real_root = tmp_path / "real"
    link_root = tmp_path / "link"
    ext = tmp_path / "external"
    real_root.mkdir()
    ext.mkdir()
    link_root.symlink_to(real_root)

    w_flag = make_work(real_root, "20260101-000000-0001", mtime=NOW - 30 * DAY, files={"cfg.toml": b"x"})
    w_symlinked_sub = make_work(real_root, "20260101-000000-0002", mtime=NOW - 30 * DAY)
    (w_symlinked_sub / "ext_sub").symlink_to(ext)
    non_tag = real_root / "work" / "user-scratch"
    non_tag.mkdir(parents=True)
    os.utime(non_tag, (NOW - 30 * DAY, NOW - 30 * DAY))

    make_run(real_root, "20260101-000001-0001", state="running", ended=None, cwd="/tmp/other",
             command=["python", "train.py", f"--config={w_flag.resolve()}/cfg.toml"])
    make_run(real_root, "20260101-000001-0002", state="running", ended=None,
             cwd=str(w_symlinked_sub.resolve() / "ext_sub"))

    report = prune.prune(link_root, 14 * DAY, dry_run=False, now=NOW)
    assert report.removed_work == []
    assert w_flag.exists() and w_symlinked_sub.exists() and non_tag.exists()
    assert report.kept.active_work == 2
    assert report.kept.unrecognized_work == 1


def test_broken_symlinks_non_dir_root_and_fifo_or_dir_lock_fail_closed(tmp_path):
    file_root = tmp_path / "not-a-dir"
    file_root.write_text("file")
    with pytest.raises(SystemExit, match="not a directory"):
        prune.prune(file_root, 14 * DAY, dry_run=True, now=NOW)

    broken_root = tmp_path / "broken-root"
    broken_root.symlink_to(tmp_path / "does-not-exist")
    with pytest.raises(SystemExit, match="broken symlink"):
        prune.prune(broken_root, 14 * DAY, dry_run=True, now=NOW)

    bad_runs_root = tmp_path / "bad-runs"
    bad_runs_root.mkdir()
    (bad_runs_root / "runs").symlink_to(tmp_path / "missing-target")
    with pytest.raises(SystemExit, match="not a directory"):
        prune.prune(bad_runs_root, 14 * DAY, dry_run=True, now=NOW)

    fifo_root = tmp_path / "fifo-root"
    r_dir_lock = make_run(fifo_root, "20260101-000000-0001", state="exited", ended=NOW - 30 * DAY)
    (r_dir_lock / "lock").mkdir()
    r_fifo_status = make_run(fifo_root, "20260101-000000-0002", write_status=False)
    os.mkfifo(r_fifo_status / "status.json")
    report = prune.prune(fifo_root, 14 * DAY, dry_run=False, now=NOW)
    assert report.removed_runs == []
    assert report.kept.active_runs == 1
    assert report.kept.unrecognized_runs == 1
    assert r_dir_lock.exists() and r_fifo_status.exists()


def test_toctou_skips_run_and_work_folder_that_become_active_after_plan(tmp_path, monkeypatch):
    root = tmp_path / "root"
    w1 = make_work(root, "20260101-000000-0001", mtime=NOW - 30 * DAY, files={"a.bin": b"1" * 100})
    r1 = make_run(root, "20260101-000001-0001", state="exited", ended=NOW - 30 * DAY, cwd=w1)

    real_plan = prune.plan

    def plan_then_activate(*args, **kwargs):
        planned = real_plan(*args, **kwargs)
        # Simulate state changing to running right after plan() returns.
        (r1 / "status.json").write_text(json.dumps({"state": "running"}))
        return planned

    monkeypatch.setattr(prune, "plan", plan_then_activate)
    report = prune.prune(root, 14 * DAY, dry_run=False, now=NOW)
    assert report.removed_runs == [] and report.removed_work == []
    assert r1.exists() and w1.exists()
    assert len(report.errors) == 2


def test_cli_prune_exits_nonzero_on_error_and_warns_when_work_fail_closed(lab, monkeypatch, capsys):
    w_old = make_work(lab.root, "20260101-000000-0001", mtime=time.time() - 30 * DAY, files={"x": b"1" * 100})
    r_bad = make_run(lab.root, "20260101-000001-0001", state="running", ended=None, write_run=False)
    (r_bad / "run.json").write_text("{corrupt")

    dry = subprocess.run([sys.executable, CLI, "prune", "--older-than", "14d", "--dry-run"],
                         capture_output=True, text=True, check=False)
    assert dry.returncode == 0
    assert "Work folders skipped" in dry.stderr
    assert w_old.exists()

    make_run(lab.root, "20260101-000001-0002", state="exited", ended=time.time() - 30 * DAY,
             files={"out/a.bin": b"a" * 512})
    make_run(lab.root, "20260101-000001-0003", state="exited", ended=time.time() - 30 * DAY,
             files={"out/b.bin": b"b" * 512})

    def fail_all(path):
        raise PermissionError("simulated denial")

    monkeypatch.setattr(prune.shutil, "rmtree", fail_all)
    assert cli.main(["prune", "--older-than", "14d"]) == 1
    out, err = capsys.readouterr()
    assert "Removed 0 runs" in out and "simulated denial" in err

    make_run(lab.root, "20260101-000001-0004", state="exited", ended=time.time() - 30 * DAY,
             files={"out/c.bin": b"c" * 512})
    assert cli.main(["prune", "--older-than", "14d", "--json"]) == 1
    out, _ = capsys.readouterr()
    data = json.loads(out)
    assert data["removed_runs"] == 0 and data["reclaimed_bytes"] == 0 and len(data["errors"]) == 1


# Real CLI integration tests


def test_cli_prune_protects_live_running_and_queued_jobs_and_prunes_finished(lab):
    finished = lab.run(sys.executable, "-c", "print('done')", name="finished")
    state, _ = lab.wait(finished)
    assert state == "exited"

    # Give the running job most of the allowance so a second job stays queued behind it.
    lab.configure(reserve="1G")
    running = lab.run(sys.executable, "-c", "import time; time.sleep(30)", budget="256M", name="live")
    lab.wait(running, states=("running",), timeout=15)

    # Also stage an explicit queued run folder to guarantee a queued state is present simultaneously.
    queued = make_run(lab.root, "20260101-000000-q000", state="queued", ended=None)

    try:
        dry = subprocess.run([sys.executable, CLI, "prune", "--older-than", "0s", "--dry-run", "--json"],
                             capture_output=True, text=True, check=False)
        assert dry.returncode == 0, dry.stderr
        dry_data = json.loads(dry.stdout)
        assert dry_data["dry_run"] is True
        assert dry_data["candidate_runs"] == 1
        assert dry_data["removed_runs"] == 0
        assert dry_data["reclaimable_bytes"] > 0
        assert dry_data["kept"]["active_runs"] == 2
        assert finished.exists() and running.exists() and queued.exists()

        real = subprocess.run([sys.executable, CLI, "prune", "--older-than", "0s", "--json"],
                              capture_output=True, text=True, check=False)
        assert real.returncode == 0, real.stderr
        real_data = json.loads(real.stdout)
        assert real_data["dry_run"] is False
        assert real_data["removed_runs"] == 1
        assert real_data["reclaimed_bytes"] == dry_data["reclaimable_bytes"]
        assert not finished.exists()
        assert running.exists() and runs.state(running)[0] == "running"
        assert queued.exists()
    finally:
        subprocess.run([sys.executable, CLI, "stop", running.name], capture_output=True, check=False)
        lab.wait(running, timeout=15)


def test_cli_prune_human_output_and_invalid_duration(lab):
    make_run(lab.root, "20260101-000000-0001", state="exited", ended=time.time() - 20 * DAY,
             files={"out/data.bin": b"x" * 2048})

    bad = subprocess.run([sys.executable, CLI, "prune", "--older-than", "14"],
                         capture_output=True, text=True, check=False)
    assert bad.returncode == cli.USAGE
    assert "Not a duration" in bad.stderr

    dry = subprocess.run([sys.executable, CLI, "prune", "--older-than", "14d", "--dry-run"],
                         capture_output=True, text=True, check=False)
    assert dry.returncode == 0, dry.stderr
    assert "Dry run (older than 14d): would remove 1 run and 0 work folders" in dry.stdout
    assert "bytes reclaimable" in dry.stdout

    real = subprocess.run([sys.executable, CLI, "prune", "--older-than", "14d"],
                          capture_output=True, text=True, check=False)
    assert real.returncode == 0, real.stderr
    assert "Removed 1 run and 0 work folders" in real.stdout
    assert "bytes reclaimed" in real.stdout


def test_cli_prune_forwards_to_remote_host_and_validates_locally_first(tmp_path, monkeypatch):
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[hosts.local]\nroot = "{tmp_path}/local"\n[hosts.lab2]\nssh = "lab2"\nroot = "/r/modellab"\n')
    monkeypatch.setenv(config.CONFIG_ENV, str(cfg))

    seen = []

    def fake_invoke(host, argv, **kwargs):
        seen.append((host.name, argv))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(remote, "invoke", fake_invoke)

    assert cli.main(["prune", "--host", "lab2", "--older-than", "bad"]) == cli.USAGE
    assert seen == []

    assert cli.main(["prune", "--host", "lab2", "--older-than", "14d", "--dry-run"]) == 0
    assert seen == [("lab2", ["prune", "--older-than", "14d", "--dry-run"])]
