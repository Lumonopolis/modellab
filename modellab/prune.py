"""Prune finished run folders and unreferenced work folders under a host's root."""

import json
import math
import os
import re
import shutil
import stat
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from . import runs

_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)([smhdw])")
_DURATION_FULL = re.compile(r"(?:\d+(?:\.\d+)?[smhdw])+")
WORK_TAG = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")


def parse_duration(text):
    """Seconds from forms like '14d', '12h', '30m', '45s', '2w' or '1d12h'."""
    raw = str(text).strip()
    if not raw or not _DURATION_FULL.fullmatch(raw):
        raise ValueError(f"Not a duration: {text!r}. Use forms like 14d, 12h, 30m, 45s or 2w.")
    parts = _DURATION_PART.findall(raw)
    units = [unit for _, unit in parts]
    if len(units) != len(set(units)):
        raise ValueError(f"Not a duration: {text!r}. Repeat no unit; use forms like 14d or 1d12h.")
    total = sum(float(amount) * _DURATION_UNITS[unit] for amount, unit in parts)
    if not math.isfinite(total) or total < 0:
        raise ValueError(f"Not a duration: {text!r}.")
    return total


@dataclass
class KeptCounts:
    active_runs: int = 0
    newer_runs: int = 0
    unrecognized_runs: int = 0
    active_work: int = 0
    newer_work: int = 0
    unrecognized_work: int = 0
    work_fail_closed: bool = False

    def to_dict(self):
        return {
            "active_runs": self.active_runs,
            "newer_runs": self.newer_runs,
            "unrecognized_runs": self.unrecognized_runs,
            "active_work": self.active_work,
            "newer_work": self.newer_work,
            "unrecognized_work": self.unrecognized_work,
            "work_fail_closed": self.work_fail_closed,
        }


@dataclass
class _TreeStats:
    unique_bytes: int = 0
    shared_links: Counter = field(default_factory=Counter)


@dataclass
class Plan:
    root: Path
    older_than_seconds: float
    cutoff: float
    runs: list[Path]
    work: list[Path]
    reclaimable_bytes: int
    kept: KeptCounts
    errors: list[str]
    _stats: dict[Path, _TreeStats] = field(repr=False)
    _shared_info: dict[tuple[int, int], tuple[int, int]] = field(repr=False)


@dataclass
class Report:
    root: Path
    older_than_seconds: float
    dry_run: bool
    candidate_runs: list[Path]
    candidate_work: list[Path]
    removed_runs: list[Path]
    removed_work: list[Path]
    reclaimable_bytes: int
    reclaimed_bytes: int
    kept: KeptCounts
    errors: list[str]

    def to_dict(self, older_than_text=None):
        data = {
            "root": str(self.root),
            "older_than_seconds": self.older_than_seconds,
            "dry_run": self.dry_run,
            "candidate_runs": len(self.candidate_runs),
            "candidate_work": len(self.candidate_work),
            "removed_runs": len(self.removed_runs),
            "removed_work": len(self.removed_work),
            "reclaimable_bytes": self.reclaimable_bytes,
            "reclaimed_bytes": self.reclaimed_bytes,
            "kept": self.kept.to_dict(),
            "errors": list(self.errors),
        }
        if older_than_text is not None:
            data["older_than"] = older_than_text
        return data


def _read_json_dict(path):
    """Read a regular JSON object without following symlinks or blocking on FIFOs."""
    fd = None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = None
            data = json.load(handle)
        return data if isinstance(data, dict) else None
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    finally:
        if fd is not None:
            os.close(fd)


def _finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _extract_work_tag(raw, work_dir, work_dir_resolved):
    """Return (tags, touches_work_root) for an absolute path string."""
    tags = set()
    touches_root = False
    norm = Path(os.path.normpath(raw))
    bases = (work_dir, work_dir_resolved)
    paths = [norm]
    try:
        paths.append(Path(raw).resolve())
    except (OSError, RuntimeError):
        touches_root = True
    for path in paths:
        for base in bases:
            try:
                rel = path.relative_to(base)
            except ValueError:
                continue
            if not rel.parts:
                touches_root = True
            elif rel.parts[0] not in ("", ".", ".."):
                tags.add(rel.parts[0])
    return tags, touches_root


def _inspect_spec(spec, work_dir, work_dir_resolved):
    """Return (tags, malformed_spec, touches_work_root) for a run's spec dict."""
    if spec is None:
        return set(), True, False
    tags = set()
    touches_root = False
    malformed = False

    cwd = spec.get("cwd")
    if isinstance(cwd, str) and cwd and os.path.isabs(cwd):
        cwd_tags, cwd_root = _extract_work_tag(cwd, work_dir, work_dir_resolved)
        tags.update(cwd_tags)
        touches_root |= cwd_root
    else:
        malformed = True

    command = spec.get("command")
    if isinstance(command, list) and all(isinstance(arg, str) for arg in command):
        for arg in command:
            candidates = []
            if os.path.isabs(arg):
                candidates.append(arg)
            if "=" in arg:
                _, _, value = arg.partition("=")
                if os.path.isabs(value):
                    candidates.append(value)
            for item in candidates:
                arg_tags, arg_root = _extract_work_tag(item, work_dir, work_dir_resolved)
                tags.update(arg_tags)
                touches_root |= arg_root
    else:
        malformed = True

    return tags, malformed, touches_root


def _measure_tree(folder, shared_info):
    """Measure non-directory entries under folder without following symlinks."""
    stats = _TreeStats()
    stack = [folder]
    while stack:
        current = stack.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                st = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(st.st_mode):
                    stack.append(entry.path)
                elif st.st_nlink <= 1:
                    stats.unique_bytes += st.st_size
                else:
                    key = (st.st_dev, st.st_ino)
                    stats.shared_links[key] += 1
                    shared_info[key] = (st.st_nlink, st.st_size)
    return stats


def _reclaimable(folders, stats_by_folder, shared_info):
    """Bytes freed when every folder in `folders` is removed together."""
    unique = 0
    merged = Counter()
    for folder in folders:
        st = stats_by_folder[folder]
        unique += st.unique_bytes
        merged.update(st.shared_links)
    shared = sum(
        size
        for key, count in merged.items()
        for nlink, size in (shared_info[key],)
        if count >= nlink
    )
    return unique + shared


def _validate_root(root, runs_dir, work_dir):
    if root.is_symlink() and not root.exists():
        raise SystemExit(f"{root} is a broken symlink")
    if root.exists() and not root.is_dir():
        raise SystemExit(f"{root} is not a directory")
    for folder in (runs_dir, work_dir):
        if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
            raise SystemExit(f"{folder} is not a directory")


def _scan_runs(runs_dir, cutoff, work_dir_norm, work_dir_resolved):
    """Scan `<root>/runs` read-only and return candidates, work references, and kept counts."""
    candidate_runs = []
    protected_work = set()
    finished_work_ended = {}
    kept = KeptCounts()

    if not runs_dir.exists():
        return candidate_runs, protected_work, finished_work_ended, kept

    for entry in sorted(runs_dir.iterdir()):
        if entry.is_symlink() or not entry.is_dir():
            kept.unrecognized_runs += 1
            continue
        status = _read_json_dict(entry / "status.json")
        spec = _read_json_dict(entry / "run.json")
        tags, malformed_spec, touches_work_root = _inspect_spec(spec, work_dir_norm, work_dir_resolved)
        live = runs.is_live(entry)

        if status is None:
            kept.unrecognized_runs += 1
            protected_work.update(tags)
            if malformed_spec or touches_work_root:
                kept.work_fail_closed = True
            continue

        state = status.get("state")
        if state in runs.ACTIVE or live:
            kept.active_runs += 1
            protected_work.update(tags)
            if malformed_spec or touches_work_root:
                kept.work_fail_closed = True
            continue

        if state not in runs.FINISHED:
            kept.unrecognized_runs += 1
            protected_work.update(tags)
            if malformed_spec or touches_work_root:
                kept.work_fail_closed = True
            continue

        ended = status.get("ended")
        if malformed_spec or not _finite_number(ended):
            kept.unrecognized_runs += 1
            protected_work.update(tags)
            if malformed_spec or touches_work_root:
                kept.work_fail_closed = True
            continue

        for tag in tags:
            previous = finished_work_ended.get(tag)
            finished_work_ended[tag] = ended if previous is None else max(previous, ended)

        if ended <= cutoff:
            candidate_runs.append(entry)
        else:
            kept.newer_runs += 1
            if touches_work_root:
                kept.work_fail_closed = True

    return candidate_runs, protected_work, finished_work_ended, kept


def _is_confirmed_finished_older(path, cutoff, work_dir_norm, work_dir_resolved):
    """Re-check immediately before deletion that a run folder is still finished, valid, unlocked and old."""
    if path.is_symlink() or not path.is_dir():
        return False
    status = _read_json_dict(path / "status.json")
    spec = _read_json_dict(path / "run.json")
    if status is None or spec is None:
        return False
    _, malformed_spec, _ = _inspect_spec(spec, work_dir_norm, work_dir_resolved)
    if malformed_spec:
        return False
    if status.get("state") not in runs.FINISHED:
        return False
    ended = status.get("ended")
    if not _finite_number(ended) or ended > cutoff:
        return False
    if runs.is_live(path):
        return False
    return True


def plan(root, older_than_seconds, *, now=None):
    """Inspect `<root>/runs` and `<root>/work` read-only and select prunable folders."""
    root = Path(root)
    now = time.time() if now is None else float(now)
    cutoff = now - float(older_than_seconds)
    errors = []

    runs_dir = runs.runs_dir(root)
    work_dir = root / "work"
    _validate_root(root, runs_dir, work_dir)
    work_dir_norm = Path(os.path.normpath(str(work_dir)))
    work_dir_resolved = work_dir.resolve()

    candidate_runs, protected_work, finished_work_ended, kept = _scan_runs(
        runs_dir, cutoff, work_dir_norm, work_dir_resolved)

    candidate_work = []
    if work_dir.exists():
        for entry in sorted(work_dir.iterdir()):
            if entry.is_symlink() or not entry.is_dir() or not WORK_TAG.fullmatch(entry.name):
                kept.unrecognized_work += 1
                continue
            tag = entry.name
            if kept.work_fail_closed or tag in protected_work:
                kept.active_work += 1
                continue
            if tag in finished_work_ended:
                if finished_work_ended[tag] <= cutoff:
                    candidate_work.append(entry)
                else:
                    kept.newer_work += 1
                continue
            try:
                mtime = entry.lstat().st_mtime
            except OSError as error:
                kept.unrecognized_work += 1
                errors.append(f"{entry}: {error}")
                continue
            if mtime <= cutoff:
                candidate_work.append(entry)
            else:
                kept.newer_work += 1

    stats_by_folder = {}
    shared_info = {}
    measured_runs = []
    for folder in candidate_runs:
        try:
            stats_by_folder[folder] = _measure_tree(folder, shared_info)
            measured_runs.append(folder)
        except OSError as error:
            kept.unrecognized_runs += 1
            errors.append(f"{folder}: {error}")

    measured_work = []
    for folder in candidate_work:
        try:
            stats_by_folder[folder] = _measure_tree(folder, shared_info)
            measured_work.append(folder)
        except OSError as error:
            kept.unrecognized_work += 1
            errors.append(f"{folder}: {error}")

    all_candidates = measured_runs + measured_work
    reclaimable = _reclaimable(all_candidates, stats_by_folder, shared_info)
    return Plan(
        root=root,
        older_than_seconds=float(older_than_seconds),
        cutoff=cutoff,
        runs=measured_runs,
        work=measured_work,
        reclaimable_bytes=reclaimable,
        kept=kept,
        errors=errors,
        _stats=stats_by_folder,
        _shared_info=shared_info,
    )


def _stage_and_remove(folder, staging_dir, *, lock_path=None, check=None):
    """Atomically move folder out of its live parent before deleting, so readers never see half-deleted trees."""
    staged = staging_dir / f"{folder.parent.name}-{folder.name}"
    if lock_path is not None:
        with runs.locked(lock_path):
            if check and not check():
                return False, f"{folder}: state changed before deletion; skipped"
            os.replace(folder, staged)
    else:
        if check and not check():
            return False, f"{folder}: state changed before deletion; skipped"
        os.replace(folder, staged)
    shutil.rmtree(staged)
    return True, None


def prune(root, older_than_seconds, *, dry_run=False, now=None):
    """Remove prunable finished run folders and unreferenced work folders (or plan only)."""
    planned = plan(root, older_than_seconds, now=now)
    if dry_run:
        return Report(
            root=planned.root,
            older_than_seconds=planned.older_than_seconds,
            dry_run=True,
            candidate_runs=list(planned.runs),
            candidate_work=list(planned.work),
            removed_runs=[],
            removed_work=[],
            reclaimable_bytes=planned.reclaimable_bytes,
            reclaimed_bytes=0,
            kept=planned.kept,
            errors=list(planned.errors),
        )

    removed_runs = []
    removed_work = []
    errors = list(planned.errors)
    runs_dir = runs.runs_dir(planned.root)
    work_dir = planned.root / "work"
    work_dir_norm = Path(os.path.normpath(str(work_dir)))
    work_dir_resolved = work_dir.resolve()

    staging = None
    if planned.runs or planned.work:
        tmp_dir = planned.root / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".prune-", dir=tmp_dir))

    try:
        for folder in planned.runs:
            try:
                ok, reason = _stage_and_remove(
                    folder,
                    staging,
                    lock_path=planned.root / "admit.lock",
                    check=lambda f=folder: _is_confirmed_finished_older(
                        f, planned.cutoff, work_dir_norm, work_dir_resolved),
                )
            except OSError as error:
                errors.append(f"{folder}: {error}")
                continue
            if not ok:
                errors.append(reason)
                continue
            removed_runs.append(folder)

        if planned.work:
            _, fresh_protected, fresh_finished, fresh_kept = _scan_runs(
                runs_dir, planned.cutoff, work_dir_norm, work_dir_resolved)
            for folder in planned.work:
                tag = folder.name
                if (fresh_kept.work_fail_closed
                        or tag in fresh_protected
                        or (tag in fresh_finished and fresh_finished[tag] > planned.cutoff)):
                    errors.append(f"{folder}: referenced by a run before deletion; skipped")
                    continue
                try:
                    ok, reason = _stage_and_remove(
                        folder,
                        staging,
                        check=lambda f=folder: (
                            not f.is_symlink() and f.is_dir() and WORK_TAG.fullmatch(f.name) is not None),
                    )
                except OSError as error:
                    errors.append(f"{folder}: {error}")
                    continue
                if not ok:
                    errors.append(reason)
                    continue
                removed_work.append(folder)
    finally:
        if staging is not None and staging.exists():
            try:
                staging.rmdir()
            except OSError:
                pass

    reclaimed = _reclaimable(removed_runs + removed_work, planned._stats, planned._shared_info)
    return Report(
        root=planned.root,
        older_than_seconds=planned.older_than_seconds,
        dry_run=False,
        candidate_runs=list(planned.runs),
        candidate_work=list(planned.work),
        removed_runs=removed_runs,
        removed_work=removed_work,
        reclaimable_bytes=planned.reclaimable_bytes,
        reclaimed_bytes=reclaimed,
        kept=planned.kept,
        errors=errors,
    )
