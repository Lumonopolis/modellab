"""Exclusive GPU mode among ModelLab jobs and shared-GPU annotations."""

import fcntl
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from conftest import CLI
from modellab import cli as commands, config, guard, macos, remote, runs, supervisor

G = 2**30
M = 2**20


WAIT_GATE = ("import os, sys, time\n"
             "while not os.path.exists(sys.argv[1]):\n"
             "    time.sleep(0.02)\n")


def wait_for(predicate, timeout=15):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def cli(*args):
    return subprocess.run([sys.executable, "-S", CLI, *args], capture_output=True, text=True, timeout=60)


# Unit tests: exclusive admission, make_room, GpuShare, IOKit plist parsing


def test_exclusive_admission_and_make_room_rules():
    allowance, available, floor = 64 * G, 64 * G, 4 * G
    normal = guard.Job("n1", 8 * G, 4 * G)
    resumable = guard.Job("r1", 8 * G, 4 * G, resumable=True)
    resumable2 = guard.Job("r2", 8 * G, 4 * G, resumable=True)
    excl = guard.Job("e1", 8 * G, 4 * G, exclusive=True)
    excl_resumable = guard.Job("er1", 8 * G, 4 * G, resumable=True, exclusive=True)

    # Exclusive job starts alone, waits for any running job.
    assert guard.admission(8 * G, [], allowance, available, floor, exclusive=True) is None
    assert "exclusive run waiting for n1" in guard.admission(8 * G, [normal], allowance, available, floor, exclusive=True)
    assert "2 running jobs" in guard.admission(8 * G, [resumable, resumable2], allowance, available, floor, exclusive=True)

    # Running exclusive job holds off normal and exclusive arrivals alike.
    assert "waiting for exclusive run e1" in guard.admission(8 * G, [excl], allowance, available, floor)
    assert "waiting for exclusive run er1" in guard.admission(8 * G, [excl_resumable], allowance, available, floor)

    # Non-resumable exclusive job evicts all resumable jobs if that clears the host.
    assert set(guard.make_room(8 * G, [resumable, resumable2], allowance, available, floor, exclusive=True)) == {"r1", "r2"}
    # If a non-resumable job is also running, stopping resumable jobs still cannot clear the host: stop none.
    assert guard.make_room(8 * G, [resumable, normal], allowance, available, floor, exclusive=True) is None
    # Non-resumable normal job evicts a running exclusive resumable job, never a non-resumable exclusive one.
    assert guard.make_room(8 * G, [excl_resumable], allowance, available, floor, exclusive=False) == ["er1"]
    assert guard.make_room(8 * G, [excl], allowance, available, floor, exclusive=False) is None


def test_gpu_share_baseline_deltas_reset_multi_context_and_noise_thresholds():
    tracker = guard.GpuShare()
    # Baseline keyed by IORegistryEntryID: historical GPU time before run start is never attributed.
    tracker.sample(
        10.0,
        {
            1: (100, "WindowServer", 500_000_000_000),
            2: (200, "RenderApp", 200_000_000_000),
            3: (200, "RenderApp", 80_000_000_000),  # second context on same PID
        },
        ignore_pids={999},
    )
    assert tracker.competitors() == []

    # 10s later: context 3 closes (no phantom spike!), context 2 adds 3.5s, WindowServer adds 20ms (noise),
    # own pid 999 adds 8s (ignored).
    tracker.sample(
        20.0,
        {
            1: (100, "WindowServer", 500_020_000_000),
            2: (200, "RenderApp", 203_500_000_000),
            4: (999, "Python", 8_000_000_000),
        },
        ignore_pids={999},
    )
    assert tracker.competitors() == [{"name": "RenderApp", "gpu_seconds": 3.5}]

    # A drop on the same entry_id never credits historical ns as a new spike.
    tracker.sample(25.0, {2: (200, "RenderApp", 100_000_000_000)})
    assert tracker.competitors() == [{"name": "RenderApp", "gpu_seconds": 3.5}]

    # Sub-1.5s burst on a short run does not trigger even above 2%.
    short = guard.GpuShare()
    short.sample(0.0, {10: (300, "Browser", 1_000_000_000)})
    short.sample(2.0, {10: (300, "Browser", 1_250_000_000)})
    assert short.competitors() == []

    # Sub-0.1s activity on a very short run does not trigger false positives.
    tiny = guard.GpuShare()
    tiny.sample(0.0, {11: (100, "WindowServer", 1_000_000_000)})
    tiny.sample(0.5, {11: (100, "WindowServer", 1_040_000_000)})
    assert tiny.competitors() == []

    # Multi-hour daemon trickle (> 1.5s absolute, < 2% duty cycle) is filtered out, while real
    # contention (>= 1.5s and >= 2% duty cycle) stays flagged.
    long_run = guard.GpuShare()
    long_run.sample(0.0, {
        20: (101, "loginwindow", 10_000_000_000),
        21: (102, "mediaanalysisd", 5_000_000_000),
        22: (103, "WindowServer", 50_000_000_000),
        23: (204, "RenderApp", 0),
    })
    long_run.sample(14400.0, {
        20: (101, "loginwindow", 34_600_000_000),     # +24.6s / 14400s = 0.17% (trickle)
        21: (102, "mediaanalysisd", 14_500_000_000),  # +9.5s / 14400s = 0.07% (trickle)
        22: (103, "WindowServer", 63_100_000_000),    # +13.1s / 14400s = 0.09% (trickle)
        23: (204, "RenderApp", 400_000_000_000),      # +400.0s / 14400s = 2.78% (real contention)
    })
    assert long_run.competitors() == [{"name": "RenderApp", "gpu_seconds": 400.0}]

    # Reset on requeue skips time spent queued, then resumes cleanly on restart.
    tracker.reset_attempt()
    tracker.sample(100.0, {2: (200, "RenderApp", 900_000_000_000)})
    tracker.sample(105.0, {2: (200, "RenderApp", 901_000_000_000)})
    assert tracker.competitors() == [{"name": "RenderApp", "gpu_seconds": 4.5}]


def test_parse_gpu_clients_keys_by_registry_entry_and_handles_failures(monkeypatch):
    sample_plist = [{
        "IORegistryEntryChildren": [
            {
                "IORegistryEntryID": 1001,
                "IOUserClientCreator": "pid 42, RenderApp",
                "AppUsage": [{"API": "Metal", "accumulatedGPUTime": 1_500_000_000}],
            },
            {
                "IORegistryEntryID": 1002,
                "IOUserClientCreator": "pid 42, RenderApp",
                "AppUsage": [{"API": "Metal", "accumulatedGPUTime": 500_000_000}],
            },
            {
                "IORegistryEntryID": 1003,
                "IOUserClientCreator": "pid 99, IdleApp",
                "AppUsage": [],
            },
            {
                "IORegistryEntryID": True,
                "IOUserClientCreator": "pid 42, BoolId",
                "AppUsage": [{"accumulatedGPUTime": 1_000}],
            },
            {
                "IORegistryEntryID": 1004,
                "IOUserClientCreator": "pid 42, BoolNs",
                "AppUsage": [{"accumulatedGPUTime": True}],
            },
        ]
    }]
    assert macos._parse_gpu_clients(sample_plist) == {
        1001: (42, "RenderApp", 1_500_000_000),
        1002: (42, "RenderApp", 500_000_000),
    }

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="ioreg", timeout=2)

    monkeypatch.setattr(macos.subprocess, "run", timeout)
    assert macos.gpu_clients() == {}


# Real supervisor integration tests


def test_exclusive_job_waits_for_running_job_and_holds_off_new_jobs(lab, tmp_path):
    gate1, gate2 = tmp_path / "g1", tmp_path / "g2"
    first = lab.run(sys.executable, "-c", WAIT_GATE, str(gate1), name="first")
    lab.wait(first, states=("running",))

    exclusive = lab.run(sys.executable, "-c", WAIT_GATE, str(gate2), name="bench", extra=("--exclusive",))
    wait_for(lambda: "exclusive run waiting for" in (runs.read_json(exclusive / "status.json").get("reason") or ""))

    third = lab.run(sys.executable, "-c", "print('after')", name="third")
    gate1.write_text("1")
    _, s1 = lab.wait(first)
    lab.wait(exclusive, states=("running",))
    wait_for(lambda: f"waiting for exclusive run {exclusive.name}" in
             (runs.read_json(third / "status.json").get("reason") or ""))
    gate2.write_text("1")
    _, se = lab.wait(exclusive)
    _, s3 = lab.wait(third)

    assert runs.read_json(exclusive / "run.json")["exclusive"] is True
    assert runs.read_json(first / "run.json")["exclusive"] is False
    assert se["started"] >= s1["ended"]
    assert s3["started"] >= se["ended"]
    # Neither run overlapped with another ModelLab run.
    assert not (s1.get("shared_gpu") or {}).get("runs")
    assert not (se.get("shared_gpu") or {}).get("runs")
    assert not (s3.get("shared_gpu") or {}).get("runs")


TWICE = (
    "import os, pathlib, time\n"
    "starts = pathlib.Path(os.environ['MODELLAB_RUN_DIR'], 'out', 'starts')\n"
    "count = len(starts.read_text()) + 1 if starts.exists() else 1\n"
    "starts.write_text('x' * count)\n"
    "time.sleep(60 if count == 1 else 0)\n"
)


def test_exclusive_job_makes_resumable_job_yield_even_when_memory_fits(lab):
    lab.configure(settle=0.2, requeues=0)  # make-room yields never consume requeues
    training = lab.run(sys.executable, "-c", TWICE, budget="256M", name="train", extra=("--resumable",))
    lab.wait(training, states=("running",))
    wait_for(lambda: (training / "out" / "starts").exists())

    bench = lab.run(sys.executable, "-c", "import time; time.sleep(0.2)", budget="256M", name="bench",
                    extra=("--exclusive",))
    assert lab.wait(bench)[0] == "exited"
    state, train_status = lab.wait(training)
    bench_status = runs.read_json(bench / "status.json")

    assert (state, (training / "out" / "starts").read_text()) == ("exited", "xx")
    assert [stop["kind"] for stop in train_status["stops"]] == ["make room"]
    assert bench.name in train_status["stops"][0]["reason"]
    assert bench_status["started"] < train_status["ended"]
    # Exclusive bench ran alone after training yielded: no ModelLab run overlap on either.
    assert not (bench_status.get("shared_gpu") or {}).get("runs")
    assert not (train_status.get("shared_gpu") or {}).get("runs")


def test_exclusive_crash_cleanup_immediately_releases_exclusive_mode(lab):
    crashed = lab.run(sys.executable, "-c", "import time; time.sleep(60)", name="excl-crash",
                      extra=("--exclusive",))
    lab.wait(crashed, states=("running",))
    wait_for(lambda: "job_pid" in runs.read_json(crashed / "status.json"))
    crashed_status = runs.read_json(crashed / "status.json")

    waiting = lab.run(sys.executable, "-c", "print('unblocked')", name="after-crash")
    wait_for(lambda: f"waiting for exclusive run {crashed.name}" in
             (runs.read_json(waiting / "status.json").get("reason") or ""))

    # Kill both supervisor and job process abruptly (simulating a crash): lock closes immediately.
    os.kill(crashed_status["supervisor_pid"], signal.SIGKILL)
    os.killpg(crashed_status["job_pid"], signal.SIGKILL)
    lab.wait(crashed, states=("lost",), timeout=10)

    state, waiting_status = lab.wait(waiting, timeout=15)
    assert state == "exited" and waiting_status["exit_code"] == 0
    assert not (waiting_status.get("shared_gpu") or {}).get("runs")


def test_short_overlapping_run_is_recorded_on_both_runs_without_mutating_run_json(lab, tmp_path):
    gate = tmp_path / "go"
    long_run = lab.run(sys.executable, "-c", WAIT_GATE, str(gate), name="long")
    lab.wait(long_run, states=("running",))
    long_spec_before = (long_run / "run.json").read_text()

    # Very short overlapping run that starts and exits while `long_run` is running.
    short_run = lab.run(sys.executable, "-c", "print('quick')", name="quick")
    assert lab.wait(short_run)[0] == "exited"
    gate.write_text("1")
    assert lab.wait(long_run)[0] == "exited"

    # run.json remains write-once; shared_gpu is recorded in status.json and exposed via ps/wait --json.
    assert (long_run / "run.json").read_text() == long_spec_before
    long_status = runs.read_json(long_run / "status.json")
    short_status = runs.read_json(short_run / "status.json")
    assert short_run.name in long_status["shared_gpu"]["runs"]
    assert long_run.name in short_status["shared_gpu"]["runs"]

    records = {r["id"]: r for r in (json.loads(line) for line in cli("ps", "--json").stdout.splitlines())}
    assert short_run.name in records[long_run.name]["shared_gpu"]["runs"]
    assert long_run.name in records[short_run.name]["shared_gpu"]["runs"]
    assert "shared GPU (1 run" in cli("ps").stdout

    waited = cli("wait", "--json", long_run.name)
    assert waited.returncode == 0
    wait_record = json.loads(waited.stdout.strip())
    assert wait_record["exclusive"] is False and short_run.name in wait_record["shared_gpu"]["runs"]


def test_exclusive_resumable_yields_to_non_resumable_and_never_evicts_while_queued(lab):
    lab.configure(settle=0.2, requeues=0)
    excl_res = lab.run(sys.executable, "-c", TWICE, budget="256M", name="excl-train",
                       extra=("--exclusive", "--resumable"))
    lab.wait(excl_res, states=("running",))
    wait_for(lambda: (excl_res / "out" / "starts").exists())

    # A normal non-resumable job makes the running exclusive resumable job yield.
    normal = lab.run(sys.executable, "-c", "import time; time.sleep(0.2)", budget="256M", name="eval")
    assert lab.wait(normal)[0] == "exited"
    state, status = lab.wait(excl_res)
    assert (state, (excl_res / "out" / "starts").read_text()) == ("exited", "xx")
    assert [stop["kind"] for stop in status["stops"]] == ["make room"]
    assert not (status.get("shared_gpu") or {}).get("runs")


def test_outside_gpu_competitor_and_cross_root_isolation(lab, monkeypatch):
    host = config.load()["local"].to_json()
    path = runs.new_run(lab.root, {
        "host": host, "name": "timed", "command": [sys.executable, "-c", "import time; time.sleep(1.2)"],
        "cwd": "/", "env": None, "budget": 256 * M, "resumable": False, "exclusive": True})
    spec_before = (path / "run.json").read_text()
    lock = os.open(path / "lock", os.O_WRONLY | os.O_CREAT)
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        samples = iter([
            {
                501: (77777, "ExternalRender", 10_000_000_000),
                502: (88888, "OtherRootPy", 20_000_000_000),
                503: (11111, "WindowServer", 5_000_000_000),
            },
            {
                501: (77777, "ExternalRender", 12_500_000_000),
                502: (88888, "OtherRootPy", 21_500_000_000),
                503: (11111, "WindowServer", 5_005_000_000),
            },
        ])
        last = {
            501: (77777, "ExternalRender", 12_500_000_000),
            502: (88888, "OtherRootPy", 21_500_000_000),
            503: (11111, "WindowServer", 5_005_000_000),
        }

        real_process = macos.process
        real_command = macos.command

        def fake_process(pid):
            if pid == 88888:
                return macos.Process(100, 12345, 0)
            return real_process(pid)

        def fake_command(pid):
            if pid == 88888:
                return (["python"], {"MODELLAB_RUN_ID": "20260101-000000-dead",
                                     "MODELLAB_RUN_DIR": "/some/other/root/runs/20260101-000000-dead"})
            return real_command(pid)

        monkeypatch.setattr(macos, "gpu_clients", lambda: next(samples, last))
        monkeypatch.setattr(macos, "process", fake_process)
        monkeypatch.setattr(macos, "command", fake_command)
        monkeypatch.setattr(macos, "memory_state", lambda: ("normal", 2**40))
        monkeypatch.setattr(macos, "disk_free", lambda volume: 2**50)
        job = supervisor.Supervisor(path)
        job.set(supervisor_pid=os.getpid(), supervisor_start=macos.process(os.getpid()).start, state="running")
        job.start(lock)
        job.guard()

        assert (path / "run.json").read_text() == spec_before
        status = runs.read_json(path / "status.json")
        assert status["state"] == "exited"
        # OtherRootPy belongs to a different root, so it is tracked as outside GPU, NOT in shared_gpu.runs.
        assert status["shared_gpu"] == {
            "runs": [],
            "outside": [
                {"name": "ExternalRender", "gpu_seconds": 2.5},
                {"name": "OtherRootPy", "gpu_seconds": 1.5},
            ],
        }
        row = commands._ps_row(commands.run_record(path))
        assert "exclusive" in row and "shared GPU (ExternalRender, OtherRootPy)" in row
    finally:
        os.close(lock)


def test_ps_row_and_legacy_records_formatting(lab):
    # Legacy run.json / status.json lacking exclusive and shared_gpu still read cleanly.
    legacy = lab.root / "runs" / "20260101-000000-0001"
    legacy.mkdir(parents=True)
    runs.write_json(legacy / "run.json", {"id": legacy.name, "created": 1.0, "name": "old", "budget": 256 * M})
    runs.write_json(legacy / "status.json", {"state": "exited", "exit_code": 0, "peak": M, "started": 1.0, "ended": 2.0})
    record = commands.run_record(legacy)
    assert record["exclusive"] is False and record["shared_gpu"] is None
    assert "shared GPU" not in commands._ps_row(record) and "exclusive" not in commands._ps_row(record)

    shared_only = {**record, "shared_gpu": {"runs": ["r1"], "outside": []}}
    assert "shared GPU (1 run)" in commands._ps_row(shared_only)
    both = {**record, "exclusive": True, "shared_gpu": {"runs": ["r1", "r2"], "outside": [{"name": "Render", "gpu_seconds": 2.0}]}}
    row = commands._ps_row(both)
    assert "; exclusive; shared GPU (2 runs, Render)" in row


def test_remote_run_forwards_exclusive_flag(tmp_path, monkeypatch):
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[hosts.local]\nroot = "{tmp_path}/local"\n[hosts.lab2]\nssh = "lab2"\nroot = "/r/modellab"\n')
    monkeypatch.setenv(config.CONFIG_ENV, str(cfg))
    sent = []
    monkeypatch.setattr(remote, "push_code", lambda host: None)
    monkeypatch.setattr(remote, "prepare_work", lambda host, sources: "/r/modellab/work/T")
    monkeypatch.setattr(remote, "invoke", lambda host, argv: sent.append(argv) or subprocess.CompletedProcess(argv, 0))

    commands.main(["run", "--host", "lab2", "--exclusive", "--", "python", "bench.py"])
    assert "--exclusive" in sent[0][:sent[0].index("--")]


# Graceful "make room" yield tests


CHECKPOINT_ON_TERM = (
    "import os, pathlib, signal, sys, time\n"
    "out = pathlib.Path(os.environ['MODELLAB_RUN_DIR'], 'out')\n"
    "starts = out / 'starts'\n"
    "ckpt = out / 'ckpt'\n"
    "count = len(starts.read_text()) + 1 if starts.exists() else 1\n"
    "starts.write_text('x' * count)\n"
    "def on_term(*_):\n"
    "    time.sleep(0.3)\n"
    "    ckpt.write_text(f'saved-{count}')\n"
    "    sys.exit(0)\n"
    "signal.signal(signal.SIGTERM, on_term)\n"
    "if count == 1:\n"
    "    time.sleep(60)\n"
)


def test_make_room_yield_sends_sigterm_allows_checkpoint_and_requeues(lab):
    lab.configure(settle=0.2, yield_grace=10, requeues=0)
    training = lab.run(sys.executable, "-c", CHECKPOINT_ON_TERM, budget="256M", name="ckpt-train",
                       extra=("--resumable",))
    lab.wait(training, states=("running",))
    wait_for(lambda: (training / "out" / "starts").exists())

    bench = lab.run(sys.executable, "-c", "import time; time.sleep(0.2)", budget="256M", name="bench",
                    extra=("--exclusive",))
    assert lab.wait(bench)[0] == "exited"
    state, train_status = lab.wait(training)

    assert state == "exited" and train_status["exit_code"] == 0
    assert (training / "out" / "ckpt").read_text() == "saved-1"
    assert (training / "out" / "starts").read_text() == "xx"
    assert [stop["kind"] for stop in train_status["stops"]] == ["make room"]


def test_make_room_yield_escalates_to_sigkill_after_yield_grace(lab):
    lab.configure(settle=0.2, yield_grace=0.3, requeues=0)
    ignore_first = (
        "import os, pathlib, signal, time\n"
        "starts = pathlib.Path(os.environ['MODELLAB_RUN_DIR'], 'out', 'starts')\n"
        "count = len(starts.read_text()) + 1 if starts.exists() else 1\n"
        "starts.write_text('x' * count)\n"
        "if count == 1:\n"
        "    signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "    time.sleep(60)\n"
    )
    training = lab.run(sys.executable, "-c", ignore_first, budget="256M", name="stubborn-train",
                       extra=("--resumable",))
    lab.wait(training, states=("running",))
    wait_for(lambda: (training / "out" / "starts").exists())

    bench = lab.run(sys.executable, "-c", "import time; time.sleep(0.2)", budget="256M", name="bench",
                    extra=("--exclusive",))
    assert lab.wait(bench)[0] == "exited"
    state, train_status = lab.wait(training)

    assert state == "exited" and (training / "out" / "starts").read_text() == "xx"
    assert [stop["kind"] for stop in train_status["stops"]] == ["make room"]
    assert "yield grace" in train_status["stops"][0]["reason"]


def test_make_room_yield_escalates_immediately_on_memory_emergency(lab, monkeypatch):
    lab.configure(settle=1, yield_grace=60, requeues=3)
    host = config.load()["local"].to_json()
    ignore = (
        "import os, pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pathlib.Path(os.environ['MODELLAB_RUN_DIR'], 'out', 'ready').write_text('1')\n"
        "time.sleep(60)\n"
    )
    path = runs.new_run(lab.root, {
        "host": host, "name": "emerg-yield", "command": [sys.executable, "-c", ignore],
        "cwd": "/", "env": None, "budget": 256 * M, "resumable": True, "exclusive": False})
    lock = os.open(path / "lock", os.O_WRONLY | os.O_CREAT)
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        polls = {"n": 0}
        # First 3 polls: normal memory (lets job start and enter SIGTERM yield grace).
        # Poll 4+: memory drops below emergency floor -> must escalate immediately to SIGKILL
        # without waiting out the 60s yield_grace.
        def fake_memory():
            polls["n"] += 1
            if polls["n"] == 2:
                runs.write_json(path / "guard-stop", {"reason": "make room test", "kind": "make room"})
            if polls["n"] >= 4:
                return ("critical", 1)
            return ("normal", 2**40)

        monkeypatch.setattr(macos, "memory_state", fake_memory)
        monkeypatch.setattr(macos, "disk_free", lambda volume: 2**50)
        monkeypatch.setattr(macos, "gpu_clients", lambda: {})
        job = supervisor.Supervisor(path)
        job.set(supervisor_pid=os.getpid(), supervisor_start=macos.process(os.getpid()).start, state="running")
        t0 = time.monotonic()
        job.start(lock)
        wait_for(lambda: (path / "out" / "ready").exists())
        requeued = job.guard()
        elapsed = time.monotonic() - t0

        assert requeued is True
        assert elapsed < 5.0, f"did not escalate immediately on emergency memory: {elapsed:.1f}s"
        status = runs.read_json(path / "status.json")
        assert status["state"] == "queued" and status["stops"][0]["kind"] == "memory short"
    finally:
        os.close(lock)


def test_user_stop_during_make_room_yield_grace_stops_for_good(lab):
    lab.configure(settle=0.2, yield_grace=15, stop_grace=0.3)
    trap_slow = (
        "import os, pathlib, signal, time\n"
        "out = pathlib.Path(os.environ['MODELLAB_RUN_DIR'], 'out')\n"
        "def on_term(*_):\n"
        "    (out / 'got_term').write_text('1')\n"
        "    time.sleep(30)\n"
        "signal.signal(signal.SIGTERM, on_term)\n"
        "(out / 'ready').write_text('1')\n"
        "time.sleep(60)\n"
    )
    training = lab.run(sys.executable, "-c", trap_slow, budget="256M", name="stop-mid-yield",
                       extra=("--resumable",))
    lab.wait(training, states=("running",))
    wait_for(lambda: (training / "out" / "ready").exists())

    runs.write_json(training / "guard-stop", {"reason": "make room test", "kind": "make room"})
    wait_for(lambda: (training / "out" / "got_term").exists())
    assert cli("stop", training.name).returncode == 0
    state, status = lab.wait(training)
    assert state in ("stopped", "killed") and state != "queued" and "stops" not in status


def test_ask_to_yield_preserves_emergency_and_in_flight_yield(lab):
    host = config.load()["local"].to_json()
    victim = runs.new_run(lab.root, {
        "host": host, "name": "v", "command": ["true"], "cwd": "/", "env": None,
        "budget": 256 * M, "resumable": True, "exclusive": False})
    runs.write_json(victim / "status.json", {"state": "running"})
    asker = supervisor.Supervisor(victim)

    # Polite make room writes guard-stop, and duplicate make room does not overwrite it.
    assert asker.ask_to_yield(victim, "first room", "make room") is True
    assert asker.ask_to_yield(victim, "second room", "make room") is True
    assert runs.read_json(victim / "guard-stop") == {"reason": "first room", "kind": "make room"}

    # Emergency memory short DOES upgrade an in-flight make room request, and subsequent
    # make room never downgrades an emergency stop.
    assert asker.ask_to_yield(victim, "oom now", "memory short") is True
    assert runs.read_json(victim / "guard-stop") == {"reason": "oom now", "kind": "memory short"}
    assert asker.ask_to_yield(victim, "third room", "make room") is True
    assert runs.read_json(victim / "guard-stop") == {"reason": "oom now", "kind": "memory short"}


def test_over_budget_and_requeues_cap_during_yield_grace_kill_for_good(lab, monkeypatch):
    # 1. Passing budget during yield_grace must kill permanently (never requeue).
    lab.configure(settle=1, yield_grace=30, requeues=3)
    host = config.load()["local"].to_json()
    ignore = (
        "import os, pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pathlib.Path(os.environ['MODELLAB_RUN_DIR'], 'out', 'ready').write_text('1')\n"
        "time.sleep(60)\n"
    )
    path = runs.new_run(lab.root, {
        "host": host, "name": "ob-yield", "command": [sys.executable, "-c", ignore],
        "cwd": "/", "env": None, "budget": 256 * M, "resumable": True, "exclusive": False})
    lock = os.open(path / "lock", os.O_WRONLY | os.O_CREAT)
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        polls = {"n": 0}
        real_measure = supervisor.Supervisor.measure

        def fake_measure(self):
            fp = real_measure(self)
            polls["n"] += 1
            if polls["n"] == 2:
                runs.write_json(path / "guard-stop", {"reason": "make room", "kind": "make room"})
            if polls["n"] >= 4:
                return 512 * M  # way above 256M * 1.1 budget
            return fp

        monkeypatch.setattr(supervisor.Supervisor, "measure", fake_measure)
        monkeypatch.setattr(macos, "memory_state", lambda: ("normal", 2**40))
        monkeypatch.setattr(macos, "disk_free", lambda volume: 2**50)
        monkeypatch.setattr(macos, "gpu_clients", lambda: {})
        job = supervisor.Supervisor(path)
        job.set(supervisor_pid=os.getpid(), supervisor_start=macos.process(os.getpid()).start, state="running")
        job.start(lock)
        wait_for(lambda: (path / "out" / "ready").exists())
        assert job.guard() is False
        status = runs.read_json(path / "status.json")
        assert status["state"] == "killed" and "passed budget" in status["guard_action"]
    finally:
        os.close(lock)

    # 2. Emergency memory short hitting requeues cap during yield_grace kills permanently (never requeues).
    lab.configure(settle=1, yield_grace=30, requeues=0)
    host2 = config.load()["local"].to_json()
    path2 = runs.new_run(lab.root, {
        "host": host2, "name": "cap-yield", "command": [sys.executable, "-c", ignore],
        "cwd": "/", "env": None, "budget": 256 * M, "resumable": True, "exclusive": False})
    lock2 = os.open(path2 / "lock", os.O_WRONLY | os.O_CREAT)
    fcntl.flock(lock2, fcntl.LOCK_EX)
    try:
        polls2 = {"n": 0}
        monkeypatch.setattr(supervisor.Supervisor, "measure", real_measure)

        def fake_mem2():
            polls2["n"] += 1
            if polls2["n"] == 2:
                runs.write_json(path2 / "guard-stop", {"reason": "make room", "kind": "make room"})
            if polls2["n"] >= 4:
                return ("critical", 1)
            return ("normal", 2**40)

        monkeypatch.setattr(macos, "memory_state", fake_mem2)
        job2 = supervisor.Supervisor(path2)
        job2.set(supervisor_pid=os.getpid(), supervisor_start=macos.process(os.getpid()).start, state="running")
        job2.start(lock2)
        wait_for(lambda: (path2 / "out" / "ready").exists())
        assert job2.guard() is False
        status2 = runs.read_json(path2 / "status.json")
        assert status2["state"] == "killed" and "not requeued" in status2["guard_action"]
    finally:
        os.close(lock2)


def test_emergency_memory_preempts_user_stop_grace_and_config_validates_yield_grace(lab, tmp_path, monkeypatch):
    # Config validation rejects bad yield_grace / stop_grace values.
    for bad in ('yield_grace = -1', 'yield_grace = "30"', 'yield_grace = nan', 'yield_grace = inf',
                'yield_grace = true', 'stop_grace = -5'):
        cfg = tmp_path / "bad.toml"
        cfg.write_text(f"[memory]\n{bad}\n")
        with pytest.raises(ValueError, match="non-negative"):
            config.load(cfg)

    # Zero yield_grace is valid.
    ok_cfg = tmp_path / "ok.toml"
    ok_cfg.write_text("[memory]\nyield_grace = 0\n")
    assert config.load(ok_cfg)["local"].memory["yield_grace"] == 0

    # Emergency memory pressure kills immediately even if user stop_grace is active.
    lab.configure(settle=1, stop_grace=60, yield_grace=60, requeues=3)
    host = config.load()["local"].to_json()
    ignore = (
        "import os, pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pathlib.Path(os.environ['MODELLAB_RUN_DIR'], 'out', 'ready').write_text('1')\n"
        "time.sleep(60)\n"
    )
    path = runs.new_run(lab.root, {
        "host": host, "name": "stop-then-oom", "command": [sys.executable, "-c", ignore],
        "cwd": "/", "env": None, "budget": 256 * M, "resumable": True, "exclusive": False})
    lock = os.open(path / "lock", os.O_WRONLY | os.O_CREAT)
    fcntl.flock(lock, fcntl.LOCK_EX)
    try:
        polls = {"n": 0}

        def fake_mem():
            polls["n"] += 1
            if polls["n"] == 2:
                (path / "stop").touch()
            if polls["n"] >= 4:
                return ("critical", 1)
            return ("normal", 2**40)

        monkeypatch.setattr(macos, "memory_state", fake_mem)
        monkeypatch.setattr(macos, "disk_free", lambda volume: 2**50)
        monkeypatch.setattr(macos, "gpu_clients", lambda: {})
        job = supervisor.Supervisor(path)
        job.set(supervisor_pid=os.getpid(), supervisor_start=macos.process(os.getpid()).start, state="running")
        t0 = time.monotonic()
        job.start(lock)
        wait_for(lambda: (path / "out" / "ready").exists())
        assert job.guard() is False
        assert time.monotonic() - t0 < 5.0
        status = runs.read_json(path / "status.json")
        assert status["state"] == "killed" and "memory short" in status["guard_action"]
    finally:
        os.close(lock)
