"""The machine guard: real processes on this Mac, with injected memory readings."""

import fcntl
import os
import plistlib
import subprocess
import sys
import time

import pytest

from conftest import CLI
from modellab import config, guard, machine, macos, runs, supervisor

M = 2**20
G = 2**30
HOLD = "import sys, time\nheld = bytearray(int(sys.argv[1]) * 2**20)\nprint('ready', flush=True)\ntime.sleep(60)\n"


@pytest.fixture(autouse=True)
def only_these(monkeypatch):
    """The guard under test sees only the processes a test starts, never the rest of this Mac."""
    started = []
    monkeypatch.setattr(macos, "user_processes", lambda: [child.pid for child in started])
    yield started
    for child in started:
        child.kill()
        child.wait()


def hold(started, megabytes, **env):
    child = subprocess.Popen([sys.executable, "-c", HOLD, str(megabytes)], stdout=subprocess.PIPE, text=True,
                             env={**os.environ, **env})
    assert child.stdout.readline() == "ready\n"
    started.append(child)
    return child


def stopped(child):
    info = macos.process(child.pid)
    return info is None or info.footprint == 0


def machine_guard(lab, monkeypatch, available=0, dry_run=False, **memory):
    lab.configure(guard_least="32M", **memory)
    monkeypatch.setattr(macos, "memory_state", lambda: ("normal", available))
    return machine.MachineGuard(config.load()["local"], dry_run)


def running_job(lab, footprint):
    """A run that reports this footprint, with its lock held as a live supervisor holds it."""
    path = runs.new_run(lab.root, {"host": config.load()["local"].to_json(), "name": "job", "command": [],
                                   "cwd": "/", "env": None, "budget": 2 * footprint})
    runs.write_json(path / "status.json", {"state": "running"})
    runs.write_json(path / "live.json", {"budget": 2 * footprint, "footprint": footprint, "updated": time.time() + 3600})
    lock = open(path / "lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    return path, lock


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_the_guard_may_stop_only_the_largest_process_and_only_if_it_is_not_spared():
    def process(size, path, managed=False):
        return guard.Outside(1, 1, size, path, managed)

    runaway = process(90 * G, "/opt/homebrew/Cellar/python/Python.app/Contents/MacOS/Python")
    bystander = process(20 * G, "/Users/me/bin/server")
    spare = ["/Users/me/keep/"]
    assert guard.outside_victim([bystander, runaway], 6 * G, spare) == runaway
    assert guard.outside_victim([runaway], 91 * G, spare) is None  # smaller than guard_least
    assert guard.outside_victim([], 6 * G, spare) is None
    for spared in (process(99 * G, "/Applications/Editor.app/Contents/MacOS/Editor"),
                   process(99 * G, "/Users/me/Applications/Tool.app/Contents/MacOS/Tool"),
                   process(99 * G, "/System/Library/Frameworks/x"), process(99 * G, "/usr/libexec/x"),
                   process(99 * G, "/Users/me/env/bin/python", managed=True), process(99 * G, None),
                   process(99 * G, "/Users/me/keep/bin/server")):
        assert not guard.stoppable(spared, spare)
        assert guard.outside_victim([spared, runaway, bystander], 6 * G, spare) is None  # never a bystander instead
    for tool in ("/usr/local/bin/python", "/Applications/Xcode.app/Contents/Developer/usr/bin/python3",
                 "/Users/me/keep-out/bin/server"):
        assert guard.outside_victim([process(99 * G, tool), runaway], 6 * G, spare).path == tool


def test_an_outside_process_goes_first_only_if_it_holds_more_than_every_job():
    jobs = [guard.Job("a", 40 * G, 20 * G), guard.Job("b", 40 * G, 30 * G)]
    assert guard.outside_first(31 * G, jobs)
    assert not guard.outside_first(30 * G, jobs)
    assert guard.outside_first(1 * G, [])


def test_a_process_reads_as_its_path_arguments_and_environment(only_these):
    child = hold(only_these, 1, GUARD_TEST_TAG="a b")
    arguments, environment = macos.command(child.pid)
    assert arguments[1:] == ["-c", HOLD, "1"] and environment["GUARD_TEST_TAG"] == "a b"
    assert os.path.basename(macos.path(child.pid)).lower().startswith("python")
    assert macos.environment_has(child.pid, "GUARD_TEST_TAG=a b") is True
    child.kill()
    child.wait()
    assert macos.command(child.pid) is None and macos.path(child.pid) is None


def test_below_the_floor_the_largest_outside_process_is_stopped_then_memory_settles(lab, monkeypatch, only_these, tmp_path, capsys):
    told = tmp_path / "told"
    notify = [sys.executable, "-c", "import sys, pathlib; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])", str(told)]
    watch = machine_guard(lab, monkeypatch, guard_notify=notify)
    small, large = hold(only_these, 64), hold(only_these, 256)
    watch.check()
    assert stopped(large) and not stopped(small)
    wait_for(told.exists)
    assert runs.read_json(lab.root / "guard.json")["settle_until"] > time.time()
    assert runs.read_json(lab.root / "machine-guard.json")["outside_first"] is True
    line = capsys.readouterr().out
    assert f"machine guard stopped {macos.path(small.pid)} (pid {large.pid}, " in line
    assert "memory short: 0B available" in line and "Command: " in line
    assert f"(pid {large.pid}, " in told.read_text()
    watch.check()  # still short, but within the settle time
    assert not stopped(small)
    runs.write_json(lab.root / "guard.json", {"settle_until": 0})
    watch.check()
    assert stopped(small)


def test_with_memory_to_spare_nothing_is_stopped_or_reported(lab, monkeypatch, only_these, capsys):
    watch = machine_guard(lab, monkeypatch, available=2**50)
    child = hold(only_these, 64)
    watch.check()
    assert not stopped(child) and not (lab.root / "machine-guard.json").exists()
    assert capsys.readouterr().out == ""


def test_a_modellab_job_that_holds_more_yields_first(lab, monkeypatch, only_these, capsys):
    watch = machine_guard(lab, monkeypatch)
    child = hold(only_these, 64)
    _, lock = running_job(lab, 8 * G)
    watch.check()
    assert not stopped(child) and not (lab.root / "guard.json").exists()
    assert runs.read_json(lab.root / "machine-guard.json")["outside_first"] is False
    assert "ModelLab jobs yield first" in capsys.readouterr().out
    lock.close()


def test_an_outside_process_that_holds_more_than_every_job_is_stopped(lab, monkeypatch, only_these):
    watch = machine_guard(lab, monkeypatch)
    child = hold(only_these, 64)
    _, lock = running_job(lab, 16 * M)
    watch.check()
    assert stopped(child)
    lock.close()


def test_a_modellab_jobs_own_process_is_left_to_its_supervisor(lab, monkeypatch, only_these, capsys):
    watch = machine_guard(lab, monkeypatch)
    child = hold(only_these, 64, MODELLAB_RUN_ID="20260101-000000-abcd")
    bystander = hold(only_these, 48)
    watch.check()
    assert not stopped(child) and not stopped(bystander)  # the largest is spared: no smaller one goes instead
    assert runs.read_json(lab.root / "machine-guard.json")["outside_first"] is False
    assert f"nothing stopped: the largest process, {macos.path(child.pid)} (pid {child.pid}, " in capsys.readouterr().out


def test_a_dry_run_stops_nothing_and_tells_supervisors_nothing(lab, monkeypatch, only_these, capsys):
    watch = machine_guard(lab, monkeypatch, dry_run=True)
    child = hold(only_these, 64)
    watch.check()
    watch.check()
    assert not stopped(child) and not (lab.root / "machine-guard.json").exists()
    assert capsys.readouterr().out.count(f"would stop {macos.path(child.pid)} (pid {child.pid}, ") == 1


def test_a_process_that_took_over_the_pid_is_not_signalled(lab, monkeypatch, only_these):
    watch = machine_guard(lab, monkeypatch)
    child = hold(only_these, 64)
    earlier = guard.Outside(child.pid, macos.process(child.pid).start - 1, 64 * M, sys.executable)
    assert watch.kill(earlier) is True
    assert not stopped(child)


def test_a_failing_notify_command_is_logged_and_the_stop_stands(lab, monkeypatch, only_these, capsys):
    watch = machine_guard(lab, monkeypatch, guard_notify=[sys.executable, "-c", "import sys; sys.exit('no route')"])
    child = hold(only_these, 64)
    watch.check()
    assert stopped(child)
    wait_for(lambda: isinstance(watch.noted, tuple) and watch.noted[0] == "notify")
    assert "guard_notify failed: exit 1: no route" in capsys.readouterr().out


def test_a_stop_does_not_depend_on_writing_files(lab, monkeypatch, only_these, capsys):
    watch = machine_guard(lab, monkeypatch)
    child = hold(only_these, 64)

    def full(path, data):
        raise OSError(28, "No space left on device")

    watch.prepare()
    monkeypatch.setattr(runs, "write_json", full)
    watch.check()
    assert stopped(child)
    assert "cannot write machine-guard.json: OSError: [Errno 28]" in capsys.readouterr().out


def test_while_a_supervisor_is_stopping_a_job_the_guard_stops_nothing(lab, monkeypatch, only_these):
    watch = machine_guard(lab, monkeypatch)
    child = hold(only_these, 64)
    lab.root.mkdir(parents=True, exist_ok=True)
    with open(lab.root / "guard.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        watch.check()
        assert not stopped(child)
    watch.check()
    assert stopped(child)


def test_a_process_that_survives_is_logged_and_supervisors_act_again(lab, monkeypatch, only_these, capsys):
    watch = machine_guard(lab, monkeypatch)
    child = hold(only_these, 64)
    monkeypatch.setattr(watch, "kill", lambda victim: False)
    watch.check()
    assert "sent SIGKILL to, and 10 s later it is still there" in capsys.readouterr().out
    runs.write_json(lab.root / "guard.json", {"settle_until": 0})
    watch.check()
    assert runs.read_json(lab.root / "machine-guard.json")["outside_first"] is False
    assert f"(pid {child.pid}, " in capsys.readouterr().out and not stopped(child)


def test_a_reading_that_fails_is_logged_and_the_guard_goes_on(lab, monkeypatch, only_these, capsys):
    watch = machine_guard(lab, monkeypatch)
    child = hold(only_these, 64)

    def broken():
        raise OSError("sysctl failed")

    working = macos.memory_state
    monkeypatch.setattr(macos, "memory_state", broken)
    watch.poll()
    watch.poll()
    assert capsys.readouterr().out.count("this reading failed; the guard goes on: OSError: sysctl failed") == 1
    monkeypatch.setattr(macos, "memory_state", working)
    watch.poll()
    assert stopped(child)


def test_a_spared_folder_is_compared_as_its_real_path(lab, monkeypatch, tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    watch = machine_guard(lab, monkeypatch, guard_spare=[str(tmp_path / "link")])
    assert watch.spare == [f"{(tmp_path / 'real').resolve()}/"]


def test_supervisors_leave_the_shortage_to_a_live_machine_guard(lab):
    large, lock = running_job(lab, 6 * G)
    small = runs.new_run(lab.root, {"host": config.load()["local"].to_json(), "name": "small", "command": [],
                                    "cwd": "/", "env": None, "budget": 256 * M})
    job = supervisor.Supervisor(small)
    runs.write_json(lab.root / "machine-guard.json", {"updated": time.time(), "outside_first": True})
    assert not job.relieve_pressure("normal", 0)
    assert not (large / "guard-stop").exists() and not (lab.root / "guard.lock").exists()
    runs.write_json(lab.root / "machine-guard.json", {"updated": time.time(), "outside_first": False})
    assert not job.outside_goes_first()
    runs.write_json(lab.root / "machine-guard.json", {"updated": time.time() - 60, "outside_first": True})
    job.relieve_pressure("normal", 0)  # the guard stopped reporting: jobs yield as before
    assert "memory short" in runs.read_json(large / "guard-stop")["reason"]
    job.owner[0].close()
    lock.close()


def test_guard_settings_must_be_lists_of_strings(lab):
    lab.configure(guard_notify="say")
    with pytest.raises(ValueError, match="guard_notify must be a list of strings"):
        config.load()


def test_the_launchd_agent_runs_the_guard_and_keeps_it_alive(lab):
    host = config.load()["local"]
    job = plistlib.loads(plistlib.dumps(machine.agent(host, dry_run=True)))
    assert job["ProgramArguments"][1:] == [str(CLI), "guard", "--host", "local", "--dry-run"]
    assert job["KeepAlive"] is True and job["RunAtLoad"] is True and job["ProcessType"] == "Interactive"
    assert job["StandardOutPath"] == str(lab.root / "machine-guard.log")
    assert job["EnvironmentVariables"][config.CONFIG_ENV] == str(lab.config_path)
    assert machine.agent(host)["ProgramArguments"][-1] == "local"


def test_only_one_guard_runs_per_root(lab, monkeypatch):
    watch = machine_guard(lab, monkeypatch, available=2**50)
    lab.root.mkdir(parents=True, exist_ok=True)
    with open(lab.root / "machine-guard.lock", "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="already runs"):
            watch.run()


def test_the_command_watches_in_a_dry_run(lab):
    """Only a dry run is started as a real command: it reads this Mac's processes and stops none."""
    dry = subprocess.Popen([sys.executable, CLI, "guard", "--dry-run"], stdout=subprocess.PIPE, text=True)
    try:
        assert "watching (dry run: stops nothing): " in dry.stdout.readline()
    finally:
        dry.terminate()
        dry.wait(timeout=10)
