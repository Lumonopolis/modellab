"""The machine guard: stop a process outside ModelLab that is running this Mac out of memory.

`modellab guard` runs until it is stopped, one per host root. Job supervisors guard only
ModelLab's own jobs; a process started any other way can still take the machine down. Once
less than the floor is available, the guard stops (SIGKILL) this user's largest process, if it
may (guard.outside_victim) and if that process holds more than every running ModelLab job.
While it says so in machine-guard.json, supervisors leave the shortage to it and stop no job.
It then records the settle time the supervisors also respect.

It reads memory through sysctl and libproc and starts no process before a stop. A stop does
not depend on writing a file, since a full disk is one way a Mac runs short. macOS's pressure
level decides nothing here: it has read critical with a quarter of memory available.
"""

import fcntl
import os
import plistlib
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import HOME, config, guard, macos, runs, supervisor
from .config import format_size

LABEL = "modellab.guard"
_GONE_WAIT = 10  # seconds to wait for a stopped process to go


class MachineGuard:
    def __init__(self, host, dry_run=False):
        self.root, self.memory, self.dry_run = host.root, host.memory, dry_run
        total = macos.total_memory()
        self.floor = host.size("floor", total)
        self.least = host.size("guard_least", total)
        # proc_pidpath gives real paths, so a spared folder is compared as its real path too.
        self.spare = [f"{Path(folder).expanduser().resolve()}/" for folder in self.memory["guard_spare"]]
        self.survived = set()  # (pid, start time) of processes still there after SIGKILL
        self.noted = None      # what the last line written by note() was about
        self.short = False

    def prepare(self):
        """Create what a stop needs while the disk still has room."""
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "guard.lock").touch()

    def run(self):
        self.prepare()
        with open(self.root / "machine-guard.lock", "a") as lock:
            if not self.dry_run:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise SystemExit(f"A machine guard already runs on {self.root}") from None
            first = guard.outside_victim(self.outside(), self.least, self.spare)
            self.note("start", f"watching{' (dry run: stops nothing)' if self.dry_run else ''}: "
                               f"{format_size(macos.memory_state()[1])} available, floor {format_size(self.floor)}; "
                               f"the process it would stop now: {describe(first) if first else 'none'}")
            while True:
                self.poll()
                time.sleep(self.memory["poll"])

    def poll(self):
        """One reading. An error is logged and the guard goes on: ending here would leave the
        machine unwatched."""
        try:
            self.check()
        except Exception as error:
            self.note(("error", repr(error)), f"this reading failed; the guard goes on: {type(error).__name__}: {error}")

    def check(self):
        available = macos.memory_state()[1]
        if available >= self.floor:
            if self.short:
                self.short = False
                self.report(False)
                self.note("back", f"memory is back: {format_size(available)} available")
            return
        self.short = True
        short = f"memory short: {format_size(available)} available (floor {format_size(self.floor)})"
        processes = self.outside()
        victim = guard.outside_victim(processes, self.least, self.spare)
        if victim and (victim.pid, victim.start) in self.survived:
            self.report(False)
            self.note(("survived", victim.pid), f"{short}; nothing stopped: {describe(victim)} is still there after SIGKILL")
            return
        jobs = supervisor.running_jobs(self.root, self.memory["poll"]) if victim else []
        first = victim is not None and guard.outside_first(victim.footprint, jobs)
        self.report(first)
        if victim is None:
            largest = max(processes, key=lambda process: process.footprint, default=None)
            why = (f"the largest process, {describe(largest)}, is spared" if largest
                   else f"no process of this user holds at least {format_size(self.least)}")
            self.note(("none", largest and largest.pid), f"{short}; nothing stopped: {why}")
        elif not first:
            self.note("jobs", f"{short}; a ModelLab job holds more than {describe(victim)}; ModelLab jobs yield first")
        elif self.dry_run:
            self.note(("would", victim.pid, victim.start), f"{short}; would stop {describe(victim)}")
        else:
            self.stop(victim, short)

    def report(self, outside_first):
        """Tell the supervisors whether an outside process goes before their jobs."""
        if not self.dry_run:
            self.write("machine-guard.json", {"updated": time.time(), "outside_first": outside_first})

    def write(self, name, data):
        """Write a file under the root. A failure is logged and never keeps a stop from happening."""
        try:
            runs.write_json(self.root / name, data)
        except OSError as error:
            self.note(("write", name, error.errno), f"cannot write {name}: {type(error).__name__}: {error}")

    def outside(self):
        """Every process of this user that holds at least guard_least, as guard.Outside. Read
        anew each time: a process keeps its PID and start time when it becomes another program."""
        found = []
        for pid in macos.user_processes():
            info = macos.process(pid)
            if not info or info.footprint < self.least or pid == os.getpid():
                continue
            started = macos.command(pid)
            managed = started is None or "MODELLAB_RUN_ID" in started[1]
            found.append(guard.Outside(pid, info.start, info.footprint, macos.path(pid), managed))
        return found

    def stop(self, victim, short):
        with open(self.root / "guard.lock", "a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return  # a supervisor is stopping a job; the next reading decides again
            if time.time() < runs.read_json(self.root / "guard.json", {"settle_until": 0})["settle_until"]:
                return
            started = macos.command(victim.pid)
            gone = self.kill(victim)
            self.write("guard.json", {"settle_until": time.time() + self.memory["settle"]})
        if not gone:
            self.survived.add((victim.pid, victim.start))
        outcome = "stopped" if gone else f"sent SIGKILL to, and {_GONE_WAIT} s later it is still there:"
        message = f"ModelLab machine guard {outcome} {describe(victim)}; {short}."
        if started and started[0]:
            message += f" Command: {' '.join(started[0])[:300]}"
        self.note(("stop", victim.pid, victim.start, gone), message)
        if self.memory["guard_notify"]:  # in a thread: the guard keeps reading while the command runs
            threading.Thread(target=self.tell, args=(message,), daemon=True).start()

    def kill(self, victim):
        """SIGKILL the process while it is still the one that was read. True once it is gone,
        or has ended and gave its memory back but its parent has not collected it yet."""
        deadline = time.monotonic() + _GONE_WAIT
        while (info := macos.process(victim.pid)) and info.start == victim.start and info.footprint:
            if time.monotonic() > deadline:
                return False
            try:
                os.kill(victim.pid, signal.SIGKILL)
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
            time.sleep(0.1)
        return True

    def tell(self, message):
        """Run guard_notify with the message as its last argument. A failure is logged."""
        try:
            done = subprocess.run([*self.memory["guard_notify"], message], stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, errors="replace", timeout=30)
            problem = f"exit {done.returncode}: {(done.stderr or done.stdout).strip()[-300:]}" if done.returncode else None
        except (OSError, subprocess.TimeoutExpired) as error:
            problem = f"{type(error).__name__}: {error}"
        if problem:
            self.note(("notify", problem), f"guard_notify failed: {problem}")

    def note(self, about, line):
        """Write a line to the log, once until a line about something else is written."""
        if about != self.noted:
            self.noted = about
            try:
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}", flush=True)
            except OSError:
                pass  # the log cannot be written, as on a full disk; the guard still acts


def describe(process):
    return f"{process.path} (pid {process.pid}, {format_size(process.footprint)})"


def agent_path():
    return Path("~/Library/LaunchAgents").expanduser() / f"{LABEL}.plist"


def agent(host, dry_run=False):
    """The launchd job that runs the guard: started at login and restarted if it ends. There
    is one per user, whatever the host root."""
    log = str(host.root / "machine-guard.log")
    return {
        "Label": LABEL,
        "ProgramArguments": [sys.executable, str(HOME / "bin" / "modellab"), "guard", "--host", host.name,
                             *(["--dry-run"] if dry_run else [])],
        "RunAtLoad": True,
        "KeepAlive": True,
        "ProcessType": "Interactive",  # otherwise launchd throttles the job's CPU and disk use
        "StandardOutPath": log,
        "StandardErrorPath": log,
        # PATH so guard_notify finds its command as it would in this shell.
        "EnvironmentVariables": {name: os.environ[name] for name in ("PATH", config.CONFIG_ENV) if name in os.environ},
    }


def install(host, dry_run=False):
    try:  # a mistake in the settings shows here, not in a job that keeps restarting
        MachineGuard(host, dry_run)
    except ValueError as error:
        raise SystemExit(f"The machine guard was not installed: {error}") from None
    uninstall()
    host.root.mkdir(parents=True, exist_ok=True)
    agent_path().parent.mkdir(parents=True, exist_ok=True)
    agent_path().write_bytes(plistlib.dumps(agent(host, dry_run)))
    target = f"gui/{os.getuid()}"
    loaded = subprocess.run(["launchctl", "bootstrap", target, str(agent_path())], capture_output=True, text=True)
    log = host.root / "machine-guard.log"
    deadline = time.monotonic() + 5
    while loaded.returncode == 0 and "state = running" not in _launchctl_print(target) and time.monotonic() < deadline:
        time.sleep(0.1)
    if loaded.returncode != 0 or "state = running" not in _launchctl_print(target):
        raise SystemExit(f"The machine guard did not start: {loaded.stderr.strip() or f'see {log}'}")
    print(f"The machine guard runs now and from each login{' (dry run: it stops nothing)' if dry_run else ''}. Log: {log}")


def _launchctl_print(target):
    return subprocess.run(["launchctl", "print", f"{target}/{LABEL}"], capture_output=True, text=True).stdout


def uninstall():
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)
    agent_path().unlink(missing_ok=True)
