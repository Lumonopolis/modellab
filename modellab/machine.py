"""The machine guard: stop a process outside ModelLab that is running this Mac out of memory.

`modellab guard` runs until it is stopped, one per host root. Job supervisors guard only
ModelLab's own jobs; a process started any other way can still take the machine down. Once
less than the floor is available, the guard stops (SIGKILL) the largest process it may stop
(guard.outside_victim), if that process holds more than every running ModelLab job. While it
says so in machine-guard.json, supervisors leave the shortage to it and stop no job. It then
records the settle time the supervisors also respect.

It reads memory through sysctl and libproc and starts no process before a stop. macOS's
pressure level decides nothing here: it has read critical with a quarter of memory available.
"""

import fcntl
import os
import plistlib
import signal
import subprocess
import sys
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
        self.spare = [str(Path(folder).expanduser()).rstrip("/") + "/" for folder in self.memory["guard_spare"]]
        self.read = {}     # (pid, start time) -> (path, whether it is a ModelLab job's process)
        self.noted = None  # what the last line written by note() was about
        self.short = False

    def run(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / "machine-guard.lock", "a") as lock:
            if not self.dry_run:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise SystemExit(f"A machine guard already runs on {self.root}") from None
            first = guard.outside_victim(self.outside(), self.least, self.spare)
            self.note("start", f"watching{' (dry run: stops nothing)' if self.dry_run else ''}: "
                               f"{format_size(macos.memory_state()[1])} available, floor {format_size(self.floor)}; "
                               f"the largest process it may stop now: {describe(first) if first else 'none'}")
            while True:
                self.check()
                time.sleep(self.memory["poll"])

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
        victim = guard.outside_victim(self.outside(), self.least, self.spare)
        jobs = supervisor.running_jobs(self.root, self.memory["poll"]) if victim else []
        first = victim is not None and guard.outside_first(victim.footprint, jobs)
        self.report(first)
        if victim is None:
            self.note("none", f"{short}; no process outside ModelLab of at least {format_size(self.least)} to stop")
        elif not first:
            self.note("jobs", f"{short}; a ModelLab job holds more than {describe(victim)}; ModelLab jobs yield first")
        elif self.dry_run:
            self.note(("would", victim.pid, victim.start), f"{short}; would stop {describe(victim)}")
        else:
            self.stop(victim, short)

    def report(self, outside_first):
        """Tell the supervisors whether an outside process goes before their jobs."""
        if not self.dry_run:
            runs.write_json(self.root / "machine-guard.json", {"updated": time.time(), "outside_first": outside_first})

    def outside(self):
        """Every process of this user that is large enough to stop, as guard.Outside."""
        found, read = [], {}
        for pid in macos.user_processes():
            info = macos.process(pid)
            if not info or info.footprint < self.least or pid == os.getpid():
                continue
            key = (pid, info.start)
            if key not in self.read:
                started = macos.command(pid)
                self.read[key] = (macos.path(pid), bool(started) and "MODELLAB_RUN_ID" in started[1])
            read[key] = self.read[key]
            found.append(guard.Outside(pid, info.start, info.footprint, *read[key]))
        self.read = read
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
            runs.write_json(self.root / "guard.json", {"settle_until": time.time() + self.memory["settle"]})
        outcome = "stopped" if gone else f"sent SIGKILL to, and {_GONE_WAIT} s later it is still there:"
        message = f"ModelLab machine guard {outcome} {describe(victim)}; {short}."
        if started and started[0]:
            message += f" Command: {' '.join(started[0])[:300]}"
        self.note(("stop", victim.pid, victim.start, gone), message)
        self.tell(message)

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
            time.sleep(0.1)
        return True

    def tell(self, message):
        """Run guard_notify with the message as its last argument. A failure is logged."""
        if not self.memory["guard_notify"]:
            return
        try:
            done = subprocess.run([*self.memory["guard_notify"], message], stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=30)
            problem = f"exit {done.returncode}: {(done.stderr or done.stdout).strip()[-300:]}" if done.returncode else None
        except (OSError, subprocess.TimeoutExpired) as error:
            problem = f"{type(error).__name__}: {error}"
        if problem:
            self.note(("notify", problem), f"guard_notify failed: {problem}")

    def note(self, about, line):
        """Write a line to the log, once until a line about something else is written."""
        if about != self.noted:
            print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}", flush=True)
            self.noted = about


def describe(process):
    return f"{process.path} (pid {process.pid}, {format_size(process.footprint)})"


def agent_path():
    return Path("~/Library/LaunchAgents").expanduser() / f"{LABEL}.plist"


def agent(host, dry_run=False):
    """The launchd job that runs the guard: started at login and restarted if it ends."""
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
    uninstall()
    host.root.mkdir(parents=True, exist_ok=True)
    agent_path().parent.mkdir(parents=True, exist_ok=True)
    agent_path().write_bytes(plistlib.dumps(agent(host, dry_run)))
    subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(agent_path())], check=True)
    print(f"The machine guard runs now and from each login{' (dry run: it stops nothing)' if dry_run else ''}. "
          f"Log: {host.root / 'machine-guard.log'}")


def uninstall():
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)
    agent_path().unlink(missing_ok=True)
