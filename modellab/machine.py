"""The machine guard: stop a process outside ModelLab that is running this Mac out of memory.

`modellab guard` runs until it is stopped, one per host root. Job supervisors guard only
ModelLab's own jobs; a process started any other way can still take the machine down. Once
less than the floor is available, the guard stops (SIGKILL) this user's largest process, if it
may (guard.outside_victim) and if that process holds more than each ModelLab job.
While it says so in machine-guard.json, supervisors leave the shortage to it and stop no job.
It then records the settle time the supervisors also respect.

It reads memory and processes through sysctl and libproc, run folders not at all, and starts
no process before a stop. A stop does not depend on any file, since a full disk is one way a
Mac runs short. macOS's pressure level decides nothing here: it has read critical with a
quarter of memory available.
"""

import fcntl
import os
import plistlib
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from . import HOME, config, guard, macos, runs
from .config import format_size

LABEL = "modellab.guard"
_GONE_WAIT = 10  # seconds to wait for a stopped process to go
_REPEAT = 60     # seconds after which a reading that still fails is logged again
_LOCK_WAIT = 60  # seconds to wait for guard.lock; a supervisor holds it for 30 at most


class MachineGuard:
    def __init__(self, host, dry_run=False):
        self.root, self.memory, self.dry_run = host.root, host.memory, dry_run
        total = macos.total_memory()
        self.floor = host.size("floor", total)
        self.least = host.size("guard_least", total)
        # proc_pidpath gives real paths, so a spared folder is compared as its real path too.
        self.spare = [f"{str(Path(folder).expanduser().resolve()).rstrip('/')}/" for folder in self.memory["guard_spare"]]
        self.survived = set()   # (pid, start time) of processes that could not be stopped
        self.noted = None       # what the last line written by note() was about
        self.failed = (None, 0.0)  # the last reading's error and when it was logged
        self.unwritten = set()  # files whose last write failed
        self.settled = 0.0      # until when (time.monotonic) to wait after this guard's own stop
        self.locked_since = None  # since when guard.lock has been held by another process
        self.output = threading.Lock()
        self.short = False

    def prepare(self):
        """Create what a stop uses while the disk still has room."""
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
            first = guard.outside_victim(self.outside()[0], self.least, self.spare)
            self.note("start", f"watching{' (dry run: stops nothing)' if self.dry_run else ''}: "
                               f"{format_size(macos.available_memory())} available, floor {format_size(self.floor)}; "
                               f"the process it would stop now: {describe(first) if first else 'none'}")
            while True:
                self.poll()
                time.sleep(self.memory["poll"])

    def poll(self):
        """One reading. An error is logged with its traceback, again every _REPEAT seconds while
        it lasts, and the guard goes on: ending here would leave the machine unwatched."""
        try:
            self.check()
        except Exception as error:
            if self.failed[0] != repr(error) or time.monotonic() >= self.failed[1] + _REPEAT:
                self.failed = (repr(error), time.monotonic())
                self.log(f"this reading failed and stopped nothing; the guard goes on:\n{traceback.format_exc().rstrip()}")

    def check(self):
        available = macos.available_memory()
        if available >= self.floor:
            if self.short:
                self.short = False
                self.report(False)
                self.note("back", f"memory is back: {format_size(available)} available")
            return
        self.short = True
        short = f"memory short: {format_size(available)} available (floor {format_size(self.floor)})"
        processes, jobs = self.outside()
        victim = guard.outside_victim(processes, self.least, self.spare)
        if victim and (victim.pid, victim.start) in self.survived:
            self.report(False)
            self.note(("survived", victim.pid), f"{short}; nothing stopped: {describe(victim)} could not be stopped before")
            return
        first = victim is not None and guard.outside_first(victim.footprint, jobs.values())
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
        """Write a file under the root. A failure is logged once until a write works again,
        and never keeps a stop from happening."""
        try:
            runs.write_json(self.root / name, data)
            self.unwritten.discard(name)
        except OSError as error:
            if name not in self.unwritten:
                self.unwritten.add(name)
                self.log(f"cannot write {name}: {type(error).__name__}: {error}")

    def outside(self):
        """(this user's processes of at least guard_least, as guard.Outside; what each ModelLab
        job's processes hold together, by run id). Read anew each time from the processes
        themselves: a process keeps its PID and start time when it becomes another program, and
        a job's own report can be late just when memory is short."""
        found, jobs = [], {}
        for pid in macos.user_processes():
            info = macos.process(pid)
            if not info or pid == os.getpid():
                continue
            started = macos.command(pid)
            run = started[1].get("MODELLAB_RUN_ID") if started else None
            if run:
                jobs[run] = jobs.get(run, 0) + info.footprint
            if info.footprint >= self.least:
                found.append(guard.Outside(pid, info.start, info.footprint, macos.path(pid), started is None or bool(run)))
        return found, jobs

    def settling(self):
        """True within the settle time after a stop: this guard's own, which it also keeps in
        memory in case guard.json cannot be written, or one a supervisor recorded. An unreadable
        guard.json settles nothing, nor does a time further ahead than one settle period, which
        comes from a clock change."""
        if time.monotonic() < self.settled:
            return True
        try:
            until = runs.read_json(self.root / "guard.json", {"settle_until": 0})["settle_until"]
            return time.time() < until <= time.time() + self.memory["settle"]
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def stop(self, victim, short):
        try:
            handle = open(self.root / "guard.lock", "a")
        except OSError as error:  # stopping the process matters more than holding supervisors off
            handle = None
            self.note(("lock", error.errno), f"cannot open guard.lock: {type(error).__name__}: {error}")
        try:
            if handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.locked_since = None
                except BlockingIOError:  # a supervisor is stopping a job; the next reading decides again
                    self.locked_since = self.locked_since or time.monotonic()
                    if time.monotonic() < self.locked_since + _LOCK_WAIT:
                        self.note("locked", f"{short}; waiting while a supervisor holds guard.lock")
                        return
                    self.note("lock held", f"guard.lock has been held for {_LOCK_WAIT} s; stopping without it")
            if self.settling():
                return
            started = macos.command(victim.pid)
            try:
                outcome = "stopped" if self.kill(victim) else f"sent SIGKILL to, and {_GONE_WAIT} s later it is still there:"
            except PermissionError:
                outcome = "may not signal"
            if outcome != "may not signal":  # a signal that was refused freed nothing to settle
                self.settled = time.monotonic() + self.memory["settle"]
                self.write("guard.json", {"settle_until": time.time() + self.memory["settle"]})
        finally:
            if handle:
                handle.close()
        if outcome != "stopped":
            self.survived.add((victim.pid, victim.start))
        message = f"ModelLab machine guard {outcome} {describe(victim)}; {short}."
        if started and started[0]:
            message += f" Command: {' '.join(started[0])[:300]}"
        self.note(("stop", victim.pid, victim.start, outcome), message)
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
            time.sleep(0.02)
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
            self.log(f"guard_notify failed: {problem}")

    def note(self, about, line):
        """Write a line to the log, once until a line about something else is written."""
        if about != self.noted and self.log(line):
            self.noted = about

    def log(self, line):
        """True if the line was written. It cannot be while the disk is full; the guard still acts."""
        with self.output:
            try:
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {line}", flush=True)
                return True
            except OSError:
                return False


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
    loaded = subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(agent_path())],
                            capture_output=True, text=True)
    log = host.root / "machine-guard.log"
    if loaded.returncode != 0 or not _keeps_running():
        uninstall()  # so a job that does not work is not started at each login either
        raise SystemExit(f"The machine guard did not start and was removed: {loaded.stderr.strip() or f'see {log}'}")
    print(f"The machine guard runs now and from each login{' (dry run: it stops nothing)' if dry_run else ''}. Log: {log}")


def _agent_pid():
    """The PID launchd reports for the running agent, or None."""
    shown = subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/{LABEL}"], capture_output=True, text=True).stdout
    found = re.search(r"^\s*pid = (\d+)$", shown, re.MULTILINE)
    return int(found[1]) if found and "state = running" in shown else None


def _keeps_running(wait=5, steady=2, poll=0.1):
    """True once the agent has run as one process for `steady` seconds. A job that ends at
    once is started again by launchd under a new PID, and reads as running in between."""
    deadline = time.monotonic() + wait + steady
    pid, since = None, 0.0
    while time.monotonic() < deadline:
        now = _agent_pid()
        if now != pid:
            pid, since = now, time.monotonic()
        elif pid and time.monotonic() - since >= steady:
            return True
        time.sleep(poll)
    return False


def uninstall():
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}"], capture_output=True)
    agent_path().unlink(missing_ok=True)
