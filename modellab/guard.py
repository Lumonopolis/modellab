"""Admission and guard decisions. No I/O here, so any reading can be tested.

ModelLab jobs yield first. The guard stops a job only when memory is actually short
(macOS reports critical pressure, or less than the floor is available) or disk space is
(less than the disk floor free where swap lives). The warn level alone decides nothing.
Resumable jobs yield to the others: queued jobs pass them, a job that does not fit may
stop them, and they are stopped first when memory is short.

The machine guard (`modellab guard`, machine.py) is the one part that stops a process outside
ModelLab: this user's largest process, once less than the floor is available, and only if it
may be stopped and holds more than each ModelLab job. Otherwise ModelLab jobs yield first.
"""

from collections import deque
from dataclasses import dataclass

from .config import format_size

WRITING = 2**20  # bytes per second: a job writing less (logs, a save now and then) cannot fill a disk soon
DAY = 86400      # seconds: a slower writer still counts once it would fill what is left within a day
GPU_SHARE_MIN_SECONDS = 1.5   # minimum outside GPU time before it counts as material contention
GPU_SHARE_FRACTION = 0.02     # minimum share of elapsed run time (2%), filtering long-run daemon trickle


SYSTEM = ("/System/", "/bin/", "/sbin/", "/usr/")  # macOS's own programs, except under /usr/local/


@dataclass(frozen=True)
class Outside:
    """A process of this user as the machine guard reads it."""
    pid: int
    start: int
    footprint: int
    path: str | None       # its executable; None once it is gone
    managed: bool = False  # a ModelLab job's process (it carries MODELLAB_RUN_ID), or its command is unreadable


@dataclass(frozen=True)
class Job:
    run_id: str
    budget: int
    footprint: int
    resumable: bool = False
    written: int = 0          # bytes the job has written to disk
    write_rate: float = 0.0   # bytes per second now: over the last `recent` seconds (Writes)
    window_rate: float = 0.0  # bytes per second over the last `window` seconds (Writes)
    window: float = 0.0       # that window, in seconds
    exclusive: bool = False   # runs alone among ModelLab jobs


class Writes:
    """A job's writing as bytes per second, now (over the last `recent` seconds) and over the
    last `window` seconds.

    Each rate divides the bytes by its whole span, not by the time they took to write, so one
    checkpoint save counts as what it adds over the window: on 2026-10-02 a 192 MB save, which
    the 10-second rate read as 19 MB/s, is 0.1 MB/s over 30 minutes. Time before the first
    reading counts as writing nothing; `since` is the byte count at that point (a restarted job
    is judged on what it writes after the restart).
    """

    def __init__(self, window, recent, since=0):
        self.window, self.recent, self.since = window, recent, since
        self.readings = deque()  # (time, bytes written so far); the oldest at or before the longer span's start

    def rates(self, now, written):
        """(rate now, rate over the window) after this reading."""
        if not self.readings:
            self.readings.append((now, self.since))
        self.readings.append((now, written))
        while len(self.readings) > 1 and self.readings[1][0] <= now - max(self.window, self.recent):
            self.readings.popleft()
        return (written - self._at(now - self.recent)) / self.recent, (written - self._at(now - self.window)) / self.window

    def _at(self, start):
        """Bytes written by the last reading at or before `start`, else by the oldest kept."""
        readings = self.readings
        if len(readings) == 1 or start < readings[0][0] or readings[1][0] > start:
            return readings[0][1]
        for when, written in reversed(readings):
            if when <= start:
                return written
        return readings[0][1]


class GpuShare:
    """Accumulate outside-process GPU time across periodic IOKit readings during a run.

    Keyed by IORegistryEntryID so closing one context of a multi-context process or reusing
    a PID never creates a phantom spike. The first reading sets a baseline so pre-existing
    GPU time is never attributed to this run.
    """

    def __init__(self):
        self.started = None
        self.elapsed = 0.0
        self.previous = None      # entry_id -> (pid, name, ns) from the last reading
        self.by_name = {}         # outside process name -> accumulated seconds during this run

    def reset_attempt(self):
        """Start a fresh baseline on restart so time while queued is not attributed to this run."""
        self.previous = None
        self.started = None

    def sample(self, now, clients, ignore_pids=()):
        """Record GPU time deltas for entries whose PID is not in `ignore_pids`.

        clients: {entry_id: (pid, name, ns)}.
        """
        if self.previous is None:
            self.previous = dict(clients)
            self.started = now
            return
        dt = max(0.0, now - self.started)
        self.elapsed += dt
        self.started = now
        ignored = set(ignore_pids)
        for entry_id, (pid, name, ns) in clients.items():
            if pid in ignored:
                continue
            prev = self.previous.get(entry_id)
            if prev is None:
                delta = ns
            else:
                delta = ns - prev[2] if ns >= prev[2] else 0
            if delta > 0:
                label = name or f"pid {pid}"
                self.by_name[label] = self.by_name.get(label, 0.0) + delta / 1e9
        self.previous = dict(clients)

    def competitors(self):
        """Outside processes that used material GPU time during the run, largest first."""
        elapsed = max(self.elapsed, 1e-6)
        found = []
        for name, seconds in self.by_name.items():
            if seconds >= GPU_SHARE_MIN_SECONDS and seconds / elapsed >= GPU_SHARE_FRACTION:
                found.append({"name": name, "gpu_seconds": round(seconds, 1)})
        return sorted(found, key=lambda entry: (-entry["gpu_seconds"], entry["name"]))


def queued_ahead(created, resumable, queued):
    """How many other queued jobs a job waits behind. queued: (created, resumable) of each.

    Jobs start oldest first, except that no job waits for a resumable one, and a resumable
    job waits for every job that is not resumable.
    """
    if resumable:
        return sum(1 for when, other in queued if not other or when < created)
    return sum(1 for when, other in queued if not other and when < created)


def admission(budget, running, allowance, available, floor, exclusive=False):
    """None if a job may start now; otherwise why it waits.

    running: Jobs already running. An exclusive job waits for every running ModelLab job, and
    no new ModelLab job starts while an exclusive job runs. Budgets must fit the allowance
    together with this one, and the part running jobs have not used yet must still fit in
    available memory.
    """
    if exclusive and running:
        if len(running) == 1:
            return f"exclusive run waiting for {running[0].run_id}"
        return f"exclusive run waiting for {len(running)} running jobs"
    if holder := next((job for job in running if job.exclusive), None):
        return f"waiting for exclusive run {holder.run_id}"
    held = sum(job.budget for job in running)
    if held + budget > allowance:
        return f"running jobs hold {format_size(held)} of {format_size(allowance)}"
    headroom = sum(max(0, job.budget - job.footprint) for job in running)
    if budget + headroom > available - floor:
        return (f"{format_size(available)} available; running jobs may still grow by "
                f"{format_size(headroom)} and {format_size(floor)} must stay free")
    return None


def make_room(budget, running, allowance, available, floor, exclusive=False):
    """Resumable jobs to stop, largest budget first, so that a job that does not fit can start.

    None when stopping every resumable job would still leave too little room: then nothing
    is stopped. The memory a stopped job frees is taken to be its current footprint.
    """
    stopping = []
    for job in sorted((job for job in running if job.resumable),
                      key=lambda job: (job.exclusive, job.budget, job.footprint), reverse=True):
        stopping.append(job)
        rest = [other for other in running if other not in stopping]
        freed = sum(stopped.footprint for stopped in stopping)
        if admission(budget, rest, allowance, available + freed, floor, exclusive=exclusive) is None:
            return [stopped.run_id for stopped in stopping]
    return None


def over_budget(job, factor):
    return job.footprint > job.budget * factor


def short_of_memory(pressure, available, floor):
    """Memory is actually short: critical pressure, or less than the floor available."""
    return pressure == "critical" or available < floor


def pressure_victim(jobs):
    """The job to stop when memory is short: the one furthest over its budget, otherwise a
    resumable job, otherwise any job; the largest first."""
    if not jobs:
        return None
    return max(jobs, key=lambda job: (max(job.footprint / job.budget, 1.0), job.resumable, job.footprint)).run_id


def stoppable(process, spare=()):
    """False for a process the machine guard never stops: a ModelLab job's, one it cannot read,
    macOS's own, an app (it may hold work its user has not saved), or one under a `spare` folder."""
    path = process.path
    if process.managed or not path or path.startswith(tuple(spare)):
        return False
    if path.startswith(SYSTEM) and not path.startswith("/usr/local/"):
        return False
    return not _app(path)


def _app(path):
    """True for a program in an Applications folder. Xcode keeps its command-line tools there
    too, such as the /usr/bin/python3 it provides, under Contents/Developer: those are not apps,
    but the apps beside them (Contents/Developer/Applications, such as Simulator) are."""
    tools = path.partition("/Contents/Developer/")[2]
    return "/Applications/" in path and (not tools or tools.startswith("Applications/"))


def outside_victim(processes, least, spare=()):
    """The process the machine guard may stop: this user's largest, if it holds at least
    `least` bytes and is stoppable. None otherwise: when the largest process is spared,
    stopping a smaller one would cost a bystander and leave the cause running."""
    largest = max(processes, key=lambda process: process.footprint, default=None)
    if largest is None or largest.footprint < least or not stoppable(largest, spare):
        return None
    return largest


def outside_first(footprint, jobs):
    """True when an outside process of this footprint goes before the ModelLab jobs: it holds
    more than each of them. jobs: what each job's processes hold together. With no job it
    always does."""
    return all(footprint > held for held in jobs)


def disk_victim(jobs, free):
    """The job to stop when disk space is short: the one filling it fastest. Stopping a job
    frees none of the space its files hold; it only stops the filling, so a job that is not
    filling the disk is never chosen, and None means no ModelLab job is.

    A job is filling the disk when it writes at least WRITING, or fast enough to fill the
    `free` bytes left within a day, both now and over the write window. The window spares
    one checkpoint save; "now" spares a job that has stopped writing, since stopping it
    would stop nothing."""
    bar = min(WRITING, free / DAY)
    rates = {job.run_id: min(job.write_rate, job.window_rate) for job in jobs}
    filling = [job for job in jobs if rates[job.run_id] > 0 and rates[job.run_id] >= bar]
    if not filling:
        return None
    return max(filling, key=lambda job: job.window_rate).run_id
