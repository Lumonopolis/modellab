"""Process, memory and disk readings on macOS through libproc, sysctl and statvfs. None of
these need root."""

import collections
import os

_RUSAGE_INFO_V2 = 2
_PROC_PGRP_ONLY = 2
_PROC_UID_ONLY = 4
_CTL_KERN = 1
_KERN_ARGMAX = 8
_KERN_PROCARGS2 = 49
# kern.memorystatus_vm_pressure_level reports dispatch levels; xnu maps "urgent" to warn.
_PRESSURE = {1: "normal", 2: "warn", 4: "critical"}

_ct = None
_libc = None
_libproc = None
_RusageInfoV2 = None


def _load_libs():
    global _ct, _libc, _libproc, _RusageInfoV2
    if _ct is None:
        import ctypes
        _libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        _libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)

        class RusageInfoV2(ctypes.Structure):
            """struct rusage_info_v2 from <sys/resource.h>."""
            _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
                "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size",
                "resident_size", "phys_footprint", "proc_start_abstime", "proc_exit_abstime",
                "child_user_time", "child_system_time", "child_pkg_idle_wkups", "child_interrupt_wkups",
                "child_pageins", "child_elapsed_abstime", "diskio_bytesread", "diskio_byteswritten")]

        _RusageInfoV2 = RusageInfoV2
        _ct = ctypes
    return _ct, _libc, _libproc


Process = collections.namedtuple("Process", ("footprint", "start", "written"))


def process(pid):
    """A process's readings, or None once it is gone."""
    ct, _, libproc = _load_libs()
    info = _RusageInfoV2()
    if libproc.proc_pid_rusage(pid, _RUSAGE_INFO_V2, ct.byref(info)) != 0:
        return None
    return Process(info.phys_footprint, info.proc_start_abstime, info.diskio_byteswritten)


def disk_free(path):
    """Bytes available on the volume holding path, or its nearest existing parent. On APFS,
    volumes in one container share this space. Purgeable space, such as local snapshots,
    is not counted, so the reading errs low."""
    current = os.path.abspath(os.fspath(path))
    while True:
        try:
            info = os.statvfs(current)
            return info.f_bavail * info.f_frsize
        except FileNotFoundError:
            parent = os.path.dirname(current)
            if parent == current:
                raise
            current = parent


def swap_volume():
    """Where macOS keeps swap: a full disk here can hang the machine when memory runs short."""
    return "/System/Volumes/VM" if os.path.isdir("/System/Volumes/VM") else "/"


def children(pid):
    ct, _, libproc = _load_libs()
    buffer = (ct.c_int * 4096)()
    count = libproc.proc_listchildpids(pid, buffer, ct.sizeof(buffer))
    return list(buffer[:count]) if count > 0 else []


def group(pgid):
    return _listpids(_PROC_PGRP_ONLY, pgid)


def user_processes():
    """PIDs of every process of this user."""
    return _listpids(_PROC_UID_ONLY, os.getuid())


def _listpids(kind, argument):
    ct, _, libproc = _load_libs()
    buffer = (ct.c_int * 16384)()
    size = libproc.proc_listpids(kind, argument, buffer, ct.sizeof(buffer))
    return [pid for pid in buffer[: size // ct.sizeof(ct.c_int)] if pid > 0]


_procargs = None


def _arguments(pid):
    """The process's KERN_PROCARGS2 data after its argument count, or None if unreadable."""
    global _procargs
    ct, libc, _ = _load_libs()
    if _procargs is None:
        _procargs = ct.create_string_buffer(_sysctl_mib((_CTL_KERN, _KERN_ARGMAX), ct.c_int))
    mib = (ct.c_int * 3)(_CTL_KERN, _KERN_PROCARGS2, pid)
    size = ct.c_size_t(len(_procargs))
    if libc.sysctl(mib, 3, _procargs, ct.byref(size), None, 0) != 0 or size.value < 4:
        return None
    return int.from_bytes(_procargs.raw[:4], "little"), _procargs.raw[4:size.value]


def environment_has(pid, entry):
    """True if the process's environment holds entry ('NAME=value'), False if not, None if unreadable.

    macOS hides the environment of Apple platform binaries such as /bin/sleep; their
    readable data holds only the path and arguments, so they read as False.
    """
    read = _arguments(pid)
    return None if read is None else entry.encode() in read[1].split(b"\0")


def command(pid):
    """(arguments, environment) the process was started with, or None if unreadable. The
    environment of an Apple platform binary reads as empty (see environment_has)."""
    read = _arguments(pid)
    if read is None:
        return None
    count, data = read
    parts = data.partition(b"\0")[2].lstrip(b"\0").split(b"\0")
    environment = {}
    for entry in parts[count:]:
        name, found, value = entry.partition(b"=")
        if not found:
            break
        environment[os.fsdecode(name)] = os.fsdecode(value)
    return [os.fsdecode(part) for part in parts[:count]], environment


def path(pid):
    """The process's executable, or None once it is gone."""
    ct, _, libproc = _load_libs()
    buffer = ct.create_string_buffer(4096)  # PROC_PIDPATHINFO_MAXSIZE
    if libproc.proc_pidpath(pid, buffer, len(buffer)) <= 0:
        return None
    return os.fsdecode(buffer.value)


def _sysctl_mib(mib, ctype):
    ct, libc, _ = _load_libs()
    value = ctype()
    size = ct.c_size_t(ct.sizeof(value))
    names = (ct.c_int * len(mib))(*mib)
    if libc.sysctl(names, len(mib), ct.byref(value), ct.byref(size), None, 0) != 0:
        error = ct.get_errno()
        raise OSError(error, f"sysctl {mib}: {os.strerror(error)}")
    return value.value


def _sysctl(name, ctype):
    ct, libc, _ = _load_libs()
    value = ctype()
    size = ct.c_size_t(ct.sizeof(value))
    if libc.sysctlbyname(name.encode(), ct.byref(value), ct.byref(size), None, 0) != 0:
        error = ct.get_errno()
        raise OSError(error, f"sysctl {name}: {os.strerror(error)}")
    return value.value


def total_memory():
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def available_memory():
    """Bytes available now: xnu's own estimate, not free pages."""
    ct, _, _ = _load_libs()
    return total_memory() * _sysctl("kern.memorystatus_level", ct.c_int) // 100


def memory_state():
    """(pressure level, bytes available now)."""
    ct, _, _ = _load_libs()
    level = _sysctl("kern.memorystatus_vm_pressure_level", ct.c_int)
    if level not in _PRESSURE:
        raise OSError(f"Unexpected memory pressure level {level}")
    return _PRESSURE[level], available_memory()


def _parse_gpu_clients(data):
    """Map IORegistryEntryID -> (pid, name, accumulated_gpu_ns) from an `ioreg -l -r -d 2 -c IOAccelerator -a` plist."""
    clients = {}
    stack = [data]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            entry_id = node.get("IORegistryEntryID")
            creator = node.get("IOUserClientCreator")
            usage = node.get("AppUsage")
            if (isinstance(entry_id, int) and not isinstance(entry_id, bool)
                    and isinstance(creator, str) and creator.startswith("pid ")
                    and isinstance(usage, list)):
                pid_text, _, name = creator[4:].partition(", ")
                if pid_text.isdigit():
                    ns = sum(entry["accumulatedGPUTime"] for entry in usage
                             if isinstance(entry, dict)
                             and isinstance(entry.get("accumulatedGPUTime"), int)
                             and not isinstance(entry["accumulatedGPUTime"], bool)
                             and entry["accumulatedGPUTime"] > 0)
                    if ns > 0:
                        clients[entry_id] = (int(pid_text), name, ns)
            for value in node.values():
                if isinstance(value, (dict, list)):
                    stack.append(value)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    stack.append(item)
    return clients


def __getattr__(name):
    if name in ("plistlib", "subprocess"):
        module = __import__(name)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def gpu_clients():
    """Per-IOUserClient GPU time in nanoseconds from IOKit, or {} when unavailable."""
    plist = globals().get("plistlib") or __getattr__("plistlib")
    sp = globals().get("subprocess") or __getattr__("subprocess")
    try:
        result = sp.run(
            ["/usr/sbin/ioreg", "-l", "-r", "-d", "2", "-c", "IOAccelerator", "-a"],
            stdin=sp.DEVNULL, capture_output=True, timeout=2, check=False,
        )
        if result.returncode != 0 or not result.stdout:
            return {}
        return _parse_gpu_clients(plist.loads(result.stdout))
    except (OSError, sp.TimeoutExpired, plist.InvalidFileException, ValueError):
        return {}
