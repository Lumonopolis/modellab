"""ModelLab: a forkable workbench for local model work on Apple Silicon Macs."""

import os

_HOME_STR = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))


def __getattr__(name):
    if name == "HOME":
        from pathlib import Path
        value = Path(_HOME_STR)
        globals()["HOME"] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def revision():
    """Which ModelLab code is running: REVISION where it was pushed, else the last Git commit
    that changed ModelLab, plus "+dirty" when its code differs from that commit."""
    home = os.fspath(globals()["HOME"]) if "HOME" in globals() else _HOME_STR
    pushed = os.path.join(home, "REVISION")
    if os.path.exists(pushed):
        with open(pushed, encoding="utf-8") as handle:
            return handle.read().strip()
    import subprocess
    last = subprocess.run(["git", "-C", home, "log", "-1", "--format=%H", "--", "."],
                          capture_output=True, text=True)
    if last.returncode != 0 or not last.stdout.strip():
        return "unknown"
    dirty = subprocess.run(["git", "-C", home, "status", "--porcelain", "--", "."], capture_output=True, text=True)
    return last.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
