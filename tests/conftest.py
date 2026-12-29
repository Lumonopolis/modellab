import contextlib
import io
import json
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modellab import HOME, cli as modellab_cli, cli_jobs, config, runs  # noqa: E402

CLI = HOME / "bin" / "modellab"


def inproc_cli(*args):
    """Run modellab.cli.main in-process with captured stdout/stderr and exit code."""
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = modellab_cli.main([str(a) for a in args])
            code = int(rc) if isinstance(rc, int) else 0
        except SystemExit as exc:
            if exc.code is None:
                code = 0
            elif isinstance(exc.code, int):
                code = exc.code
            else:
                err.write(f"{exc.code}\n")
                code = 1
    return types.SimpleNamespace(returncode=code, stdout=out.getvalue(), stderr=err.getvalue())


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A host root and config of its own, so tests never touch a real installation."""
    path = tmp_path / "config.toml"
    monkeypatch.setenv(config.CONFIG_ENV, str(path))
    return Lab(tmp_path, path)


class Lab:
    def __init__(self, tmp, config_path):
        self.root = tmp / "root"
        self.config_path = config_path
        self.configure()

    def configure(self, **memory):
        memory = {"reserve": "1G", "poll": 0.01, **memory}  # fits any machine, a 7 GB CI runner too; a test may set its own
        lines = [f'[hosts.local]\nroot = "{self.root}"\n[memory]\n']
        lines += [f"{key} = {json.dumps(value)}\n" for key, value in memory.items()]
        self.config_path.write_text("".join(lines))

    def run(self, *command, budget="256M", env="none", name="test", extra=()):
        self.root.mkdir(parents=True, exist_ok=True)
        resumable = False
        exclusive = False
        cwd = self.root
        models = []
        idx = 0
        fallback = False
        while idx < len(extra):
            opt = extra[idx]
            if opt == "--resumable":
                resumable = True
                idx += 1
            elif opt == "--exclusive":
                exclusive = True
                idx += 1
            elif opt == "--cwd" and idx + 1 < len(extra):
                cwd = Path(extra[idx + 1]).resolve()
                idx += 2
            elif opt == "--model" and idx + 1 < len(extra):
                models.append(extra[idx + 1])
                idx += 2
            else:
                fallback = True
                break
        if fallback:
            cwd_arg = () if "--cwd" in extra else ("--cwd", str(self.root))
            result = subprocess.run([sys.executable, "-S", CLI, "run", "--budget", budget, "--env", env,
                                     "--name", name, *cwd_arg, *extra, "--", *command],
                                    capture_output=True, text=True, check=True)
            return self.root / "runs" / result.stdout.split()[0]
        host = config.load()["local"]
        real_popen = subprocess.Popen

        def _reaping_popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            threading.Thread(target=proc.wait, daemon=True).start()
            return proc

        subprocess.Popen = _reaping_popen
        try:
            path = cli_jobs.submit(host, list(command), budget, env, models, name, cwd,
                                   resumable=resumable, exclusive=exclusive)
        finally:
            subprocess.Popen = real_popen
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = runs.read_json(path / "status.json")
            state = status["state"]
            if state == "error":
                raise RuntimeError(status["error"])
            if state != "queued" or status.get("reason") != "starting":
                break
            time.sleep(0.005)
        return path

    def wait(self, path, states=("exited", "killed", "stopped", "error", "lost"), timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state, status = runs.state(path)
            if state in states:
                return state, status
            time.sleep(0.005)
        raise AssertionError(f"{path.name} still {runs.state(path)} after {timeout} s")
