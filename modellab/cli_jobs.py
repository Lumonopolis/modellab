"""CLI subcommands for guarded jobs: run, serve, ps, wait, logs, stop and prune."""

import os
import sys

from . import cli

SERVERS = {"mlx-lm": "mlx_lm.server", "mlx-vlm": "mlx_vlm.server"}


def register(commands, Parser):
    import argparse

    run = commands.add_parser("run", help="run a command as a guarded job")
    run.add_argument("--host", default="local")
    run.add_argument("--budget", help="memory the job may use, e.g. 40G (default: what can be admitted now)")
    run.add_argument("--env", help="environment to run in, or 'none' (default: the host's)")
    run.add_argument("--name")
    run.add_argument("--cwd", help="working directory (default: the current one)")
    run.add_argument("--sync", action="append", default=[], metavar="PATH",
                     help="remote hosts: copy PATH into <root>/work before the job starts (the default cwd there)")
    run.add_argument("--resumable", action="store_true",
                     help="the job resumes from its own checkpoints: ModelLab may stop it to make room for "
                          "other jobs or when memory is short, and starts it again when there is room")
    run.add_argument("--exclusive", action="store_true",
                     help="run alone among ModelLab jobs: wait for running jobs (making resumable ones yield "
                          "if not resumable) and hold off other ModelLab jobs until done")
    run.add_argument("--commit", help=argparse.SUPPRESS)
    run.add_argument("--model", action="append", default=[], metavar="ALIAS",
                     help="a pulled model; its folder is passed as $MODELLAB_MODEL_<ALIAS> "
                          "(and $MODELLAB_MODEL when only one is given)")
    run.add_argument("argv", nargs=argparse.REMAINDER, metavar="-- command ...")
    run.set_defaults(handler=cmd_run)

    serve = commands.add_parser("serve", help="serve a pulled model on 127.0.0.1 as a guarded job")
    serve.add_argument("alias")
    serve.add_argument("--host", default="local")
    serve.add_argument("--budget", help="memory the server may use (default: what can be admitted now)")
    serve.add_argument("--port", type=int, help="default: a free port")
    serve.add_argument("--adapter", help="a LoRA adapter folder to load with the model")
    serve.add_argument("--max-num-seqs", type=int, default=8, help="vision models: concurrent sequences")
    serve.add_argument("--top-logprobs-k", type=int, default=20, help="vision models: log-probabilities returned")
    serve.add_argument("--wait", type=float, default=60, help="seconds to wait for the server to answer")
    serve.set_defaults(handler=cmd_serve)

    ps = commands.add_parser("ps", help="list runs")
    ps.add_argument("--host", default="local")
    ps.add_argument("--all", action="store_true", help="all runs, not only the latest 20 and those still active")
    ps.add_argument("--json", action="store_true", help="one JSON record per run")
    ps.set_defaults(handler=cmd_ps)

    wait = commands.add_parser("wait", help="wait until runs end; exit 0 only if each exited 0")
    wait.add_argument("run_ids", nargs="+", metavar="run_id")
    wait.add_argument("--host", default="local")
    wait.add_argument("--timeout", type=float, help=f"seconds; exit {cli.TIMED_OUT} if a run is still active then")
    wait.add_argument("--json", action="store_true", help="each run's record as it ends, as `ps --json` gives it")
    wait.set_defaults(handler=cmd_wait)

    logs = commands.add_parser("logs", help="print a run's output")
    logs.add_argument("run_id")
    logs.add_argument("--host", default="local")
    logs.add_argument("-f", "--follow", action="store_true")
    logs.set_defaults(handler=cmd_logs)

    stop = commands.add_parser("stop", help="stop a run (SIGTERM, then SIGKILL after a grace period)")
    stop.add_argument("run_id")
    stop.add_argument("--host", default="local")
    stop.set_defaults(handler=cmd_stop)

    prune_parser = commands.add_parser("prune", help="remove old finished run folders and unused work folders")
    prune_parser.add_argument("--host", default="local")
    prune_parser.add_argument("--older-than", required=True, metavar="DURATION",
                              help="age threshold, e.g. 14d, 12h, 30m, 2w")
    prune_parser.add_argument("--dry-run", action="store_true",
                              help="report candidate count and reclaimable bytes without deleting anything")
    prune_parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    prune_parser.set_defaults(handler=cmd_prune)

    tf_parser = commands.add_parser(
        "train-forensics",
        help="audit and compare training runs for pathologies (NaN, plateau, overfit, throttling, RAM ceiling)",
    )
    tf_parser.add_argument("runs", nargs="+", metavar="RUN",
                           help="run id (or unique suffix/prefix), run directory, or log/JSONL file")
    tf_parser.add_argument("--host", default="local", help="host whose runs/ folder to resolve run ids against")
    tf_parser.add_argument("--metric", help="primary validation metric name for ranking and best-checkpoint checks")
    tf_parser.add_argument("--json", action="store_true", help="print the audit report as JSON")
    tf_parser.add_argument("--html", metavar="PATH",
                           help="write a self-contained offline interactive SVG comparison report to PATH")
    tf_parser.set_defaults(handler=cmd_train_forensics)


def cmd_run(args):
    from pathlib import Path
    host = cli.host_named(args.host)
    command = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
    if not command:
        raise SystemExit("Give the command after --, e.g. modellab run -- python train.py")
    name = args.name or Path(command[0]).name
    if host.ssh:
        from . import remote, source
        remote.push_code(host)
        work = remote.prepare_work(host, args.sync)
        cwd = args.cwd if args.cwd and args.cwd.startswith("/") else f"{work}/{args.cwd}" if args.cwd else work
        argv = ["run", "--name", name, "--cwd", cwd, "--commit", source.commit(Path.cwd()) or "none"]
        for option, value in (("--budget", args.budget), ("--env", args.env)):
            if value:
                argv += [option, value]
        if args.resumable:
            argv.append("--resumable")
        if args.exclusive:
            argv.append("--exclusive")
        for alias in args.model:
            argv += ["--model", alias]
        return remote.invoke(host, [*argv, "--", *command]).returncode
    if args.sync:
        raise SystemExit("--sync copies inputs to a remote host; this host is local")
    path = submit(host, command, args.budget, args.env, args.model, name, Path(args.cwd or os.getcwd()).resolve(),
                  commit=args.commit, resumable=args.resumable, exclusive=args.exclusive)
    report_start(path)


def submit(host, command, budget_text, env_arg, aliases, name, cwd, extra=None, commit=None, resumable=False,
           keep_code=True, exclusive=False):
    """Check a job against the host, write its run folder and start its supervisor."""
    import fcntl
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path
    from . import HOME, config, macos, models, revision, runs, source
    from .config import format_size

    total = macos.total_memory()
    allowance = host.allowance(total)
    if allowance < cli.MIN_BUDGET:
        raise SystemExit(f"{host.name} leaves jobs {format_size(max(allowance, 0))}: its reserve is "
                         f"{format_size(total - allowance)} of {format_size(total)}. Set a smaller reserve "
                         f"under [memory] in the configuration (README: Give a budget).")
    _, available = macos.memory_state()
    admissible = min(allowance, available - host.size("floor", total))
    try:
        budget = config.parse_size(budget_text, total) if budget_text else admissible
    except ValueError as error:
        raise SystemExit(str(error))
    if budget < cli.MIN_BUDGET:
        raise SystemExit(f"Budget {format_size(budget)} is below the minimum {format_size(cli.MIN_BUDGET)}"
                         + ("" if budget_text else "; this host has too little memory available now"))
    if budget > allowance:
        raise SystemExit(f"Budget {format_size(budget)} exceeds {host.name}'s allowance "
                         f"{format_size(allowance)} (memory minus reserve)")
    env_name = None if env_arg == "none" else env_arg or host.env
    if env_name:
        env_dir = host.root / "envs" / env_name
        if not (env_dir / "bin" / "python").exists() or not list(env_dir.glob("lib/python*/site-packages/modellab_hook.pth")):
            raise SystemExit(f"Environment {env_name!r} is not installed on {host.name}. "
                             f"Run: modellab env sync {env_name}")
    chosen = {}
    for alias in aliases:
        entry = models.get(alias)
        if (folder := models.path(host, alias)) is None:
            raise SystemExit(f"Model {alias!r} is not pulled on {host.name}. Run: modellab models pull {alias}")
        chosen[alias] = {**entry, "path": folder}
    (host.root / "tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=host.root / "tmp") as staging:
        keeps_code = keep_code and commit is None
        code = source.snapshot(cwd, Path(staging) / "code", command) if keeps_code else None
        if keeps_code:
            commit = source.commit(cwd)
        path = runs.new_run(host.root, {
            "host": host.to_json(), "name": name, "command": command, "cwd": str(cwd), "env": env_name,
            "budget": budget, "resumable": resumable, "exclusive": bool(exclusive), "models": chosen,
            "commit": commit, "keeps_code": keeps_code, "modellab": revision(), **(extra or {})})
        if code:
            shutil.move(Path(staging) / "code", path / "code")
    lock = os.open(path / "lock", os.O_WRONLY | os.O_CREAT, 0o644)
    fcntl.flock(lock, fcntl.LOCK_EX)
    with open(path / "supervisor.log", "ab") as log:
        subprocess.Popen([sys.executable, "-S", str(HOME / "bin" / "modellab"), "_supervise", str(path), str(lock)],
                         cwd=path, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                         pass_fds=(lock,), start_new_session=True)
    os.close(lock)
    return path


def report_start(path):
    """Print the run id alone on stdout and the first state on stderr."""
    import time
    from . import runs
    print(path.name, flush=True)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = runs.read_json(path / "status.json")
        state = status["state"]
        if state == "error":
            raise SystemExit(f"error: {_last_line(status['error'])} (see {path / 'status.json'})")
        if state != "queued" or status.get("reason") != "starting":
            print(state + (f": {status['reason']}" if status.get("reason") else ""), file=sys.stderr)
            return state
        time.sleep(0.02)
    print(f"queued; the supervisor has not reported yet (see {path / 'supervisor.log'})", file=sys.stderr)
    return "queued"


def cmd_serve(args):
    """Serve a pulled model on 127.0.0.1 as a guarded job."""
    import time
    from pathlib import Path
    from . import HOME, models, remote, runs
    host = cli.host_named(args.host)
    if host.ssh:
        remote.push_code(host)
        result = cli.forward(host, args, capture_output=True, text=True)
        sys.stdout.write(result.stdout)
        sys.stderr.write(result.stderr)
        for line in result.stdout.splitlines():
            if line.startswith("ready: "):
                port = line.rsplit(":", 1)[1].split("/")[0]
                print(f"On this Mac: ssh -N -L {port}:127.0.0.1:{port} {host.ssh}")
        return result.returncode
    entry = models.get(args.alias)
    folder = models.path(host, args.alias)
    if folder is None:
        raise SystemExit(f"Model {args.alias!r} is not pulled on {host.name}. Run: modellab models pull {args.alias}")
    port = args.port or free_port()
    command = ["python", "-m", SERVERS[entry["kind"]], "--model", folder, "--host", "127.0.0.1", "--port", str(port)]
    if entry["kind"] == "mlx-vlm":
        command += ["--max-num-seqs", str(args.max_num_seqs), "--top-logprobs-k", str(args.top_logprobs_k)]
    if args.adapter:
        command += ["--adapter-path", str(Path(args.adapter).resolve())]
    url = f"http://127.0.0.1:{port}/v1"
    path = submit(host, command, args.budget, None, [args.alias], f"serve {args.alias}", HOME,
                  extra={"serve": {"model": args.alias, "url": url}}, keep_code=False)
    if report_start(path) != "running":
        return
    import urllib.request
    deadline = time.monotonic() + args.wait
    while time.monotonic() < deadline and runs.state(path)[0] == "running":
        try:
            urllib.request.urlopen(f"{url}/models", timeout=2).close()
            print(f"ready: {url}")
            return
        except OSError:
            time.sleep(0.5)
    state = runs.state(path)[0]
    print(f"{state}: {url} is not answering yet (see modellab logs {path.name})")


def free_port():
    import socket
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _last_line(text):
    return text.strip().splitlines()[-1] if text.strip() else ""


def cmd_ps(args):
    import json
    from . import runs
    host = cli.host_named(args.host)
    if host.ssh:
        return cli.forward_reading(host, args)
    if args.all:
        paths = runs.all_runs(host.root)
    else:
        older_candidates, recent = runs.recent_and_live(host.root, limit=20)
        older_live = []
        for path in older_candidates:
            try:
                if runs.state(path)[0] in cli.LIVE:
                    older_live.append(path)
            except FileNotFoundError:
                continue
        paths = older_live + recent
    if short := _disk_short(host):
        print(short, file=sys.stderr if args.json else sys.stdout)
    if not args.json:
        print(cli.PS_HEADER)
    for path in paths:
        try:
            record = run_record(path)
        except FileNotFoundError:
            continue
        print(json.dumps(record) if args.json else _ps_row(record))


def run_record(path):
    """A run as `ps --json` and `wait --json` give it."""
    from . import runs
    spec = runs.read_json(path / "run.json")
    state, status = runs.state(path)
    live = runs.read_json(path / "live.json", {}) if state in ("running", "unguarded") else {}
    loaded = runs.libraries(path)
    return {"id": path.name, "name": spec["name"], "state": state, "exit_code": status.get("exit_code"),
            "reason": status.get("reason"), "guard_action": status.get("guard_action"),
            "error": status.get("error"), "budget": spec["budget"], "footprint": live.get("footprint"),
            "peak": status.get("peak"), "created": spec["created"], "started": status.get("started"),
            "ended": status.get("ended"), "resumable": bool(spec.get("resumable")),
            "exclusive": bool(spec.get("exclusive")), "shared_gpu": status.get("shared_gpu"),
            "yields": len(status.get("stops", [])), "dir": str(path),
            "serve": {"model": spec["serve"]["model"], "url": spec["serve"]["url"]} if "serve" in spec else None,
            "outside_env": sorted({entry["module"] for entry in loaded if entry["inside_env"] is False}),
            "unreadable_libraries": any(entry["inside_env"] is None for entry in loaded)}


def _ps_row(record):
    import time
    from .config import format_size
    now = format_size(record["footprint"]) if record["footprint"] is not None else "-"
    peak = format_size(record["peak"]) if record["peak"] is not None else "-"
    started = record["started"]
    seconds = (record["ended"] or time.time()) - started if started else 0
    note = record["guard_action"] or record["reason"] or _last_line(record["error"] or "")
    if record["state"] == "running" and record["serve"]:
        note = record["serve"]["url"]
    if record["exit_code"] is not None:
        note = f"exit {record['exit_code']}" + (f"; {note}" if note else "")
    if record["yields"]:
        note += f"; yielded {record['yields']}x"
    if record.get("exclusive"):
        note += "; exclusive"
    if shared := record.get("shared_gpu"):
        parts = []
        if shared.get("runs"):
            count = len(shared["runs"])
            parts.append(f"{count} run" if count == 1 else f"{count} runs")
        if shared.get("outside"):
            parts.append(", ".join(entry["name"] for entry in shared["outside"]))
        if parts:
            note += f"; shared GPU ({', '.join(parts)})"
    if record["outside_env"]:
        note += f"; {', '.join(record['outside_env'])} loaded from outside the environment"
    if record["unreadable_libraries"]:
        note += "; libraries.jsonl has unreadable lines"
    note = note.lstrip("; ")
    return (f"{record['id']:<21} {record['state']:<8} {format_size(record['budget']):>7} {now:>7} {peak:>7} "
            f"{_duration(seconds):>7}  {record['name']}" + (f" / {note}" if note else ""))


def cmd_wait(args):
    """Wait until each run has ended. Stopping `wait` never touches the runs."""
    import json
    import time
    from . import runs
    try:
        host = cli.host_named(args.host)
        waiting = {} if host.ssh else {run_id: runs.find(host.root, run_id) for run_id in args.run_ids}
    except SystemExit as error:
        print(error, file=sys.stderr)
        return cli.USAGE
    if host.ssh:
        return cli.forward_reading(host, args, None if args.timeout is None else args.timeout + cli.REMOTE_MARGIN)
    deadline = None if args.timeout is None else time.monotonic() + args.timeout
    failed, shown = False, False
    while True:
        for run_id, path in list(waiting.items()):
            if runs.state(path)[0] in cli.LIVE:
                continue
            record = run_record(path)
            if not args.json and not shown:
                print(cli.PS_HEADER)
                shown = True
            print(json.dumps(record) if args.json else _ps_row(record), flush=True)
            failed |= (record["state"], record["exit_code"]) != ("exited", 0)
            del waiting[run_id]
        if not waiting:
            return 1 if failed else 0
        if deadline is not None and time.monotonic() >= deadline:
            print(f"Still active after {args.timeout:g} s: {' '.join(waiting)}", file=sys.stderr)
            return cli.TIMED_OUT
        time.sleep(0.15 if deadline is None else max(0, min(0.15, deadline - time.monotonic())))


def _disk_short(host):
    from . import macos
    from .config import format_size
    volume, floor = macos.swap_volume(), cli.disk_floor(host)
    try:
        free = macos.disk_free(volume)
    except OSError as error:
        return f"Cannot read free space on {volume}: {type(error).__name__}: {error}"
    if free >= floor:
        return None
    return (f"Disk short: {format_size(free)} free on {volume}, floor {format_size(floor)}. New jobs wait; "
            f"a running job is stopped only if it is filling the disk.")


def _duration(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{seconds:02d}s"


def cmd_logs(args):
    import time
    from . import runs
    host = cli.host_named(args.host)
    if host.ssh:
        return cli.forward(host, args).returncode
    path = runs.find(host.root, args.run_id)
    log = path / "log"
    position = 0
    while True:
        if log.exists():
            with open(log, "rb") as handle:
                handle.seek(position)
                chunk = handle.read()
                position += len(chunk)
                sys.stdout.buffer.write(chunk)
                sys.stdout.flush()
        if not args.follow or runs.state(path)[0] not in runs.ACTIVE:
            return
        time.sleep(0.5)


def cmd_stop(args):
    from . import runs
    host = cli.host_named(args.host)
    if host.ssh:
        return cli.forward(host, args).returncode
    path = runs.find(host.root, args.run_id)
    state, status = runs.state(path)
    if state == "unguarded":
        pid = status.get("job_pid")
        hint = f" Its job's process group is {pid}: kill -TERM -{pid}" if pid else ""
        raise SystemExit(f"{args.run_id} has no supervisor, so nothing can act on a stop request.{hint}")
    if state not in runs.ACTIVE:
        raise SystemExit(f"{args.run_id} is not active ({state})")
    (path / "stop").touch()
    print(f"stop requested for {args.run_id}")


def _plural(count, singular, plural=None):
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {word}"


def cmd_prune(args):
    import json
    from . import prune
    from .config import format_size
    try:
        seconds = prune.parse_duration(args.older_than)
    except ValueError as error:
        print(error, file=sys.stderr)
        return cli.USAGE
    host = cli.host_named(args.host)
    if host.ssh:
        note = ("runs there are not affected." if args.dry_run
                else "active runs there are not affected; partial pruning is safe to re-run.")
        return cli.forward_reading(host, args, note=note)
    report = prune.prune(host.root, seconds, dry_run=args.dry_run)
    if args.json:
        print(json.dumps(report.to_dict(older_than_text=args.older_than)))
        return 1 if report.errors else 0
    if args.dry_run:
        size = format_size(report.reclaimable_bytes)
        print(f"Dry run (older than {args.older_than}): would remove "
              f"{_plural(len(report.candidate_runs), 'run')} and "
              f"{_plural(len(report.candidate_work), 'work folder')} "
              f"({size}, {report.reclaimable_bytes} bytes reclaimable)")
    else:
        size = format_size(report.reclaimed_bytes)
        print(f"Removed {_plural(len(report.removed_runs), 'run')} and "
              f"{_plural(len(report.removed_work), 'work folder')} "
              f"({size}, {report.reclaimed_bytes} bytes reclaimed)")
    kept = report.kept
    parts = [
        _plural(kept.active_runs, "active run") if kept.active_runs else "",
        _plural(kept.newer_runs, "newer run") if kept.newer_runs else "",
        _plural(kept.unrecognized_runs, "unrecognized run") if kept.unrecognized_runs else "",
        _plural(kept.active_work, "active work folder") if kept.active_work else "",
        _plural(kept.newer_work, "newer work folder") if kept.newer_work else "",
        _plural(kept.unrecognized_work, "unrecognized work folder") if kept.unrecognized_work else "",
    ]
    parts = [part for part in parts if part]
    if parts:
        print(f"Kept: {', '.join(parts)}")
    if kept.work_fail_closed and kept.active_work:
        print("Work folders skipped: could not determine work-folder references for every active, kept or unrecognized run",
              file=sys.stderr)
    for error in report.errors:
        print(f"error: {error}", file=sys.stderr)
    return 1 if report.errors else 0


def cmd_train_forensics(args):
    import json
    from . import runs as runs_mod, train_forensics

    host = cli.host_named(args.host)
    if host.ssh:
        if args.html:
            raise SystemExit("--html writes a local file; fetch remote runs first or run without --host")
        return cli.forward_reading(host, args)
    try:
        result, analyses = train_forensics._audit_with_runs(
            args.runs, runs_root=runs_mod.runs_dir(host.root), metric=args.metric,
        )
    except (FileNotFoundError, ValueError) as error:
        print(error, file=sys.stderr)
        return cli.USAGE
    if args.html:
        from . import train_forensics_html
        out = train_forensics_html.write_html(args.html, result=result, analyses=analyses)
        print(f"Wrote training forensics HTML comparator to {out}", file=sys.stderr if args.json else sys.stdout)
    if args.json:
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    else:
        print(train_forensics.format_report(result).encode("utf-8", errors="replace").decode("utf-8"))
    return 0 if result["passed"] else 1
