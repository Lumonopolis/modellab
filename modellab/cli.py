"""modellab: run guarded jobs and manage environments on configured Macs."""

import os
import sys

USAGE = 2  # a mistake in the command, such as an unknown run: argparse's own status for one
TIMED_OUT = 124  # `wait --timeout` ran out, as timeout(1) exits
SSH_FAILED = 255  # ssh's own exit status when the connection fails or drops
REMOTE_MARGIN = 30  # seconds past `wait --timeout` for SSH to connect and the host to answer
MIN_BUDGET = 64 * 2**20
LIVE = ("queued", "running", "unguarded")  # states in which a run can still change
PS_HEADER = f"{'RUN':<21} {'STATE':<8} {'BUDGET':>7} {'NOW':>7} {'PEAK':>7} {'TIME':>7}  NAME / NOTE"

_TOP_HELP = """\
usage: modellab [-h]
                {run,serve,ps,wait,logs,stop,prune,train-forensics,env,models,fetch,gold,look,colour,report,forensics,scorer,label,host,guard} ...

modellab: run guarded jobs and manage environments on configured Macs.

positional arguments:
  {run,serve,ps,wait,logs,stop,prune,train-forensics,env,models,fetch,gold,look,colour,report,forensics,scorer,label,host,guard}
    run                 run a command as a guarded job
    serve               serve a pulled model on 127.0.0.1 as a guarded job
    ps                  list runs
    wait                wait until runs end; exit 0 only if each exited 0
    logs                print a run's output
    stop                stop a run (SIGTERM, then SIGKILL after a grace period)
    prune               remove old finished run folders and unused work folders
    train-forensics     audit and compare training runs for pathologies (NaN, plateau, overfit, throttling, RAM ceiling)
    env                 manage environments
    models              pin, pull and locate models
    fetch               copy a remote run's folder (log, status, out/) to this Mac
    gold                check, audit and freeze gold sets (docs/gold-sets.md)
    look                render a gold set, with outputs, as sheets an agent can see whole
    colour              how different pictures of the same framing look (CIEDE2000)
    report              an evaluation's items first, then its numbers (an Inspect AI log)
    forensics           audit eval logs for truncation traps, choice bias/collapse, and suspect gold labels
    scorer              check a model or agent scorer against human labels
    label               answer a gold set's questions in a page on this Mac
    host                prepare hosts
    guard               watch this Mac; stop a process outside ModelLab that runs it out of memory

options:
  -h, --help            show this help message and exit
"""


class _FastPsArgs:
    __slots__ = ("command", "host", "all", "json", "argv_given")

    def __init__(self, host, show_all, as_json, argv_given):
        self.command = "ps"
        self.host = host
        self.all = show_all
        self.json = as_json
        self.argv_given = argv_given


def _fast_ps(given):
    """Parse `modellab ps [--host H] [--all] [--json]` without importing argparse."""
    host, show_all, as_json = "local", False, False
    i = 1
    n = len(given)
    while i < n:
        arg = given[i]
        if arg == "--all":
            show_all = True
        elif arg == "--json":
            as_json = True
        elif arg == "--host":
            if i + 1 >= n or given[i + 1].startswith("-"):
                return None
            host = given[i + 1]
            i += 1
        elif arg.startswith("--host="):
            host = arg[7:]
        else:
            return None
        i += 1
    return _FastPsArgs(host, show_all, as_json, given)


class _FastGoldAuditArgs:
    __slots__ = ("command", "gold_command", "set", "against", "split_field", "label_field",
                 "key_fields", "shared_media_fields", "json", "argv_given")

    def __init__(self, target, against, split_field, label_field, key_fields, shared_media_fields, as_json, argv_given):
        self.command = "gold"
        self.gold_command = "audit"
        self.set = target
        self.against = against
        self.split_field = split_field
        self.label_field = label_field
        self.key_fields = key_fields
        self.shared_media_fields = shared_media_fields
        self.json = as_json
        self.argv_given = argv_given


def _fast_gold_audit(given):
    """Parse `modellab gold audit <set> [options]` without argparse."""
    target, against, key_fields, shared_media_fields = None, [], [], []
    split_field = label_field = None
    as_json = False
    i, n = 2, len(given)
    while i < n:
        arg = given[i]
        if arg == "--json":
            as_json = True
        elif arg in ("--against", "--split-field", "--label-field", "--key-fields", "--shared-media-fields"):
            if i + 1 >= n or given[i + 1].startswith("-"):
                return None
            val = given[i + 1]
            if arg == "--against":
                against.append(val)
            elif arg == "--split-field":
                split_field = val
            elif arg == "--label-field":
                label_field = val
            elif arg == "--key-fields":
                key_fields.append(val)
            else:
                shared_media_fields.append(val)
            i += 1
        elif arg.startswith("--against="):
            against.append(arg[10:])
        elif arg.startswith("--split-field="):
            split_field = arg[14:]
        elif arg.startswith("--label-field="):
            label_field = arg[14:]
        elif arg.startswith("--key-fields="):
            key_fields.append(arg[13:])
        elif arg.startswith("--shared-media-fields="):
            shared_media_fields.append(arg[22:])
        elif arg.startswith("-"):
            return None
        elif target is None:
            target = arg
        else:
            return None
        i += 1
    if target is None:
        return None
    return _FastGoldAuditArgs(target, against, split_field, label_field, key_fields, shared_media_fields, as_json, given)


def main(argv=None):
    given = list(sys.argv[1:] if argv is None else argv)
    if given in (["-h"], ["--help"]):
        sys.stdout.write(_TOP_HELP)
        return 0
    if given and given[0] == "ps":
        fast = _fast_ps(given)
        if fast is not None:
            return getattr(sys.modules[__name__], "cmd_ps")(fast) or 0
    if len(given) >= 3 and given[0] == "gold" and given[1] == "audit":
        fast = _fast_gold_audit(given)
        if fast is not None:
            return getattr(sys.modules[__name__], "cmd_gold_audit")(fast) or 0
    if (len(given) == 3 and given[0] == "_supervise"
            and not given[1].startswith("-") and given[2].isascii() and given[2].isdigit()):
        from . import supervisor
        return supervisor.main(given[1], int(given[2])) or 0

    import argparse
    import functools
    from . import cli_admin, cli_eval, cli_jobs

    Parser = functools.partial(argparse.ArgumentParser, allow_abbrev=False)  # "--hos" must not mean "--host"
    parser = Parser(prog="modellab", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, parser_class=Parser)

    cli_jobs.register(commands, Parser)
    cli_admin.register_env_models(commands, Parser)
    cli_eval.register(commands, Parser)
    cli_admin.register_host_guard(commands, Parser)

    args = parser.parse_args(given)
    args.argv_given = given
    return args.handler(args) or 0


def host_named(name):
    from . import config
    hosts = config.load()
    if name not in hosts:
        raise SystemExit(f"Unknown host {name!r}. Configured: {', '.join(hosts)} ({config.config_path()})")
    return hosts[name]


def local_host(name="local"):
    host = host_named(name)
    if host.ssh:
        raise SystemExit(f"Host {name!r} is remote; this command runs on this Mac only")
    return host


def forwarded(args):
    """The command as given, without its --host option (words after `--` are the job's own)."""
    given, kept, skip = args.argv_given, [], False
    for index, word in enumerate(given):
        if word == "--":
            return kept + given[index:]
        if skip:
            skip = False
        elif word == "--host":
            skip = True
        elif not word.startswith("--host="):
            kept.append(word)
    return kept


def forward(host, args, **kwargs):
    """Run the same command on a remote host."""
    from . import remote
    return remote.invoke(host, forwarded(args), **kwargs)


def forward_reading(host, args, timeout=None, note="runs there are not affected."):
    """Forward a read command and explain SSH failures or older remote ModelLab code."""
    import subprocess
    try:
        result = forward(host, args, stderr=subprocess.PIPE, text=True, errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as expired:
        sys.stderr.write((expired.stderr or b"").decode(errors="replace"))
        print(f"No answer from {host.name} within {timeout:g} s; {note}", file=sys.stderr)
        return TIMED_OUT
    sys.stderr.write(result.stderr)
    if result.returncode == SSH_FAILED:
        print(f"SSH to {host.name} failed or dropped; {note} Try the same command again.",
              file=sys.stderr)
    elif "invalid choice" in result.stderr or "unrecognized arguments" in result.stderr:
        print(f"{host.name} has ModelLab code from before this command; `modellab host init {host.name}` "
              "updates it.", file=sys.stderr)
    return result.returncode


def in_env(host, module, request, env=None):
    """Run a ModelLab module in an environment with one JSON request; return its last stdout line as JSON."""
    import json
    import subprocess
    from . import HOME
    env = env or host.env
    python = host.root / "envs" / env / "bin" / "python"
    if not python.exists():
        raise SystemExit(f"This command needs the {env!r} environment. Run: modellab env sync {env}")
    result = subprocess.run([python, "-m", module, json.dumps(request)], cwd=HOME, stdout=subprocess.PIPE,
                            text=True, env={**os.environ, "PYTHONPATH": str(HOME)})
    if result.returncode != 0:
        raise SystemExit(f"{module} failed (see above)")
    return json.loads(result.stdout.strip().splitlines()[-1])


def disk_floor(host):
    from . import macos
    return host.size("disk_floor", macos.total_memory())


_EXPORTS = {
    "cli_jobs": ("SERVERS", "cmd_run", "submit", "report_start", "cmd_serve", "free_port", "cmd_ps",
                 "run_record", "_ps_row", "cmd_wait", "cmd_logs", "cmd_stop", "cmd_prune", "cmd_train_forensics"),
    "cli_eval": ("cmd_gold_check", "cmd_gold_audit", "cmd_gold_freeze", "cmd_look", "cmd_report",
                 "cmd_scorer_check", "cmd_colour", "cmd_label"),
    "cli_admin": ("cmd_env_sync", "cmd_models_add", "cmd_models_pull", "cmd_models_path",
                  "cmd_models_list", "cmd_fetch", "cmd_host_init", "cmd_probe",
                  "cmd_record_pulled", "cmd_guard", "cmd_supervise"),
}


def __getattr__(name):
    import importlib
    for mod_name, names in _EXPORTS.items():
        if name in names:
            return getattr(importlib.import_module(f".{mod_name}", __package__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
