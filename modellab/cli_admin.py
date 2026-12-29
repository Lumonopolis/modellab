"""CLI subcommands for environments, models, remote fetch, host setup, machine guard and internals."""

import sys

from . import cli


def register_env_models(commands, Parser):
    env_parser = commands.add_parser("env", help="manage environments")
    env_commands = env_parser.add_subparsers(dest="env_command", required=True, parser_class=Parser)
    sync = env_commands.add_parser("sync", help="install an environment's lock on a host")
    sync.add_argument("name", nargs="?", default="mlx")
    sync.add_argument("--host", default="local")
    sync.set_defaults(handler=cmd_env_sync)

    models_parser = commands.add_parser("models", help="pin, pull and locate models")
    model_commands = models_parser.add_subparsers(dest="models_command", required=True, parser_class=Parser)
    add = model_commands.add_parser("add", help="pin a Hub model to one commit: REPO[@REVISION]")
    add.add_argument("spec")
    add.add_argument("--alias")
    add.add_argument("--replace", action="store_true", help="repoint an existing alias")
    pull = model_commands.add_parser("pull", help="download and verify models (default: all)")
    pull.add_argument("aliases", nargs="*")
    where = model_commands.add_parser("path", help="print a pulled model's folder")
    where.add_argument("alias")
    listing = model_commands.add_parser("list", help="list pinned models and whether they are pulled")
    add.set_defaults(handler=cmd_models_add)
    for parser_, handler in ((pull, cmd_models_pull), (where, cmd_models_path), (listing, cmd_models_list)):
        parser_.add_argument("--host", default="local")
        parser_.set_defaults(handler=handler)

    fetch = commands.add_parser("fetch", help="copy a remote run's folder (log, status, out/) to this Mac")
    fetch.add_argument("run_id")
    fetch.add_argument("--host", required=True)
    fetch.add_argument("--to", help="destination folder (default: <local root>/fetched/<host>/<run-id>)")
    fetch.set_defaults(handler=cmd_fetch)


def register_host_guard(commands, Parser):
    host_parser = commands.add_parser("host", help="prepare hosts")
    host_commands = host_parser.add_subparsers(dest="host_command", required=True, parser_class=Parser)
    init = host_commands.add_parser("init", help="set up ModelLab on a host and report what the host allows")
    init.add_argument("name")
    init.set_defaults(handler=cmd_host_init)

    machine_guard = commands.add_parser(
        "guard", help="watch this Mac; stop a process outside ModelLab that runs it out of memory")
    machine_guard.add_argument("--host", default="local")
    machine_guard.add_argument("--dry-run", action="store_true", help="log what it would stop; stop nothing")
    service = machine_guard.add_mutually_exclusive_group()
    service.add_argument("--install", action="store_true",
                         help="run it as a launchd agent: now, from each login, and again if it ends")
    service.add_argument("--uninstall", action="store_true", help="stop and remove that agent")
    machine_guard.set_defaults(handler=cmd_guard)

    probe_parser = commands.add_parser("_probe")
    probe_parser.set_defaults(handler=cmd_probe)
    record = commands.add_parser("_record-pulled")
    record.add_argument("alias")
    record.add_argument("path")
    record.add_argument("how")
    record.set_defaults(handler=cmd_record_pulled)

    supervise = commands.add_parser("_supervise")
    supervise.add_argument("path")
    supervise.add_argument("lock", type=int)
    supervise.set_defaults(handler=cmd_supervise)


def cmd_env_sync(args):
    from . import env, remote
    host = cli.host_named(args.host)
    if host.ssh:
        return remote.env_sync(host, cli.local_host(), args.name)
    print(env.sync(host, args.name))


def cmd_models_add(args):
    from . import models
    alias, entry, old = models.add(cli.local_host(), args.spec, args.alias, args.replace)
    was = f" (was {old['repo']}@{old['revision'][:10]})" if old and old != entry else ""
    print(f"{alias}: {entry['repo']}@{entry['revision']} ({entry['kind']}, {entry['quantization']}){was}")


def cmd_models_pull(args):
    from . import models, remote
    host = cli.host_named(args.host)
    aliases = args.aliases or list(models.load())
    if not aliases:
        raise SystemExit("No models pinned yet. Pin one with: modellab models add <org/name>")
    if host.ssh:
        for alias, target in remote.models_pull(host, cli.local_host(), aliases).items():
            print(f"{alias}: {target} on {host.name}")
        return
    for alias in aliases:
        result = models.pull(host, alias)
        print(f"{alias}: {result['checked']} files verified in {result['path']}")


def cmd_models_path(args):
    from . import models, remote
    host = cli.host_named(args.host)
    if host.ssh:
        remote.push_lock(host)
        return cli.forward(host, args).returncode
    folder = models.path(host, args.alias)
    if folder is None:
        raise SystemExit(f"{args.alias} is not pulled. Run: modellab models pull {args.alias}")
    print(folder)


def cmd_models_list(args):
    from . import models, remote
    host = cli.host_named(args.host)
    if host.ssh:
        remote.push_lock(host)
        return cli.forward(host, args).returncode
    pinned = models.load()
    if not pinned:
        print(f"No models pinned in {models.lock_path()}. Pin one with: modellab models add <org/name>")
    for alias, entry in pinned.items():
        pulled = "pulled" if models.path(host, alias) else "not pulled"
        print(f"{alias:<24} {entry['repo']}@{entry['revision'][:10]}  {entry['kind']}, "
              f"{entry['quantization']}  [{pulled}]")


def cmd_fetch(args):
    import json
    import re
    from . import remote, runs
    if not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{4}", args.run_id):
        raise SystemExit(f"Not a run id: {args.run_id!r}")
    host = cli.host_named(args.host)
    if not host.ssh:
        raise SystemExit(f"{args.run_id} is on this Mac already: {runs.find(host.root, args.run_id)}")
    folder = remote.fetch(host, args.run_id, args.to or cli.local_host().root / "fetched" / args.host / args.run_id)
    print(folder)
    out = folder / "out"
    if not out.is_dir() or not any(out.iterdir()):
        cwd = json.loads((folder / "run.json").read_text()).get("cwd")
        print(f"out/ is empty: the job wrote no results to $MODELLAB_RUN_DIR/out, which is all fetch copies. "
              f"Anything it wrote elsewhere is still on {args.host}, such as in its working folder {cwd}.", file=sys.stderr)


def cmd_host_init(args):
    from . import probe, remote
    host = cli.host_named(args.name)
    report = remote.init(host, cli.local_host()) if host.ssh else probe.run(host.root, cli.disk_floor(host))
    for check, result in report.items():
        print(f"{'ok ' if result['ok'] else 'NO '} {check}: {result['detail']}")
    if not all(result["ok"] for result in report.values()):
        return 1


def cmd_probe(args):
    import json
    from . import probe
    host = cli.local_host()
    print(json.dumps(probe.run(host.root, cli.disk_floor(host))))


def cmd_record_pulled(args):
    from . import models
    models.record(cli.local_host(), args.alias, args.path, args.how)


def cmd_guard(args):
    from . import machine
    host = cli.local_host(args.host)
    if args.uninstall:
        return machine.uninstall()
    if args.install:
        return machine.install(host, args.dry_run)
    try:
        machine.MachineGuard(host, args.dry_run).run()
    except KeyboardInterrupt:
        return 130


def cmd_supervise(args):
    from . import supervisor
    supervisor.main(args.path, args.lock)
