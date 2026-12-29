"""CLI subcommands for gold sets, visual sheets, evaluation reports, scorer checks and labelling."""

import os

from . import cli


def register(commands, Parser):
    gold_parser = commands.add_parser("gold", help="check, audit and freeze gold sets (docs/gold-sets.md)")
    gold_commands = gold_parser.add_subparsers(dest="gold_command", required=True, parser_class=Parser)
    gold_check = gold_commands.add_parser("check", help="report every problem in a gold set")
    gold_check.add_argument("set", help="a gold-set folder, or <folder>@<version>")
    gold_check.add_argument("--outputs", action="append", default=[], metavar="JSONL",
                            help="outputs joined to the items by id, checked with them")
    gold_check.set_defaults(handler=cmd_gold_check)
    gold_audit_p = gold_commands.add_parser(
        "audit", help="check split/cross-set leakage, duplicates, media integrity, and label skew; exit 1 on failure")
    gold_audit_p.add_argument("set", help="a gold-set folder, or <folder>@<version>")
    gold_audit_p.add_argument("--against", action="append", default=[], metavar="SET",
                              help="other gold-set folder or <folder>@<version> to check cross-set leakage against (repeatable)")
    gold_audit_p.add_argument("--split-field", help="item field naming each item's split (auto-detected if 'split' exists)")
    gold_audit_p.add_argument("--label-field", help="item field to include in the label-skew summary")
    gold_audit_p.add_argument("--key-fields", action="append", default=[], metavar="FIELD[,FIELD...]",
                              help="fields hashed for duplicate/leakage detection (default: declared task.toml pane fields)")
    gold_audit_p.add_argument("--shared-media-fields", action="append", default=[], metavar="FIELD[,FIELD...]",
                              help="media fields intentionally shared across splits (excluded from split_media_leakage)")
    gold_audit_p.add_argument("--json", action="store_true", help="print the audit report as JSON")
    gold_audit_p.set_defaults(handler=cmd_gold_audit)
    gold_freeze = gold_commands.add_parser("freeze", help="keep the set as it is now, as a version with its own id")
    gold_freeze.add_argument("set")
    gold_freeze.set_defaults(handler=cmd_gold_freeze)

    look = commands.add_parser("look", help="render a gold set, with outputs, as sheets an agent can see whole")
    look.add_argument("set", help="a gold-set folder, or <folder>@<version>")
    look.add_argument("--outputs", action="append", default=[], metavar="JSONL",
                      help="outputs joined to the items by id; their media paths are relative to the file")
    look.add_argument("--sample", type=int, default=24, help="how many items (default 24)")
    look.add_argument("--seed", type=int, help="for the random sample (default: a new one, recorded)")
    which = look.add_mutually_exclusive_group()
    which.add_argument("--lowest", metavar="FIELD", help="the items with the lowest number in FIELD")
    which.add_argument("--highest", metavar="FIELD", help="the items with the highest number in FIELD")
    look.add_argument("--size", default="1600x1600", help="sheet size in pixels (default 1600x1600)")
    look.add_argument("--to", help="a new folder for the sheets (default: ./look-<set>-<time>)")
    look.add_argument("--blind", action="store_true",
                      help="a judge's view: targets withheld, shuffled panes lettered per item, the key beside the folder")
    look.set_defaults(handler=cmd_look)

    colour = commands.add_parser("colour", help="how different pictures of the same framing look (CIEDE2000)")
    colour.add_argument("pictures", nargs="+", metavar="FIRST SECOND", help="pairs of pictures, compared in order")
    colour.add_argument("--json", action="store_true", help="one JSON report per pair")
    colour.set_defaults(handler=cmd_colour)

    report = commands.add_parser("report", help="an evaluation's items first, then its numbers (an Inspect AI log)")
    report.add_argument("log", help="an Inspect AI log (.eval)")
    report.add_argument("--set", required=True, help="the gold set its sample ids belong to")
    report.add_argument("--scorer", help="which scorer to report (default: the log's first)")
    report.add_argument("--sample", type=int, default=24, help="items per sheet set (default 24)")
    report.add_argument("--seed", type=int, help="for the sample and the intervals (default: a new one, recorded)")
    report.add_argument("--to", help="a new folder (default: ./report-<log>)")
    report.set_defaults(handler=cmd_report)

    forensics_p = commands.add_parser(
        "forensics", help="audit eval logs for truncation traps, choice bias/collapse, and suspect gold labels")
    forensics_p.add_argument("logs", nargs="+", metavar="LOG", help="Inspect AI .eval, .json, or .jsonl eval log(s)")
    forensics_p.add_argument("--scorer", help="which scorer to inspect (default: each log's first)")
    forensics_p.add_argument("--set", dest="gold_set", help="optional gold set to enrich suspect item inputs")
    forensics_p.add_argument("--top", type=int, default=20, help="max suspect ground-truth items to show (default 20)")
    forensics_p.add_argument("--compare", action="store_true", help="run differential comparison (McNemar, universal failures, counterfactual flips, format penalties)")
    forensics_p.add_argument("--html", metavar="PATH", help="write a self-contained interactive HTML forensic workbench to PATH")
    forensics_p.add_argument("--json", action="store_true", help="print the forensics report as JSON")
    forensics_p.set_defaults(handler=cmd_forensics)

    scorer_parser = commands.add_parser("scorer", help="check a model or agent scorer against human labels")
    scorer_commands = scorer_parser.add_subparsers(dest="scorer_command", required=True, parser_class=Parser)
    scorer_check = scorer_commands.add_parser(
        "check", help="measure scorer agreement with people and render a disagreements/ sheet; exit 1 if trivial")
    scorer_check.add_argument("source", help="scorer outputs (.jsonl) or an Inspect AI log (.eval)")
    scorer_check.add_argument("--set", required=True, help="gold-set folder, or <folder>@<version>")
    scorer_check.add_argument("--human", required=True,
                              help="human target: task.toml question id (or id:pane) in labels.jsonl, "
                                   "or items.jsonl field (prefix with labels: or item: if ambiguous)")
    scorer_check.add_argument("--field", help="JSONL source: column holding the scorer's prediction or score")
    scorer_check.add_argument("--reason-field", help="JSONL source: column holding the scorer's explanation")
    scorer_check.add_argument("--prob-field",
                              help="JSONL source: column holding predicted confidence in the scorer's chosen label in [0, 1] for ECE/Brier calibration")
    scorer_check.add_argument("--scorer", help=".eval source: which scorer to check (default: the log's first)")
    scorer_check.add_argument("--use", choices=("auto", "score", "answer"), default="auto",
                              help=".eval source: compare the scorer's numeric score or parsed answer (default: auto)")
    scorer_check.add_argument("--kind", choices=("auto", "categorical", "ordinal"), default="auto",
                              help="agreement mode: categorical (kappa/accuracy) or ordinal (Spearman/Kendall)")
    scorer_check.add_argument("--labeller", help="labels.jsonl source: compare against one labeller only")
    scorer_check.add_argument("--slice-by", action="append", default=[], metavar="FIELD",
                              help="items.jsonl metadata field to run stratified subgroup checks on (repeatable)")
    scorer_check.add_argument("--swap", metavar="SOURCE",
                              help="pairwise A/B check: second scorer outputs (.jsonl or .eval) with A/B order swapped")
    scorer_check.add_argument("--swap-mode", choices=("auto", "position", "canonical"), default="auto",
                              help="how --swap labels map to forward order (default: auto-detect A/B, 1/2, left/right, first/second)")
    scorer_check.add_argument("--max-flip-rate", type=float, default=0.20,
                              help="maximum allowed order-swap flip rate before failing closed (default: 0.20)")
    scorer_check.add_argument("--min-class-recall", type=float,
                              help="fail closed if any human class with >=5 items has recall below this threshold (default: fail on 0.0 collapse)")
    scorer_check.add_argument("--max-ece", type=float,
                              help="fail closed if calibration ECE exceeds this threshold")
    scorer_check.add_argument("--allow-subset", action="store_true",
                              help="allow checking a subset of human-labeled items instead of requiring >=90%% coverage of all human labels")
    scorer_check.add_argument("--sample", type=int, default=24, help="items per sheet set (default 24)")
    scorer_check.add_argument("--seed", type=int, help="for the sample and bootstrap intervals (default: new, recorded)")
    scorer_check.add_argument("--to", help="a new folder (default: ./scorer-check-<source>)")
    scorer_check.add_argument("--json", action="store_true", help="print verdict.json to standard output")
    scorer_check.set_defaults(handler=cmd_scorer_check)

    label = commands.add_parser("label", help="answer a gold set's questions in a page on this Mac")
    label.add_argument("set", help="a gold-set folder (answers go to its labels.jsonl)")
    label.add_argument("--labeller", default=os.environ.get("USER", "me"), help="who is answering (default: $USER)")
    label.add_argument("--port", type=int, default=0, help="default: a free port")
    label.add_argument("--prefix", default="", metavar="PATH",
                       help="serve under a URL path prefix, e.g. /feedback (default: /)")
    label.add_argument("--allow-host", action="append", default=[], metavar="HOST",
                       help="also accept this HTTP Host header behind a local reverse proxy or tunnel (repeatable)")
    label.add_argument("--no-open", action="store_true", help="print the address without opening a browser")
    label.set_defaults(handler=cmd_label)


def cmd_gold_check(args):
    from . import gold
    problems = gold.check(args.set, args.outputs)
    for problem in problems:
        print(problem)
    if problems:
        return 1
    print(f"{args.set}: no problems")


def cmd_gold_audit(args):
    import json
    from . import gold_audit
    result = gold_audit.audit(
        args.set, against=args.against, split_field=args.split_field, label_field=args.label_field,
        key_fields=args.key_fields, shared_media_fields=args.shared_media_fields,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    else:
        print(gold_audit.format_report(result))
    return 0 if result["passed"] else 1


def cmd_gold_freeze(args):
    from . import gold
    try:
        version = gold.freeze(args.set)
    except gold.Invalid as error:
        raise SystemExit(f"Not frozen: {error}")
    print(f"{args.set}@{version}")


def cmd_look(args):
    import random
    import time
    from pathlib import Path
    try:
        width, height = (int(side) for side in args.size.lower().split("x"))
    except ValueError:
        raise SystemExit(f"--size {args.size!r}: give WIDTHxHEIGHT, e.g. 1600x1600")
    if min(width, height) < 400 or args.sample < 1:
        raise SystemExit("--size needs at least 400 px a side, and --sample at least 1")
    folder, _, version = args.set.partition("@")
    to = Path(args.to or f"look-{Path(folder).name}-{time.strftime('%Y%m%d-%H%M%S')}").resolve()
    if to.exists():
        raise SystemExit(f"{to} exists; give a new folder with --to")
    request = {"set": str(Path(folder).resolve()) + (f"@{version}" if version else ""),
               "outputs": [str(Path(path).resolve()) for path in args.outputs], "sample": args.sample,
               "seed": args.seed if args.seed is not None else random.randrange(2**31), "lowest": args.lowest,
               "highest": args.highest, "size": [width, height], "to": str(to), "blind": args.blind}
    result = cli.in_env(cli.local_host(), "modellab.look", request)
    print(f"{result['items']} items in {result['to']}: {', '.join(result['sheets']) or 'no image panes'}; sheets.md")
    if "key" in result:
        print(f"Key (keep it from the judge): {result['key']}")


def cmd_report(args):
    import random
    import shutil
    from pathlib import Path
    from . import gold, report
    log_path = Path(args.log).resolve()
    to = Path(args.to or f"report-{log_path.stem}").resolve()
    if to.exists():
        raise SystemExit(f"{to} exists; give a new folder with --to")
    if args.sample < 1:
        raise SystemExit("--sample needs at least 1")
    folder, files = gold.open_set(args.set)
    known = {item["id"]: item for item in gold.read_items(files / "items.jsonl")}
    if clash := sorted({field for item in known.values() for field in item} & set(report.FIELDS)):
        raise SystemExit(f"The gold set has fields {clash}, which the report's outputs would replace")
    host = cli.local_host()
    log = cli.in_env(host, "modellab.inspect_log", {"log": str(log_path)}, env="eval")
    if not log["rows"]:
        raise SystemExit(f"{log_path} holds no items (was it saved with --no-log-samples?)")
    if unknown := sorted({row["id"] for row in log["rows"]} - set(known)):
        raise SystemExit(f"{len(unknown)} items of the log are not in {args.set}, e.g. {unknown[:5]}. "
                         "Give each Sample the gold set's item id (Sample(id=...)).")
    scorer = args.scorer or next(iter(log["scorers"]), None)
    if scorer is None:
        raise SystemExit(f"{log_path} has no scores to report")
    items, events = report.per_item(log["rows"], scorer)
    summary = report.scoring_summary(events)
    if not items:
        raise SystemExit(f"No item of {log_path} has a finite score; {summary}")
    seed = args.seed if args.seed is not None else random.randrange(2**31)
    figures = report.numbers(items, seed)
    recorded = str(folder.resolve()) + (f"@{files.name}" if files != folder else "")
    shown = min(args.sample, len(items))
    sheets = [("sample", {}, f"a random sample of {shown} of the {len(items)} items scored"),
              ("lowest", {"lowest": "eval_score"}, f"the {shown} items that scored lowest, misses first")]
    partial = to.with_name(f".{to.name}.partial-{os.getpid()}")
    partial.mkdir(parents=True)
    try:
        outputs = report.outputs(partial / "outputs.jsonl", items)
        common = {"set": recorded, "outputs": [str(outputs)], "ids": [item["id"] for item in items],
                  "sample": args.sample, "seed": seed, "lowest": None, "highest": None, "size": [1600, 1600],
                  "blind": False}
        for name, extra, _ in sheets:
            cli.in_env(host, "modellab.look", {**common, **extra, "to": str(partial / name)})
        report.write(partial, {**log, "path": str(log_path), "set": recorded}, scorer, figures, events,
                     [(name, how) for name, _, how in sheets])
        os.replace(partial, to)
        for index in to.glob("*/sheets.md"):
            index.write_text(index.read_text().replace(str(partial), str(to)))
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    verdict = {True: "better than trivial", False: "NO BETTER THAN TRIVIAL",
               None: "no constant-answer baseline"}[figures["better_than_trivial"]]
    print(f"{to / 'report.md'}: {figures['result']:.3f} over {figures['n']} items, {verdict}"
          + (f"; {summary}" if summary else ""))


def _load_scorer_source(host, source_path, args, hinted_kind, *, is_swap=False, human_vocab=None, human_labels=None, forced_scorer=None):
    from . import scorer_check
    if not source_path.is_file():
        raise SystemExit(f"Scorer source file not found: {source_path}")
    if source_path.suffix.lower() == ".eval":
        if not is_swap and (args.field or args.reason_field or args.prob_field):
            raise SystemExit("--field, --reason-field, and --prob-field apply to JSONL scorer files, not .eval logs")
        log = cli.in_env(host, "modellab.inspect_log", {"log": str(source_path)}, env="eval")
        log["path"] = str(source_path)
        scores, scorer_source, score_events = scorer_check.load_eval_scores(
            log, scorer=forced_scorer if forced_scorer is not None else args.scorer, use=args.use,
            hinted_kind=hinted_kind if args.kind == "auto" else args.kind,
            human_vocab=human_vocab, human_labels=human_labels)
        epoch_totals = {}
        for row in log.get("rows", []):
            iid = str(row["id"])
            epoch_totals[iid] = epoch_totals.get(iid, 0) + 1
        eval_scorer_name = scorer_source.split(":", 1)[1].rsplit(" (", 1)[0] if ":" in scorer_source else None
        return scores, {}, scorer_source, score_events, epoch_totals, eval_scorer_name
    if not is_swap and (args.scorer or args.use != "auto"):
        raise SystemExit("--scorer and --use apply to Inspect AI .eval logs, not JSONL files")
    if not is_swap and args.prob_field is not None:
        scores, probs, scorer_source, score_events = scorer_check.load_jsonl_scores(
            source_path, field=args.field, reason_field=args.reason_field, prob_field=args.prob_field)
        return scores, probs, scorer_source, score_events, None, None
    ignore = (args.prob_field,) if args.prob_field else ()
    scores, scorer_source, score_events = scorer_check.load_jsonl_scores(
        source_path, field=args.field, reason_field=args.reason_field, ignore_fields=ignore)
    return scores, {}, scorer_source, score_events, None, None


def cmd_scorer_check(args):
    import json
    import random
    import shutil
    from pathlib import Path
    from . import gold, scorer_check

    source_path = Path(args.source).resolve()
    if args.swap is not None and not str(args.swap).strip():
        raise SystemExit("--swap path cannot be empty")
    to = Path(args.to or f"scorer-check-{source_path.stem}").resolve()
    if to.exists():
        raise SystemExit(f"{to} exists; give a new folder with --to")
    if args.sample < 1:
        raise SystemExit("--sample needs at least 1")
    try:
        from . import gold_audit
        folder, files = gold.open_set(args.set)
        files_res = files.resolve()
        folder_res = folder.resolve()
        is_version_dir = files_res == folder_res and files_res.parent.name == "versions"
        is_frozen = (files_res != folder_res) or (files / "manifest.json").is_file() or is_version_dir
        if is_frozen:
            loaded = gold_audit._load_set(args.set, {})
            integrity_kinds = {
                "invalid_set", "corrupt_manifest", "missing_media", "corrupt_media",
                "invalid_task", "missing_items", "malformed_item", "duplicate_id",
            }
            bad = [f for f in loaded["failures"] if f["kind"] in integrity_kinds]
            if bad:
                raise SystemExit(f"Frozen gold set {args.set} failed integrity verification: {bad[0]['detail']}")
            task = loaded["task"]
            gold_items = [rec["item"] for rec in loaded["records"]]
        else:
            task = gold.load_task(files)
            scanned, scan_fails = gold_audit._scan_items(files / "items.jsonl")
            if scan_fails:
                raise SystemExit(f"Invalid gold set {args.set}: {scan_fails[0]['detail']}")
            gold_items = [item for _, item in scanned]
        known = {item["id"]: item for item in gold_items}
        reserved = set(scorer_check.FIELDS)
        if args.swap:
            reserved |= set(scorer_check.SWAP_FIELDS)
        if args.prob_field:
            reserved.add(scorer_check.PROB_FIELD)
        if clash := sorted({field for item in known.values() for field in item} & reserved):
            raise SystemExit(f"The gold set has fields {clash}, which the scorer check's outputs would replace")

        humans, human_source, hinted_kind, human_events = scorer_check.load_human_labels(
            files, task, gold_items, args.human, labeller=args.labeller, requested_kind=args.kind)
    except (gold.Invalid, FileNotFoundError, UnicodeDecodeError, TypeError, AttributeError, ValueError, RecursionError, OSError) as error:
        raise SystemExit(f"Invalid gold set {args.set}: {error}")

    host = cli.local_host()
    human_vocab = set(humans.values())
    scores, probs, scorer_source, score_events, epoch_totals, primary_eval_scorer = _load_scorer_source(
        host, source_path, args, hinted_kind, is_swap=False, human_vocab=human_vocab, human_labels=humans)
    scored_or_noted = set(scores) | {event["id"] for event in score_events}
    if unknown := sorted(scored_or_noted - set(known)):
        raise SystemExit(f"{len(unknown)} items in {source_path.name} are not in {args.set}, e.g. {unknown[:5]}.")

    swap_scores = None
    swap_source = None
    swap_events = []
    swap_epoch_totals = None
    raw_swap_events = []
    if args.swap:
        swap_path = Path(args.swap).resolve()
        if swap_path.exists() and source_path.exists() and os.path.samefile(source_path, swap_path):
            raise SystemExit("--swap must point to a different scorer file from the primary source")
        swap_forced = primary_eval_scorer if (args.scorer is None and primary_eval_scorer is not None and swap_path.suffix.lower() == ".eval") else None
        swap_scores, _, swap_source, raw_swap_events, swap_epoch_totals, _ = _load_scorer_source(
            host, swap_path, args, hinted_kind, is_swap=True, human_vocab=human_vocab, human_labels=humans, forced_scorer=swap_forced)
        swap_events = [{**event, "source": "swap"} for event in raw_swap_events]
        swap_ids = set(swap_scores) | {event["id"] for event in swap_events}
        if unknown_swap := sorted(swap_ids - set(known)):
            raise SystemExit(f"{len(unknown_swap)} items in {swap_path.name} are not in {args.set}, e.g. {unknown_swap[:5]}.")

    score_event_ids = {event["id"] for event in score_events}
    matched, match_events = [], []
    for item in gold_items:
        item_id = item["id"]
        if item_id not in humans:
            continue
        if item_id not in scores:
            if item_id not in score_event_ids:
                match_events.append({"id": item_id, "status": "missing_scorer"})
            continue
        value, reason = scores[item_id]
        entry = {"id": item_id, "human": humans[item_id], "scorer": value, "reason": reason}
        if item_id in probs:
            entry["prob"] = probs[item_id]
        matched.append(entry)

    failed_human_ids = {
        event["id"] for event in score_events
        if event["id"] in humans and event["id"] not in scores
    }
    invalid_human_count = sum(1 for ev in human_events if ev["status"] == "invalid_human")
    human_tie_count = sum(1 for ev in human_events if ev["status"] == "human_tie")
    missing_human_count = sum(1 for ev in human_events if ev["status"] == "missing_human")
    attempted_ids = ({m["id"] for m in matched} | failed_human_ids) if args.allow_subset else set(humans)
    attempted_count = len(attempted_ids)
    if not matched and (invalid_human_count > 0 or human_tie_count > 0):
        raise SystemExit(
            f"No usable matched items (invalid human labels: {invalid_human_count}, human ties: {human_tie_count})"
        )
    epoch_coverage = None
    if epoch_totals is not None and matched:
        ep_ids = attempted_ids if attempted_ids else {m["id"] for m in matched}
        total_ep = sum(epoch_totals.get(iid, 0) for iid in ep_ids)
        failed_ep = sum(1 for ev in score_events if ev["id"] in ep_ids and "epoch" in ev)
        if total_ep > len(ep_ids):
            epoch_coverage = (max(0, total_ep - failed_ep), total_ep)
    swap_epoch_coverage = None
    if swap_epoch_totals is not None and swap_scores is not None and matched:
        matched_ids = {m["id"] for m in matched}
        sw_ep_ids = {iid for iid in matched_ids if swap_epoch_totals.get(iid, 0) > 0}
        total_sw_ep = sum(swap_epoch_totals.get(iid, 0) for iid in sw_ep_ids)
        failed_sw_ep = sum(1 for ev in raw_swap_events if ev["id"] in sw_ep_ids and "epoch" in ev)
        if total_sw_ep > len(sw_ep_ids):
            swap_epoch_coverage = (max(0, total_sw_ep - failed_sw_ep), total_sw_ep)

    seed = args.seed if args.seed is not None else random.randrange(2**31)
    evaluated, summary = scorer_check.evaluate(
        matched, kind=args.kind, hinted_kind=hinted_kind, seed=seed,
        min_class_recall=args.min_class_recall, max_ece=args.max_ece,
        slices_spec=args.slice_by, items_by_id=known,
        swap_scores=swap_scores, swap_mode=args.swap_mode, max_flip_rate=args.max_flip_rate,
        attempted_count=attempted_count, attempted_ids=attempted_ids, allow_subset=args.allow_subset,
        total_human_count=len(humans), prob_requested=args.prob_field is not None,
        epoch_coverage=epoch_coverage, swap_epoch_coverage=swap_epoch_coverage,
        all_human_ids=set(humans), all_human_labels=humans, invalid_human_count=invalid_human_count,
        human_tie_count=human_tie_count, missing_human_count=missing_human_count,
    )
    all_events = [*human_events, *score_events, *swap_events, *match_events]
    recorded = str(folder.resolve()) + (f"@{files.name}" if files != folder else "")
    disagreed_ids = [item["id"] for item in evaluated if item.get("sheet_disagreement", item["disagreement"]) > 0]
    sheets = []
    if disagreed_ids:
        shown_d = min(args.sample, len(disagreed_ids))
        label_what = "disagreed with people or flipped on swap" if args.swap else "disagreed with people"
        sheets.append(("disagreements", {"ids": disagreed_ids, "highest": "scorer_disagreement"},
                       f"{shown_d} of the {len(disagreed_ids)} items where the scorer {label_what}, worst first"))
    shown_s = min(args.sample, len(evaluated))
    sheets.append(("sample", {"ids": [item["id"] for item in evaluated]},
                   f"a random sample of {shown_s} of the {len(evaluated)} compared items"))

    partial = to.with_name(f".{to.name}.partial-{os.getpid()}")
    partial.mkdir(parents=True)
    try:
        out_path = scorer_check.outputs(partial / "outputs.jsonl", evaluated)
        captions = [["human_label", "human"], ["scorer_value", "scorer"]]
        if args.swap:
            captions.append(["swap_value", "swap"])
        common = {"set": recorded, "outputs": [str(out_path)], "sample": args.sample, "seed": seed,
                  "lowest": None, "highest": None, "size": [1600, 1600], "blind": False,
                  "caption_fields": captions}
        sheet_meta = []
        for name, extra, how in sheets:
            rendered = cli.in_env(host, "modellab.look", {**common, **extra, "to": str(partial / name)})
            sheet_meta.append((name, how, bool(rendered.get("sheets"))))
        verdict = scorer_check.write(
            partial,
            {"set": recorded, "human_source": human_source, "scorer_source": scorer_source, "swap_source": swap_source},
            summary, all_events, sheet_meta,
        )
        for index in partial.glob("*/sheets.md"):
            index.write_text(index.read_text().replace(str(partial), str(to)))
        os.replace(partial, to)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise

    if args.json:
        print(json.dumps(verdict, allow_nan=False))
    else:
        status_text = ("PASS (better than trivial)" if verdict["passed"]
                       else ("SCORER FAILED (no better than trivial)" if not verdict["better_than_trivial"]
                             else "SCORER FAILED (diagnostic gate failed)"))
        metrics = verdict["metrics"]
        headline = (f"agreement {metrics['agreement']:.3f}, kappa {metrics['cohen_kappa']:.3f}, alpha {metrics['krippendorff_alpha']:.3f}"
                    if verdict["kind"] == "categorical"
                    else f"Spearman {metrics['spearman']:.3f}, Kendall {metrics['kendall_tau_b']:.3f}, wkappa {metrics['weighted_kappa']:.3f}")
        unchecked_tail = f" [{len(verdict['unchecked'])} unchecked — see report.md]" if verdict.get("unchecked") else ""
        print(f"{to / 'report.md'}: {headline} over {verdict['n']} items ({verdict['disagreements']} disagreements), "
              f"{status_text}{unchecked_tail}")
    return 0 if verdict["passed"] else 1


def cmd_colour(args):
    import json
    from pathlib import Path
    if len(args.pictures) % 2:
        raise SystemExit("Give pictures in pairs: FIRST SECOND [FIRST SECOND ...]")
    pictures = [str(Path(path).resolve()) for path in args.pictures]
    reports = cli.in_env(cli.local_host(), "modellab.colour", {"pairs": [pictures[i:i + 2] for i in range(0, len(pictures), 2)]})
    for report in reports:
        if args.json:
            print(json.dumps(report))
        elif "error" in report:
            print(f"{report['first']} / {report['second']}: {report['error']}")
        else:
            print(f"{report['first']} / {report['second']}: CIEDE2000 mean {report['mean']:.2f}, "
                  f"95th percentile {report['p95']:.2f} (CIE76 mean {report['cie76_mean']:.2f})")
    return 1 if any("error" in report for report in reports) else 0


def cmd_label(args):
    import subprocess
    from . import gold, label
    if "@" in args.set:
        raise SystemExit("A frozen version does not change; label the set's folder, then freeze it again")
    if not gold.ID.fullmatch(args.labeller):
        raise SystemExit(f"--labeller {args.labeller!r}: use letters, digits, '_', '.' or '-'")
    try:
        prefix = label.normalize_prefix(args.prefix)
        allow_hosts = tuple(dict.fromkeys(label.normalize_host(host) for host in args.allow_host))
    except ValueError as error:
        raise SystemExit(str(error))

    def ready(url):
        extra = f" (also allowing Host: {', '.join(allow_hosts)})" if allow_hosts else ""
        print(f"Labelling {args.set} as {args.labeller} at {url}{extra} (Ctrl-C to stop)", flush=True)
        if not args.no_open:
            subprocess.run(["open", url], check=False)
    try:
        label.serve(args.set, args.labeller, args.port, ready, prefix=prefix, allow_hosts=allow_hosts)
    except gold.Invalid as error:
        raise SystemExit(f"Cannot label {args.set}: {error}")
    except KeyboardInterrupt:
        print("stopped")


def cmd_forensics(args):
    import json
    import sys
    from . import forensics
    if args.top < 1:
        raise SystemExit("--top needs at least 1")
    if args.html:
        from . import forensics_html
        result, runs, items_by_id, gold_dir, html_meta = forensics._audit_with_runs(
            args.logs, scorer=args.scorer, gold_set=args.gold_set, top=args.top, compare=args.compare, collect_html=True
        )
        out_path = forensics_html.write_html(
            args.html, result=result, runs=runs, items_by_id=items_by_id, gold_dir=gold_dir, html_meta=html_meta
        )
    else:
        result = forensics.audit(args.logs, scorer=args.scorer, gold_set=args.gold_set, top=args.top, compare=args.compare)
        out_path = None
    if args.json:
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
        if out_path is not None:
            print(f"Wrote forensic HTML workbench to {out_path}", file=sys.stderr)
    else:
        print(forensics.format_report(result).encode("utf-8", errors="replace").decode("utf-8"))
        if out_path is not None:
            print(f"\nHTML workbench: {out_path}")
    return 0 if result["passed"] else 1
