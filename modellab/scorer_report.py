"""Output writers (outputs.jsonl, verdict.json, report.md) for `modellab scorer check`."""

import collections
import datetime
from fractions import Fraction
import json
from pathlib import Path

from . import report
from .scorer_loaders import FEW, PROB_FIELD, _fmt_threshold_pair


def outputs(path, items):
    """Write outputs.jsonl for `modellab look`."""
    path = Path(path)
    lines = []
    for item in items:
        row = {
            "id": item["id"],
            "human_label": float(item["human"]) if isinstance(item["human"], Fraction) else item["human"],
            "scorer_value": float(item["scorer"]) if isinstance(item["scorer"], Fraction) else item["scorer"],
            "scorer_disagreement": item.get("sheet_disagreement", item["disagreement"]),
        }
        if item.get("reason") is not None:
            row["scorer_reason"] = item["reason"]
        if item.get("prob") is not None:
            row[PROB_FIELD] = item["prob"]
        if "swap_value" in item:
            row["swap_value"] = item["swap_value"]
            row["order_flip"] = item["order_flip"]
        lines.append(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    path.write_text("".join(lines), encoding="utf-8", errors="replace")
    return path


def write(folder, meta, summary, events, sheets):
    """Write report.md and machine-readable verdict.json into folder."""
    folder = Path(folder)
    norm_sheets = [(entry[0], entry[1], entry[2] if len(entry) > 2 else True) for entry in sheets]
    verdict_data = {
        **{k: summary[k] for k in ("passed", "better_than_trivial", "kind", "n", "disagreements", "seed", "reason", "metrics")},
        "human_source": meta["human_source"], "scorer_source": meta["scorer_source"], "set": meta["set"],
        "unchecked": summary.get("unchecked", []),
        "sheets": {name: f"{name}/sheets.md" for name, _, _ in norm_sheets},
        "events": events,
    }
    if meta.get("swap_source"):
        verdict_data["swap_source"] = meta["swap_source"]
    for key in ("attempted", "coverage", "subset_mode", "total_human_items", "epoch_coverage",
                "swap_epoch_coverage", "failure_reasons", "human_counts", "scorer_counts", "confusion",
                "per_class", "collapsed_classes", "slices", "swap"):
        if key in summary:
            verdict_data[key] = summary[key]
    (folder / "verdict.json").write_text(
        json.dumps(verdict_data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8", errors="replace",
    )

    fmt = lambda v: f"{v:.3f}"
    if summary["passed"]:
        verdict_line = "**PASS — better than trivial**"
    elif not summary["better_than_trivial"]:
        verdict_line = "**SCORER FAILED — no better than trivial**: do not let this scorer select training data"
    else:
        verdict_line = "**SCORER FAILED — diagnostic gate failed**: do not let this scorer select training data"

    lines = [
        f"# Scorer check: {meta['scorer_source']} vs {meta['human_source']}", "",
        f"- Verdict: {verdict_line}", f"- Reason: {summary['reason']}",
        f"- Gold set: `{meta['set']}`", f"- Mode: {summary['kind']}",
        f"- Items compared: {summary['n']} ({summary['disagreements']} with disagreement)",
    ]
    if "attempted" in summary and "coverage" in summary:
        cov_line = f"- Coverage: {summary['n']}/{summary['attempted']} ({summary['coverage'] * 100:.1f}%)"
        if summary.get("subset_mode") and "total_human_items" in summary:
            cov_line += f" — subset mode (--allow-subset; {summary['total_human_items']} total human-labeled items)"
        lines.append(cov_line)
    if "epoch_coverage" in summary:
        lines.append(f"- Epoch coverage: {summary['epoch_coverage'] * 100:.1f}%")
    if meta.get("swap_source"):
        lines.append(f"- Swap source: `{meta['swap_source']}`")
    lines += [f"- Made: {datetime.datetime.now().isoformat(timespec='seconds')}", "", "## Look first", ""]
    if norm_sheets:
        for name, how, has_images in norm_sheets:
            tail = f"see `{name}/sheets.md` and its sheets." if has_images else f"see `{name}/sheets.md`."
            lines.append(f"- `{name}/`: {how}; {tail}")
    else:
        lines.append("- No sheets rendered.")
    if summary["disagreements"] == 0:
        if summary["kind"] == "ordinal":
            lines.append("- No rank-order disagreements found between human labels and scorer outputs (ordinal disagreement tracks rank order; check MAE for scale shift).")
        elif summary.get("swap", {}).get("flips", 0) > 0:
            lines.append("- No forward human-vs-scorer disagreements found (`disagreements/` sheet shows order-swap flips).")
        else:
            lines.append("- No disagreements found between human labels and scorer outputs.")

    lines += ["", "## Numbers", ""]
    metrics = summary["metrics"]
    if summary["kind"] == "categorical":
        low, high = metrics["agreement_interval"]
        k_low, k_high = metrics["cohen_kappa_interval"]
        b_low, b_high = metrics["balanced_accuracy_interval"]
        d_low, d_high = metrics["difference_vs_trivial"]
        lines += [
            f"- Exact agreement: {fmt(metrics['agreement'])} (95% interval {fmt(low)} to {fmt(high)}, {summary['n']} items, bootstrap seed {summary['seed']})",
            f"- Balanced accuracy: {fmt(metrics['balanced_accuracy'])} (95% interval {fmt(b_low)} to {fmt(b_high)}); macro F1: {fmt(metrics['macro_f1'])}",
            f"- Cohen's kappa: {fmt(metrics['cohen_kappa'])} (95% interval {fmt(k_low)} to {fmt(k_high)}); Krippendorff's alpha (nominal): {fmt(metrics['krippendorff_alpha'])}",
            "- Trivial constant-scorer accuracy: " + ", ".join(f'"{k}" {fmt(v)}' for k, v in metrics["baselines"].items()),
            f"- Against best constant scorer: paired 95% interval {d_low:+.3f} to {d_high:+.3f}",
            f"- Human labels: {report._counts(summary['human_counts'])}",
            f"- Scorer outputs: {report._counts(summary['scorer_counts'])}",
        ]
        if summary.get("per_class"):
            lines += ["", "### Per-class recall and confusion", "",
                      "| Class | Support | Predicted | Recall | Precision | F1 |", "|---|---:|---:|---:|---:|---:|"]
            for cls, stats in summary["per_class"].items():
                flag = " (collapsed)" if cls in summary.get("collapsed_classes", []) else ""
                lines.append(f"| `{cls}`{flag} | {stats['support']} | {stats['predicted']} | {fmt(stats['recall'])} | {fmt(stats['precision'])} | {fmt(stats['f1'])} |")
    else:
        r_low, r_high = metrics["spearman_interval"]
        lines += [
            f"- Spearman rho: {fmt(metrics['spearman'])} (95% interval {fmt(r_low)} to {fmt(r_high)}, {summary['n']} items, bootstrap seed {summary['seed']}; constant scorer = 0.000)",
            f"- Kendall tau-b: {fmt(metrics['kendall_tau_b'])}",
            f"- Quadratic weighted kappa: {fmt(metrics['weighted_kappa'])}; Krippendorff's alpha (ordinal): {fmt(metrics['krippendorff_alpha'])}, (interval): {fmt(metrics['krippendorff_alpha_interval'])}",
            f"- Mean absolute error: {fmt(metrics['mae'])} (constant-median baseline MAE {fmt(metrics['median_baseline_mae'])}; comparable only on matching scales)",
        ]

    if cal := metrics.get("calibration"):
        bss = f"{cal['brier_skill']:+.3f}" if cal["brier_skill"] is not None else "n/a"
        lines += [
            "", "### Calibration", "",
            f"- Items with probabilities: {cal['n']}/{summary['n']}",
            f"- ECE ({cal['n_bins']} bins): {fmt(cal['ece'])} (MCE {fmt(cal['mce'])}, overconfidence {cal['overconfidence']:+.3f})",
            f"- Brier score: {fmt(cal['brier'])} (constant base-rate Brier {fmt(cal['baseline_brier'])}, skill {bss})",
        ]

    if swap := summary.get("swap"):
        f_lo, f_hi = swap["flip_rate_interval"]
        c_lo, c_hi = swap["consistent_agreement_interval"]
        s_lo, s_hi = swap["accuracy_shift_interval"]
        flip_s, lim_s = (_fmt_threshold_pair(swap["flip_rate"], swap["max_flip_rate"], min_digits=3)
                         if swap["flip_rate"] > swap["max_flip_rate"] else (fmt(swap["flip_rate"]), fmt(swap["max_flip_rate"])))
        lines += [
            "", "### Order-swap and position bias", "",
            f"- Verdict: {'PASS' if swap['passed'] else 'FAIL'} ({swap['n_paired']} paired items, {swap['missing_swap']} missing from swap, mode: {swap['mode']})",
            f"- Flip rate: {flip_s} ({swap['flips']}/{swap['n_paired']}, 95% CI {fmt(f_lo)} to {fmt(f_hi)}; limit {lim_s})",
            f"- Order-consistent agreement: {fmt(swap['consistent_agreement'])} (95% CI {fmt(c_lo)} to {fmt(c_hi)})",
            f"- Forward vs swapped agreement: {fmt(swap['forward_agreement'])} vs {fmt(swap['swapped_agreement'])} (shift {swap['accuracy_shift']:+.3f}, 95% CI {s_lo:+.3f} to {s_hi:+.3f})",
        ]
        if swap.get("unexpected_tokens"):
            lines.append(f"- Unexpected non-position outputs: {swap['unexpected_items']}/{swap['n_paired']} items ({', '.join(swap['unexpected_tokens'][:6])})")
        if swap["position_bias"] is not None:
            b_lo, b_hi = swap["position_bias_interval"]
            p0, p1 = swap["position_pair"]
            p_txt = f", sign-test p={swap['position_bias_p']:.4f}" if swap.get("position_bias_p") is not None else ""
            lines.append(f"- Signed position bias ({p0} vs {p1}): {swap['position_bias']:+.3f} (95% CI {b_lo:+.3f} to {b_hi:+.3f}{p_txt}; pick rates {p0}={fmt(swap['first_position_rate'])}, {p1}={fmt(swap['second_position_rate'])})")
        else:
            lines.append("- Position bias: unchecked (canonical mode; pass `--swap-mode position` for position-slot labels)")

    if slices := summary.get("slices"):
        esc = lambda text: str(text).replace("|", "\\|").replace("\n", " ")
        lines += ["", "### Subgroup slices", ""]
        for field, groups in slices.items():
            lines += [f"#### `{esc(field)}`", "", "| Slice | n | Status | Metric | Note |", "|---|---:|---|---|---|"]
            for val, info in groups.items():
                m = info["metrics"]
                score_txt = "n/a" if not m else (f"acc={fmt(m['agreement'])}, κ={fmt(m['cohen_kappa'])}" if summary["kind"] == "categorical" else f"ρ={fmt(m['spearman'])}, τ={fmt(m['kendall_tau_b'])}")
                lines.append(f"| `{esc(val)}` | {info['n']} | {info['status']} | {score_txt} | {esc(info['reason'])} |")
            lines.append("")

    if summary.get("unchecked"):
        lines += ["", "### Unchecked", ""] + [f"- {note}" for note in summary["unchecked"]]
    if summary["n"] < FEW:
        lines.append(f"- With fewer than {FEW} items the bootstrap interval is rough; read the sheets.")
    if events:
        counts = collections.Counter(event["status"] for event in events)
        lines.append("- Omitted / noted items: " + ", ".join(f"{status}: {count}" for status, count in sorted(counts.items())))
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", errors="replace")
    return verdict_data
