"""Self-contained interactive HTML forensic workbench for `modellab forensics --html`."""

import base64, collections, hashlib, io, json, mimetypes, re
from pathlib import Path

from . import forensics as F

_IMG_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"})
_THINK_TAG_RE = re.compile(r"<(think|thinking|thought|reasoning)>([\s\S]*?)</\1>", re.I)
_THINK_OPEN_RE = re.compile(r"<(?:think|thinking|thought|reasoning)>([\s\S]*)$", re.I)


def _safe_json_for_script(obj):
    raw = json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _split_think(reply, explicit_thinking=""):
    """Separate <think>...</think> (including unclosed CoT) from visible completion."""
    text = str(reply or "")
    thinks = [explicit_thinking.strip()] if str(explicit_thinking or "").strip() else []
    vis = text
    for m in _THINK_TAG_RE.finditer(text):
        chunk = m.group(2).strip()
        if chunk:
            thinks.append(chunk)
    vis = _THINK_TAG_RE.sub("", vis).strip()
    if (om := _THINK_OPEN_RE.search(vis)):
        chunk = om.group(1).strip()
        if chunk:
            thinks.append(chunk)
        vis = vis[:om.start()].strip()
    think_str = "\n---\n".join(dict.fromkeys(thinks))
    return think_str[:1200], vis[:1200]


def _build_image_index(runs, gold_dir=None):
    """Index nearby image directories (bounded depth) for bare-filename image_path refs."""
    by_name = {}
    search_roots = []
    if gold_dir is not None:
        gd = Path(gold_dir)
        search_roots.extend([gd, gd / "media"])
    seen_dirs = set()
    for run in runs:
        src = run.get("source")
        if not src or src == "<memory>":
            continue
        p = Path(src)
        if not p.exists():
            continue
        cur = p.parent.resolve()
        for _ in range(4):
            if cur not in seen_dirs:
                seen_dirs.add(cur)
                img_dir = cur / "images"
                if img_dir.is_dir():
                    search_roots.append(img_dir)
            if cur.parent == cur:
                break
            cur = cur.parent
    indexed = 0
    for root in search_roots:
        if not root.is_dir():
            continue
        stack = [(root, 0)]
        while stack and indexed < 8000:
            d, depth = stack.pop()
            try:
                entries = list(d.iterdir())
            except OSError:
                continue
            for ent in entries:
                if ent.name.startswith("."):
                    continue
                if ent.is_dir() and depth < 3:
                    stack.append((ent, depth + 1))
                elif ent.is_file() and ent.suffix.lower() in _IMG_EXTS:
                    by_name.setdefault(ent.name, ent)
                    indexed += 1
    return by_name


def _resolve_image_path(ref, *, log_dir=None, gold_dir=None, img_index=None):
    if not isinstance(ref, str) or not ref.strip() or ref.startswith("data:image/"):
        return None
    s = ref.strip()
    if s.startswith(("http://", "https://", "attachment://")) or "\x00" in s:
        return None
    p = Path(s)
    if p.suffix.lower() not in _IMG_EXTS:
        return None
    cands = []
    if p.is_absolute():
        cands.append(p)
    else:
        if gold_dir is not None:
            cands.extend([Path(gold_dir) / p, Path(gold_dir) / "media" / p.name])
        if log_dir is not None:
            cur = Path(log_dir)
            for _ in range(4):
                cands.append(cur / p)
                if cur.parent == cur:
                    break
                cur = cur.parent
    for cand in cands:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    if img_index and p.name in img_index:
        return img_index[p.name]
    return None


def _encode_thumb(ref, *, log_dir=None, gold_dir=None, img_index=None, max_px=360, cache=None):
    """Return (thumb_id, data_uri) or (None, None) for an image ref or data URI."""
    if not isinstance(ref, str) or not ref.strip():
        return None, None
    s = ref.strip()
    raw_bytes = None
    mime = "image/jpeg"
    if s.startswith("data:image/"):
        key = "uri:" + hashlib.sha256(s.encode("ascii", "ignore")).hexdigest()[:16]
        if cache is not None and key in cache:
            return cache[key]
        m = re.match(r"^data:(image/[a-zA-Z0-9.+-]+);base64,([\s\S]+)$", s)
        if not m:
            return None, None
        mime = m.group(1).lower()
        try:
            raw_bytes = base64.b64decode(m.group(2), validate=False)
        except (ValueError, OSError):
            return None, None
        if len(raw_bytes) <= 45_000 and mime in ("image/png", "image/jpeg", "image/webp", "image/gif"):
            tid = hashlib.sha256(raw_bytes).hexdigest()[:12]
            res = (tid, f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}")
            if cache is not None:
                cache[key] = res
            return res
    else:
        path = _resolve_image_path(s, log_dir=log_dir, gold_dir=gold_dir, img_index=img_index)
        if path is None:
            return None, None
        key = f"path:{path}"
        if cache is not None and key in cache:
            return cache[key]
        try:
            if path.stat().st_size > 25_000_000:
                return None, None
            raw_bytes = path.read_bytes()
        except OSError:
            return None, None
        mime = mimetypes.guess_type(path.name)[0] or "image/png"

    tid = hashlib.sha256(raw_bytes).hexdigest()[:12]
    data_uri = None
    try:
        from PIL import Image
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.thumbnail((max_px, max_px))
            if im.mode not in ("RGB", "L"):
                bg = Image.new("RGB", im.size, (255, 255, 255))
                if im.mode in ("RGBA", "LA"):
                    bg.paste(im, mask=im.split()[-1])
                else:
                    bg.paste(im.convert("RGB"))
                im = bg
            buf = io.BytesIO()
            try:
                im.save(buf, format="WEBP", quality=76, method=4)
                data_uri = "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            except Exception:
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=76, optimize=True)
                data_uri = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        if len(raw_bytes) <= 140_000 and mime in ("image/png", "image/jpeg", "image/webp", "image/gif"):
            data_uri = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
    res = (tid, data_uri) if data_uri else (None, None)
    if cache is not None:
        cache[key] = res
    return res


def _gold_image_ref(item):
    if not isinstance(item, dict):
        return None
    for k, v in item.items():
        if k == "id":
            continue
        if isinstance(v, dict):
            ref = v.get("file") or v.get("media")
            if isinstance(ref, str) and Path(ref).suffix.lower() in _IMG_EXTS:
                return ref
        elif isinstance(v, str) and Path(v).suffix.lower() in _IMG_EXTS:
            return v
    return None


def _short_model(name):
    s = str(name or "model")
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    return s if len(s) <= 28 else s[:27] + "…"


def _build_payload(result, runs, *, items_by_id=None, gold_dir=None, max_items=250, max_thumbs=120, max_thumb_px=360):
    from . import forensics_compare as C

    seen_lb, labels = set(), []
    for run in runs:
        lb, k = run["model"], 2
        while lb in seen_lb:
            lb, k = f"{run['model']}#{k}", k + 1
        seen_lb.add(lb)
        labels.append(lb)

    collapsed = []
    log_dirs = []
    for run in runs:
        src = run.get("source")
        log_dirs.append(Path(src).parent if src and src != "<memory>" else None)
        cmap = {}
        for r in F._collapse_epochs(run["rows"]):
            key = (r["id"] or r["display_id"], r.get("family"), r.get("split"))
            cmap[key] = r
        collapsed.append(cmap)

    # Identify per-run format-penalty recoverable items & counterfactual carryover items cleanly.
    recov_by_run = [set() for _ in runs]
    carry_by_run = [set() for _ in runs]
    for idx, run in enumerate(runs):
        is_ms, _ = F._detect_multi_target_mode(run["rows"])
        for key, r in collapsed[idx].items():
            if not F._is_truncated(r) and r["error"] is None and not F._is_refusal(r) and r["score"] is not None and r["score"] <= 0.0:
                if (not F._has_ans(r) or F._is_raw_completion_answer(r)) and C._recover_answer(r, is_multiselect=is_ms):
                    recov_by_run[idx].add(key)
        cf_items = F._collapse_epochs(run["rows"])
        by_id = {r["id"]: r for r in cf_items if r["id"]}
        by_pid = collections.defaultdict(list)
        for r in cf_items:
            if r.get("pair_id"):
                by_pid[r["pair_id"]].append(r)
        cf_is_ms, cf_has_alt = F._detect_multi_target_mode(cf_items)
        cf_pairs = []
        for r in cf_items:
            pid = r.get("pair_id")
            if pid and pid in by_id and by_id[pid] is not r:
                cf_pairs.append((by_id[pid], r))
        for pid, grp in by_pid.items():
            if pid in by_id or len(grp) < 2:
                continue
            cores = [x for x in grp if not C._FLIP_RE.search(f"{x.get('split') or ''} {x['id']}")]
            flips = [x for x in grp if C._FLIP_RE.search(f"{x.get('split') or ''} {x['id']}")]
            if len(cores) == 1 and flips:
                for fl in flips:
                    cf_pairs.append((cores[0], fl))
        for core, fl in cf_pairs:
            if core["target"] is not None and fl["target"] is not None and not C._same_target(
                core["target"], fl["target"], a_targets=core.get("targets"), b_targets=fl.get("targets"),
                a_row=core, b_row=fl, is_multiselect=cf_is_ms, has_alt_pos=cf_has_alt
            ):
                if C._is_carryover(core, fl, is_multiselect=cf_is_ms, has_alt_pos=cf_has_alt):
                    carry_by_run[idx].add((fl["id"] or fl["display_id"], fl.get("family"), fl.get("split")))

    sus_map = {(s["id"], s.get("family"), s.get("split")): s for s in result.get("suspect_targets", [])}
    cmp_data = result.get("compare") or {}
    uf_map = {(u["id"], None, None): u for u in cmp_data.get("universal_failures", [])}
    uf_by_id = {u["id"]: u for u in cmp_data.get("universal_failures", [])}

    # Build discordant lookup for clickable McNemar matrix cells.
    pair_discord = {}
    for pair in cmp_data.get("mcnemar", []):
        ia = labels.index(pair["model_a"]) if pair["model_a"] in labels else -1
        ib = labels.index(pair["model_b"]) if pair["model_b"] in labels else -1
        if ia < 0 or ib < 0:
            continue
        a_only_keys, b_only_keys = [], []
        for key in sorted(set(collapsed[ia]) & set(collapsed[ib]), key=lambda k: (k[0], k[1] or "", k[2] or "")):
            ra, rb = collapsed[ia][key], collapsed[ib][key]
            if ra["score"] is None or rb["score"] is None or ra["error"] is not None or rb["error"] is not None:
                continue
            if ra.get("target_conflict") or rb.get("target_conflict") or ra.get("input_conflict") or rb.get("input_conflict"):
                continue
            if ra.get("input_hash") and rb.get("input_hash") and (ra.get("input_hash_kind") or "") == (rb.get("input_hash_kind") or "") and not F._inputs_compatible(ra, rb):
                continue
            if ra["target"] is not None and rb["target"] is not None and not C._same_target(ra["target"], rb["target"], a_targets=ra.get("targets"), b_targets=rb.get("targets"), a_row=ra, b_row=rb):
                continue
            if ra["score"] > rb["score"]:
                a_only_keys.append(key)
            elif rb["score"] > ra["score"]:
                b_only_keys.append(key)
        pair_discord[(ia, ib)] = (a_only_keys, b_only_keys)

    # Collect union of keys prioritized for the inspector: Suspect -> Universal -> Discordant -> Flagged -> Other.
    all_keys = list(dict.fromkeys(k for cmap in collapsed for k in cmap))
    key_priority = {}
    discord_keys = {k for a_ks, b_ks in pair_discord.values() for k in (*a_ks, *b_ks)}
    for k in all_keys:
        iid = k[0]
        is_sus = (k in sus_map) or any(s["id"] == iid for s in result.get("suspect_targets", []))
        is_uf = iid in uf_by_id
        is_trunc = any((k in cmap) and (F._is_truncated(cmap[k]) or cmap[k]["error"] is not None) for cmap in collapsed)
        is_recov = any(k in recov_by_run[i] for i in range(len(runs)))
        is_carry = any(k in carry_by_run[i] for i in range(len(runs)))
        is_disc = k in discord_keys
        prio = 0 if is_sus else (1 if is_uf else (2 if (is_carry or is_recov or is_trunc) else (3 if is_disc else 4)))
        key_priority[k] = (prio, iid, k[1] or "", k[2] or "")

    ordered_keys = sorted(all_keys, key=lambda k: key_priority[k])
    selected_keys = ordered_keys[:max_items]
    key_to_idx = {k: idx for idx, k in enumerate(selected_keys)}

    img_index = _build_image_index(runs, gold_dir=gold_dir)
    thumb_cache, thumbs = {}, {}

    items_out = []
    for idx_it, k in enumerate(selected_keys):
        iid, fam, split = k
        ref_r = next((cmap[k] for cmap in collapsed if k in cmap), None)
        if ref_r is None:
            continue
        sus = sus_map.get(k) or next((s for s in result.get("suspect_targets", []) if s["id"] == iid and (s.get("family") == fam or s.get("family") is None)), None)
        uf = uf_map.get((iid, None, None)) or uf_by_id.get(iid)
        # Resolve thumbnail once per item
        tid = None
        if len(thumbs) < max_thumbs:
            for r_idx, cmap in enumerate(collapsed):
                if k in cmap and cmap[k].get("image_ref"):
                    cand_tid, cand_uri = _encode_thumb(
                        cmap[k]["image_ref"], log_dir=log_dirs[r_idx], gold_dir=gold_dir,
                        img_index=img_index, max_px=max_thumb_px, cache=thumb_cache,
                    )
                    if cand_tid and cand_uri:
                        thumbs.setdefault(cand_tid, cand_uri)
                        tid = cand_tid
                        break
            if tid is None and items_by_id and iid in items_by_id:
                gref = _gold_image_ref(items_by_id[iid])
                if gref:
                    cand_tid, cand_uri = _encode_thumb(
                        gref, gold_dir=gold_dir, img_index=img_index,
                        max_px=max_thumb_px, cache=thumb_cache,
                    )
                    if cand_tid and cand_uri:
                        thumbs.setdefault(cand_tid, cand_uri)
                        tid = cand_tid

        inp = ref_r["input"] or (F._preview({fk: fv for fk, fv in items_by_id[iid].items() if fk != "id"}, limit=280) if items_by_id and iid in items_by_id else "")
        models_out = []
        item_flags = []
        if sus:
            item_flags.append("suspect")
        if uf:
            item_flags.append("uf_" + uf["bucket"])
        any_trunc = any_err = any_recov = any_carry = False
        for r_idx, lb in enumerate(labels):
            r = collapsed[r_idx].get(k)
            if r is None:
                continue
            tr = F._is_truncated(r)
            er = r["error"] is not None
            rf = F._is_refusal(r)
            rc = k in recov_by_run[r_idx]
            cy = k in carry_by_run[r_idx]
            any_trunc = any_trunc or tr
            any_err = any_err or er
            any_recov = any_recov or rc
            any_carry = any_carry or cy
            think_s, vis_s = _split_think(r["reply"], r.get("thinking", ""))
            ans_disp = r["answer"]
            if ans_disp is None:
                ans_disp = "<refusal>" if rf else ("<truncated>" if tr else ("<error>" if er else ("<tied>" if r.get("answer_tied") else "<unparsed>")))
            elif isinstance(ans_disp, (dict, list)):
                ans_disp = json.dumps(ans_disp, ensure_ascii=False)
            else:
                ans_disp = str(ans_disp)
            st_tag = "err" if er else ("trunc" if tr else ("refusal" if rf else ("recov" if rc else ("carry" if cy else ""))))
            models_out.append({
                "m": r_idx,
                "s": None if r["score"] is None else round(float(r["score"]), 4),
                "a": ans_disp[:400],
                "st": st_tag,
                "fr": r.get("finish_reason") or "",
                "err": (r["error"] or "")[:200],
                "th": think_s,
                "rp": vis_s,
            })
        if any_trunc:
            item_flags.append("trunc")
        if any_err:
            item_flags.append("err")
        if any_recov:
            item_flags.append("recov")
        if any_carry:
            item_flags.append("carry")
        items_out.append({
            "id": iid,
            "fam": fam or "",
            "sp": split or "",
            "inp": inp[:320],
            "tgt": "" if ref_r["target"] is None else str(ref_r["target"])[:500],
            "th": tid,
            "fl": item_flags,
            "cons": sus["consensus_answer"] if sus else (uf["consensus_answer"] if uf else ""),
            "ag": f"{sus['agreeing_models']}/{sus['total_models']}" if sus else (f"{uf['agreeing_models']}/{uf['total_models']}" if uf else ""),
            "ms": models_out,
        })

    # Remap discordant pair item lists to indices in items_out.
    mcnemar_out = []
    for pair in cmp_data.get("mcnemar", []):
        ia = labels.index(pair["model_a"]) if pair["model_a"] in labels else -1
        ib = labels.index(pair["model_b"]) if pair["model_b"] in labels else -1
        if ia < 0 or ib < 0:
            continue
        a_ks, b_ks = pair_discord.get((ia, ib), ([], []))
        mcnemar_out.append({
            "a": ia, "b": ib,
            "test": pair.get("test", "mcnemar"),
            "n": pair["n_shared"],
            "aa": pair["acc_a"], "ab": pair["acc_b"],
            "d": pair["delta"],
            "ao": pair["a_only"], "bo": pair["b_only"],
            "p": pair["p_value"], "sig": bool(pair["significant"]),
            "ai": [key_to_idx[k] for k in a_ks if k in key_to_idx],
            "bi": [key_to_idx[k] for k in b_ks if k in key_to_idx],
        })

    fmt_by_run = cmp_data.get("format_penalties", {})
    cf_by_run = cmp_data.get("counterfactuals", {})
    runs_out = []
    for lb, rr in zip(labels, result["runs"]):
        t, b, h = rr["truncation"], rr["bias_collapse"], rr["hygiene"]
        fp = fmt_by_run.get(lb)
        cf = cf_by_run.get(lb)
        r_flags = [fl["kind"] for fl in (*t["flags"], *b["flags"], *h["flags"])]
        if fp:
            r_flags += [fl["kind"] for fl in fp.get("flags", [])]
        for fl in cmp_data.get("flags", []):
            if fl.get("model") == lb and fl["kind"] not in r_flags:
                r_flags.append(fl["kind"])
        runs_out.append({
            "lb": lb,
            "sh": _short_model(lb),
            "n": t["n"],
            "acc": t.get("overall_acc"),
            "cacc": t.get("completed_acc"),
            "tr": t["truncated"],
            "trr": t["truncation_rate"],
            "err": t["errors"],
            "usd": h.get("total_cost_usd"),
            "wsh": h.get("wasted_share"),
            "cap": h.get("max_tokens"),
            "rec": fp["recoverable_correct"] if fp else None,
            "rloss": fp["parser_score_loss"] if fp else None,
            "cf": ({
                "n": cf["n_paired"], "d": cf["delta"], "p": cf["mcnemar_p"],
                "cc": cf["carryover_count"], "cm": cf["n_shifted_measurable"], "cr": cf["carryover_rate"],
            } if cf else None),
            "fl": list(dict.fromkeys(r_flags)),
        })

    # Executive strip summary metrics
    tot_n = sum(r["n"] for r in runs_out)
    tot_tr = sum(r["tr"] for r in runs_out)
    max_wsh = max((r["wsh"] for r in runs_out if r["wsh"] is not None), default=None)
    bias_flags = [fl for fl in result["findings"] if fl["kind"] in ("choice_slot_bias", "dead_class_collapse", "constant_prediction")]
    trunc_flags = [fl for fl in result["findings"] if fl["kind"] in ("silent_truncation", "token_cap_risk", "wasted_spend", "truncated_fallback_parse", "sample_errors")]
    cf_flags = [fl for fl in result["findings"] if fl["kind"] == "counterfactual_regression"]
    cf_runs = [r["cf"] for r in runs_out if r["cf"]]
    worst_cf_d = min((c["d"] for c in cf_runs if c["d"] is not None), default=None)
    tot_carry = sum(c["cc"] for c in cf_runs)
    tot_shift = sum(c["cm"] for c in cf_runs)
    n_sus = len(result.get("suspect_targets", []))
    n_uf = cmp_data.get("universal_failure_total", len(cmp_data.get("universal_failures", [])))

    return {
        "passed": bool(result["passed"]),
        "n_findings": len(result["findings"]),
        "n_total_items": len(all_keys),
        "n_shown_items": len(items_out),
        "has_compare": "compare" in result,
        "exec": {
            "trunc_n": tot_tr, "tot_n": tot_n, "max_wsh": max_wsh, "trunc_flags": len(trunc_flags),
            "bias_flags": len(bias_flags),
            "cf_n": len(cf_runs), "cf_flags": len(cf_flags), "cf_d": worst_cf_d, "carry": tot_carry, "shift": tot_shift,
            "sus_n": n_sus, "uf_n": n_uf,
        },
        "findings": [{"m": f.get("model") or "", "k": f["kind"], "d": f["detail"]} for f in result["findings"]],
        "runs": runs_out,
        "mcnemar": mcnemar_out,
        "items": items_out,
        "thumbs": thumbs,
        "unchecked": list(result.get("unchecked", [])),
    }


_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ModelLab Eval Forensics</title>
<style>
:root{--bg:#f7f6f2;--card:#fff;--surf:#f2f0ea;--ink:#141413;--mut:#57534e;--bd:#e4e1d8;--ok:#0f766e;--okbg:#ecfdf5;--warn:#b45309;--warnbg:#fffbeb;--bad:#b91c1c;--badbg:#fef2f2;--acc:#1d4ed8;--accbg:#eff6ff;--mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;--sans:ui-sans-serif,-apple-system,BlinkMacSystemFont,"Inter","Segoe UI",sans-serif}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 var(--sans);-webkit-font-smoothing:antialiased}
.wrap{max-width:1360px;margin:0 auto;padding:20px 18px 48px}
.hdr{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:18px;padding-bottom:14px;border-bottom:1px solid var(--bd)}
.hdr-l{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
h1{margin:0;font-size:19px;font-weight:700;letter-spacing:-.02em}
.pill{display:inline-flex;align-items:center;gap:5px;padding:3px 9px;border-radius:99px;font:600 12px/1.2 var(--mono);border:1px solid transparent}
.pill.ok{background:var(--okbg);color:var(--ok);border-color:#a7f3d0}
.pill.bad{background:var(--badbg);color:var(--bad);border-color:#fecaca}
.pill.warn{background:var(--warnbg);color:var(--warn);border-color:#fde68a}
.pill.neu{background:var(--surf);color:var(--mut);border-color:var(--bd)}
.pill.acc{background:var(--accbg);color:var(--acc);border-color:#bfdbfe}
.meta{color:var(--mut);font:12px var(--mono)}
.exec{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:18px}
.ec{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:14px 15px;text-align:left;cursor:pointer;transition:border-color .15s,box-shadow .15s;font:inherit;color:inherit;width:100%}
.ec:hover,.ec:focus-visible{border-color:var(--ink);box-shadow:0 2px 10px rgba(20,20,19,.06);outline:none}
.ec.bad{border-left:3px solid var(--bad)}.ec.warn{border-left:3px solid var(--warn)}.ec.ok{border-left:3px solid var(--ok)}
.ec-t{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.05em;color:var(--mut);margin-bottom:6px}
.ec-v{font:700 22px/1.15 var(--mono);font-variant-numeric:tabular-nums;margin-bottom:4px}
.ec-s{font-size:12px;color:var(--mut);line-height:1.35}
.sec{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:16px;margin-bottom:16px}
.sec-h{display:flex;align-items:baseline;justify-content:space-between;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.sec-h h2{margin:0;font-size:15px;font-weight:700;letter-spacing:-.01em}
.scr{overflow-x:auto;max-width:100%}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;border-bottom:1px solid var(--bd);text-align:left;vertical-align:middle}
th{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);background:var(--surf);white-space:nowrap}
td.num,th.num{text-align:right;font-family:var(--mono)}
tr:last-child td{border-bottom:none}
.chips{display:flex;flex-wrap:wrap;gap:4px}
.chip{display:inline-block;padding:2px 6px;border-radius:5px;font:500 11px/1.2 var(--mono);background:var(--surf);color:var(--ink);border:1px solid var(--bd);white-space:nowrap}
.chip.bad{background:var(--badbg);color:var(--bad);border-color:#fecaca}
.chip.warn{background:var(--warnbg);color:var(--warn);border-color:#fde68a}
.chip.ok{background:var(--okbg);color:var(--ok);border-color:#a7f3d0}
.chip.acc{background:var(--accbg);color:var(--acc);border-color:#bfdbfe}
.mx th,.mx td{text-align:center;padding:6px 8px;border:1px solid var(--bd)}
.mx th.rl{text-align:left;max-width:180px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-family:var(--mono);font-size:12px;color:var(--ink);text-transform:none;letter-spacing:0}
.mc{display:block;width:100%;min-width:94px;padding:6px;border:0;border-radius:6px;background:transparent;cursor:pointer;font:inherit;color:inherit;text-align:center;transition:background .12s,box-shadow .12s}
.mc:hover{background:var(--surf)}
.mc.pos{background:#ecfdf5}.mc.neg{background:#fef2f2}
.mc.act{box-shadow:inset 0 0 0 2px var(--ink)}
.mc-d{display:block;font:700 13px var(--mono)}
.mc-s{display:block;font:11px var(--mono);color:var(--mut);margin-top:2px}
.diag{color:var(--mut);font-family:var(--mono)}
.bar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:12px}
.tabs{display:flex;flex-wrap:wrap;gap:6px}
.tab{padding:6px 11px;border-radius:7px;border:1px solid var(--bd);background:var(--surf);color:var(--ink);font:600 12px var(--sans);cursor:pointer}
.tab.on{background:var(--ink);color:#fff;border-color:var(--ink)}
.tab .cnt{opacity:.75;font-family:var(--mono);margin-left:4px}
.inp,.sel,.btn{padding:6px 10px;border:1px solid var(--bd);border-radius:7px;background:#fff;color:var(--ink);font:13px var(--sans)}
.inp{min-width:180px;flex:1 1 200px;max-width:340px}
.btn{cursor:pointer;font-weight:600;background:var(--surf)}
.btn:hover{border-color:var(--ink)}
.pbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:10px 12px;margin-bottom:12px;border-radius:8px;background:var(--accbg);border:1px solid #bfdbfe;font-size:13px}
.pbar .tab{padding:4px 9px;font-size:12px}
.cards{display:grid;gap:12px}
.it{border:1px solid var(--bd);border-radius:10px;background:var(--card);overflow:hidden}
.it-h{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;padding:10px 14px;background:var(--surf);border-bottom:1px solid var(--bd)}
.it-id{font:700 13px var(--mono);overflow-wrap:anywhere}
.it-b{display:grid;grid-template-columns:minmax(240px,340px) minmax(0,1fr);gap:14px;padding:14px}
.it-b.no-l{grid-template-columns:minmax(0,1fr)}
.it-l{min-width:0;display:flex;flex-direction:column;gap:10px}
.thumb{display:block;width:100%;max-height:220px;object-fit:contain;background:#fff;border:1px solid var(--bd);border-radius:7px;cursor:zoom-in}
.box{padding:8px 10px;border-radius:7px;background:var(--bg);border:1px solid var(--bd);font-size:12px;overflow-wrap:anywhere}
.box-k{font:600 10px var(--mono);text-transform:uppercase;letter-spacing:.05em;color:var(--mut);margin-bottom:3px}
.pre{margin:0;font:12px/1.4 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere}
.it-r{min-width:0;display:flex;flex-direction:column;gap:7px}
.mr{border:1px solid var(--bd);border-radius:8px;padding:9px 11px;background:#fff}
.mr.hi{border-color:#93c5fd;background:#f8fbff}
.mr-t{display:flex;flex-wrap:wrap;align-items:center;gap:7px;margin-bottom:4px}
.mr-m{font:600 12px var(--mono);overflow-wrap:anywhere}
.mr-a{font:12.5px/1.4 var(--mono);overflow-wrap:anywhere;color:var(--ink)}
.kv{display:flex;flex-wrap:wrap;gap:4px}
.kv-i{display:inline-flex;gap:3px;padding:1px 6px;border-radius:4px;font:11.5px/1.35 var(--mono);background:var(--surf);border:1px solid var(--bd);max-width:100%;overflow-wrap:anywhere}
.kv-i.diff{background:var(--badbg);border-color:#fecaca;color:var(--bad)}
.kv-i.eq{background:var(--okbg);border-color:#a7f3d0;color:var(--ok)}
.kv-k{opacity:.72}
details{margin-top:6px}
summary{cursor:pointer;font:600 11.5px var(--sans);color:var(--mut);user-select:none}
.trc{margin-top:6px;padding:8px 10px;border-radius:6px;background:var(--bg);border:1px solid var(--bd);font:12px/1.45 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere;max-height:260px;overflow-y:auto}
.trc.thk{background:#fffbeb;border-color:#fde68a}
.empty{padding:28px;text-align:center;color:var(--mut);font-size:13px;border:1px dashed var(--bd);border-radius:8px}
.more{margin-top:12px;text-align:center}
.lb{position:fixed;inset:0;background:rgba(20,20,19,.82);display:none;align-items:center;justify-content:center;padding:20px;z-index:50;cursor:zoom-out}
.lb.on{display:flex}
.lb img{max-width:95vw;max-height:92vh;border-radius:8px;background:#fff;box-shadow:0 12px 40px rgba(0,0,0,.4)}
.unc summary{font-size:13px;color:var(--ink)}
.unc ul{margin:8px 0 0;padding-left:18px;font:12px/1.55 var(--mono);color:var(--mut)}
.flash{animation:fl 1.1s ease}
@keyframes fl{0%{box-shadow:0 0 0 2px var(--warn)}100%{box-shadow:none}}
@media(max-width:900px){.exec{grid-template-columns:repeat(2,minmax(0,1fr))}.it-b{grid-template-columns:minmax(0,1fr)}}
@media(max-width:560px){.wrap{padding:14px 12px 36px}.exec{grid-template-columns:1fr}.inp{max-width:none;width:100%}}
</style>
</head>
<body>
<div class="wrap" id="app"></div>
<div class="lb" id="lb" role="dialog" aria-label="Image preview"><img id="lb-img" alt=""></div>
<script type="application/json" id="forensics-data">__DATA__</script>
<script>
(()=>{
const D=JSON.parse(document.getElementById("forensics-data").textContent);
const $=s=>document.querySelector(s);
const esc=s=>String(s==null?"":s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct=v=>v==null?"—":(v*100).toFixed(1)+"%";
const sgn=v=>v==null?"—":(v>=0?"+":"")+(v*100).toFixed(1)+"%";
const usd=v=>v==null?"—":"$"+(v<1?v.toFixed(4):v.toFixed(2));
const pretty=s=>{
  const t=String(s==null?"":s).trim();
  if(t.startsWith("{")&&t.endsWith("}")){try{return JSON.stringify(JSON.parse(t),null,2)}catch(_){}}
  return t;
};
const parseObj=s=>{
  const t=String(s==null?"":s).trim();
  if(t.startsWith("{")&&t.endsWith("}")){try{const o=JSON.parse(t);return o&&typeof o==="object"&&!Array.isArray(o)?o:null}catch(_){}}
  return null;
};
const fmtAns=(a,tgtObj)=>{
  const ao=parseObj(a);
  if(!ao)return esc(a);
  return `<div class="kv">${Object.entries(ao).map(([k,v])=>{
    const vs=typeof v==="object"&&v!==null?JSON.stringify(v):String(v);
    let cls="";
    if(tgtObj&&Object.prototype.hasOwnProperty.call(tgtObj,k)){
      const tv=tgtObj[k];
      const eq=typeof v==="number"&&typeof tv==="number"?(Number.isInteger(tv)?v===tv:Math.abs(v-tv)<=1e-6):String(v).trim().toLowerCase()===String(tv).trim().toLowerCase();
      cls=eq?" eq":" diff";
    }
    return `<span class="kv-i${cls}"><span class="kv-k">${esc(k)}:</span>${esc(vs)}</span>`;
  }).join("")}</div>`;
};
const S={
  tab:D.exec.sus_n>0?"suspect":(D.exec.uf_n>0?"uf":(D.items.some(i=>i.fl.some(f=>f==="trunc"||f==="err"||f==="recov"||f==="carry"))?"flagged":"all")),
  q:"",fam:"",sp:"",pair:null,pdir:"all",fsub:"all",lim:24
};
const pairMap=new Map();
D.mcnemar.forEach(p=>{
  pairMap.set(p.a+","+p.b,{a:p.a,b:p.b,d:p.d,ao:p.ao,bo:p.bo,p:p.p,sig:p.sig,n:p.n,test:p.test,ai:p.ai,bi:p.bi});
  pairMap.set(p.b+","+p.a,{a:p.b,b:p.a,d:p.d==null?null:-p.d,ao:p.bo,bo:p.ao,p:p.p,sig:p.sig,n:p.n,test:p.test,ai:p.bi,bi:p.ai});
});
const fams=[...new Set(D.items.map(i=>i.fam).filter(Boolean))].sort();
const sps=[...new Set(D.items.map(i=>i.sp).filter(Boolean))].sort();
const hasFlag=(it,k)=>it.fl.includes(k);
const matchTab=(it,idx)=>{
  if(S.tab==="suspect")return hasFlag(it,"suspect");
  if(S.tab==="uf")return hasFlag(it,"uf_likely_gt_bug")||hasFlag(it,"uf_universal_hard");
  if(S.tab==="discord"){
    if(!S.pair)return false;
    const pr=pairMap.get(S.pair);if(!pr)return false;
    if(S.pdir==="a")return pr.ai.includes(idx);
    if(S.pdir==="b")return pr.bi.includes(idx);
    return pr.ai.includes(idx)||pr.bi.includes(idx);
  }
  if(S.tab==="flagged"){
    if(S.fsub==="trunc")return hasFlag(it,"trunc")||hasFlag(it,"err");
    if(S.fsub==="carry")return hasFlag(it,"carry");
    if(S.fsub==="recov")return hasFlag(it,"recov");
    return hasFlag(it,"trunc")||hasFlag(it,"err")||hasFlag(it,"recov")||hasFlag(it,"carry");
  }
  return true;
};
const filtered=()=>{
  const ql=S.q.trim().toLowerCase();
  const out=[];
  for(let i=0;i<D.items.length;i++){
    const it=D.items[i];
    if(!matchTab(it,i))continue;
    if(S.fam&&it.fam!==S.fam)continue;
    if(S.sp&&it.sp!==S.sp)continue;
    if(ql){
      const hay=(it.id+" "+it.fam+" "+it.sp+" "+it.tgt+" "+it.inp+" "+it.ms.map(m=>m.a).join(" ")).toLowerCase();
      if(!hay.includes(ql))continue;
    }
    out.push([it,i]);
  }
  return out;
};
const render=()=>{
  const E=D.exec;
  const trCls=E.trunc_flags?"bad":(E.trunc_n?"warn":"ok");
  const biCls=E.bias_flags?"bad":"ok";
  const cfCls=E.cf_flags?"bad":(E.cf_n?"ok":"");
  const suCls=E.sus_n?"bad":(E.uf_n?"warn":"ok");
  const pr=S.pair?pairMap.get(S.pair):null;
  const tabCnt={
    suspect:D.items.filter(i=>hasFlag(i,"suspect")).length,
    uf:D.items.filter(i=>hasFlag(i,"uf_likely_gt_bug")||hasFlag(i,"uf_universal_hard")).length,
    discord:pr?(pr.ai.length+pr.bi.length):0,
    flagged:D.items.filter(i=>hasFlag(i,"trunc")||hasFlag(i,"err")||hasFlag(i,"recov")||hasFlag(i,"carry")).length,
    all:D.items.length
  };
  let html=`<div class="hdr"><div class="hdr-l"><h1>ModelLab Eval Forensics</h1><span class="pill ${D.passed?"ok":"bad"}">${D.passed?"CLEAN":`FLAGGED · ${D.n_findings}`}</span></div><div class="meta">${D.runs.length} run${D.runs.length===1?"":"s"} · ${D.n_total_items} item${D.n_total_items===1?"":"s"}${D.n_shown_items<D.n_total_items?` (${D.n_shown_items} indexed)`:""}</div></div>`;
  html+=`<div class="exec">
    <button class="ec ${trCls}" data-act="trunc"><div class="ec-t">Truncation &amp; Spend</div><div class="ec-v">${E.trunc_n}<span style="font-size:13px;color:var(--mut)"> / ${E.tot_n}</span></div><div class="ec-s">${E.tot_n?pct(E.trunc_n/E.tot_n):"0%"} truncated${E.max_wsh!=null?` · peak wasted ${pct(E.max_wsh)}`:""}${E.trunc_flags?` · ${E.trunc_flags} flag${E.trunc_flags>1?"s":""}`:""}</div></button>
    <button class="ec ${biCls}" data-act="bias"><div class="ec-t">Choice &amp; Collapse Bias</div><div class="ec-v">${E.bias_flags||"Clean"}</div><div class="ec-s">${E.bias_flags?`${E.bias_flags} slot/collapse flag${E.bias_flags>1?"s":""}`:"No slot bias or dead classes"}</div></button>
    <button class="ec ${cfCls}" data-act="carry"><div class="ec-t">Counterfactual Carryover</div><div class="ec-v">${E.cf_n?(E.shift?`${E.carry}/${E.shift}`:sgn(E.cf_d)):"—"}</div><div class="ec-s">${E.cf_n?`worst Δ ${sgn(E.cf_d)}${E.shift?` · ${pct(E.carry/E.shift)} carryover`:""}`:"No paired counterfactuals"}</div></button>
    <button class="ec ${suCls}" data-act="suspect"><div class="ec-t">Suspect Gold Labels</div><div class="ec-v">${E.sus_n}</div><div class="ec-s">${E.sus_n?"≥80% models agree vs gold":"0 consensus-vs-gold items"}${E.uf_n?` · ${E.uf_n} universal fail${E.uf_n>1?"s":""}`:""}</div></button>
  </div>`;
  html+=`<section class="sec" id="sec-runs"><div class="sec-h"><h2>Models &amp; Flags</h2><span class="meta">${D.findings.length} finding${D.findings.length===1?"":"s"}</span></div><div class="scr"><table><thead><tr><th>Model</th><th class="num">n</th><th class="num">Overall</th><th class="num">Completed</th><th class="num">Trunc</th><th class="num">Spend</th>${D.has_compare?`<th class="num">Fmt Loss</th>`:""}<th>Flags</th></tr></thead><tbody>`;
  D.runs.forEach(r=>{
    const gap=r.acc!=null&&r.cacc!=null&&(r.cacc-r.acc)>=0.05;
    html+=`<tr><td><span style="font-family:var(--mono);font-weight:600" title="${esc(r.lb)}">${esc(r.lb)}</span></td><td class="num">${r.n}</td><td class="num">${pct(r.acc)}</td><td class="num"${gap?' style="color:var(--bad);font-weight:700"':""}>${pct(r.cacc)}</td><td class="num"${r.tr?' style="color:var(--bad);font-weight:600"':""}>${r.tr}</td><td class="num">${usd(r.usd)}</td>${D.has_compare?`<td class="num">${r.rec!=null?`${r.rec} (${pct(r.rloss)})`:"—"}</td>`:""}<td><div class="chips">${r.fl.length?r.fl.map(f=>`<span class="chip bad">${esc(f)}</span>`).join(""):`<span class="chip ok">clean</span>`}</div></td></tr>`;
  });
  html+=`</tbody></table></div></section>`;
  if(D.mcnemar.length){
    html+=`<section class="sec" id="sec-mx"><div class="sec-h"><h2>McNemar Head-to-Head Matrix</h2><span class="meta">Click any cell to inspect exact disagreeing items (row − column)</span></div><div class="scr"><table class="mx"><thead><tr><th class="rl">Row vs Col</th>${D.runs.map(r=>`<th title="${esc(r.lb)}">${esc(r.sh)}</th>`).join("")}</tr></thead><tbody>`;
    D.runs.forEach((ra,i)=>{
      html+=`<tr><th class="rl" title="${esc(ra.lb)}">${esc(ra.sh)}</th>`;
      D.runs.forEach((rb,j)=>{
        if(i===j){html+=`<td class="diag">—</td>`;return;}
        const p=pairMap.get(i+","+j);
        if(!p){html+=`<td class="diag">n/a</td>`;return;}
        const act=S.pair===i+","+j;
        const cls=p.sig?(p.d>0?"pos":(p.d<0?"neg":"")):"";
        html+=`<td><button class="mc ${cls}${act?" act":""}" data-pair="${i},${j}" aria-pressed="${act?"true":"false"}" title="${esc(ra.lb)} vs ${esc(rb.lb)} (n=${p.n}, ${p.test})"><span class="mc-d">${sgn(p.d)}</span><span class="mc-s">${p.ao}/${p.bo} · ${p.p<0.0001?"p<1e-4":"p="+p.p.toFixed(4)}${p.sig?" *":""}</span></button></td>`;
      });
      html+=`</tr>`;
    });
    html+=`</tbody></table></div></section>`;
  }
  const rows=filtered();
  html+=`<section class="sec" id="sec-insp"><div class="sec-h"><h2>Item Autopsy Inspector</h2><span class="meta">${rows.length} matching item${rows.length===1?"":"s"}</span></div>`;
  html+=`<div class="bar"><div class="tabs">`;
  [["suspect","Suspect Gold"],["uf","Universal Failures"],["discord","Discordant"],["flagged","Flagged"],["all","All Items"]].forEach(([k,lb])=>{
    if((k==="discord"&&!D.mcnemar.length)||(k==="uf"&&!D.has_compare))return;
    html+=`<button class="tab${S.tab===k?" on":""}" data-tab="${k}">${lb}<span class="cnt">${tabCnt[k]}</span></button>`;
  });
  html+=`</div><input class="inp" id="q" type="search" placeholder="Filter id, target, answer, prompt…" value="${esc(S.q)}">`;
  if(fams.length>1)html+=`<select class="sel" id="fam"><option value="">All families</option>${fams.map(f=>`<option value="${esc(f)}"${S.fam===f?" selected":""}>${esc(f)}</option>`).join("")}</select>`;
  if(sps.length>1)html+=`<select class="sel" id="sp"><option value="">All splits</option>${sps.map(s=>`<option value="${esc(s)}"${S.sp===s?" selected":""}>${esc(s)}</option>`).join("")}</select>`;
  if(S.q||S.fam||S.sp||S.fsub!=="all")html+=`<button class="btn" id="rst">Reset</button>`;
  html+=`</div>`;
  if(S.tab==="discord"&&pr){
    const ma=D.runs[pr.a].sh,mb=D.runs[pr.b].sh;
    html+=`<div class="pbar"><strong>${esc(ma)} vs ${esc(mb)}</strong><span class="meta">Δ ${sgn(pr.d)} · p=${pr.p.toFixed(4)}</span>
      <button class="tab${S.pdir==="all"?" on":""}" data-pdir="all">All (${pr.ai.length+pr.bi.length})</button>
      <button class="tab${S.pdir==="a"?" on":""}" data-pdir="a">${esc(ma)}✓ ${esc(mb)}✗ (${pr.ai.length})</button>
      <button class="tab${S.pdir==="b"?" on":""}" data-pdir="b">${esc(ma)}✗ ${esc(mb)}✓ (${pr.bi.length})</button>
      <button class="btn" id="clr-pair">Clear pair</button></div>`;
  }else if(S.tab==="discord"){
    html+=`<div class="empty">Click any off-diagonal cell in the McNemar matrix above to inspect its exact disagreeing items.</div>`;
  }
  if(S.tab==="flagged"){
    html+=`<div class="bar"><button class="tab${S.fsub==="all"?" on":""}" data-fsub="all">All flagged</button><button class="tab${S.fsub==="trunc"?" on":""}" data-fsub="trunc">Truncated / Error</button><button class="tab${S.fsub==="recov"?" on":""}" data-fsub="recov">Format Recoverable</button><button class="tab${S.fsub==="carry"?" on":""}" data-fsub="carry">Carryover</button></div>`;
  }
  if(S.tab!=="discord"||pr){
    if(!rows.length){html+=`<div class="empty">No items match the current filter.</div>`;}
    else{
      html+=`<div class="cards">`;
      rows.slice(0,S.lim).forEach(([it,idx])=>{
        const badges=[];
        if(hasFlag(it,"suspect"))badges.push(`<span class="chip bad">Suspect Gold ${esc(it.ag)}</span>`);
        if(hasFlag(it,"uf_likely_gt_bug"))badges.push(`<span class="chip bad">Likely GT Bug</span>`);
        else if(hasFlag(it,"uf_universal_hard"))badges.push(`<span class="chip warn">Universal Hard</span>`);
        if(pr){
          if(pr.ai.includes(idx))badges.push(`<span class="chip ok">${esc(D.runs[pr.a].sh)}✓ ${esc(D.runs[pr.b].sh)}✗</span>`);
          else if(pr.bi.includes(idx))badges.push(`<span class="chip bad">${esc(D.runs[pr.a].sh)}✗ ${esc(D.runs[pr.b].sh)}✓</span>`);
        }
        if(hasFlag(it,"trunc"))badges.push(`<span class="chip bad">Truncated</span>`);
        if(hasFlag(it,"err"))badges.push(`<span class="chip bad">Error</span>`);
        if(hasFlag(it,"recov"))badges.push(`<span class="chip acc">Format Recoverable</span>`);
        if(hasFlag(it,"carry"))badges.push(`<span class="chip warn">Carryover</span>`);
        const thUri=it.th?D.thumbs[it.th]:null;
        const showCons=Boolean(it.cons&&(hasFlag(it,"suspect")||hasFlag(it,"uf_likely_gt_bug")));
        const hasLeft=Boolean(thUri||it.inp||it.tgt||showCons);
        html+=`<article class="it"><div class="it-h"><div class="chips"><span class="it-id">${esc(it.id)}</span>${it.fam?`<span class="chip">${esc(it.fam)}</span>`:""}${it.sp?`<span class="chip">${esc(it.sp)}</span>`:""}</div><div class="chips">${badges.join("")}</div></div><div class="it-b${hasLeft?"":" no-l"}">`;
        if(hasLeft){
          html+=`<div class="it-l">`;
          if(thUri)html+=`<img class="thumb" src="${thUri}" alt="${esc(it.id)}" data-zoom="${esc(it.th)}">`;
          if(it.tgt)html+=`<div class="box"><div class="box-k">Gold Target</div><pre class="pre">${esc(pretty(it.tgt))}</pre></div>`;
          if(showCons)html+=`<div class="box" style="border-color:#fecaca;background:var(--badbg)"><div class="box-k">Model Consensus (${esc(it.ag)})</div><pre class="pre">${esc(pretty(it.cons))}</pre></div>`;
          if(it.inp)html+=`<div class="box"><div class="box-k">Prompt</div><div>${esc(it.inp)}</div></div>`;
          html+=`</div>`;
        }
        html+=`<div class="it-r">`;
        const tgtObj=parseObj(it.tgt);
        it.ms.forEach(m=>{
          const hi=S.tab==="discord"&&pr&&(m.m===pr.a||m.m===pr.b);
          const ok=m.s!=null&&m.s>=0.999,bad=m.s!=null&&m.s<=0;
          const scCls=ok?"ok":(bad?"bad":(m.s!=null?"warn":"neu"));
          const scTxt=m.s==null?"—":(ok?"✓ 1":(bad?"✗ 0":String(m.s)));
          const stChip=m.st==="trunc"?`<span class="chip bad">trunc:${esc(m.fr||"limit")}</span>`:(m.st==="err"?`<span class="chip bad">error</span>`:(m.st==="refusal"?`<span class="chip warn">refusal</span>`:(m.st==="recov"?`<span class="chip acc">recoverable</span>`:(m.st==="carry"?`<span class="chip warn">carryover</span>`:""))));
          const hasDet=Boolean(m.th||m.rp||m.err);
          html+=`<div class="mr${hi?" hi":""}"><div class="mr-t"><span class="pill ${scCls}" style="padding:1px 7px;font-size:11px">${scTxt}</span><span class="mr-m" title="${esc(D.runs[m.m].lb)}">${esc(D.runs[m.m].sh)}</span>${stChip}</div><div class="mr-a">${fmtAns(m.a,tgtObj)}</div>`;
          if(hasDet){
            html+=`<details><summary>${m.th?"<think> &amp; Reply":"Raw reply / details"}</summary>${m.err?`<div class="trc" style="border-color:#fecaca;background:var(--badbg)">${esc(m.err)}</div>`:""}${m.th?`<div class="trc thk">${esc(m.th)}</div>`:""}${m.rp?`<div class="trc">${esc(m.rp)}</div>`:""}</details>`;
          }
          html+=`</div>`;
        });
        html+=`</div></div></article>`;
      });
      html+=`</div>`;
      if(rows.length>S.lim)html+=`<div class="more"><button class="btn" id="more">Show more (${rows.length-S.lim} remaining)</button></div>`;
    }
  }
  html+=`</section>`;
  if(D.unchecked.length){
    html+=`<section class="sec unc"><details><summary>Audit notes &amp; unchecked items (${D.unchecked.length})</summary><ul>${D.unchecked.map(u=>`<li>${esc(u)}</li>`).join("")}</ul></details></section>`;
  }
  const app=$("#app"),qEl=$("#q"),wasQ=document.activeElement===qEl,qPos=wasQ?qEl.selectionStart:null;
  app.innerHTML=html;
  if(wasQ){const nq=$("#q");if(nq){nq.focus();if(qPos!=null)nq.setSelectionRange(qPos,qPos);}}
};
document.addEventListener("click",e=>{
  const ec=e.target.closest("[data-act]");
  if(ec){
    const a=ec.dataset.act;
    if(a==="trunc"){S.tab="flagged";S.fsub="trunc";S.lim=24;render();$("#sec-insp").scrollIntoView({behavior:"smooth"});}
    else if(a==="carry"){S.tab="flagged";S.fsub="carry";S.lim=24;render();$("#sec-insp").scrollIntoView({behavior:"smooth"});}
    else if(a==="suspect"){S.tab=D.exec.sus_n?"suspect":(D.exec.uf_n?"uf":"all");S.lim=24;render();$("#sec-insp").scrollIntoView({behavior:"smooth"});}
    else if(a==="bias"){const sr=$("#sec-runs");sr.scrollIntoView({behavior:"smooth"});sr.classList.remove("flash");void sr.offsetWidth;sr.classList.add("flash");}
    return;
  }
  const mc=e.target.closest("[data-pair]");
  if(mc){S.pair=mc.dataset.pair;S.tab="discord";S.pdir="all";S.lim=24;render();$("#sec-insp").scrollIntoView({behavior:"smooth"});return;}
  const tb=e.target.closest("[data-tab]");
  if(tb){S.tab=tb.dataset.tab;S.lim=24;render();return;}
  const pd=e.target.closest("[data-pdir]");
  if(pd){S.pdir=pd.dataset.pdir;S.lim=24;render();return;}
  const fs=e.target.closest("[data-fsub]");
  if(fs){S.fsub=fs.dataset.fsub;S.lim=24;render();return;}
  if(e.target.id==="clr-pair"){S.pair=null;S.tab="all";render();return;}
  if(e.target.id==="rst"){S.q="";S.fam="";S.sp="";S.fsub="all";S.lim=24;render();return;}
  if(e.target.id==="more"){S.lim+=24;render();return;}
  const zm=e.target.closest("[data-zoom]");
  if(zm){const uri=D.thumbs[zm.dataset.zoom];if(uri){$("#lb-img").src=uri;$("#lb").classList.add("on");}return;}
  if(e.target.closest("#lb")){$("#lb").classList.remove("on");$("#lb-img").removeAttribute("src");}
});
document.addEventListener("input",e=>{if(e.target.id==="q"){S.q=e.target.value;S.lim=24;render();}});
document.addEventListener("change",e=>{
  if(e.target.id==="fam"){S.fam=e.target.value;S.lim=24;render();}
  if(e.target.id==="sp"){S.sp=e.target.value;S.lim=24;render();}
});
document.addEventListener("keydown",e=>{if(e.key==="Escape"){$("#lb").classList.remove("on");$("#lb-img").removeAttribute("src");}});
render();
})();
</script>
</body>
</html>
"""

SHELL_OVERHEAD_BYTES = len(_HTML_TEMPLATE.replace("__DATA__", "").encode("utf-8"))


def render_html(sources=None, *, scorer=None, gold_set=None, top=20, compare=False,
                result=None, runs=None, items_by_id=None, gold_dir=None,
                max_items=250, max_thumbs=120, max_thumb_px=360):
    """Build a self-contained, zero-CDN interactive HTML forensic workbench."""
    if result is None or runs is None:
        if sources is None:
            raise ValueError("render_html requires either sources or (result, runs)")
        result, runs, items_by_id, gold_dir = F._audit_with_runs(
            sources, scorer=scorer, gold_set=gold_set, top=top, compare=compare
        )
    payload = _build_payload(
        result, runs, items_by_id=items_by_id, gold_dir=gold_dir,
        max_items=max_items, max_thumbs=max_thumbs, max_thumb_px=max_thumb_px,
    )
    return _HTML_TEMPLATE.replace("__DATA__", _safe_json_for_script(payload))


def write_html(path, *, sources=None, scorer=None, gold_set=None, top=20, compare=False,
               result=None, runs=None, items_by_id=None, gold_dir=None,
               max_items=250, max_thumbs=120, max_thumb_px=360):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = render_html(
        sources=sources, scorer=scorer, gold_set=gold_set, top=top, compare=compare,
        result=result, runs=runs, items_by_id=items_by_id, gold_dir=gold_dir,
        max_items=max_items, max_thumbs=max_thumbs, max_thumb_px=max_thumb_px,
    )
    out.write_text(html, encoding="utf-8")
    return out
