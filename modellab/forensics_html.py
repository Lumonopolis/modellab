"""Self-contained interactive HTML forensic workbench for `modellab forensics --html`."""

import base64, collections, hashlib, io, json, mimetypes, re
from pathlib import Path

from . import forensics as F

_IMG_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"})
_THINK_TAG_RE = re.compile(r"<(think|thinking|thought|reasoning)>([\s\S]*?)</\1>", re.I)
_THINK_OPEN_RE = re.compile(r"<(?:think|thinking|thought|reasoning)>([\s\S]*)$", re.I)
_PIL_IMAGE = False  # False=unloaded, None=unavailable, module=PIL.Image


def _get_pil_image():
    global _PIL_IMAGE
    if _PIL_IMAGE is not False:
        return _PIL_IMAGE
    try:
        from PIL import Image
        _PIL_IMAGE = Image
        return _PIL_IMAGE
    except ImportError:
        pass
    # bin/modellab starts with `python3 -S` for fast CLI startup; load site-packages lazily only when encoding thumbnails.
    try:
        import site
        site.main()
        from PIL import Image
        _PIL_IMAGE = Image
    except Exception:
        _PIL_IMAGE = None
    return _PIL_IMAGE


def _is_valid_image_bytes(raw):
    if not raw or len(raw) < 8:
        return False
    return (
        raw.startswith(b"\x89PNG\r\n\x1a\n")
        or raw.startswith(b"\xff\xd8\xff")
        or raw.startswith((b"GIF87a", b"GIF89a"))
        or (len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP")
    )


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


def _is_within(path, roots):
    try:
        rp = path.resolve(strict=True)
    except OSError:
        return False
    return any(rp.is_relative_to(root) for root in roots)


def _build_image_index(runs, gold_dir=None):
    """Collect per-run and gold media roots plus per-root relative/basename maps (zero cross-run bleed)."""
    gold_roots = []
    search_roots = []

    def _add_root(d, target_list, *, index_images=True):
        try:
            rd = Path(d).resolve(strict=True)
        except OSError:
            return None
        if rd.is_dir():
            if rd not in target_list:
                target_list.append(rd)
            if index_images and rd not in search_roots:
                search_roots.append(rd)
            return rd
        return None

    if gold_dir is not None:
        gd = Path(gold_dir)
        g_root = _add_root(gd, gold_roots, index_images=True)
        media_dir = gd / "media"
        if g_root is not None and not media_dir.is_symlink() and media_dir.is_dir():
            try:
                if media_dir.resolve(strict=True).is_relative_to(g_root):
                    _add_root(media_dir, gold_roots, index_images=True)
            except OSError:
                pass

    run_roots = []
    for run in runs:
        own = []
        src = run.get("source")
        if src and src != "<memory>":
            p = Path(src)
            if p.exists():
                log_parent = p.parent
                _add_root(log_parent, own, index_images=False)
                cur = log_parent.resolve()
                for _ in range(4):
                    img_dir = cur / "images"
                    if not img_dir.is_symlink() and img_dir.is_dir():
                        try:
                            if img_dir.resolve(strict=True).is_relative_to(cur):
                                _add_root(img_dir, own, index_images=True)
                        except OSError:
                            pass
                    if cur.parent == cur:
                        break
                    cur = cur.parent
        run_roots.append(own)

    root_maps = {}  # root -> (by_rel, by_name), each value Path or None if ambiguous within root
    for root in search_roots:
        r_rel, r_name = {}, {}
        stack = [(root, 0)]
        indexed = 0
        while stack and indexed < 8000:
            d, depth = stack.pop()
            try:
                entries = sorted(d.iterdir(), key=lambda x: x.name)
            except OSError:
                continue
            for ent in entries:
                if ent.name.startswith(".") or ent.is_symlink():
                    continue
                if ent.is_dir() and depth < 3:
                    stack.append((ent, depth + 1))
                elif ent.is_file() and ent.suffix.lower() in _IMG_EXTS and _is_within(ent, (root,)):
                    rp = ent.resolve()
                    rel = rp.relative_to(root).as_posix()
                    for rk in (rel, f"{root.name}/{rel}"):
                        prev_rel = r_rel.get(rk, False)
                        if prev_rel is False:
                            r_rel[rk] = rp
                        elif prev_rel != rp:
                            r_rel[rk] = None
                    prev = r_name.get(ent.name, False)
                    if prev is False:
                        r_name[ent.name] = rp
                    elif prev != rp:
                        r_name[ent.name] = None
                    indexed += 1
        root_maps[root] = (r_rel, r_name)
    return gold_roots, run_roots, root_maps


def _resolve_image_path(ref, *, log_dir=None, own_roots=(), gold_dir=None, gold_roots=(), root_maps=None):
    if not isinstance(ref, str) or not ref.strip() or ref.startswith("data:image/"):
        return None
    s = ref.strip()
    if s.startswith(("http://", "https://", "attachment://")) or "\x00" in s:
        return None
    p = Path(s)
    scope_roots = list(dict.fromkeys([*own_roots, *gold_roots]))
    if p.suffix.lower() not in _IMG_EXTS or not scope_roots:
        return None
    cands = []
    if p.is_absolute():
        cands.append(p)
    else:
        rel_posix = p.as_posix().lstrip("./")
        if log_dir is not None:
            cands.append(Path(log_dir) / p)
        for root in own_roots:
            cands.append(root / p)
            if len(p.parts) >= 2 and p.parts[0] == root.name:
                cands.append(root / Path(*p.parts[1:]))
        if gold_dir is not None:
            cands.extend([Path(gold_dir) / p, Path(gold_dir) / "media" / p.name])
        if root_maps:
            rel_hits = []
            for root in scope_roots:
                rm = root_maps.get(root)
                if not rm:
                    continue
                hit = rm[0].get(rel_posix, False)
                if hit is None:
                    rel_hits = [None, None]
                    break
                if hit is not False and hit not in rel_hits:
                    rel_hits.append(hit)
            if len(rel_hits) == 1 and rel_hits[0] is not None:
                cands.append(rel_hits[0])
    for cand in cands:
        if _is_within(cand, scope_roots):
            try:
                rp = cand.resolve(strict=True)
                if rp.is_file():
                    return rp
            except OSError:
                continue
    # Unique bare-filename fallback ONLY within this run's own + gold roots when basename is unambiguous.
    if not p.is_absolute() and len(p.parts) == 1 and root_maps:
        name_hits = []
        for root in scope_roots:
            rm = root_maps.get(root)
            if not rm:
                continue
            hit = rm[1].get(p.name, False)
            if hit is None:
                return None
            if hit is not False and hit not in name_hits:
                name_hits.append(hit)
        if len(name_hits) == 1 and _is_within(name_hits[0], scope_roots):
            return name_hits[0]
    return None


def _encode_thumb(ref, *, log_dir=None, own_roots=(), gold_dir=None, gold_roots=(), root_maps=None, max_px=340, cache=None):
    """Return (thumb_id, data_uri) or (None, None) for a validated image ref or data URI."""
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
        if not _is_valid_image_bytes(raw_bytes):
            return None, None
        if len(raw_bytes) <= 45_000 and mime in ("image/png", "image/jpeg", "image/webp", "image/gif"):
            tid = hashlib.sha256(raw_bytes).hexdigest()[:12]
            res = (tid, f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}")
            if cache is not None:
                cache[key] = res
            return res
    else:
        path = _resolve_image_path(
            s, log_dir=log_dir, own_roots=own_roots, gold_dir=gold_dir,
            gold_roots=gold_roots, root_maps=root_maps,
        )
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
        if not _is_valid_image_bytes(raw_bytes):
            return None, None
        mime = mimetypes.guess_type(path.name)[0] or "image/png"

    tid = hashlib.sha256(raw_bytes).hexdigest()[:12]
    data_uri = None
    PILImage = _get_pil_image()
    if PILImage is not None:
        try:
            with PILImage.open(io.BytesIO(raw_bytes)) as im:
                im.thumbnail((max_px, max_px))
                if im.mode not in ("RGB", "L"):
                    bg = PILImage.new("RGB", im.size, (255, 255, 255))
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
            data_uri = None
    if data_uri is None and len(raw_bytes) <= 140_000 and mime in ("image/png", "image/jpeg", "image/webp", "image/gif"):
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


def _json_key_diff(ans_raw, tgt_raw):
    """Return [[key, val_str, status], ...] (1=eq, 0=diff, -1=missing) using forensics._scalar_eq, or None if not JSON dicts."""
    ao = F._canon_dict(ans_raw)
    if ao is None:
        return None
    to = F._canon_dict(tgt_raw)
    out = []
    for k, v in ao.items():
        vs = json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else str(v)
        if to is not None and k in to:
            st = 1 if F._scalar_eq(v, to[k], case_sensitive_strings=True) else 0
        else:
            st = 2  # extra / untargeted key
        out.append([str(k), vs[:160], st])
    if to is not None:
        for k in to:
            if k not in ao:
                out.append([str(k), "missing", -1])
    return out


def _build_payload(result, runs, *, items_by_id=None, gold_dir=None, html_meta=None, max_items=250, max_thumbs=120, max_thumb_px=340):
    from . import forensics_compare as C

    seen_lb, labels = set(), []
    for run in runs:
        lb, k = run["model"], 2
        while lb in seen_lb:
            lb, k = f"{run['model']}#{k}", k + 1
        seen_lb.add(lb)
        labels.append(lb)

    # Reuse exact CLI compare metadata when present; compute lazily if caller passed (result, runs) directly.
    cmp_data = result.get("compare") or {}
    if html_meta is None:
        html_meta = {}
        if cmp_data:
            C.compare_runs(runs, suspects=result.get("suspect_targets"), items_by_id=items_by_id, top=max(len(cmp_data.get("universal_failures", [])), 20), html_meta=html_meta)

    pair_discord = html_meta.get("pair_discord", {})
    uf_by_key = html_meta.get("uf_by_key", {})
    recov_by_run = html_meta.get("recov_by_run", [set() for _ in runs])
    carry_by_run = html_meta.get("carry_by_run", [set() for _ in runs])

    collapsed = []
    raw_trunc_by_run = []
    raw_err_by_run = []
    log_dirs = []
    for run in runs:
        src = run.get("source")
        log_dirs.append(Path(src).parent if src and src != "<memory>" else None)
        tr_keys, er_keys = set(), set()
        for r in run["rows"]:
            k = (r["id"] or r["display_id"], r.get("family"), r.get("split"))
            if F._is_truncated(r):
                tr_keys.add(k)
            if r["error"] is not None:
                er_keys.add(k)
        raw_trunc_by_run.append(tr_keys)
        raw_err_by_run.append(er_keys)
        cmap = {}
        for r in F._collapse_epochs(run["rows"]):
            key = (r["id"] or r["display_id"], r.get("family"), r.get("split"))
            cmap[key] = r
        collapsed.append(cmap)

    # Exact (id, family, split) suspect & universal-failure lookups (preserving multi-scorer entries).
    sus_by_key = collections.defaultdict(list)
    for s in result.get("suspect_targets", []):
        sus_by_key[(s["id"], s.get("family"), s.get("split"))].append(s)

    def _uf_list(k):
        v = uf_by_key.get(k)
        if not v:
            return []
        return v if isinstance(v, list) else [(None, v)]

    all_keys = list(dict.fromkeys(k for cmap in collapsed for k in cmap))
    discord_keys = {k for a_ks, b_ks in pair_discord.values() for k in (*a_ks, *b_ks)}
    key_priority = {}
    for k in all_keys:
        iid = k[0]
        is_sus = k in sus_by_key
        is_uf = bool(_uf_list(k))
        is_trunc = any(k in raw_trunc_by_run[i] or k in raw_err_by_run[i] for i in range(len(runs)))
        is_recov = any(k in recov_by_run[i] for i in range(len(runs)))
        is_carry = any(k in carry_by_run[i] for i in range(len(runs)))
        is_disc = k in discord_keys
        prio = 0 if is_sus else (1 if is_uf else (2 if (is_carry or is_recov or is_trunc) else (3 if is_disc else 4)))
        key_priority[k] = (prio, iid, k[1] or "", k[2] or "")

    ordered_keys = sorted(all_keys, key=lambda k: key_priority[k])
    # Always preserve every suspect, universal-failure, flagged, and discordant item; apply max_items only to clean unflagged items.
    must_keep = [k for k in ordered_keys if key_priority[k][0] < 4]
    must_set = set(must_keep)
    rest_budget = max(0, max_items - len(must_keep))
    rest_keys = [k for k in ordered_keys if k not in must_set][:rest_budget]
    selected_keys = sorted(must_keep + rest_keys, key=lambda k: key_priority[k])

    gold_roots, run_roots, root_maps = _build_image_index(runs, gold_dir=gold_dir)
    thumb_cache, thumbs = {}, {}
    key_to_idx = {}
    key_sc_to_idx = {}
    named_scorers = sorted({run["scorer_name"] for run in runs if run.get("scorer_name")})
    split_by_scorer = len(named_scorers) >= 2

    items_out = []
    for k in selected_keys:
        iid, fam, split = k
        sus_entries = sus_by_key.get(k, [])
        uf_entries = _uf_list(k)
        # Split item cards by scorer whenever multiple distinct scorers are audited together so runs/flags/McNemar never mix.
        if split_by_scorer:
            present_scs = list(dict.fromkeys(
                runs[r_idx].get("scorer_name")
                for r_idx in range(len(labels))
                if k in collapsed[r_idx]
            ))
            entry_specs = [
                (
                    sc,
                    next((s for s in sus_entries if s.get("scorer") == sc), None),
                    next((u for u_sc, u in uf_entries if u_sc == sc), None),
                    [r_idx for r_idx in range(len(labels)) if runs[r_idx].get("scorer_name") == sc and k in collapsed[r_idx]],
                )
                for sc in present_scs
            ]
        else:
            sc_tag = (uf_entries[0][0] if uf_entries else (sus_entries[0].get("scorer") if sus_entries else None))
            entry_specs = [(sc_tag, sus_entries[0] if sus_entries else None, uf_entries[0][1] if uf_entries else None, list(range(len(labels))))]

        for sc_tag, sus, uf, run_indices in entry_specs:
            ref_r = next((collapsed[r_idx][k] for r_idx in run_indices if k in collapsed[r_idx]), None)
            if ref_r is None:
                continue
            tid = None
            if len(thumbs) < max_thumbs:
                for r_idx in run_indices:
                    cmap = collapsed[r_idx]
                    if k in cmap and cmap[k].get("image_ref"):
                        cand_tid, cand_uri = _encode_thumb(
                            cmap[k]["image_ref"], log_dir=log_dirs[r_idx], own_roots=run_roots[r_idx], gold_dir=gold_dir,
                            gold_roots=gold_roots, root_maps=root_maps,
                            max_px=max_thumb_px, cache=thumb_cache,
                        )
                        if cand_tid and cand_uri:
                            thumbs.setdefault(cand_tid, cand_uri)
                            tid = cand_tid
                            break
                if tid is None and items_by_id and iid in items_by_id:
                    gref = _gold_image_ref(items_by_id[iid])
                    if gref:
                        cand_tid, cand_uri = _encode_thumb(
                            gref, gold_dir=gold_dir, gold_roots=gold_roots,
                            root_maps=root_maps, max_px=max_thumb_px, cache=thumb_cache,
                        )
                        if cand_tid and cand_uri:
                            thumbs.setdefault(cand_tid, cand_uri)
                            tid = cand_tid

            inp = ref_r["input"] or (F._preview({fk: fv for fk, fv in items_by_id[iid].items() if fk != "id"}, limit=280) if items_by_id and iid in items_by_id else "")
            ref_tgt = "" if ref_r["target"] is None else str(ref_r["target"])
            models_out = []
            item_flags = []
            if sus:
                item_flags.append("suspect")
            if uf:
                item_flags.append("uf_" + uf["bucket"])
            any_trunc = any_err = any_recov = any_carry = False
            for r_idx in run_indices:
                r = collapsed[r_idx].get(k)
                if r is None:
                    continue
                tr = F._is_truncated(r) or (k in raw_trunc_by_run[r_idx])
                er = (r["error"] is not None) or (k in raw_err_by_run[r_idx])
                rf = F._is_refusal(r)
                rc = k in recov_by_run[r_idx]
                cy = k in carry_by_run[r_idx]
                any_trunc = any_trunc or tr
                any_err = any_err or er
                any_recov = any_recov or rc
                any_carry = any_carry or cy
                think_s, vis_s = _split_think(r["reply"], r.get("thinking", ""))
                ans_raw = r["answer"]
                if ans_raw is None:
                    ans_disp = "<refusal>" if rf else ("<truncated>" if F._is_truncated(r) else ("<error>" if r["error"] is not None else ("<tied>" if r.get("answer_tied") else "<unparsed>")))
                elif isinstance(ans_raw, (dict, list)):
                    ans_disp = json.dumps(ans_raw, ensure_ascii=False)
                else:
                    ans_disp = str(ans_raw)
                own_tgt = "" if r["target"] is None else str(r["target"])
                eff_tgt = own_tgt or ref_tgt
                kd = _json_key_diff(ans_raw, eff_tgt) if ans_raw is not None else None
                st_tag = "err" if er else ("trunc" if tr else ("refusal" if rf else ("recov" if rc else ("carry" if cy else ""))))
                m_rec = {
                    "m": r_idx,
                    "s": None if r["score"] is None else round(float(r["score"]), 4),
                    "a": ans_disp[:400],
                    "st": st_tag,
                    "fr": r.get("finish_reason") or "",
                    "err": (r["error"] or "")[:200],
                    "th": think_s,
                    "rp": vis_s,
                }
                if kd is not None:
                    m_rec["kd"] = kd
                if own_tgt and ref_tgt and own_tgt != ref_tgt:
                    m_rec["mt"] = own_tgt[:300]
                models_out.append(m_rec)
            if any_trunc:
                item_flags.append("trunc")
            if any_err:
                item_flags.append("err")
            if any_recov:
                item_flags.append("recov")
            if any_carry:
                item_flags.append("carry")
            item_idx = len(items_out)
            key_to_idx.setdefault(k, item_idx)
            if split_by_scorer or sc_tag is not None:
                key_sc_to_idx[(k, sc_tag)] = item_idx
            item_rec = {
                "id": iid,
                "fam": fam or "",
                "sp": split or "",
                "inp": inp[:320],
                "tgt": ref_tgt[:500],
                "th": tid,
                "fl": item_flags,
                "cons": sus["consensus_answer"] if sus else (uf["consensus_answer"] if uf else ""),
                "ag": f"{sus['agreeing_models']}/{sus['total_models']}" if sus else (f"{uf['agreeing_models']}/{uf['total_models']}" if uf else ""),
                "ms": models_out,
            }
            if sc_tag:
                item_rec["sc"] = sc_tag
            items_out.append(item_rec)

    mcnemar_out = []
    for pair in cmp_data.get("mcnemar", []):
        ia = labels.index(pair["model_a"]) if pair["model_a"] in labels else -1
        ib = labels.index(pair["model_b"]) if pair["model_b"] in labels else -1
        if ia < 0 or ib < 0:
            continue
        pair_sc = runs[ia].get("scorer_name") or runs[ib].get("scorer_name")
        a_ks, b_ks = pair_discord.get((ia, ib), ([], []))
        def _idx_for(k):
            return key_sc_to_idx.get((k, pair_sc), key_to_idx.get(k))
        mcnemar_out.append({
            "a": ia, "b": ib,
            "test": pair.get("test", "mcnemar"),
            "n": pair["n_shared"],
            "aa": pair["acc_a"], "ab": pair["acc_b"],
            "d": pair["delta"],
            "ao": pair["a_only"], "bo": pair["b_only"],
            "p": pair["p_value"], "sig": bool(pair["significant"]),
            "ai": [idx for k in a_ks if (idx := _idx_for(k)) is not None],
            "bi": [idx for k in b_ks if (idx := _idx_for(k)) is not None],
        })

    # Determine binary {0,1} vs nonbinary score mode per scorer group so graded/rubric scales never render "✓ 1".
    sc_bin = {}
    for r_idx, run in enumerate(runs):
        sc_k = run.get("scorer_name") if split_by_scorer else None
        is_b = all(r["score"] in (0.0, 1.0) for r in collapsed[r_idx].values() if r["score"] is not None)
        sc_bin[sc_k] = sc_bin.get(sc_k, True) and is_b

    fmt_by_run = cmp_data.get("format_penalties", {})
    cf_by_run = cmp_data.get("counterfactuals", {})
    runs_out = []
    for r_idx, (lb, rr) in enumerate(zip(labels, result["runs"])):
        t, b, h = rr["truncation"], rr["bias_collapse"], rr["hygiene"]
        fp = fmt_by_run.get(lb)
        cf = cf_by_run.get(lb)
        r_flags = [fl["kind"] for fl in (*t["flags"], *b["flags"], *h["flags"])]
        if fp:
            r_flags += [fl["kind"] for fl in fp.get("flags", [])]
        for fl in cmp_data.get("flags", []):
            if fl.get("model") == lb and fl["kind"] not in r_flags:
                r_flags.append(fl["kind"])
        sc_k = runs[r_idx].get("scorer_name") if split_by_scorer else None
        runs_out.append({
            "lb": lb,
            "sh": _short_model(lb),
            "bin": bool(sc_bin.get(sc_k, True)),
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

    tot_n = sum(r["n"] for r in runs_out)
    tot_tr = sum(r["tr"] for r in runs_out)
    max_wsh = max((r["wsh"] for r in runs_out if r["wsh"] is not None), default=None)
    bias_checked = any(rr["bias_collapse"].get("n", 0) > 0 for rr in result["runs"])
    bias_flags = [fl for fl in result["findings"] if fl["kind"] in ("choice_slot_bias", "dead_class_collapse", "constant_prediction")]
    trunc_flags = [fl for fl in result["findings"] if fl["kind"] in ("silent_truncation", "token_cap_risk", "wasted_spend", "truncated_fallback_parse", "sample_errors")]
    cf_flags = [fl for fl in result["findings"] if fl["kind"] == "counterfactual_regression"]
    cf_runs = [r["cf"] for r in runs_out if r["cf"]]
    cf_bin = all(
        c.get("test") != "sign_test"
        and (c.get("core_acc") is None or 0.0 <= c["core_acc"] <= 1.0)
        and (c.get("flip_acc") is None or 0.0 <= c["flip_acc"] <= 1.0)
        for c in cf_by_run.values()
    )
    worst_cf_d = min((c["d"] for c in cf_runs if c["d"] is not None), default=None)
    tot_carry = sum(c["cc"] for c in cf_runs)
    tot_shift = sum(c["cm"] for c in cf_runs)
    sus_finding = next((f for f in result["findings"] if f["kind"] == "suspect_gold_labels"), None)
    sus_shown = len(result.get("suspect_targets", []))
    sus_total = int(sus_finding["count"]) if sus_finding and sus_finding.get("count") is not None else sus_shown
    n_uf = cmp_data.get("universal_failure_total", len(cmp_data.get("universal_failures", [])))

    return {
        "passed": bool(result["passed"]),
        "n_findings": len(result["findings"]),
        "n_total_items": len(all_keys),
        "n_shown_items": len(selected_keys),
        "has_compare": "compare" in result,
        "exec": {
            "trunc_n": tot_tr, "tot_n": tot_n, "max_wsh": max_wsh, "trunc_flags": len(trunc_flags),
            "bias_flags": len(bias_flags), "bias_chk": bias_checked,
            "cf_n": len(cf_runs), "cf_flags": len(cf_flags), "cf_d": worst_cf_d, "cf_bin": cf_bin, "carry": tot_carry, "shift": tot_shift,
            "sus_n": sus_total, "sus_shown": sus_shown, "sus_chk": len(runs) >= 2, "uf_n": n_uf,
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
.kv-i.miss{background:var(--badbg);border-color:#fecaca;color:var(--bad);font-style:italic}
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
const fmtS=v=>v==null?"—":(v<0||v>1?v.toFixed(3):pct(v));
const fmtD=p=>p.d==null?"—":(p.test==="sign_test"&&(p.aa>1||p.ab>1||p.aa<0||p.ab<0)?((p.d>=0?"+":"")+p.d.toFixed(3)):sgn(p.d));
const usd=v=>v==null?"—":"$"+(v<1?v.toFixed(4):v.toFixed(2));
const pretty=s=>{
  const t=String(s==null?"":s).trim();
  if(t.startsWith("{")&&t.endsWith("}")){try{return JSON.stringify(JSON.parse(t),null,2)}catch(_){}}
  return t;
};
const fmtAns=m=>{
  if(!m.kd)return esc(m.a);
  return `<div class="kv">${m.kd.map(([k,v,st])=>{
    const cls=st===1?" eq":(st===0?" diff":(st===-1?" miss":""));
    return `<span class="kv-i${cls}"><span class="kv-k">${esc(k)}:</span>${esc(v)}</span>`;
  }).join("")}</div>`;
};
const S={
  tab:D.exec.sus_shown>0?"suspect":(D.exec.uf_n>0?"uf":(D.items.some(i=>i.fl.some(f=>f==="trunc"||f==="err"||f==="recov"||f==="carry"))?"flagged":"all")),
  q:"",fam:"",sp:"",pair:null,pdir:"all",fsub:"all",lim:24
};
const pairMap=new Map();
D.mcnemar.forEach(p=>{
  pairMap.set(p.a+","+p.b,{a:p.a,b:p.b,aa:p.aa,ab:p.ab,d:p.d,ao:p.ao,bo:p.bo,p:p.p,sig:p.sig,n:p.n,test:p.test,ai:p.ai,bi:p.bi});
  pairMap.set(p.b+","+p.a,{a:p.b,b:p.a,aa:p.ab,ab:p.aa,d:p.d==null?null:-p.d,ao:p.bo,bo:p.ao,p:p.p,sig:p.sig,n:p.n,test:p.test,ai:p.bi,bi:p.ai});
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
const cardMs=(it,pr)=>{
  if(S.tab!=="discord"||!pr)return it.ms;
  const out=[...it.ms];
  [pr.a,pr.b].forEach(mid=>{
    if(!out.some(m=>m.m===mid)){
      const sib=D.items.find(o=>o!==it&&o.id===it.id&&o.fam===it.fam&&o.sp===it.sp&&o.ms.some(m=>m.m===mid));
      if(sib)out.push(sib.ms.find(m=>m.m===mid));
    }
  });
  return out.length===it.ms.length?out:out.sort((x,y)=>x.m-y.m);
};
const filtered=()=>{
  const ql=S.q.trim().toLowerCase();
  const pr=S.tab==="discord"&&S.pair?pairMap.get(S.pair):null;
  const out=[];
  for(let i=0;i<D.items.length;i++){
    const it=D.items[i];
    if(!matchTab(it,i))continue;
    if(S.fam&&it.fam!==S.fam)continue;
    if(S.sp&&it.sp!==S.sp)continue;
    if(ql){
      const hay=(it.id+" "+it.fam+" "+it.sp+" "+it.tgt+" "+it.inp+" "+cardMs(it,pr).map(m=>m.a).join(" ")).toLowerCase();
      if(!hay.includes(ql))continue;
    }
    out.push([it,i]);
  }
  return out;
};
const render=()=>{
  const E=D.exec;
  const trCls=E.trunc_flags?"bad":(E.trunc_n?"warn":(E.tot_n?"ok":""));
  const biCls=E.bias_flags?"bad":(E.bias_chk?"ok":"");
  const cfCls=E.cf_flags?"bad":(E.cf_n?"ok":"");
  const suCls=E.sus_n?"bad":(E.uf_n?"warn":(E.sus_chk?"ok":""));
  const pr=S.pair?pairMap.get(S.pair):null;
  const tabCnt={
    suspect:E.sus_n>E.sus_shown?`${E.sus_shown}/${E.sus_n}`:String(D.items.filter(i=>hasFlag(i,"suspect")).length),
    uf:String(D.items.filter(i=>hasFlag(i,"uf_likely_gt_bug")||hasFlag(i,"uf_universal_hard")).length),
    discord:String(pr?(pr.ai.length+pr.bi.length):0),
    flagged:String(D.items.filter(i=>hasFlag(i,"trunc")||hasFlag(i,"err")||hasFlag(i,"recov")||hasFlag(i,"carry")).length),
    all:String(D.items.length)
  };
  const fmtCfD=v=>v==null?"—":(E.cf_bin?sgn(v):((v>=0?"+":"")+v.toFixed(3)));
  let html=`<div class="hdr"><div class="hdr-l"><h1>ModelLab Eval Forensics</h1><span class="pill ${D.passed?"ok":"bad"}">${D.passed?"CLEAN":`FLAGGED · ${D.n_findings}`}</span></div><div class="meta">${D.runs.length} run${D.runs.length===1?"":"s"} · ${D.n_total_items} item${D.n_total_items===1?"":"s"}${D.n_shown_items<D.n_total_items?` (${D.n_shown_items} indexed)`:""}</div></div>`;
  html+=`<div class="exec">
    <button class="ec ${trCls}" data-act="trunc"><div class="ec-t">Truncation &amp; Spend</div><div class="ec-v">${E.trunc_n}<span style="font-size:13px;color:var(--mut)"> / ${E.tot_n}</span></div><div class="ec-s">${E.tot_n?pct(E.trunc_n/E.tot_n):"0%"} truncated${E.max_wsh!=null?` · peak wasted ${pct(E.max_wsh)}`:""}${E.trunc_flags?` · ${E.trunc_flags} flag${E.trunc_flags>1?"s":""}`:""}</div></button>
    <button class="ec ${biCls}" data-act="bias"><div class="ec-t">Choice &amp; Collapse Bias</div><div class="ec-v">${E.bias_flags?E.bias_flags:(E.bias_chk?"Clean":"Unchecked")}</div><div class="ec-s">${E.bias_flags?`${E.bias_flags} slot/collapse flag${E.bias_flags>1?"s":""}`:(E.bias_chk?"No slot bias or dead classes":"Too few items/classes to test")}</div></button>
    <button class="ec ${cfCls}" data-act="carry"><div class="ec-t">Counterfactual Carryover</div><div class="ec-v">${E.cf_n?(E.shift?`${E.carry}/${E.shift}`:fmtCfD(E.cf_d)):"—"}</div><div class="ec-s">${E.cf_n?`worst Δ ${fmtCfD(E.cf_d)}${E.shift?` · ${pct(E.carry/E.shift)} carryover`:""}`:(D.has_compare?"No paired counterfactuals":"Unchecked (pass --compare)")}</div></button>
    <button class="ec ${suCls}" data-act="suspect"><div class="ec-t">Suspect Gold Labels</div><div class="ec-v">${E.sus_chk?E.sus_n:"—"}</div><div class="ec-s">${!E.sus_chk?"Needs ≥2 runs":(E.sus_n?(E.sus_n>E.sus_shown?`top ${E.sus_shown} of ${E.sus_n} shown`:"≥80% models agree vs gold"):"0 consensus-vs-gold items")}${E.uf_n?` · ${E.uf_n} universal fail${E.uf_n>1?"s":""}`:""}</div></button>
  </div>`;
  html+=`<section class="sec" id="sec-runs"><div class="sec-h"><h2>Models &amp; Flags</h2><span class="meta">${D.findings.length} finding${D.findings.length===1?"":"s"}</span></div><div class="scr"><table><thead><tr><th>Model</th><th class="num">n</th><th class="num">Overall</th><th class="num">Completed</th><th class="num">Trunc</th><th class="num">Spend</th>${D.has_compare?`<th class="num">Fmt Loss</th>`:""}<th>Flags</th></tr></thead><tbody>`;
  D.runs.forEach(r=>{
    const gap=r.acc!=null&&r.cacc!=null&&(r.cacc-r.acc)>=0.05;
    html+=`<tr><td><span style="font-family:var(--mono);font-weight:600" title="${esc(r.lb)}">${esc(r.lb)}</span></td><td class="num">${r.n}</td><td class="num">${fmtS(r.acc)}</td><td class="num"${gap?' style="color:var(--bad);font-weight:700"':""}>${fmtS(r.cacc)}</td><td class="num"${r.tr?' style="color:var(--bad);font-weight:600"':""}>${r.tr}</td><td class="num">${usd(r.usd)}</td>${D.has_compare?`<td class="num">${r.rec!=null?`${r.rec} (${pct(r.rloss)})`:"—"}</td>`:""}<td><div class="chips">${r.fl.length?r.fl.map(f=>`<span class="chip bad">${esc(f)}</span>`).join(""):`<span class="chip ok">clean</span>`}</div></td></tr>`;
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
        html+=`<td><button class="mc ${cls}${act?" act":""}" data-pair="${i},${j}" aria-pressed="${act?"true":"false"}" title="${esc(ra.lb)} vs ${esc(rb.lb)} (n=${p.n}, ${p.test})"><span class="mc-d">${fmtD(p)}</span><span class="mc-s">${p.ao}/${p.bo} · ${p.p<0.0001?"p<1e-4":"p="+p.p.toFixed(4)}${p.sig?" *":""}</span></button></td>`;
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
    const ma=D.runs[pr.a].sh,mb=D.runs[pr.b].sh,isBin=pr.test!=="sign_test";
    const lbA=isBin?`${esc(ma)}✓ ${esc(mb)}✗`:`${esc(ma)} &gt; ${esc(mb)}`;
    const lbB=isBin?`${esc(ma)}✗ ${esc(mb)}✓`:`${esc(mb)} &gt; ${esc(ma)}`;
    html+=`<div class="pbar"><strong>${esc(ma)} vs ${esc(mb)}</strong><span class="meta">Δ ${fmtD(pr)} · ${pr.p<0.0001?"p<1e-4":"p="+pr.p.toFixed(4)}</span>
      <button class="tab${S.pdir==="all"?" on":""}" data-pdir="all">All (${pr.ai.length+pr.bi.length})</button>
      <button class="tab${S.pdir==="a"?" on":""}" data-pdir="a">${lbA} (${pr.ai.length})</button>
      <button class="tab${S.pdir==="b"?" on":""}" data-pdir="b">${lbB} (${pr.bi.length})</button>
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
        if(S.tab==="discord"&&pr){
          const ma=D.runs[pr.a].sh,mb=D.runs[pr.b].sh,isBin=pr.test!=="sign_test";
          if(pr.ai.includes(idx))badges.push(`<span class="chip ok">${isBin?`${esc(ma)}✓ ${esc(mb)}✗`:`${esc(ma)} &gt; ${esc(mb)}`}</span>`);
          else if(pr.bi.includes(idx))badges.push(`<span class="chip bad">${isBin?`${esc(ma)}✗ ${esc(mb)}✓`:`${esc(mb)} &gt; ${esc(ma)}`}</span>`);
        }
        if(hasFlag(it,"trunc"))badges.push(`<span class="chip bad">Truncated</span>`);
        if(hasFlag(it,"err"))badges.push(`<span class="chip bad">Error</span>`);
        if(hasFlag(it,"recov"))badges.push(`<span class="chip acc">Format Recoverable</span>`);
        if(hasFlag(it,"carry"))badges.push(`<span class="chip warn">Carryover</span>`);
        const thUri=it.th?D.thumbs[it.th]:null;
        const showCons=Boolean(it.cons&&(hasFlag(it,"suspect")||hasFlag(it,"uf_likely_gt_bug")));
        const hasLeft=Boolean(thUri||it.inp||it.tgt||showCons);
        html+=`<article class="it"><div class="it-h"><div class="chips"><span class="it-id">${esc(it.id)}</span>${it.fam?`<span class="chip">${esc(it.fam)}</span>`:""}${it.sp?`<span class="chip">${esc(it.sp)}</span>`:""}${it.sc?`<span class="chip acc">${esc(it.sc)}</span>`:""}</div><div class="chips">${badges.join("")}</div></div><div class="it-b${hasLeft?"":" no-l"}">`;
        if(hasLeft){
          html+=`<div class="it-l">`;
          if(thUri)html+=`<img class="thumb" src="${thUri}" alt="${esc(it.id)}" data-zoom="${esc(it.th)}">`;
          if(it.tgt)html+=`<div class="box"><div class="box-k">Gold Target</div><pre class="pre">${esc(pretty(it.tgt))}</pre></div>`;
          if(showCons)html+=`<div class="box" style="border-color:#fecaca;background:var(--badbg)"><div class="box-k">Model Consensus (${esc(it.ag)})</div><pre class="pre">${esc(pretty(it.cons))}</pre></div>`;
          if(it.inp)html+=`<div class="box"><div class="box-k">Prompt</div><div>${esc(it.inp)}</div></div>`;
          html+=`</div>`;
        }
        html+=`<div class="it-r">`;
        cardMs(it,pr).forEach(m=>{
          const hi=S.tab==="discord"&&pr&&(m.m===pr.a||m.m===pr.b);
          const rBin=D.runs[m.m].bin;
          const scCls=m.s==null?"neu":(rBin?(m.s===1?"ok":"bad"):(m.s<=0?"bad":(m.s<1?"warn":"acc")));
          const scTxt=m.s==null?"—":(rBin?(m.s===1?"✓ 1":"✗ 0"):String(m.s));
          const stChip=m.st==="trunc"?`<span class="chip bad">trunc:${esc(m.fr||"limit")}</span>`:(m.st==="err"?`<span class="chip bad">error</span>`:(m.st==="refusal"?`<span class="chip warn">refusal</span>`:(m.st==="recov"?`<span class="chip acc">recoverable</span>`:(m.st==="carry"?`<span class="chip warn">carryover</span>`:""))));
          const hasDet=Boolean(m.th||m.rp||m.err);
          html+=`<div class="mr${hi?" hi":""}"><div class="mr-t"><span class="pill ${scCls}" style="padding:1px 7px;font-size:11px">${scTxt}</span><span class="mr-m" title="${esc(D.runs[m.m].lb)}">${esc(D.runs[m.m].sh)}</span>${stChip}${m.mt?`<span class="chip warn" title="${esc(m.mt)}">diff target</span>`:""}</div><div class="mr-a">${fmtAns(m)}</div>`;
          if(hasDet){
            html+=`<details><summary>${m.th?"&lt;think&gt; &amp; Reply":"Raw reply / details"}</summary>${m.err?`<div class="trc" style="border-color:#fecaca;background:var(--badbg)">${esc(m.err)}</div>`:""}${m.th?`<div class="trc thk">${esc(m.th)}</div>`:""}${m.rp?`<div class="trc">${esc(m.rp)}</div>`:""}</details>`;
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
    else if(a==="suspect"){S.tab=D.exec.sus_shown?"suspect":(D.exec.uf_n?"uf":"all");S.lim=24;render();$("#sec-insp").scrollIntoView({behavior:"smooth"});}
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
                result=None, runs=None, items_by_id=None, gold_dir=None, html_meta=None,
                max_items=250, max_thumbs=120, max_thumb_px=340):
    """Build a self-contained, zero-CDN interactive HTML forensic workbench."""
    if result is None or runs is None:
        if sources is None:
            raise ValueError("render_html requires either sources or (result, runs)")
        result, runs, items_by_id, gold_dir, html_meta = F._audit_with_runs(
            sources, scorer=scorer, gold_set=gold_set, top=top, compare=compare, collect_html=True
        )
    payload = _build_payload(
        result, runs, items_by_id=items_by_id, gold_dir=gold_dir, html_meta=html_meta,
        max_items=max_items, max_thumbs=max_thumbs, max_thumb_px=max_thumb_px,
    )
    return _HTML_TEMPLATE.replace("__DATA__", _safe_json_for_script(payload))


def write_html(path, *, sources=None, scorer=None, gold_set=None, top=20, compare=False,
               result=None, runs=None, items_by_id=None, gold_dir=None, html_meta=None,
               max_items=250, max_thumbs=120, max_thumb_px=340):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = render_html(
        sources=sources, scorer=scorer, gold_set=gold_set, top=top, compare=compare,
        result=result, runs=runs, items_by_id=items_by_id, gold_dir=gold_dir, html_meta=html_meta,
        max_items=max_items, max_thumbs=max_thumbs, max_thumb_px=max_thumb_px,
    )
    out.write_text(html, encoding="utf-8")
    return out
