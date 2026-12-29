"""Cross-model differential forensics: McNemar/sign test, universal-failure GT queue, counterfactual flips, format penalties."""

import collections, json, math, re
from fractions import Fraction

from . import forensics as F, report

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.I)
_THINK_END_RE = re.compile(r"</(?:think|thinking|thought|reasoning)>", re.I)
_ANS_RE = re.compile(r"(?<!wrong\s)(?<!incorrect\s)(?<!not\s)(?:\b(?:final\s+(?:answer|result|value|verdict|choice)|answer)\*{0,2}\s*(?:is\s*[:=]?|:|=)|####)\s*\*{0,2}((?:(?!(?:final\s+)?(?:answer|result|value|verdict|choice)\*{0,2}\s*(?:is|:|=)|\*\*|```)[^\n]){1,100})", re.I)
_RETRACT_RE = re.compile(r"\b(?:actually|wait|instead|correction|scratch|sorry|however|contradiction|contradicts|impossible|absurd|on\s+second\s+thought|recheck(?:ing|ed)?|double[- ]check(?:ing|ed)?|recalculat(?:ing|ed)|recomput(?:ing|ed)|reconsider(?:ing|ed)?|revised?\s+(?:answer|result|value)|final\s+(?:choice|option|selection|decision|response|result|value|output|number|verdict|prediction)|(?:do\s+not|don't)\s+return|is\s+(?:wrong|incorrect|false|invalid|ruled\s+out|eliminated)|correct\s+\w+\s+is|but\s+(?:the\s+)?(?:correct|right|true)|not\s+[A-Za-z0-9(\-\"]+)", re.I)
_HYPOTHETICAL_RE = re.compile(r"\b(?:suppose|assume|assuming|if|say|what\s+if|hypothetically|pretend|imagine|consider|don't\s+think|do\s+not\s+think|not\s+think|cannot\s+be|can't\s+be|isn't|is\s+not|never)\b", re.I)
_BOX_NEG_RE = re.compile(r"(?:\bnot|\bisn't|\baren't|\bnever|\bwrong|\bincorrect|\bcannot\s+be|\bcan't\s+be)\s*$", re.I)
_HEDGE_ALT_RE = re.compile(r"^(?:[,;:]\s*)?(?:or\b|versus\b|vs\.?\b|/\s*\S|and\s+(?:\*\*|\$|`|\\boxed|[A-HJ-Za-hj-z]\b|\d+))", re.I)
_BOX_ALT_BEFORE_RE = re.compile(r"(?:\\boxed\{[^}]*\}|\$[^$]+\$|\*\*[^*]+\*\*)\s*,?\s*(?:or|versus|vs\.?|/)\s*$", re.I)
_LATER_CONCLUDE_RE = re.compile(r"\b(?:is\s+not|i\s+choose|final\s+(?:answer|result|value|output|choice|verdict))\b|\bit\s+is\s+(?!the\b|a\b|an\b|not\b|clear\b|true\b|only\b|also\b|important\b|because\b|correct\b|right\b|valid\b|exact\b|accurate\b|complete\b|helpful\b|consistent\b|done\b|finished\b|verified\b|confirmed\b)[A-Za-z0-9(\-\"]+(?:\s*[.!?;]*)?$", re.I)
_TEX_WRAP_RE = re.compile(r"\\(?:text|textbf|textrm|mathrm|mathbf|operatorname)\{([^{}]*)\}")
_FLIP_RE = re.compile(r"(?:^|[^a-z])(?!(?:non|no|un)[-_]?)(?:flip|counterfactual|perturb|contrast|swap)", re.I)
_NEG_FLIP_RE = re.compile(r"(?:^|[^a-z])(?:non|no|un)[-_]?(?:flip|counterfactual|perturb|contrast|swap)", re.I)
_CORE_RE = re.compile(r"(?:^|[^a-z])(?:core|base|orig|original|clean|test|non[-_]?flip|no[-_]?swap|unperturbed)(?:$|[^a-z])", re.I)
_EXPLICIT_CORE_RE = re.compile(r"(?:^|[^a-z])(?:core|base|orig|original|clean|non[-_]?flip|no[-_]?swap|unperturbed)(?:$|[^a-z])", re.I)
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•]\s+|\(?[A-Za-z]\)[.\s]|(?:\d+|[A-Za-z])[.)]\s+)")
_mcnemar_p = lambda b, c: 1.0 if (m := b + c) == 0 else min(1.0, 2.0 * F._binom_upper_p(m - min(b, c), m, 0.5))


def _parse_json_dict(v):
    if isinstance(v, dict): return v
    try: return obj if isinstance(v, str) and v.lstrip().startswith("{") and isinstance(obj := json.loads(v), dict) else None
    except (ValueError, RecursionError): return None


def _extract_json_dict(text):
    # Pick whichever valid JSON object appears LAST in text (fenced or bare) so an earlier draft never overrides a later final object.
    dec, last, last_start, last_end, end = json.JSONDecoder(), None, -1, -1, 0
    for m in re.finditer(r"\{", text):
        if m.start() < end: continue
        try:
            obj, e = dec.raw_decode(text, m.start())
            if isinstance(obj, dict) and e >= last_end:
                last, last_start, last_end, end = obj, m.start(), e, e
        except (ValueError, RecursionError):
            pass
    for fm in _FENCE_RE.finditer(text):
        if fm.end() > last_end and (obj := _parse_json_dict(fm.group(1).strip())):
            last, last_start, last_end = obj, fm.start(), fm.end()
    return last, last_start, last_end


def _last_boxed(text):
    pos, last, last_start, last_end = text.find("\\boxed{"), None, -1, -1
    while pos != -1:
        i, depth = pos + 7, 1
        while i < len(text) and depth: depth += (text[i] == "{") - (text[i] == "}"); i += 1
        if depth == 0: last, last_start, last_end = _TEX_WRAP_RE.sub(r"\1", text[pos + 7:i - 1]).strip(), pos, i
        pos = text.find("\\boxed{", pos + 7)
    return last, last_start, last_end


def _norm_target_scalar(val):
    if not isinstance(val, str):
        return val
    s = val.strip()
    if len(s) >= 3 and s[0] == "(" and s[-1] == ")" and s[1:-1].isalnum():
        s = s[1:-1]
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    return s


def _clean_candidates(raw):
    """Return candidate cleaned answers (full cleaned clause first, then unambiguous single-option prefix if prose follows)."""
    s0 = raw.strip()
    if not s0:
        return []
    if re.match(r"^not\b", s0, re.I) or _RETRACT_RE.search(s0):
        return []
    # Unwrap leading LaTeX $...$ or bold **...** before stripping delimiters (e.g. "The final answer is $B$. I hope it is correct." or "$B$.").
    for pat in (r"^\$([^$]+?)\$(.*)$", r"^\*\*([^*]+?)\*\*(.*)$"):
        if (lm := re.match(pat, s0)):
            inner, rest = lm.group(1).strip(), lm.group(2).strip()
            if _HEDGE_ALT_RE.match(rest):
                return []
            if inner and (not rest or rest[0] in ".,;:! \t") and not (_RETRACT_RE.search(rest) or _LATER_CONCLUDE_RE.search(rest)):
                s0 = inner
                break
    s = s0.strip().strip("$*` ")
    if not s:
        return []
    if "\\boxed{" in s:
        bval, bstart, bend = _last_boxed(s)
        if bval is not None:
            before_b, after_b = s[:bstart], s[bend:]
            if re.match(r"^not\b", s, re.I) or _BOX_NEG_RE.search(before_b) or _RETRACT_RE.search(after_b) or _LATER_CONCLUDE_RE.search(after_b):
                return []
            return [bval] if bval else []
    if re.match(r"^not\b", s, re.I) or _RETRACT_RE.search(s):
        return []
    cands = []
    full = _norm_target_scalar(s.rstrip(".,;!"))
    if full:
        cands.append(full)
    # Strip trailing explanation prose only for unambiguous choice prefixes (e.g. "B) text", "(B) Paris", "H: Paris", "B - Paris", "B, because ..."),
    # never for hedged lists ("A, B", "12, or 15") or multi-token answers ("Paris, France", "x - y").
    m_choice = re.match(
        r"^(\([A-Za-z0-9]+\)|[A-Ja-j])(?:\s*([.):,-])\s+(.+)|\s+([A-Za-z0-9].*))$",
        s,
    )
    if m_choice:
        tok, sep, rest_p, rest_sp = m_choice.group(1), m_choice.group(2), m_choice.group(3), m_choice.group(4)
        trailing = rest_p if rest_p is not None else (rest_sp or "")
        if trailing and (_RETRACT_RE.search(trailing) or _LATER_CONCLUDE_RE.search(trailing)):
            return []
        is_paren = len(tok) >= 3 and tok[0] == "(" and tok[-1] == ")"
        hedged = bool(re.match(r"^(?:or|and)\b", trailing.strip(), re.I)) or (
            sep == "," and bool(re.match(r"^(?:[A-Ja-j](?:$|[\s.,;!?])|\d+(?:$|[\s.,;!?]))", trailing.strip(), re.I))
        )
        if not hedged and (is_paren or sep is not None):
            if sep == ",":
                allow_strip = bool(re.match(r"^(?:because|since|as|which|where|meaning|i\.e\.|for\b)", trailing.strip(), re.I))
            else:
                allow_strip = True
            if allow_strip:
                stripped = _norm_target_scalar(tok).rstrip(".,;!")
                if stripped and stripped not in cands:
                    cands.append(stripped)
    else:
        # Handle bare token followed by sentence period ("42. That satisfies...") or explicit causal clause ("42, because ...")
        m_sent = re.match(
            r"^([A-Za-z0-9_+-]+(?:[.,][A-Za-z0-9_+-]+)*)(?:\.\s+([A-Za-z].*)|,\s+((?:because|since|as|which|where|so\b).*))$",
            s, re.I,
        )
        if m_sent:
            trailing = m_sent.group(2) or m_sent.group(3) or ""
            if _RETRACT_RE.search(trailing) or _LATER_CONCLUDE_RE.search(trailing):
                return []
            tok = _norm_target_scalar(m_sent.group(1)).rstrip(".,;!")
            if tok and tok not in cands:
                cands.append(tok)
    return cands


def _clean_scalar(raw):
    cands = _clean_candidates(raw)
    return cands[-1] if cands else ""


def _bool_val(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        low = v.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    return None


def _val_eq(a, b, tol=0.0):
    stack = [(a, b)]
    while stack:
        x, y = stack.pop()
        bx, by = _bool_val(x), _bool_val(y)
        if bx is not None or by is not None:
            if bx is None or by is None or bx != by:
                return False
            continue
        dx, dy = _parse_json_dict(x), _parse_json_dict(y)
        if dx is not None and dy is not None:
            if set(dx) != set(dy):
                return False
            for k in dx:
                stack.append((dx[k], dy[k]))
            continue
        if isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                return False
            for xi, yi in zip(x, y):
                stack.append((xi, yi))
            continue
        fx, fy = F._exact_frac(x), F._exact_frac(y)
        if fx is not None and fy is not None:
            if tol > 0:
                if abs(fx - fy) > Fraction(tol):
                    return False
            elif fx != fy:
                return False
            continue
        if (fx is None) != (fy is None):
            return False
        sx, sy = str(x), str(y)
        if F._UNIT_CASE_RE.search(sx) or F._UNIT_CASE_RE.search(sy):
            if " ".join(sx.split()) != " ".join(sy.split()):
                return False
        elif report.normal(sx) != report.normal(sy):
            return False
    return True


def _same_target_scalar(a, b):
    stack = [(a, b)]
    while stack:
        x, y = stack.pop()
        bx, by = _bool_val(x), _bool_val(y)
        if bx is not None or by is not None:
            if bx is None or by is None or bx != by:
                return False
            continue
        dx, dy = _parse_json_dict(x), _parse_json_dict(y)
        if dx is not None and dy is not None:
            if set(dx) != set(dy):
                return False
            for k in dx:
                stack.append((dx[k], dy[k]))
            continue
        if isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                return False
            for xi, yi in zip(x, y):
                stack.append((xi, yi))
            continue
        fx, fy = F._exact_frac(x), F._exact_frac(y)
        if fx is not None and fy is not None:
            if fx != fy:
                return False
            continue
        if (fx is None) != (fy is None):
            return False
        # Preserve case and punctuation on target compatibility so "mW" != "MW" and "." != ",".
        if " ".join(str(x).split()) != " ".join(str(y).split()):
            return False
    return True


def _same_target(a, b, *, a_targets=None, b_targets=None, a_row=None, b_row=None, is_multiselect=False, has_alt_pos=False):
    if (
        a_row is not None and b_row is not None
        and F._is_multi_select_row(a_row, is_multiselect=is_multiselect, has_alt_pos=has_alt_pos)
        and F._is_multi_select_row(b_row, is_multiselect=is_multiselect, has_alt_pos=has_alt_pos)
    ):
        return _ms_tokset(F._multi_select_targets(a_row)) == _ms_tokset(F._multi_select_targets(b_row))
    ta = a_targets if a_targets is not None else ([a] if a is not None else [])
    tb = b_targets if b_targets is not None else ([b] if b is not None else [])
    if len(ta) > 1 or len(tb) > 1:
        if len(ta) != len(tb):
            return False
        used = [False] * len(tb)
        for x in ta:
            idx = next((i for i, y in enumerate(tb) if not used[i] and _same_target_scalar(x, y)), None)
            if idx is None:
                return False
            used[idx] = True
        return True
    return _same_target_scalar(a, b)


def _recover_answer(r, *, is_multiselect=False):
    reply, target = r["reply"], r["target"]
    if not reply.strip() or target is None: return None
    tail = _THINK_END_RE.split(reply)[-1].strip()
    if (t_obj := _parse_json_dict(target)):
        cand, json_start, json_end = _extract_json_dict(tail)
        if not cand or not all(k in cand for k in t_obj): return None
        line_start_j = tail.rfind("\n", 0, json_start) + 1
        before_json = tail[line_start_j:json_start]
        after_json = tail[json_end:]
        if _BOX_NEG_RE.search(before_json) or _RETRACT_RE.search(before_json) or _RETRACT_RE.search(after_json) or _LATER_CONCLUDE_RE.search(after_json):
            return None
        errs, ok = [], True
        for k, tv in t_obj.items():
            if type(tv) is int:
                ok = ok and _val_eq(tv, cand[k])
                errs.append(0.0 if ok else 1.0)
            elif isinstance(tv, float) and (tn := F._num(tv)) is not None and (cn := F._num(cand[k])) is not None:
                if tn == 0:
                    err = abs(cn); errs.append(err); ok = ok and err <= 1e-6
                else:
                    rel = abs(cn - tn) / abs(tn); errs.append(rel); ok = ok and rel <= 0.05
            elif not _val_eq(tv, cand[k]):
                ok = False
        return {"kind": "parser_dropped_json", "key_coverage": 1.0, "max_rel_err": F._r4(max(errs) if errs else 0.0), "likely_correct": True} if ok else None
    acc_targets = r["targets"] or [target]
    ans_m = list(_ANS_RE.finditer(tail))
    box_val, box_start, box_end = _last_boxed(tail)
    if box_val is not None:
        line_start_b = tail.rfind("\n", 0, box_start) + 1
        before_box = re.sub(r"(?:\$|\\[\(\[])+\s*$", "", tail[line_start_b:box_start])
        after_box = tail[box_end:]
        after_box_clean = after_box.lstrip("$\\)] \t")
        if _BOX_NEG_RE.search(before_box) or _BOX_ALT_BEFORE_RE.search(before_box) or _HEDGE_ALT_RE.match(after_box_clean) or _RETRACT_RE.search(after_box) or _LATER_CONCLUDE_RE.search(after_box):
            box_val, box_start, box_end = None, -1, -1
    ans_cands, ans_end = ([], -1)
    if ans_m:
        last_m = ans_m[-1]
        line_start = tail.rfind("\n", 0, last_m.start()) + 1
        before_ctx = tail[line_start:last_m.start()]
        after_tail = tail[last_m.end():]
        after_clean = after_tail.lstrip("*`$ \t")
        if not (_HYPOTHETICAL_RE.search(before_ctx) or _HEDGE_ALT_RE.match(after_clean) or _RETRACT_RE.search(after_tail) or _LATER_CONCLUDE_RE.search(after_tail)):
            ans_cands = _clean_candidates(last_m.group(1))
            ans_end = last_m.end()
    non_empty = [ln.strip() for ln in tail.splitlines() if ln.strip()]
    last_raw = non_empty[-1] if non_empty else ""
    prev_raw = non_empty[-2] if len(non_empty) >= 2 else ""
    is_list_tail = bool(_LIST_ITEM_RE.match(last_raw)) and (bool(_LIST_ITEM_RE.match(prev_raw)) or prev_raw.endswith(":"))
    if box_val is not None or ans_cands:
        if box_val is not None and ans_m and ans_m[-1].start() <= box_start and box_end <= ans_m[-1].end() + 4:
            final_cands = [box_val]
        else:
            final_cands = [box_val] if box_end >= ans_end else ans_cands
    elif ans_m or "\\boxed{" in tail:
        final_cands = []
    elif last_raw and len(last_raw) <= 40 and not is_list_tail:
        final_cands = _clean_candidates(last_raw)
    else:
        final_cands = []
    if is_multiselect and len(F._multi_select_targets(r)) > 1:
        ms_tset = _ms_tokset(F._multi_select_targets(r))
        allow_cmp = all(len(x) == 1 for x in ms_tset)
        for cand_val in final_cands:
            if ms_tset and _ms_tokset([cand_val], allow_compact=allow_cmp) == ms_tset:
                return {"kind": "parser_dropped_scalar", "recovered": cand_val, "likely_correct": True}
        return None
    for cand_val in final_cands:
        if any(_val_eq(cand_val, t) or _val_eq(cand_val, _norm_target_scalar(t)) for t in acc_targets):
            return {"kind": "parser_dropped_scalar", "recovered": cand_val, "likely_correct": True}
    return None


def _agg_items(rows):
    return F._collapse_epochs(rows)


def _ms_tokset(vals, *, allow_compact=False):
    flat = [x for v in vals for x in (v if isinstance(v, (list, tuple)) else (v,))]
    if allow_compact and len(flat) == 1:
        s = str(flat[0]).strip()
        if len(s) >= 2 and s.isalpha() and len(set(s.upper())) == len(s):
            return {F._canon_label(ch) for ch in s}
    return {F._canon_label(tok) for v in flat for tok in re.split(r"[,;\s]+", str(v)) if tok.strip()}


def _match_sig5_eq(row, cand, target):
    """Handle Inspect match(numeric=True) .5g rounding (e.g. 124456 -> '1.2446e+05')."""
    if str(row.get("scorer_name") or "").lower() != "match":
        return False
    fa, ft = F._num(cand), F._num(target)
    if fa is None or ft is None:
        return False
    return format(fa, ".5g") == format(ft, ".5g")


def _carry_answer_cands(flip):
    cands = [flip["answer"]]
    if (st := F._extract_stated_answer(flip["answer"])) is not None:
        cands.append(st)
        for c in _clean_candidates(st):
            if c not in cands:
                cands.append(c)
    if flip.get("reply") and str(flip.get("scorer_name") or "").lower() == "match":
        if (st_r := F._extract_stated_answer(flip["reply"])) is not None and st_r not in cands:
            cands.append(st_r)
    return cands


def _is_carryover(core, flip, *, is_multiselect=False, has_alt_pos=False):
    if not F._has_ans(flip) or (flip["score"] is not None and flip["score"] >= 0.999): return False
    stated = F._extract_stated_answer(flip["answer"])
    eff_ans = stated if stated is not None else flip["answer"]
    if F._is_multi_select_row(core, is_multiselect=is_multiselect, has_alt_pos=has_alt_pos) or F._is_multi_select_row(flip, is_multiselect=is_multiselect, has_alt_pos=has_alt_pos):
        core_set = _ms_tokset(F._multi_select_targets(core))
        flip_set = _ms_tokset(F._multi_select_targets(flip))
        ans_set = _ms_tokset([eff_ans], allow_compact=all(len(x) == 1 for x in (core_set | flip_set)))
        return bool(core_set and ans_set == core_set and ans_set != flip_set)
    core_ts = core.get("targets") or ([core["target"]] if core["target"] is not None else [])
    flip_ts = flip.get("targets") or ([flip["target"]] if flip["target"] is not None else [])
    cands = _carry_answer_cands(flip)
    for cand_a in cands:
        if any(_val_eq(cand_a, ct) for ct in core_ts) and not any(_val_eq(cand_a, ft) for ft in flip_ts):
            return True
    if any(_match_sig5_eq(flip, cand_a, ct) for cand_a in cands for ct in core_ts) and not any(_match_sig5_eq(flip, cand_a, ft) for cand_a in cands for ft in flip_ts):
        return True
    if (co := _parse_json_dict(core["target"])) and (fo := _parse_json_dict(flip["target"])) and (ao := _parse_json_dict(flip["answer"])):
        if (shifted := [k for k in co if k in fo and not _val_eq(co[k], fo[k])]):
            def _key_carry(k):
                cn, fn, an = F._exact_frac(co[k]), F._exact_frac(fo[k]), F._exact_frac(ao[k])
                if cn is not None and fn is not None and an is not None:
                    ac = abs(an - cn)
                    return ac <= max(Fraction(1, 10) * abs(fn - cn), Fraction(1, 10) * abs(cn), Fraction(1, 10**9)) and ac < abs(an - fn)
                return _val_eq(ao[k], co[k])
            return all(k in ao and _key_carry(k) for k in shifted)
    return False


def audit_format_penalties(rows, *, penalty_keys_out=None):
    """Separate completed parser-dropped answers from genuine reasoning, refusal, empty, and truncation failures."""
    can_recover = F._scorer_emits_answers(rows) or (
        not any(r["score"] > 0 for r in rows if r["score"] is not None)
        and all(r.get("scorer_name") is None for r in rows)
    )
    is_multiselect, has_alt_pos = F._detect_multi_target_mode(rows)
    penalties, reasoning_fail, refusal_fail, empty_fail, trunc_fail, err_fail, grader_fail, rec_credit = [], 0, 0, 0, 0, 0, 0, Fraction(0)
    for r in rows:
        if F._is_excluded(r): continue
        if F._is_scorer_failed(r):
            grader_fail += 1
            continue
        if r["score"] is None or r["score"] >= 0.999: continue
        if r["error"] is not None: err_fail += 1
        elif F._is_truncated(r): trunc_fail += 1
        elif F._is_refusal(r): refusal_fail += 1
        elif F._is_zeroed(r): continue
        elif str(r.get("score_reason") or "").strip().lower() == "no_response" or (r.get("has_reply_key") and not r["reply"].strip() and not F._has_ans(r) and not r.get("has_tool_calls")):
            empty_fail += 1
        elif (not F._has_ans(r) or (F._is_raw_completion_answer(r) and not str(r.get("scorer_name") or "").lower().startswith("model_graded"))) and not r.get("no_answer_field") and can_recover and (rec := _recover_answer(r, is_multiselect=F._is_multi_select_row(r, is_multiselect=is_multiselect, has_alt_pos=has_alt_pos))):
            penalties.append({"id": r["display_id"], **rec})
            if penalty_keys_out is not None:
                penalty_keys_out.add((r["id"] or r["display_id"], r.get("family"), r.get("split")))
            gain = Fraction(1) - Fraction(r["score"])
            if gain > 0:
                rec_credit += gain
        else: reasoning_fail += 1
    n, n_scored, rec_ok = len(rows), sum(1 for r in rows if r["score"] is not None and not F._is_excluded(r) and not F._is_scorer_failed(r)), len(penalties)
    try:
        raw_loss = float(rec_credit / n_scored) if n_scored else 0.0
    except OverflowError:
        raw_loss = None
    loss = F._r4(raw_loss) if raw_loss is not None else None
    loss_txt = f"+{loss * 100:.1f}pp" if loss is not None else "overflow"
    flags = [{"kind": "format_penalty", "count": rec_ok, "recoverable_correct": rec_ok, "parser_score_loss": loss, "ids": [x["id"] for x in penalties[:10]],
              "detail": f"{rec_ok} completed reply/replies dropped by strict parser ({loss_txt} recoverable): {', '.join(x['id'] for x in penalties[:5])}"}] if penalties else []
    return {"n": n, "n_scored": n_scored, "format_penalties": penalties, "recoverable_correct": rec_ok, "parser_score_loss": loss, "reasoning_failures": reasoning_fail, "refusal_failures": refusal_fail, "empty_failures": empty_fail, "truncation_failures": trunc_fail, "error_failures": err_fail, "grader_failures": grader_fail, "flags": flags}


def _orient_pair(a, b, *, directed_flip=None):
    is_flip = lambda r: bool((s := str(r.get("split") or "")) and _FLIP_RE.search(s) and not _NEG_FLIP_RE.search(s))
    is_exp_core = lambda r: bool((s := str(r.get("split") or "")) and _EXPLICIT_CORE_RE.search(s) and not is_flip(r))
    is_core = lambda r: bool((s := str(r.get("split") or "")) and _CORE_RE.search(s) and not is_flip(r))
    af, bf = is_flip(a), is_flip(b)
    if bf and not af: return a, b, True
    if af and not bf: return b, a, True
    ea, eb = is_exp_core(a), is_exp_core(b)
    if ea and not eb: return a, b, True
    if eb and not ea: return b, a, True
    if directed_flip is not None:
        return (b, a, True) if directed_flip is a else (a, b, True)
    ac, bc = is_core(a), is_core(b)
    if ac and not bc: return a, b, True
    if bc and not ac: return b, a, True
    return a, b, False


def audit_counterfactuals(rows, *, unchecked_out=None, carryover_keys_out=None):
    """Analyze paired core -> counterfactual/convention-flip regression and unshifted carry-over."""
    all_agg = _agg_items(rows)
    conflict_rows = [r for r in all_agg if r.get("input_conflict") or r.get("target_conflict") or r.get("pair_id_conflict")]
    if conflict_rows and unchecked_out is not None:
        unchecked_out.append(f"counterfactuals: excluded {len(conflict_rows)} item(s) with conflicting inputs, targets, or pair_id values across epochs")
    items = [
        r for r in all_agg
        if (r["error"] is None or (F._is_zeroed(r) and r["score"] is not None))
        and not F._is_excluded(r) and not F._is_scorer_failed(r)
        and not r.get("input_conflict") and not r.get("target_conflict") and not r.get("pair_id_conflict")
    ]
    by_id = {}
    by_pid = collections.defaultdict(list)
    for r in items:
        if r["id"]:
            by_id.setdefault(r["id"], []).append(r)
        if r.get("pair_id"):
            by_pid[(r["pair_id"], r.get("family"))].append(r)
    is_flip_fn = lambda r: bool((s := str(r.get("split") or "")) and _FLIP_RE.search(s) and not _NEG_FLIP_RE.search(s))
    is_core_fn = lambda r: bool((s := str(r.get("split") or "")) and _CORE_RE.search(s) and not is_flip_fn(r))
    is_explicit_core_fn = lambda r: bool((s := str(r.get("split") or "")) and _EXPLICIT_CORE_RE.search(s) and not is_flip_fn(r))
    _fam_ok = lambda a, b: not (a.get("family") and b.get("family") and a["family"] != b["family"])
    pairs, seen, grp, ambiguous, ambiguous_objs = [], set(), collections.defaultdict(list), 0, set()
    for r in items:
        if not (pid := r.get("pair_id")): continue
        gkey = (pid, r.get("family"))
        same_pid = by_pid[gkey]
        # Treat pid as a shared group ID when >=2 rows in the same family share pid with a recognized core+flip partition.
        if len(same_pid) >= 2 and any(is_flip_fn(x) for x in same_pid) and (
            any(is_explicit_core_fn(x) for x in same_pid)
            or (sum(1 for x in same_pid if is_core_fn(x)) == 1 and all(is_core_fn(x) or is_flip_fn(x) for x in same_pid))
        ):
            grp[gkey].append(r)
            continue
        cands = [o for o in by_id.get(pid, ()) if o is not r and _fam_ok(r, o) and o.get("pair_id") in (None, r["id"], o["id"])]
        if is_flip_fn(r):
            non_flip = [o for o in cands if not is_flip_fn(o)]
            exp_cores = [o for o in non_flip if is_explicit_core_fn(o)]
            cands = exp_cores or non_flip
        if len(cands) == 1:
            other = cands[0]
            key = tuple(sorted((id(r), id(other))))
            if key not in seen:
                seen.add(key)
                mutual = other.get("pair_id") == r["id"] and r["id"] != pid
                self_linked = r["id"] == pid
                core, flip, known_dir = _orient_pair(other, r, directed_flip=(None if (mutual or self_linked) else r))
                if not known_dir:
                    ambiguous += 1
                    ambiguous_objs.update((id(core), id(flip)))
                else:
                    pairs.append((core, flip))
        else:
            grp[gkey].append(r)
    dropped_grps = 0
    for pid, g in grp.items():
        if len(g) == 2:
            # Never pair two flip rows pointing to the same missing core against each other.
            if is_flip_fn(g[0]) and is_flip_fn(g[1]):
                continue
            core, flip, known_dir = _orient_pair(g[0], g[1])
            if not known_dir:
                ambiguous += 1
                ambiguous_objs.update((id(core), id(flip)))
            else:
                pairs.append((core, flip))
        elif len(g) > 2:
            cores = [r for r in g if is_core_fn(r)] or [r for r in g if not is_flip_fn(r)]
            if len(cores) == 1:
                c0 = cores[0]
                for fl in g:
                    if fl is not c0:
                        pairs.append((c0, fl))
            else:
                dropped_grps += 1
    paired_objs = {id(x) for pair in pairs for x in pair} | ambiguous_objs
    unpaired_meta = sum(
        1 for r in items
        if id(r) not in paired_objs and (r.get("pair_id") or is_flip_fn(r))
    )
    pid_conflicts = sum(1 for r in items if r.get("pair_id_conflict"))
    if pid_conflicts and unchecked_out is not None:
        unchecked_out.append(f"counterfactuals: {pid_conflicts} item(s) had conflicting pair_id values across epochs and were skipped")
    if dropped_grps and unchecked_out is not None:
        unchecked_out.append(f"counterfactuals: {dropped_grps} pair_id group(s) with >2 items and ambiguous core were skipped")
    if ambiguous and unchecked_out is not None:
        unchecked_out.append(f"counterfactuals: {ambiguous} pair(s) lacked core/flip split labels or directed link and were excluded from directional regression")
    if unpaired_meta and unchecked_out is not None:
        unchecked_out.append(f"counterfactuals: {unpaired_meta} row(s) carried pair_id/flip metadata but matched 0 core counterparts")
    if not pairs:
        return None
    c_sc, f_sc = [], []
    by_core = collections.defaultdict(list)
    cf_is_ms, cf_has_alt_pos = F._detect_multi_target_mode(items)
    n_shift, n_shift_meas, carry, n_inv, inv_keep, inv_pass = 0, 0, 0, 0, 0, 0
    for core, flip in pairs:
        if core["score"] is not None and flip["score"] is not None:
            c_sc.append(core["score"]); f_sc.append(flip["score"])
            by_core[id(core)].append((core["score"], flip["score"]))
        if core["target"] is not None and flip["target"] is not None and str(core["target"]).strip() and str(flip["target"]).strip():
            if not _same_target(core["target"], flip["target"], a_targets=core.get("targets"), b_targets=flip.get("targets"), a_row=core, b_row=flip, is_multiselect=cf_is_ms, has_alt_pos=cf_has_alt_pos):
                n_shift += 1
                if F._has_ans(flip):
                    co = _is_carryover(core, flip, is_multiselect=cf_is_ms, has_alt_pos=cf_has_alt_pos)
                    fl_ts = flip.get("targets") or ([flip["target"]] if flip["target"] is not None else [])
                    stated = F._extract_stated_answer(flip["answer"])
                    eff_ans = stated if stated is not None else flip["answer"]
                    fl_cands = _carry_answer_cands(flip)
                    eq_flip = any(_val_eq(cand_a, ft) or _match_sig5_eq(flip, cand_a, ft) for cand_a in fl_cands for ft in fl_ts) or (
                        F._is_multi_select_row(flip, is_multiselect=cf_is_ms, has_alt_pos=cf_has_alt_pos)
                        and _ms_tokset([eff_ans]) == _ms_tokset(F._multi_select_targets(flip))
                    )
                    full_comp = (
                        F._is_raw_completion_answer(flip)
                        or (
                            str(flip.get("scorer_name") or "").lower() == "match"
                            and isinstance(flip["answer"], str)
                            and len(flip["answer"].split()) >= 4
                            and all(len(str(t).split()) <= 2 for t in (*fl_ts, *(core.get("targets") or [core["target"]])))
                        )
                    )
                    if (not full_comp) or co or eq_flip or (stated is not None) or (flip["score"] is not None and flip["score"] >= 0.999):
                        n_shift_meas += 1
                        carry += int(co)
                        if co and carryover_keys_out is not None:
                            carryover_keys_out.add((flip["id"] or flip["display_id"], flip.get("family"), flip.get("split")))
            else:
                n_inv += 1
                if core["score"] is not None and flip["score"] is not None and core["score"] >= 0.999:
                    inv_pass += 1; inv_keep += int(flip["score"] >= 0.999)
    # Run paired sign/McNemar test once per unique core item so 1-core-to-K-flips never inflates statistical independence.
    b, c = 0, 0
    core_means_c, core_means_f = [], []
    for core_pairs in by_core.values():
        c_val = Fraction(core_pairs[0][0])
        f_val = sum((Fraction(fv) for _, fv in core_pairs), Fraction(0)) / len(core_pairs)
        core_means_c.append(c_val)
        core_means_f.append(f_val)
        b += int(c_val > f_val)
        c += int(f_val > c_val)
    ca, fa = F._mean(c_sc), F._mean(f_sc)
    try:
        ca_f = sum((Fraction(x) for x in c_sc), Fraction(0)) / len(c_sc) if c_sc else None
        fa_f = sum((Fraction(x) for x in f_sc), Fraction(0)) / len(f_sc) if f_sc else None
        raw_delta = float(fa_f - ca_f) if (ca_f is not None and fa_f is not None) else None
    except OverflowError:
        raw_delta = None
    try:
        cca_f = sum(core_means_c, Fraction(0)) / len(core_means_c) if core_means_c else None
        cfa_f = sum(core_means_f, Fraction(0)) / len(core_means_f) if core_means_f else None
        core_raw_delta = float(cfa_f - cca_f) if (cca_f is not None and cfa_f is not None) else None
    except OverflowError:
        core_raw_delta = None
    raw_carry = (carry / n_shift_meas) if n_shift_meas else None
    raw_p = _mcnemar_p(b, c) if by_core else None
    is_binary_cf = bool(c_sc) and all(v in (0.0, 1.0) for v in (*c_sc, *f_sc)) and all(cv in (0, 1) and fv in (0, 1) for cv, fv in zip(core_means_c, core_means_f))
    pass_to_fail = b if is_binary_cf else sum(1 for cv, fv in zip(core_means_c, core_means_f) if cv >= Fraction(999, 1000) and fv < Fraction(999, 1000))
    fail_to_pass = c if is_binary_cf else sum(1 for cv, fv in zip(core_means_c, core_means_f) if cv < Fraction(999, 1000) and fv >= Fraction(999, 1000))
    if n_shift > 0 and n_shift_meas < n_shift and unchecked_out is not None:
        unchecked_out.append(f"counterfactuals: carryover unmeasurable on {n_shift - n_shift_meas}/{n_shift} shifted pair(s) lacking parsed flip answer")
    inv_retention = (F._r4(inv_keep / inv_pass) if (inv_pass and all(0.0 <= s <= 1.0 for s in (*c_sc, *f_sc))) else None)
    return {"n_paired": len(pairs), "n_scored_pairs": len(c_sc), "n_scored_cores": len(by_core), "core_acc": F._r4(ca), "flip_acc": F._r4(fa),
            "delta": F._r4(raw_delta), "_raw_delta": raw_delta, "_core_raw_delta": core_raw_delta,
            "test": "mcnemar" if is_binary_cf else "sign_test",
            "core_gt_flip": b, "flip_gt_core": c,
            "core_pass_flip_fail": pass_to_fail, "core_fail_flip_pass": fail_to_pass,
            "mcnemar_p": round(raw_p, 6) if raw_p is not None else None, "p_value": round(raw_p, 6) if raw_p is not None else None, "_raw_mcnemar_p": raw_p,
            "n_shifted": n_shift, "n_shifted_measurable": n_shift_meas, "carryover_count": carry,
            "carryover_rate": F._r4(raw_carry), "_raw_carryover": raw_carry,
            "n_invariant": n_inv, "invariant_retention": inv_retention}


def compare_runs(runs, *, suspects=None, items_by_id=None, top=20, html_meta=None):
    """Run all 4 cross-model differential forensics analyses across 1+ loaded runs."""
    if html_meta is not None:
        html_meta.setdefault("pair_discord", {})
        html_meta.setdefault("uf_by_key", {})
        html_meta.setdefault("recov_by_run", [set() for _ in runs])
        html_meta.setdefault("carry_by_run", [set() for _ in runs])
    seen_lb, labels = set(), []
    for run in runs:
        lb, k = run["model"], 2
        while lb in seen_lb: lb, k = f"{run['model']}#{k}", k + 1
        seen_lb.add(lb); labels.append(lb)
    collapsed = []
    unchecked = []
    for lb, run in zip(labels, runs):
        cmap = {}
        for r in _agg_items(run["rows"]):
            if r["id"]:
                key = (r["id"], r.get("family"), r.get("split"))
                cmap[key] = r
        collapsed.append(cmap)
        unkeyed_n = sum(1 for r in run["rows"] if not r["id"])
        if unkeyed_n:
            unchecked.append(f"compare({lb}): {unkeyed_n} sample(s) lacked item id and were excluded from pairing")
    if len(runs) < 2:
        unchecked.append("compare: only 1 run supplied; pairwise McNemar and universal-failure queue require >=2 runs")
    mcnemar = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            if runs[i].get("scorer_name") and runs[j].get("scorer_name") and runs[i]["scorer_name"] != runs[j]["scorer_name"]:
                unchecked.append(f"compare({labels[i]} vs {labels[j]}): skipped McNemar due to differing scorers ({runs[i]['scorer_name']!r} vs {runs[j]['scorer_name']!r}); pass --scorer to align")
                continue
            shared_keys = sorted(set(collapsed[i]) & set(collapsed[j]), key=lambda k: (k[0], k[1] or "", k[2] or ""))
            sa, sb, b, c, dropped, target_diff, prompt_diff, cross_fmt = [], [], 0, 0, 0, 0, 0, False
            a_only_keys, b_only_keys = [], []
            for key in shared_keys:
                ra, rb = collapsed[i][key], collapsed[j][key]
                ra_ok = (ra["error"] is None or (F._is_zeroed(ra) and ra["score"] is not None)) and not F._is_excluded(ra) and not F._is_scorer_failed(ra) and ra["score"] is not None
                rb_ok = (rb["error"] is None or (F._is_zeroed(rb) and rb["score"] is not None)) and not F._is_excluded(rb) and not F._is_scorer_failed(rb) and rb["score"] is not None
                if not (ra_ok and rb_ok):
                    dropped += 1; continue
                if ra.get("target_conflict") or rb.get("target_conflict"):
                    target_diff += 1; continue
                if ra.get("input_conflict") or rb.get("input_conflict"):
                    prompt_diff += 1; continue
                if ra.get("input_hash") and rb.get("input_hash"):
                    if (ra.get("input_hash_kind") or "") == (rb.get("input_hash_kind") or ""):
                        if not F._inputs_compatible(ra, rb):
                            prompt_diff += 1; continue
                    else:
                        cross_fmt = True
                if ra["target"] is not None and rb["target"] is not None and not _same_target(ra["target"], rb["target"], a_targets=ra.get("targets"), b_targets=rb.get("targets"), a_row=ra, b_row=rb):
                    target_diff += 1; continue
                sa.append(ra["score"]); sb.append(rb["score"])
                if ra["score"] > rb["score"]:
                    b += 1
                    if html_meta is not None:
                        a_only_keys.append(key)
                elif rb["score"] > ra["score"]:
                    c += 1
                    if html_meta is not None:
                        b_only_keys.append(key)
            if html_meta is not None and sa:
                html_meta["pair_discord"][(i, j)] = (a_only_keys, b_only_keys)
            if not shared_keys:
                unchecked.append(f"compare({labels[i]} vs {labels[j]}): 0 shared item IDs")
            if dropped:
                unchecked.append(f"compare({labels[i]} vs {labels[j]}): {dropped} shared item(s) excluded due to error or missing score")
            if target_diff:
                unchecked.append(f"compare({labels[i]} vs {labels[j]}): {target_diff} shared item(s) excluded due to differing targets across runs")
            if prompt_diff:
                unchecked.append(f"compare({labels[i]} vs {labels[j]}): {prompt_diff} shared item(s) excluded due to differing prompts/inputs across runs")
            if cross_fmt:
                unchecked.append(f"compare({labels[i]} vs {labels[j]}): cross-format comparison; prompt-text identity unchecked across formats")
            if sa:
                aa, ab, pv = F._mean(sa), F._mean(sb), _mcnemar_p(b, c)
                try:
                    raw_d = float(sum((Fraction(a) - Fraction(bv) for a, bv in zip(sa, sb)), Fraction(0)) / len(sa))
                except OverflowError:
                    raw_d = None
                binary = all(v in (0.0, 1.0) for v in (*sa, *sb))
                mcnemar.append({"model_a": labels[i], "model_b": labels[j], "test": "mcnemar" if binary else "sign_test",
                                "n_shared": len(sa), "dropped_pairs": dropped, "target_mismatches": target_diff,
                                "acc_a": F._r4(aa), "acc_b": F._r4(ab), "delta": F._r4(raw_d),
                                "a_only": b, "b_only": c, "p_value": round(pv, 6), "significant": pv < 0.05})
    sus_by_key, universal = {(s["id"], s.get("family"), s.get("split"), s.get("scorer")): s for s in (suspects or [])}, []
    uniq_idx, seen_fp = [], set()
    for idx, run in enumerate(runs):
        fp = F._run_fingerprint(run)
        if fp and fp in seen_fp:
            continue
        if fp:
            seen_fp.add(fp)
        uniq_idx.append(idx)
    if len(uniq_idx) < len(runs):
        unchecked.append(f"universal_failures: ignored {len(runs) - len(uniq_idx)} duplicate copy/copies of an identical run")
    if len(uniq_idx) >= 2:
        uniq_named_scorers = sorted({runs[idx]["scorer_name"] for idx in uniq_idx if runs[idx].get("scorer_name")})
        uf_split_scorer = len(uniq_named_scorers) >= 2
        if uf_split_scorer:
            unchecked.append(f"universal_failures: runs use differing scorers ({', '.join(uniq_named_scorers)}); cross-scorer failures are not combined (pass --scorer to align)")
        run_mod_ids = {}
        for idx in uniq_idx:
            run = runs[idx]
            rmid = run.get("model_identity") or F._vote_mod_id(run.get("actual_model") or run.get("requested_model"))
            if rmid is None:
                row_mods = {m_id for r in run["rows"] for m in (r.get("actual_model"), r.get("requested_model")) if (m_id := F._vote_mod_id(m))}
                if len(row_mods) == 1:
                    rmid = next(iter(row_mods))
            run_mod_ids[idx] = rmid
        uf_same_model_drops, uf_prompt_diff = 0, 0
        scorer_groups = (
            [([idx for idx in uniq_idx if runs[idx].get("scorer_name") == sc], sc) for sc in uniq_named_scorers]
            + ([([idx for idx in uniq_idx if runs[idx].get("scorer_name") is None], None)] if any(runs[idx].get("scorer_name") is None for idx in uniq_idx) else [])
            if uf_split_scorer else [(uniq_idx, None)]
        )
        for grp_idx, grp_sc in scorer_groups:
            if len(grp_idx) < 2:
                continue
            grp_collapsed = [collapsed[idx] for idx in grp_idx]
            grp_rows_all = [r for cm in grp_collapsed for r in cm.values()]
            grp_is_ms, grp_has_alt = F._detect_multi_target_mode(grp_rows_all)
            def _uf_norm_ans(r):
                eff_a = F._effective_answer(r)
                if F._is_multi_select_row(r, is_multiselect=grp_is_ms, has_alt_pos=grp_has_alt):
                    ms_ts = sorted({F._canon_label(x) for x in F._multi_select_targets(r)})
                    return F._canon_multi_select(eff_a, allow_compact=all(len(x) == 1 for x in ms_ts))
                return F._canon_label(eff_a)
            for key in sorted(set().union(*grp_collapsed), key=lambda k: (k[0], k[1] or "", k[2] or "")):
                raw_scored = [
                    (idx, labels[idx], collapsed[idx][key])
                    for idx in grp_idx
                    if key in collapsed[idx]
                    and (collapsed[idx][key]["error"] is None or (F._is_zeroed(collapsed[idx][key]) and collapsed[idx][key]["score"] is not None))
                    and not F._is_excluded(collapsed[idx][key])
                    and not F._is_scorer_failed(collapsed[idx][key])
                    and collapsed[idx][key]["score"] is not None
                ]
                if len(raw_scored) < 2:
                    continue
                # Exclude items where models were graded against incompatible gold targets or prompts (check across all runs first).
                if any(r.get("target_conflict") or r.get("input_conflict") for _, _, r in raw_scored):
                    uf_prompt_diff += 1
                    continue
                ref_r = next((r for _, _, r in raw_scored if r["target"] is not None), None)
                if ref_r is not None and any(r["target"] is not None and not _same_target(ref_r["target"], r["target"], a_targets=ref_r.get("targets"), b_targets=r.get("targets"), a_row=ref_r, b_row=r) for _, _, r in raw_scored):
                    continue
                if any(not F._inputs_compatible(raw_scored[a][2], raw_scored[b][2]) for a in range(len(raw_scored)) for b in range(a + 1, len(raw_scored))):
                    uf_prompt_diff += 1
                    continue
                # If ANY run or epoch (including repeated seeds of one model or signed multi-epoch runs) had a positive score, it is never a universal failure.
                if any(r["score"] > 0.0 or r.get("any_epoch_pos") or r.get("any_epoch_passed") for _, _, r in raw_scored):
                    continue
                by_mod = collections.defaultdict(list)
                for idx, lb, r in raw_scored:
                    mid = runs[idx].get("model_identity") or F._vote_mod_id(r.get("actual_model")) or F._vote_mod_id(r.get("requested_model")) or run_mod_ids.get(idx)
                    mkey = ("mod", mid) if mid else ("anon", idx)
                    by_mod[mkey].append((lb, r))
                scored = []
                for grp in by_mod.values():
                    if len(grp) > 1:
                        uf_same_model_drops += len(grp) - 1
                    elig_grp = [pair for pair in grp if not F._is_truncated(pair[1]) and not F._is_refusal(pair[1]) and F._has_ans(pair[1])] or grp
                    cnts = collections.Counter(_uf_norm_ans(r) if F._has_ans(r) else "" for _, r in elig_grp)
                    mc = cnts.most_common(2)
                    pick = sorted(elig_grp, key=lambda pair: (-cnts[_uf_norm_ans(pair[1]) if F._has_ans(pair[1]) else ""], _uf_norm_ans(pair[1]) if F._has_ans(pair[1]) else "", pair[0]))[0]
                    if len(mc) > 1 and mc[0][1] == mc[1][1] and mc[0][0] != "":
                        pick = (pick[0], {**pick[1], "answer": None, "answer_tied": True})
                    scored.append(pick)
                if len(scored) < 2:
                    continue
                iid = key[0]
                row, sus = scored[0][1], sus_by_key.get((*key, grp_sc)) or sus_by_key.get((*key, None))
                ans_map = {lb: ("<refusal>" if F._is_refusal(r) else (_uf_norm_ans(r) if F._has_ans(r) else ("<tied>" if r.get("answer_tied") else ("<truncated>" if F._is_truncated(r) else "<unparsed>")))) for lb, r in scored}
                valid_a = [_uf_norm_ans(r) for _, r in scored if not F._is_truncated(r) and not F._is_refusal(r) and F._has_ans(r)]
                top_ans, top_n = collections.Counter(valid_a).most_common(1)[0] if valid_a else (None, 0)
                cons_ans = sus["consensus_answer"] if sus else top_ans
                # Count agreeing models strictly within the scored population (using the same numeric cluster rule as suspect_targets).
                if sus and cons_ans and str(cons_ans).startswith("~"):
                    c_num = F._num(str(cons_ans)[1:])
                    t_num = F._num(row["target"])
                    if c_num is not None and t_num is not None and abs(c_num - t_num) > 0:
                        s_nums = [v for _, r in scored if not F._is_truncated(r) and not F._is_refusal(r) and F._has_ans(r) and (v := F._num(F._effective_answer(r))) is not None]
                        cl = F._numeric_consensus_cluster(t_num, s_nums, side_ref=c_num)
                        agree_n = len(cl) if cl else top_n
                    else:
                        agree_n = top_n
                elif sus and cons_ans:
                    agree_n = sum(1 for a in valid_a if a == cons_ans)
                else:
                    agree_n = top_n
                inp = row["input"] or (F._preview({k: v for k, v in items_by_id[iid].items() if k != "id"}) if items_by_id and iid in items_by_id else "")
                uf_entry = {"id": iid, "bucket": "likely_gt_bug" if sus else "universal_hard", "target": row["target"], "consensus_answer": cons_ans,
                            "agreeing_models": agree_n, "total_models": len(scored), "agreement_rate": F._r4(agree_n / len(scored)), "input": inp, "model_answers": ans_map}
                universal.append(uf_entry)
                if html_meta is not None:
                    html_meta["uf_by_key"].setdefault(key, []).append((grp_sc, uf_entry))
        if uf_same_model_drops:
            unchecked.append(f"universal_failures: deduplicated {uf_same_model_drops} repeated-model vote(s) sharing the same model identity")
        if uf_prompt_diff:
            unchecked.append(f"universal_failures: {uf_prompt_diff} shared item(s) excluded due to differing prompts/inputs across runs")
        universal.sort(key=lambda u: (0 if u["bucket"] == "likely_gt_bug" else 1, 0 if u["total_models"] == len(uniq_idx) else 1, -u["agreeing_models"], -u["agreement_rate"], -u["total_models"], u["id"]))
    fmt_by_run, cf_by_run, flags = {}, {}, []
    for r_idx, (lb, run) in enumerate(zip(labels, runs)):
        p_keys = html_meta["recov_by_run"][r_idx] if html_meta is not None else None
        c_keys = html_meta["carry_by_run"][r_idx] if html_meta is not None else None
        fmt_by_run[lb] = (fp := audit_format_penalties(run["rows"], penalty_keys_out=p_keys)); flags += [{"model": lb, **fl} for fl in fp["flags"]]
        cf_notes = []
        if (cf := audit_counterfactuals(run["rows"], unchecked_out=cf_notes, carryover_keys_out=c_keys)) is not None:
            raw_delta = cf.pop("_raw_delta", None)
            core_raw_delta = cf.pop("_core_raw_delta", None)
            raw_carry = cf.pop("_raw_carryover", None)
            raw_p = cf.pop("_raw_mcnemar_p", None)
            cf_by_run[lb] = cf
            reg_hit = (
                cf.get("n_scored_cores", cf["n_scored_pairs"]) >= 6
                and raw_delta is not None and raw_delta <= -0.15 + 1e-12
                and (core_raw_delta is None or core_raw_delta <= -0.15 + 1e-12)
                and cf["core_gt_flip"] > cf["flip_gt_core"]
                and raw_p is not None and raw_p < 0.05
            )
            carry_hit = cf["n_shifted_measurable"] >= 5 and raw_carry is not None and raw_carry >= 0.50 - 1e-12
            if reg_hit or carry_hit:
                parts = []
                if reg_hit:
                    d_txt = f"{cf['delta']:+.3f}" if cf["delta"] is not None else "overflow"
                    parts.append(f"core={cf['core_acc']:.3f} -> flip={cf['flip_acc']:.3f} (delta={d_txt}, p={cf['mcnemar_p']:.4f})")
                if carry_hit: parts.append(f"carryover={cf['carryover_count']}/{cf['n_shifted_measurable']} ({cf['carryover_rate']*100:.1f}%)")
                flags.append({"model": lb, "kind": "counterfactual_regression", "n_paired": cf["n_paired"],
                              "delta": cf["delta"], "carryover_rate": cf["carryover_rate"], "detail": "; ".join(parts)})
        unchecked.extend(f"[{lb}] {u}" for u in cf_notes)
    return {"mcnemar": mcnemar, "universal_failures": universal[:top], "universal_failure_total": len(universal), "counterfactuals": cf_by_run, "format_penalties": fmt_by_run, "unchecked": unchecked, "flags": flags}


def format_compare(cmp):
    lines = []
    _f3 = lambda v: "n/a" if v is None else f"{v:.3f}"
    _fd = lambda v: "overflow" if v is None else f"{v:+.3f}"
    if cmp["mcnemar"]:
        lines += ["  Pairwise McNemar (shared items):"] + [f"    - {p['model_a']} vs {p['model_b']} (n={p['n_shared']}, {p.get('test', 'mcnemar')}): {_f3(p['acc_a'])} vs {_f3(p['acc_b'])} (delta={_fd(p['delta'])}, discordant={p['a_only']}/{p['b_only']}, p={p['p_value']:.4f}{' *' if p['significant'] else ' ns'})" for p in cmp["mcnemar"]]
    if cmp["counterfactuals"]:
        lines += ["  Paired counterfactual / convention-flip:"] + [
            f"    - [{lb}] n={cf['n_paired']}: "
            + (f"core={_f3(cf['core_acc'])} -> flip={_f3(cf['flip_acc'])} (delta={_fd(cf['delta'])}, p={cf['mcnemar_p']:.4f}" if cf["core_acc"] is not None else "unscored (")
            + (f", carryover={cf['carryover_count']}/{cf['n_shifted_measurable']} ({cf['carryover_rate']*100:.1f}%)" if cf["carryover_rate"] is not None else "")
            + (f", retention={cf['invariant_retention']*100:.1f}%" if cf["invariant_retention"] is not None else "") + ")"
            for lb, cf in cmp["counterfactuals"].items()
        ]
    if cmp["universal_failures"]:
        n_gt = sum(1 for u in cmp["universal_failures"] if u["bucket"] == "likely_gt_bug")
        lines += [f"  Universal-failure GT audit queue ({cmp['universal_failure_total']} total; {n_gt} likely GT bug in top {len(cmp['universal_failures'])}):"] + [f"    - [{u['bucket']}] {u['id']}: gold={u['target']!r} vs top={u['consensus_answer']!r} ({u['agreeing_models']}/{u['total_models']} agree)" for u in cmp["universal_failures"]]
    return lines
