"""Post-eval forensics: truncation traps, bias/collapse, suspect targets, and harness hygiene."""

import collections, hashlib, json, math, re, statistics, sys, zipfile, zlib
from fractions import Fraction
from pathlib import Path

from . import gold, report

TRUNCATED_REASONS = frozenset({
    "length", "max_tokens", "max_output_tokens", "max_completion_tokens",
    "model_length", "model_context_window_exceeded",
})
ERROR_FINISH_REASONS = frozenset({
    "error", "failed", "aborted", "cancelled", "canceled",
    "network_error", "timeout", "internal_error", "api_error",
})
REFUSAL_FINISH_REASONS = frozenset({
    "content_filter", "content_filtered", "safety", "recitation",
    "prohibited_content", "blocklist", "spii", "refusal", "guardrail_intervened",
})
MAX_SUBRUN_DEPTH = 100
MIN_CLASS_SUPPORT, BIAS_P_THRESHOLD, BIAS_DELTA_FLOOR = 5, 0.05, 0.10
_GRADES = {"C": 1.0, "CORRECT": 1.0, "TRUE": 1.0, "YES": 1.0, "I": 0.0, "INCORRECT": 0.0, "FALSE": 0.0, "NO": 0.0, "N": 0.0, "NOANSWER": 0.0, "P": 0.5}
_FULL_COMPLETION_SCORERS = frozenset({"includes", "model_graded_qa", "model_graded_fact"})
_REASONING_TAGS = (("<think>", "</think>"), ("<thinking>", "</thinking>"), ("<thought>", "</thought>"), ("<reasoning>", "</reasoning>"))
_THINK_END_RE = re.compile(r"</(?:think|thinking|thought|reasoning)>", re.I)
_TEX_WRAP_RE = re.compile(r"\\(?:text|textbf|textrm|mathrm|mathbf|operatorname)\{([^{}]*)\}")
_STATED_ANS_RE = re.compile(
    r"(?:(?:^|[\n\r.;,])\s*(?:(?:so|thus|therefore|hence)\b[,\s]*)?\*{0,2}(?:(?:the\s+(?:(?:correct|final|best)\s+)?)?(?:(?:final\s+)?answer|choice|option|verdict)\*{0,2}\s*(?:[:=]|\bis\b\s*[:=]?)\s*)([^\n\r]+)|(?:^|[\n\r])\s*####\s*(?=[-+$\d])([^\n\r]+))",
    re.I,
)
_NESTED_ANS_PFX_RE = re.compile(
    r"^\*{0,2}(?:the\s+(?:(?:correct|final|best)\s+)?)?(?:(?:final\s+)?answer|choice|option|verdict)\*{0,2}\s*(?:[:=]|\bis\b\s*[:=]?)\s*",
    re.I,
)
_STATED_RETRACT_RE = re.compile(r"\b(?:actually|wait|instead|correction|scratch|sorry|however|on\s+second\s+thought|recheck(?:ing|ed)?|final\s+(?:answer|result|value|choice|verdict))\b", re.I)
_TITLE_PREFIXES = frozenset({"mr", "mrs", "ms", "dr", "prof", "st", "sr", "jr", "mt", "vol", "fig"})


def _clean_stated_token(raw):
    s = raw.strip()
    while (nm := _NESTED_ANS_PFX_RE.match(s)):
        s = s[nm.end():].strip()
    # Unwrap leading **...** or $...$ before prose (e.g. "**B**. This is because..." or "$42$.") unless retracted afterward.
    for pat in (r"^\*\*([^*]+?)\*\*(.*)$", r"^\$([^$]+?)\$(.*)$"):
        if (lm := re.match(pat, s)):
            inner, rest = lm.group(1).strip(), lm.group(2).strip()
            if inner and (not rest or rest[0] in ".,;:! \t") and not _STATED_RETRACT_RE.search(rest):
                s = inner
                break
    while s:
        nxt = s.strip("$`'\"* \t").rstrip(".,;:!")
        if nxt == s:
            break
        s = nxt
    if not s:
        return None
    if (pm := re.fullmatch(r"\(([A-Za-z0-9]+)\)", s)):
        return pm.group(1)
    if (om := re.match(r"^\(?([A-Ja-j])\)\s+(.+)$", s)):
        return None if _STATED_RETRACT_RE.search(om.group(2)) else om.group(1)
    if (oc := re.match(r"^([A-J])(?::\s+|\s+[-–—]\s+|\s+(?:because|since)\b)(.*)$", s)):
        return None if _STATED_RETRACT_RE.search(oc.group(2)) else oc.group(1)
    if (nc := re.match(r"^([+-]?\d+(?:[.,]\d+)?)\s+(?:because|since)\b(.*)$", s, re.I)):
        return None if _STATED_RETRACT_RE.search(nc.group(2)) else nc.group(1)
    # Drop trailing explanatory sentence ("42. This is because x", "42, because ...") while preserving titles like "Dr. Smith".
    if (ms := re.match(r"^([A-Za-z0-9_+-]+(?:[.,][A-Za-z0-9_+-]+)*)(?:\.\s+([A-Za-z].*)|,\s+((?:because|since|as|which|where|so\b).*))$", s, re.I)):
        trailing = ms.group(2) or ms.group(3) or ""
        if _STATED_RETRACT_RE.search(trailing):
            return None
        tok = ms.group(1).strip("$`'\"* ").rstrip(".,;:!")
        if tok and tok.lower() not in _TITLE_PREFIXES:
            return tok
    if _STATED_RETRACT_RE.search(s):
        return None
    return s


def _extract_stated_answer(val):
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    had_think = bool(_THINK_END_RE.search(s))
    if had_think:
        s = _THINK_END_RE.split(s)[-1].strip()
        if not s:
            return None
    box_cand, box_start, box_end = None, -1, -1
    if (bidx := s.rfind("\\boxed{")) != -1:
        depth, i, start = 1, bidx + 7, bidx + 7
        while i < len(s) and depth > 0:
            if s[i] == "{": depth += 1
            elif s[i] == "}": depth -= 1
            i += 1
        if depth == 0 and (inner := s[start:i - 1].strip()):
            after_box = s[i:]
            if not _STATED_RETRACT_RE.search(after_box):
                while True:
                    unwrapped = _TEX_WRAP_RE.sub(r"\1", inner)
                    if unwrapped == inner:
                        break
                    inner = unwrapped
                if (cleaned := _clean_stated_token(inner)):
                    box_cand, box_start, box_end = cleaned, bidx, i
    ans_cand, ans_end = None, -1
    if (ms := list(_STATED_ANS_RE.finditer(s))):
        last_m = ms[-1]
        if not _STATED_RETRACT_RE.search(s[last_m.end():]):
            raw_cap = last_m.group(1) if last_m.group(1) is not None else last_m.group(2)
            if (cleaned := _clean_stated_token(raw_cap)):
                ans_cand, ans_end = cleaned, last_m.end()
    if box_cand is not None or ans_cand is not None:
        if box_cand is not None and ans_cand is not None:
            if ms and ms[-1].start() <= box_start and box_end <= ms[-1].end() + 4:
                return box_cand
            return box_cand if box_end >= ans_end else ans_cand
        return box_cand if box_cand is not None else ans_cand
    if (pm := re.fullmatch(r"\(([A-Za-z0-9]+)\)", s)):
        return pm.group(1)
    if had_think and "\n" not in s and len(s) <= 40:
        return _clean_stated_token(s)
    return None


def _is_raw_completion_answer(r):
    sn = str(r.get("scorer_name") or "").lower()
    if sn in _FULL_COMPLETION_SCORERS:
        return True
    if sn in ("match", "exact", "f1") and isinstance(r["answer"], str) and r["reply"].strip():
        return r["answer"].strip() == r["reply"].strip()
    return False


def _effective_answer(r):
    if _is_raw_completion_answer(r) and (st := _extract_stated_answer(r["answer"])) is not None:
        return st
    return r["answer"]


def _detect_multi_target_mode(rows):
    non_fc = [r for r in rows if not _is_raw_completion_answer(r)]
    has_alt = any(len(r["targets"]) > 1 and r["score"] is not None and r["score"] > 0 and _answers_match_target(r) for r in non_fc)
    is_ms = any(len(r["targets"]) > 1 and r["score"] is not None and r["score"] > 0 and not _answers_match_target(r) for r in non_fc)
    return is_ms, has_alt
_PROV_RE = re.compile(r"^(?:openai-api/[^/]+/|openai/|anthropic/|google/|vertex/|bedrock/|together/|openrouter/|vllm/|hf/|ollama/|mockllm/|models/)+")
_BEDROCK_RE = re.compile(r"^(?:(?:us|eu|apac|global)\.)?(?:anthropic|meta|amazon|mistral|cohere)\.")
_ROUTE_TAG_RE = re.compile(r":(?:free|nitro|extended|floor|beta)$")
_SNAP_RE = re.compile(r"(?:[-:@](?:20\d{2}-?\d{2}-?\d{2}|(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])|(?:exp|preview)-\d{2}-\d{2}|latest|v\d+:\d+|\d{3}))+$")
_LOSSLESS_RE = re.compile(r"\.(?:png|tiff?|bmp)(?:$|[?#])", re.I)
_KB_FULL_UUID_RE = re.compile(r"-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_KB_SHORT_HEX_RE = re.compile(r"-[0-9a-f]{8}$")
_KB_ANY_SUFFIX_RE = re.compile(r"(?:-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|-[0-9a-f]{8})$")
_KB_JUDGE_ID_RE = re.compile(r"(?:^|[^a-z])(?:judge|assess(?:ment)?|grader?|grading|evaluator|critique|rubric)(?:$|[^a-z])", re.I)
_KB_JUDGE_PROMPT_RE = re.compile(r"\b(?:you\s+are\s+(?:a|an)\s+(?:[\w-]+\s+){0,4}(?:judge|evaluator|grader)|assess\s+(?:the|this)\s+response|evaluate\s+whether\s+the\s+response|grade\s+this\s+response|rate\s+this\s+response|score\s+this\s+response|judge\s+the\s+following)\b", re.I)
_UNIT_CASE_RE = re.compile(r"\d\s*(?:[munpkMGT]?(?:[Bb]ps|[Bb]/s)|[munpkMGT](?:W|Hz|V|A|F|H|J|N|Pa|S|T|Wb|lm|lx|Bq|Gy|Sv|eV|B|b|s|m|g|L|mol|cd))\b")
_PATH_KEYS = ("image", "img", "file", "path", "src", "media", "pane")
_has_ans = lambda r: r["answer"] is not None and (isinstance(r["answer"], (dict, list)) or str(r["answer"]).strip() != "")
_hash_ans = lambda v: json.dumps(v, sort_keys=True, ensure_ascii=False) if isinstance(v, (dict, list)) else v
_truthy_flag = lambda v: (v.strip().lower() not in ("", "0", "false", "no", "none", "off", "null")) if isinstance(v, str) else bool(v)
_p95 = lambda xs: xs[min(len(xs) - 1, math.ceil(0.95 * len(xs)) - 1)]
def _is_finite_num(v):
    if v is None or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except (OverflowError, TypeError):
        return False


_r4 = lambda v: None if not _is_finite_num(v) else round(float(v), 4)
_is_jpeg = lambda u: isinstance(u, str) and u.lower().startswith(("data:image/jpeg", "data:image/jpg"))
_is_png = lambda u: isinstance(u, str) and u.lower().startswith(("data:image/png", "data:image/tiff", "data:image/bmp"))
_is_kb = lambda d: isinstance(d, dict) and isinstance(d.get("taskVersion"), dict) and any(k in d for k in ("conversations", "subruns", "modelVersion", "state"))


def _mean(xs):
    if not xs:
        return None
    try:
        val = float(sum((Fraction(x) for x in xs), Fraction(0)) / len(xs))
    except (OverflowError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _kb_completed(st):
    u = str(st or "").strip().upper()
    return not u or u in ("COMPLETED", "BENCHMARK_TASK_RUN_STATE_COMPLETED", "SUCCESS")


def _is_err_reason(s):
    if not s:
        return False
    low = str(s).strip().lower().rsplit(".", 1)[-1]
    return low in ERROR_FINISH_REASONS or low.endswith("_error") or low.startswith("error")


def _is_trunc_reason(s):
    if not s:
        return False
    low = str(s).strip().lower().rsplit(".", 1)[-1]
    return low in TRUNCATED_REASONS or any(low.endswith("_" + t) for t in TRUNCATED_REASONS)


def _is_refusal_reason(s):
    if not s:
        return False
    low = str(s).strip().lower().rsplit(".", 1)[-1]
    return low in REFUSAL_FINISH_REASONS or any(low.endswith("_" + r) for r in REFUSAL_FINISH_REASONS)


def _is_refusal(r):
    return _is_refusal_reason(r.get("finish_reason")) or str(r.get("score_reason") or "").strip().lower() == "refusal"


def _is_zeroed(r):
    return str(r.get("score_reason") or "").strip().lower() == "zeroed"


def _is_excluded(r):
    return str(r.get("score_reason") or "").strip().lower() == "excluded"


def _is_scorer_failed(r):
    rsn = str(r.get("score_reason") or "").strip().lower()
    return rsn in ("scoring_failed", "grader_failed") or bool(r.get("missing_scorer"))


def _norm_model_parts(s):
    raw = _ROUTE_TAG_RE.sub("", str(s).strip().rstrip("/").lower())
    raw = _PROV_RE.sub("", raw)
    parts = [p for p in raw.split("/") if p]
    org = parts[-2] if len(parts) >= 2 and parts[-2] not in ("models", "local") else ""
    leaf = _BEDROCK_RE.sub("", parts[-1] if parts else "")
    leaf = re.sub(r"(?<=\d)\.(?=\d)", "-", leaf)
    m = _SNAP_RE.search(leaf)
    snap = m.group(0) if m else ""
    base = _SNAP_RE.sub("", leaf)
    base = re.sub(r"^(claude-(?:sonnet|opus|haiku)-\d+)-0$", r"\1", base)
    return org, base, snap


def _norm_model(s, *, keep_snap=False):
    org, base, snap = _norm_model_parts(s)
    if keep_snap and snap and snap not in ("-latest", ":latest", "@latest"):
        leaf = base + re.sub(r"^[-:@]", "-", snap)
    else:
        leaf = base
    return f"{org}/{leaf}" if org else leaf


def _is_unspecified_model(name):
    if not name:
        return True
    raw = str(name).strip().lower()
    if raw in ("none", "none/none", "default_model"):
        return True
    org, base, _ = _norm_model_parts(raw)
    return not base or base == "default_model" or (base == "none" and org in ("", "none"))


def _models_match(req, act):
    if not req or not act:
        return False
    if _is_unspecified_model(req) or _is_unspecified_model(act):
        return True
    r_org, r_base, r_snap = _norm_model_parts(req)
    a_org, a_base, a_snap = _norm_model_parts(act)
    if not r_base or not a_base:
        return False
    if str(req).strip().lower().startswith("mockllm/") and a_base == "mockllm":
        return True
    if r_org and a_org and r_org != a_org:
        return False
    if r_base != a_base and not (r_base.endswith("--" + a_base) or a_base.endswith("--" + r_base)):
        return False
    # Treat -latest as an unpinned alias; normalize @/: vs - snapshot separators (e.g. Vertex @20241022 == -20241022).
    r_pin = "" if r_snap in ("-latest", ":latest", "@latest") else re.sub(r"^[-:@]", "-", r_snap)
    a_pin = "" if a_snap in ("-latest", ":latest", "@latest") else re.sub(r"^[-:@]", "-", a_snap)
    if r_pin and a_pin and r_pin != a_pin:
        r_has_v, a_has_v = bool(re.search(r"[-:@]v\d+:\d+$", r_pin)), bool(re.search(r"[-:@]v\d+:\d+$", a_pin))
        if r_has_v and a_has_v:
            return False
        r_ver = re.sub(r"[-:@]v\d+:\d+$", "", r_pin)
        a_ver = re.sub(r"[-:@]v\d+:\d+$", "", a_pin)
        if r_ver != a_ver:
            return False
    return True


def _num(val, *, grades=False):
    if isinstance(val, bool):
        return (1.0 if val else 0.0) if grades else None
    if type(val) is int:
        try:
            f = float(val)
            return val if math.isfinite(f) else None
        except OverflowError:
            return None
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, str):
        s = val.strip()
        if grades and s.upper() in _GRADES:
            return _GRADES[s.upper()]
        if re.fullmatch(r"[+-]?\d+", s):
            try:
                iv = int(s)
                return iv if _is_finite_num(iv) else None
            except (ValueError, OverflowError):
                return None
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except (ValueError, OverflowError):
            return None
    return None


def _exact_int(val):
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if re.fullmatch(r"[+-]?\d+", s):
            try:
                return int(s)
            except ValueError:
                return None
    return None


_EXP_RE = re.compile(r"[eE]([+-]?\d+)$")
_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")


def _exact_frac(val):
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        # Use decimal shortest-roundtrip string so float 0.1 matches stringified JSON target "0.1".
        return Fraction(str(val))
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 100:
            return None
        if _THOUSANDS_RE.match(s):
            s = s.replace(",", "")
        try:
            f = float(s)
        except (ValueError, OverflowError):
            return None
        if not math.isfinite(f):
            return None
        if (em := _EXP_RE.search(s)):
            try:
                exp_v = int(em.group(1))
                if abs(exp_v) > 325:
                    mantissa = s[:em.start()]
                    return Fraction(0) if not re.search(r"[1-9]", mantissa) else None
            except ValueError:
                return None
        try:
            return Fraction(s)
        except (ValueError, OverflowError):
            return None
    return None


def _canon_dict(v):
    if isinstance(v, dict):
        return v
    if isinstance(v, str) and v.lstrip().startswith("{"):
        try:
            obj = json.loads(v)
            return obj if isinstance(obj, dict) else None
        except (ValueError, RecursionError):
            return None
    return None


def _scalar_eq(a, b, *, case_sensitive_strings=False):
    stack = [(a, b)]
    while stack:
        x, y = stack.pop()
        dx, dy = _canon_dict(x), _canon_dict(y)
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
        if not (case_sensitive_strings and isinstance(x, str) and isinstance(y, str) and (re.fullmatch(r"[+-]?0\d+", x.strip()) or re.fullmatch(r"[+-]?0\d+", y.strip()))):
            fx, fy = _exact_frac(x), _exact_frac(y)
            if fx is not None and fy is not None:
                if fx != fy:
                    return False
                continue
            if (fx is None) != (fy is None):
                return False
        sx, sy = str(x), str(y)
        if case_sensitive_strings or _UNIT_CASE_RE.search(sx) or _UNIT_CASE_RE.search(sy):
            if " ".join(sx.split()) != " ".join(sy.split()):
                return False
        elif report.normal(sx) != report.normal(sy):
            return False
    return True


def _exact_frac_str(fv):
    if fv.denominator == 1:
        return str(fv.numerator)
    d, twos, fives = fv.denominator, 0, 0
    while d % 2 == 0:
        d //= 2; twos += 1
    while d % 5 == 0:
        d //= 5; fives += 1
    if d == 1 and max(twos, fives) <= 40:
        k = max(twos, fives)
        sign = "-" if fv.numerator < 0 else ""
        scaled = abs(fv.numerator) * (5 ** (k - fives)) * (2 ** (k - twos))
        s = str(scaled).rjust(k + 1, "0")
        frac_part = s[-k:].rstrip("0")
        return f"{sign}{s[:-k]}.{frac_part}" if frac_part else f"{sign}{s[:-k]}"
    return f"{fv.numerator}/{fv.denominator}"


def _canon_obj(root):
    if isinstance(root, dict):
        return {k: _canon_obj(v) for k, v in root.items()}
    if isinstance(root, list):
        return [_canon_obj(v) for v in root]
    if isinstance(root, bool) or root is None:
        return root
    if (fv := _exact_frac(root)) is not None:
        return fv.numerator if fv.denominator == 1 else _exact_frac_str(fv)
    return root


def _canon_label(val):
    if (d := _canon_dict(val)) is not None:
        try:
            return json.dumps(_canon_obj(d), sort_keys=True, ensure_ascii=False)
        except RecursionError:
            return "<deep-object>"
    if isinstance(val, list):
        try:
            return json.dumps(_canon_obj(val), sort_keys=True, ensure_ascii=False)
        except RecursionError:
            return "<deep-list>"
    if (fv := _exact_frac(val)) is not None:
        return _exact_frac_str(fv)
    s = str(val)
    if _UNIT_CASE_RE.search(s):
        return " ".join(s.split())
    return report.normal(s)


def _answers_match_target(r, *, case_sensitive=False):
    if r["target"] is None or not _has_ans(r):
        return False
    ans = r["answer"]
    targets = r["targets"] or [r["target"]]
    exact_str = case_sensitive and str(r.get("scorer_name") or "").lower() == "exact"
    for t in targets:
        if exact_str and isinstance(ans, str) and isinstance(t, str):
            if " ".join(ans.split()) == " ".join(t.split()):
                return True
            continue
        if _scalar_eq(ans, t, case_sensitive_strings=case_sensitive):
            return True
    return False


_ANSWER_PARSING_SCORERS = frozenset({"choice", "pattern", "answer", "match", "exact", "f1"})


def _scorer_emits_answers(rows):
    if any(_has_ans(r) for r in rows):
        return True
    for r in rows:
        if r.get("no_answer_field"):
            continue
        if isinstance(r["answer"], str) and r["answer"].strip() == "":
            return True
        if str(r.get("scorer_name") or "").lower() in _ANSWER_PARSING_SCORERS:
            return True
        if str(r.get("score_reason") or "").strip().lower() == "invalid_response_format":
            return True
    return False


def _multi_select_targets(r):
    ts = r["targets"] or ([r["target"]] if r.get("target") is not None else [])
    if len(ts) == 1 and str(r.get("scorer_name") or "").lower() == "choice":
        s = str(ts[0]).strip()
        if len(s) >= 2 and s.isalpha() and len(set(s.upper())) == len(s):
            return list(s)
    return ts


def _canon_multi_select(val, *, allow_compact=True):
    if isinstance(val, (list, tuple)):
        toks = {_canon_label(tok) for x in val for tok in re.split(r"[,;\s]+", str(x)) if tok.strip()}
        return ", ".join(sorted(toks)) if toks else _canon_label(val)
    s = str(val).strip()
    if allow_compact and len(s) >= 2 and s.isalpha() and len(set(s.upper())) == len(s):
        return ", ".join(sorted({_canon_label(ch) for ch in s}))
    return ", ".join(sorted({_canon_label(tok) for tok in re.split(r"[,;\s]+", s) if tok.strip()})) or _canon_label(val)


def _is_multi_select_row(r, *, is_multiselect=False, has_alt_pos=False):
    ms_ts = _multi_select_targets(r)
    if len(ms_ts) <= 1:
        return False
    if is_multiselect or str(r.get("scorer_name") or "").lower() == "choice":
        return True
    return (not has_alt_pos) and all(isinstance(x, str) and len(x.strip()) == 1 and x.strip().isalpha() for x in ms_ts)


_preview = lambda raw, limit=120: t if len(t := " ".join(" ".join(str(m.get("content", "") if isinstance(m, dict) else m) for m in raw).split() if isinstance(raw, list) else ("" if raw is None else str(raw)).split())) <= limit else t[:limit - 1] + "…"


def _kb_leaves(root, *, parent_error=None, parent_cap=None):
    out = []
    stack = [(root, parent_error, parent_cap, 0)]
    while stack:
        d, perr, pcap, depth = stack.pop()
        if depth > MAX_SUBRUN_DEPTH:
            raise SystemExit(f"Kaggle subruns nesting exceeds maximum depth ({MAX_SUBRUN_DEPTH})")
        if not isinstance(d, dict):
            raise SystemExit("Malformed Kaggle subrun entry (expected JSON object)")
        own_err = d.get("errorMessage") or (d.get("state") if d.get("state") and not _kb_completed(d["state"]) else None)
        explicitly_done = bool(d.get("state") and _kb_completed(d["state"]) and (d.get("results") or d.get("assertions")))
        cur_err = own_err if own_err else (None if explicitly_done else perr)
        own_cap = d.get("max_tokens") if d.get("max_tokens") is not None else d.get("maxTokens")
        cur_cap = own_cap if own_cap is not None else pcap
        subs = d.get("subruns")
        if subs is not None and not isinstance(subs, list):
            raise SystemExit("Malformed Kaggle subruns field (expected JSON list)")
        if isinstance(subs, list):
            if subs:
                for s in reversed(subs):
                    if not isinstance(s, dict):
                        raise SystemExit("Malformed Kaggle subrun entry (expected JSON object)")
                    stack.append((s, cur_err, cur_cap, depth + 1))
                continue
            if d.get("conversations") or d.get("results") or d.get("assertions") or cur_err:
                out.append({**d, **({"errorMessage": cur_err} if cur_err and not d.get("errorMessage") else {}), **({"maxTokens": cur_cap} if cur_cap is not None and own_cap is None else {})})
            continue
        out.append({**d, **({"errorMessage": cur_err} if cur_err and not d.get("errorMessage") else {}), **({"maxTokens": cur_cap} if cur_cap is not None and own_cap is None else {})})
    return out


def _collect_lossless_paths(root, *, any_key=False):
    found = set()
    stack = [(root, any_key)]
    while stack:
        obj, ak = stack.pop()
        if isinstance(obj, str):
            s = obj.strip()
            if not s.lower().startswith("data:") and (ak or " " not in s) and _LOSSLESS_RE.search(s):
                found.add(s)
        elif isinstance(obj, list):
            for x in obj:
                stack.append((x, ak))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k not in ("image_url", "attachments") and (ak or any(pk in k.lower() for pk in _PATH_KEYS)):
                    stack.append((v, True))
    return found


def _count_lossless_paths(root, *, any_key=False):
    return len(_collect_lossless_paths(root, any_key=any_key))


def _scan_images(sample):
    att = sample.get("attachments") if isinstance(sample.get("attachments"), dict) else {}
    n_jpeg, n_png, used_att = int(str(sample.get("image_format") or sample.get("image_encoding") or "").lower() in ("jpg", "jpeg") or sample.get("jpeg_quality") is not None), 0, set()
    lossless_paths = set()
    files_v = sample.get("files")
    if isinstance(files_v, dict):
        for k, v in files_v.items():
            vp = _collect_lossless_paths(v, any_key=True)
            kp = _collect_lossless_paths(k, any_key=True)
            lossless_paths |= (vp if vp else kp)
    elif files_v is not None:
        lossless_paths |= _collect_lossless_paths(files_v, any_key=True)
    for k in ("image_path", "image_paths", "source_image", "metadata"):
        if k in sample:
            lossless_paths |= _collect_lossless_paths(sample[k], any_key=(k != "metadata"))
    uris = [sample.get("image_data_uri"), sample.get("image")]
    if isinstance(sample.get("images"), list):
        uris.extend(sample["images"])
    elif sample.get("images") is not None:
        uris.append(sample["images"])
    def _collect_uris(root, *, user_only=False, non_user_att=None):
        found_u, st = [], [(root, False)]
        while st:
            node, is_non_user = st.pop()
            if isinstance(node, list):
                for x in node:
                    st.append((x, is_non_user))
            elif isinstance(node, dict):
                role_l = str(node.get("role") or "").strip().lower()
                cur_non_user = is_non_user or (user_only and role_l in ("assistant", "model", "tool", "function"))
                if node.get("type") in ("image", "image_url", "input_image"):
                    vals = [node.get("image"), node.get("image_url"), node.get("source")]
                    if cur_non_user:
                        if non_user_att is not None:
                            for v in vals:
                                ref = v.get("url") or v.get("path") or v.get("image") if isinstance(v, dict) else v
                                if isinstance(ref, str) and ref.startswith("attachment://"):
                                    non_user_att.add(ref[13:])
                    else:
                        found_u += vals
                elif isinstance(node.get("inlineData"), dict):
                    if not cur_non_user:
                        found_u.append(node["inlineData"])
                elif "content" in node or "parts" in node:
                    st += [(node.get("content"), cur_non_user), (node.get("parts"), cur_non_user)]
        return found_u
    in_uris = _collect_uris(sample.get("input"))
    msg_uris = _collect_uris(sample.get("messages"), user_only=True, non_user_att=used_att)
    # Collect lossless source paths from input refs first, and inspect transmitted encodings from user messages
    # when present (so inline JPEG recompression in messages is never hidden by a .png path in input, while
    # identical images duplicated across input and messages are not double-counted).
    def _classify_uri(item):
        mt, ref = "", item
        if isinstance(item, dict):
            mt = str(item.get("media_type") or item.get("mimeType") or "").lower()
            ref = item.get("url") or item.get("path") or item.get("image")
        if isinstance(ref, str) and ref.startswith("attachment://"):
            key = ref[13:]
            used_att.add(key); ref = att.get(key, "")
        ref_s = ref if isinstance(ref, str) else ""
        is_jpg = mt in ("image/jpeg", "image/jpg") or _is_jpeg(ref_s)
        is_png = (not is_jpg) and (mt in ("image/png", "image/tiff", "image/bmp") or _is_png(ref_s))
        if ref_s and not ref_s.lower().startswith("data:") and _LOSSLESS_RE.search(ref_s.strip()):
            lossless_paths.add(ref_s.strip())
        return is_jpg, is_png
    for item in in_uris:
        is_jpg, is_png = _classify_uri(item)
        if not msg_uris:
            n_jpeg += int(is_jpg); n_png += int(is_png)
    for item in uris + msg_uris:
        is_jpg, is_png = _classify_uri(item)
        n_jpeg += int(is_jpg); n_png += int(is_png)
    # Unreferenced attachments can flag hidden JPEG payloads, but never offset an active JPEG with an unused PNG.
    for k, v in att.items():
        if k not in used_att:
            n_jpeg += int(_is_jpeg(v))
            if not used_att and n_jpeg == 0:
                n_png += int(_is_png(v))
    return n_jpeg, n_png, len(lossless_paths), lossless_paths


def _usage_single(usage, sample, *keys):
    srcs = (usage, *(usage[k] for k in ("completion_tokens_details", "output_tokens_details") if isinstance(usage.get(k), dict)), sample)
    return next((v for k in keys for s in srcs if (v := _num(s.get(k))) is not None and v >= 0), None)


def _usage_num(usage, mu, sample, *keys, subject_models=()):
    uv = _usage_single(usage, sample, *keys)
    mu_items = [(mk, u) for mk, u in mu.items() if isinstance(u, dict)]
    if subject_models and mu_items:
        matched_any = []
        for sm in subject_models:
            matched = [(mk, u) for mk, u in mu_items if _models_match(sm, mk)]
            if matched:
                matched_any = matched
                break
        mu_items = matched_any
    mu_vals = [
        v for _, u in mu_items
        if (v := next((val for k in keys if (val := _num(u.get(k))) is not None and val >= 0), None)) is not None
    ]
    mv = sum(mu_vals) if mu_vals else None
    if mv is not None and not _is_finite_num(mv):
        mv = None
    if uv is not None and mv is not None:
        return max(uv, mv)
    return mv if mv is not None else uv


def _nanos_usd(src):
    if (tot := next((v for k in ("totalCostNanodollars", "cost_nanodollars") if (v := _num(src.get(k))) is not None and v >= 0), None)) is not None:
        try:
            f = float(Fraction(tot) / 10**9)
            return f if math.isfinite(f) else None
        except OverflowError:
            return None
    parts = [v for k in ("inputTokensCostNanodollars", "outputTokensCostNanodollars", "input_tokens_cost_nanodollars", "output_tokens_cost_nanodollars") if (v := _num(src.get(k))) is not None and v >= 0]
    if not parts:
        return None
    try:
        f = float(sum((Fraction(p) for p in parts), Fraction(0)) / 10**9)
        return f if math.isfinite(f) else None
    except OverflowError:
        return None


def _src_cost(src):
    if (v := next((v for k in ("cost_usd", "total_cost", "spend_usd", "cost") if (v := _num(src.get(k))) is not None and v >= 0), None)) is not None:
        return v
    ic, oc = _num(src.get("input_cost")), _num(src.get("output_cost"))
    if (ic is not None and ic >= 0) or (oc is not None and oc >= 0):
        tot = (ic if ic and ic > 0 else 0.0) + (oc if oc and oc > 0 else 0.0)
        return tot if _is_finite_num(tot) else None
    return _nanos_usd(src)


def _cost_usd(usage, mu, sample):
    if (sv := _src_cost(sample)) is not None:
        return sv
    uv = _src_cost(usage)
    mu_vals = [v for u in mu.values() if isinstance(u, dict) if (v := _src_cost(u)) is not None]
    mv = sum(mu_vals) if mu_vals else None
    if mv is not None and not _is_finite_num(mv):
        mv = None
    if uv is not None and mv is not None:
        return max(uv, mv)
    return mv if mv is not None else uv


def _kb_sample(sub):
    raw_convs = sub.get("conversations")
    convs = [c for c in raw_convs if isinstance(c, dict)] if isinstance(raw_convs, list) else []
    active = [c for c in convs if isinstance(c.get("requests"), list) and c.get("requests")] or convs
    st, req_m = str(sub.get("state") or ""), (sub["modelVersion"].get("slug") if isinstance(sub.get("modelVersion"), dict) else None)
    # Exclude separate LLM-as-judge conversations (including same-model judges) only with positive judge ID or prompt evidence,
    # so genuine multi-conversation model swaps or truncations ("part two") are never hidden.
    if len(active) >= 2:
        def _conv_is_judge(c):
            if _KB_JUDGE_ID_RE.search(str(c.get("id") or "")):
                return True
            for req in (c.get("requests") or []):
                if not isinstance(req, dict): continue
                for ct in (req.get("contents") or []):
                    if not isinstance(ct, dict): continue
                    role = str(ct.get("role") or "").upper()
                    if "USER" in role or "SYSTEM" in role or "DEVELOPER" in role:
                        for p in (ct.get("parts") or []):
                            if isinstance(p, dict) and p.get("text") and _KB_JUDGE_PROMPT_RE.search(str(p["text"])):
                                return True
            return False

        subj = [c for c in active if not _conv_is_judge(c)]
        if subj and len(subj) < len(active):
            active = subj
    raw_sid = next((str(c["id"]) for c in active if c.get("id")), str(sub.get("pyRunId") or sub["taskVersion"].get("name") or ""))
    sid = raw_sid
    u_txt, sys_txt, u_seq, a_txt, msgs, senders, stops, out_t, peak_t, reas_t, costs, has_fc = [], [], [], [], [], [], [], [], [], [], [], False
    # Keep total billed spend across all conversations (including judge conversations) while excluding judges from subject metrics;
    # fall back per-metric from conversation metrics to request metrics when a field is omitted from conversation metrics.
    for c in convs:
        reqs_c = [r for r in (c.get("requests") or []) if isinstance(r, dict)] if isinstance(c.get("requests"), list) else []
        req_ms_c = [r["metrics"] for r in reqs_c if isinstance(r.get("metrics"), dict)]
        cm_c = [c["metrics"]] if isinstance(c.get("metrics"), dict) and c["metrics"] else []
        c_costs = [cv for m in cm_c if (cv := _nanos_usd(m)) is not None]
        costs += c_costs if c_costs else [cv for m in req_ms_c if (cv := _nanos_usd(m)) is not None]
    for c in active:
        reqs = [r for r in (c.get("requests") or []) if isinstance(r, dict)] if isinstance(c.get("requests"), list) else []
        req_ms = [r["metrics"] for r in reqs if isinstance(r.get("metrics"), dict)]
        cm = [c["metrics"]] if isinstance(c.get("metrics"), dict) and c["metrics"] else []
        c_out = [v for m in cm if (v := _num(m["outputTokens"] if m.get("outputTokens") is not None else m.get("output_tokens"))) is not None and v >= 0]
        r_out = [v for m in req_ms if (v := _num(m["outputTokens"] if m.get("outputTokens") is not None else m.get("output_tokens"))) is not None and v >= 0]
        out_t += c_out if c_out else r_out
        # Per-request peak prevents multi-turn conversation totals from false-triggering single-request token_cap_risk;
        # when request metrics are absent on a multi-turn conversation (>1 request), do not treat the total as a single-request peak.
        peak_t += r_out if r_out else (c_out if len(reqs) <= 1 else [])
        c_reas = [v for m in cm if (v := _num(m["reasoningTokens"] if m.get("reasoningTokens") is not None else m.get("reasoning_tokens"))) is not None and v >= 0]
        r_reas = [v for m in req_ms if (v := _num(m["reasoningTokens"] if m.get("reasoningTokens") is not None else m.get("reasoning_tokens"))) is not None and v >= 0]
        reas_t += c_reas if c_reas else r_reas
        c_senders = []
        c_turn_hashes = []
        for req in reqs:
            if (fr := req.get("finishReason") or req.get("stopReason")): stops.append(str(fr).strip().lower())
            contents = req.get("contents") if isinstance(req.get("contents"), list) else []
            a_txt, has_fc = [], False
            req_turn_hashes = []
            for ct in (x for x in contents if isinstance(x, dict)):
                msgs.append(ct); role = str(ct.get("role") or "").upper()
                parts = ct.get("parts") if isinstance(ct.get("parts"), list) else []
                txts = [str(p["text"]) for p in parts if isinstance(p, dict) and p.get("text") is not None]
                if "ASSISTANT" in role or "MODEL" in role:
                    # Track visible reply text and tool-call state from the terminal assistant turn (not stale pre-tool narration).
                    a_txt = list(txts)
                    has_fc = any(isinstance(p, dict) and any(k in p for k in ("functionCall", "function_call", "toolCall", "tool_call")) for p in parts)
                    if (sn := str(ct.get("senderName") or "").strip()) and sn.lower() not in ("assistant", "model", "user", "system"): c_senders.append(sn)
                elif "TOOL" in role or "FUNCTION" in role:
                    a_txt, has_fc = [], False
                elif "SYSTEM" in role or "DEVELOPER" in role:
                    sys_txt += txts
                    t_item = ("S", [("t", str(p["text"])) for p in parts if isinstance(p, dict) and p.get("text") is not None])
                    req_turn_hashes.append(hashlib.sha256(json.dumps(t_item, ensure_ascii=True).encode("ascii")).hexdigest())
                elif "USER" in role:
                    a_txt, has_fc = [], False
                    u_txt += txts
                    p_seq = []
                    for p in parts:
                        if not isinstance(p, dict): continue
                        if p.get("text") is not None:
                            p_seq.append(("t", str(p["text"])))
                        if isinstance(p.get("inlineData"), dict):
                            p_seq.append(("i", json.dumps(p["inlineData"], sort_keys=True)))
                        if isinstance(p.get("fileData"), dict):
                            p_seq.append(("f", json.dumps(p["fileData"], sort_keys=True)))
                    if p_seq:
                        req_turn_hashes.append(hashlib.sha256(json.dumps(("U", p_seq), ensure_ascii=True).encode("ascii")).hexdigest())
            if req_turn_hashes:
                # Kaggle requests replay cumulative history; deduplicate shared prefixes while keeping new follow-up user turns.
                if c_turn_hashes and req_turn_hashes[:len(c_turn_hashes)] == c_turn_hashes:
                    c_turn_hashes = req_turn_hashes
                elif not c_turn_hashes:
                    c_turn_hashes = req_turn_hashes
                elif req_turn_hashes != c_turn_hashes[:len(req_turn_hashes)]:
                    # Non-cumulative sequential request (e.g. req0="Read", req1="What is revenue?"): append new turns.
                    c_turn_hashes.extend(req_turn_hashes)
        if c_turn_hashes:
            u_seq.append(tuple(c_turn_hashes))
        if c_senders:
            senders.extend(c_senders)
        elif (c_slug := str(c.get("modelVersionSlug") or "").strip()) and c_slug.upper() != "DEPRECATED":
            senders.append(c_slug)
    kb_turns = tuple(u_seq)
    in_hash = hashlib.sha256(json.dumps(u_seq, ensure_ascii=True).encode("ascii")).hexdigest() if u_seq else ""
    results = sub.get("results") if isinstance(sub.get("results"), list) else []
    def _kb_res_score(r):
        if not isinstance(r, dict): return None
        if isinstance(r.get("booleanResult"), bool): return 1.0 if r["booleanResult"] else 0.0
        if "numericResult" in r and r["numericResult"] is not None:
            nr = r["numericResult"]
            if isinstance(nr, dict):
                # Proto3 JSON omits default numeric value 0.0 -> {"numericResult": {}} means 0.0!
                return 0.0 if ("value" not in nr or nr["value"] is None) else _num(nr["value"])
            return _num(nr)
        return None
    score = next((s for r in results if (s := _kb_res_score(r)) is not None), None)
    has_dict_res = any(isinstance(r, dict) and "dictResult" in r for r in results)
    asserts = [a for a in (sub.get("assertions") or []) if isinstance(a, dict)] if isinstance(sub.get("assertions"), list) else []
    if score is None and not has_dict_res and asserts:
        score = sum("PASSED" in str(a.get("status") or "").upper() for a in asserts) / len(asserts)
    act_m = next((s for s in senders if req_m and not _models_match(req_m, s)), senders[-1] if senders else sub.get("_zip_model"))
    has_transcript = bool(msgs or a_txt or stops)
    out_d = {"id": sid, "_kb_raw_id": raw_sid, "_kb_input_hash": in_hash, "_kb_turn_hashes": kb_turns, "input": " ".join(u_txt), "messages": msgs, "score": score, "no_answer_field": True, "has_tool_calls": has_fc,
             "finish_reason": next((s for s in stops if _is_trunc_reason(s)), stops[-1] if stops else None),
             "error": sub.get("errorMessage") or (st if st and not _kb_completed(st) else None),
             "requested_model": sub.get("_zip_requested_model") or req_m, "actual_model": act_m,
             "fallback": len({_norm_model(s, keep_snap=True) for s in senders}) > 1, "max_tokens": sub.get("max_tokens") or sub.get("maxTokens"),
             "output_tokens": sum(out_t) if out_t else None, "peak_output_tokens": max(peak_t) if peak_t else None, "reasoning_tokens": sum(reas_t) if reas_t else None, "cost_usd": sum(costs) if costs else None}
    if has_transcript:
        out_d["reply"] = "\n".join(a_txt)
    return out_d


def _extract_sample(sample, idx, scorer=None, raw_preds=None, finish_reasons=None, *, explicit_scorer=False, run_model=None):
    if not isinstance(sample, dict): raise SystemExit(f"Eval sample #{idx} must be a JSON object")
    if _is_kb(sample): sample = _kb_sample(sample)
    rid = next((sample[k] for k in ("id", "sample_id", "item_id") if sample.get(k) is not None), None)
    sid = "" if rid is None else str(rid)
    t_list = sample.get("targets") if isinstance(sample.get("targets"), list) and sample["targets"] else None
    t_raw = t_list if t_list is not None else next((sample[k] for k in ("target", "ground_truth", "gold") if sample.get(k) is not None), None)
    _tstr = lambda t: json.dumps(t, sort_keys=True) if isinstance(t, dict) else str(t)
    targets = [_tstr(t) for t in t_raw] if isinstance(t_raw, list) else ([] if t_raw is None else [_tstr(t_raw)])
    out_str = sample["output"] if isinstance(sample.get("output"), str) else None
    out = sample.get("output") if isinstance(sample.get("output"), dict) else {}
    ch0 = out["choices"][0] if isinstance(out.get("choices"), list) and out["choices"] and isinstance(out["choices"][0], dict) else {}
    msg0 = ch0["message"] if isinstance(ch0.get("message"), dict) else {}
    mc = msg0.get("content")
    has_reas_blk = (isinstance(mc, list) and any(isinstance(b, dict) and b.get("type") in ("reasoning", "thinking") for b in mc)) or bool(str(sample.get("thinking_trace") or "").strip())
    reas_parts = [str(sample["thinking_trace"]).strip()] if str(sample.get("thinking_trace") or "").strip() else []
    if isinstance(mc, list):
        for b in mc:
            if isinstance(b, dict) and b.get("type") in ("reasoning", "thinking"):
                rt = str(b.get("reasoning") or b.get("thinking") or b.get("text") or "").strip()
                if rt:
                    reas_parts.append(rt)
    thinking_txt = "\n".join(reas_parts)[:2000]
    # Keep private reasoning/thinking blocks out of visible completion text so reasoning-only outputs are never credited as final answers.
    mc_txt = " ".join(str(b.get("text") or "") for b in mc if isinstance(b, dict) and b.get("type") not in ("reasoning", "thinking")) if isinstance(mc, list) else (mc if mc is not None else "")
    stop_cands = [sample.get("finish_reason"), sample.get("stop_reason"), out.get("finish_reason"), out.get("stop_reason"), ch0.get("stop_reason"), ch0.get("finish_reason"), (finish_reasons.get(sid) if isinstance(finish_reasons, dict) and sid else None)]
    stop_strs = [str(x).strip().lower() for x in stop_cands if x is not None and str(x).strip()]
    stop = next((s for s in stop_strs if _is_trunc_reason(s)), stop_strs[0] if stop_strs else None)
    has_tool_calls = bool(msg0.get("tool_calls") or msg0.get("function_call") or ch0.get("tool_calls") or sample.get("tool_calls") or sample.get("has_tool_calls") or stop == "tool_calls")
    lim_type = str(sample["limit"].get("type") or "").lower() if isinstance(sample.get("limit"), dict) else ""
    limit_trunc = lim_type in ("token", "tokens", "context", "message", "turn", "time", "working", "cost")
    tok_limit_trunc = lim_type in ("token", "tokens", "context")
    has_reply_key = any(k in sample for k in ("reply", "completion", "response")) or out_str is not None or "completion" in out or mc is not None or (isinstance(raw_preds, dict) and sid in raw_preds)
    reply_cands = [sample.get("reply"), sample.get("completion"), sample.get("response"), out_str, out.get("completion"), mc_txt, (raw_preds.get(sid) if isinstance(raw_preds, dict) and sid else None)]
    reply = next((v for v in reply_cands if v is not None and v != ""), "")

    # Never fall through from explicit "answer": None into a boolean "parsed": False status flag.
    ans_key = next((k for k in ("answer", "prediction", "pred") if k in sample), None)
    answer = sample[ans_key] if ans_key is not None else (sample.get("parsed") if "parsed" in sample and not isinstance(sample.get("parsed"), bool) else None)
    score_val = None if (explicit_scorer or scorer is not None) else _num(next((sample[k] for k in ("score", "correct") if sample.get(k) is not None), None), grades=True)
    found, sc_name, sc_reason, missing_sc = False, None, None, False
    if isinstance(scores := sample.get("scores"), dict) and scores:
        chosen_sc = scorer or sorted(scores)[0]
        if chosen_sc in scores:
            name, key = chosen_sc, ""
        else:
            name, _, key = chosen_sc.partition(":")
        sc_name = name
        if isinstance(sc := scores.get(name), dict):
            found = True
            sc_reason = sc.get("reason") or (sc.get("metadata").get("reason") if isinstance(sc.get("metadata"), dict) else None)
            sub = sc.get("value") if isinstance(sc.get("value"), dict) else (sc.get("values") if isinstance(sc.get("values"), dict) else None)
            if key:
                if sub is None or key not in sub:
                    if str(sc_reason or "").strip().lower() in ("excluded", "scoring_failed", "grader_failed", "zeroed"):
                        score_val = _num(sc.get("value"), grades=True)
                    else:
                        raise SystemExit(f"Scorer {name!r} has no sub-metric {key!r} on sample {sid or idx}")
                else:
                    score_val = _num(sub.get(key), grades=True)
            elif sub is not None and _num(sc.get("value"), grades=True) is None:
                raise SystemExit(f"Scorer {name!r} produces multiple metrics ({', '.join(sorted(sub))}); pass --scorer {name}:<key>")
            else:
                score_val = _num(sc.get("value"), grades=True)
            answer = sc["answer"] if sc.get("answer") is not None else answer
        elif name in scores and _num(scores.get(name), grades=True) is not None:
            if key:
                raise SystemExit(f"Scorer {name!r} has no sub-metric {key!r} on sample {sid or idx}")
            found = True
            score_val = _num(scores.get(name), grades=True)
        else:
            missing_sc = True
            score_val = None
    elif scorer is not None and isinstance(sample.get("scores"), dict):
        missing_sc = True
        score_val = None
    elif scorer is not None and not explicit_scorer and not isinstance(sample.get("scores"), dict):
        # Allow standalone score only when the sample carries no scores dict at all (never when scores dict omits chosen scorer).
        score_val = _num(next((sample[k] for k in ("score", "correct") if sample.get(k) is not None), None), grades=True)
    usage = out.get("usage") if isinstance(out.get("usage"), dict) else (sample.get("usage") if isinstance(sample.get("usage"), dict) else {})
    mu, meta = (sample.get(k) if isinstance(sample.get(k), dict) else {} for k in ("model_usage", "metadata"))
    fam = sample.get("task_family") or sample.get("family") or sample.get("subtask") or sample.get("subject") or meta.get("task_family") or meta.get("family") or meta.get("subject")
    pid = next((v for src in (sample, meta) for k in ("paired_source_id", "pair_id", "source_item_id", "base_id", "counterfactual_of") if (v := src.get(k)) not in (None, "")), None)
    err = sample.get("error")
    is_num_err = isinstance(err, (int, float)) and not isinstance(err, bool)
    blank_out = not str(reply).strip() and (answer is None or (isinstance(answer, str) and not answer.strip()))
    # Never treat numeric 0/0.0 or regression MAE (when a prediction/reply is present) as execution failures;
    # treat numeric errors as failures only for HTTP 4xx/5xx status codes or non-zero error with missing score when output is blank/unscored.
    num_err_fail = is_num_err and err != 0 and (
        (type(err) is int and 400 <= err <= 599 and (blank_out or score_val is None))
        or (score_val is None and blank_out)
    )
    has_err_obj = (
        "error" in sample and err is not None and err is not False
        and (not is_num_err or num_err_fail)
        and (not isinstance(err, str) or err.strip() != "")
    )
    if not has_err_obj:
        err_fr = next((s for s in stop_strs if _is_err_reason(s)), None)
        err_str = f"finish_reason:{err_fr}" if err_fr else None
    elif isinstance(err, dict):
        err_str = str(err.get("message") or json.dumps(err, sort_keys=True)) if err else "<empty error object>"
    else:
        err_str = str(err)
    subj_models = tuple(dict.fromkeys(
        m for m in (sample.get("actual_model"), sample.get("response_model"), out.get("model"), sample.get("model"), sample.get("requested_model"), run_model)
        if isinstance(m, str) and m.strip() and not _is_unspecified_model(m)
    ))
    (n_jpeg, n_png, n_lossless, lossless_paths), out_tok = _scan_images(sample), _usage_num(usage, mu, sample, "output_tokens", "completion_tokens", subject_models=subj_models)
    single_out_tok = _usage_single(usage, sample, "output_tokens", "completion_tokens")
    ev_usage = []
    if isinstance(sample.get("events"), list):
        # Collect Inspect scorer spans (and their descendants) so same-model grader events without role="grader" are excluded.
        span_parent = {}
        scorer_spans = set()
        for ev in sample["events"]:
            if isinstance(ev, dict) and ev.get("event") == "span_begin" and ev.get("id") is not None:
                sid_ev = ev["id"]
                span_parent[sid_ev] = ev.get("parent_id")
                if str(ev.get("type") or "").strip().lower() in ("scorer", "scorers"):
                    scorer_spans.add(sid_ev)
        changed = bool(scorer_spans)
        while changed:
            changed = False
            for sid_ev, par_id in span_parent.items():
                if sid_ev not in scorer_spans and par_id in scorer_spans:
                    scorer_spans.add(sid_ev)
                    changed = True
        for ev in sample["events"]:
            if not isinstance(ev, dict) or ev.get("event") != "model":
                continue
            if ev.get("span_id") in scorer_spans or str(ev.get("origin") or "").strip().lower() == "scorer" or str(ev.get("role") or "").strip().lower() in ("grader", "judge", "scorer"):
                continue
            ev_out = ev.get("output") if isinstance(ev.get("output"), dict) else {}
            ev_mod = ev.get("model") or ev_out.get("model")
            if subj_models and ev_mod and not any(_models_match(sm, ev_mod) for sm in subj_models):
                continue
            ev_u = ev_out.get("usage") if isinstance(ev_out.get("usage"), dict) else {}
            ev_tok = _usage_single(ev_u, {}, "output_tokens", "completion_tokens")
            ev_cfg = ev.get("config") if isinstance(ev.get("config"), dict) else {}
            ev_cap = next((v for k in ("max_tokens", "maxTokens", "max_output_tokens", "max_completion_tokens") if (v := _num(ev_cfg.get(k))) is not None and v > 0), None)
            ev_ch0 = ev_out["choices"][0] if isinstance(ev_out.get("choices"), list) and ev_out["choices"] and isinstance(ev_out["choices"][0], dict) else {}
            ev_m0 = ev_ch0.get("message") if isinstance(ev_ch0.get("message"), dict) else {}
            ev_mc = ev_m0.get("content")
            ev_is_reas = (
                ((_usage_single(ev_u, {}, "reasoning_tokens") or 0) > 0)
                or (isinstance(ev_mc, list) and any(isinstance(b, dict) and b.get("type") in ("reasoning", "thinking") for b in ev_mc))
                or (isinstance(ev_mc, str) and any(op in ev_mc.lower() for op, _ in _REASONING_TAGS))
            )
            if ev_tok is not None or ev_cap is not None or ev_is_reas:
                ev_usage.append((ev_tok, ev_cap, ev_is_reas))
    peak_tok = _num(sample.get("peak_output_tokens"))
    ev_peak = max((t for t, _, _ in ev_usage if t is not None), default=None)
    if "peak_output_tokens" in sample:
        eff_peak_tok = peak_tok
    else:
        cands_tok = [t for t in (single_out_tok, ev_peak) if t is not None]
        eff_peak_tok = max(cands_tok) if cands_tok else None
    sample_cap = next((v for k in ("max_tokens", "maxTokens", "max_output_tokens", "max_completion_tokens") if (v := _num(sample.get(k))) is not None and v > 0), None)
    att_map = sample.get("attachments") if isinstance(sample.get("attachments"), dict) else {}
    def _resolve_att(obj, depth=0):
        if not att_map or depth > 64:
            return obj
        if isinstance(obj, str) and obj.startswith("attachment://") and obj[13:] in att_map:
            return "att_sha256:" + hashlib.sha256(str(att_map[obj[13:]]).encode("utf-8", "replace")).hexdigest()
        if isinstance(obj, list):
            return [_resolve_att(x, depth + 1) for x in obj]
        if isinstance(obj, dict):
            return {k: _resolve_att(v, depth + 1) for k, v in obj.items()}
        return obj
    media_sig = {}
    for mk in ("image_path", "image_paths", "source_image", "image_data_uri", "image", "images", "media", "files"):
        if sample.get(mk) not in (None, "", [], {}):
            media_sig[mk] = _resolve_att(sample[mk])
    for mk in ("image_path", "image_paths", "source_image", "image", "images", "media"):
        if meta.get(mk) not in (None, "", [], {}) and mk not in media_sig:
            media_sig[f"meta.{mk}"] = _resolve_att(meta[mk])
    raw_in = sample.get("input") if sample.get("input") is not None else sample.get("prompt")
    # Include initial prompt images from messages (stopping at the first generated assistant/tool turn so agent screenshots do not look like prompt changes).
    if isinstance(sample.get("messages"), list) and raw_in is not None:
        in_img_seen = set()
        init_gen_turns = 0
        if isinstance(raw_in, list):
            for m in raw_in:
                if isinstance(m, dict):
                    if str(m.get("role") or "").strip().lower() in ("assistant", "model", "tool", "function"):
                        init_gen_turns += 1
                    if isinstance(m.get("content"), list):
                        for b in m["content"]:
                            if isinstance(b, dict) and (b.get("type") in ("image", "image_url", "input_image") or isinstance(b.get("inlineData"), dict)):
                                try:
                                    in_img_seen.add(json.dumps(_resolve_att(b), sort_keys=True, ensure_ascii=True))
                                except (TypeError, ValueError, RecursionError):
                                    pass
        msg_img_parts = []
        seen_gen = 0
        for m in sample["messages"]:
            if not isinstance(m, dict):
                continue
            role_l = str(m.get("role") or "").strip().lower()
            if role_l in ("assistant", "model", "tool", "function"):
                seen_gen += 1
                if seen_gen > init_gen_turns:
                    break
                continue
            c = m.get("content")
            if isinstance(c, list):
                for b in c:
                    if isinstance(b, dict) and (b.get("type") in ("image", "image_url", "input_image") or isinstance(b.get("inlineData"), dict)):
                        rb = _resolve_att(b)
                        try:
                            key_s = json.dumps(rb, sort_keys=True, ensure_ascii=True)
                        except (TypeError, ValueError, RecursionError):
                            key_s = None
                        if key_s is None or key_s not in in_img_seen:
                            msg_img_parts.append(rb)
        if msg_img_parts:
            media_sig["msg_media"] = msg_img_parts
    msg_turn_hashes = ()
    if (raw_in is None or (isinstance(raw_in, str) and not raw_in.strip())) and isinstance(sample.get("messages"), list):
        # Keep conversation prefix up through the last substantive system/developer/user turn so preceding
        # assistant/tool context before a follow-up prompt is preserved while terminal replies and post-assistant screenshots are dropped.
        prompt_msgs, last_u_idx, seen_asst = [], -1, False
        for m in sample["messages"]:
            if not isinstance(m, dict):
                continue
            role_l = str(m.get("role") or "").strip().lower()
            if role_l in ("assistant", "model", "tool", "function"):
                seen_asst = True
                prompt_msgs.append(m)
                continue
            if role_l in ("system", "developer", "user", ""):
                c = m.get("content")
                if seen_asst and isinstance(c, list):
                    non_img = [b for b in c if not (isinstance(b, dict) and (b.get("type") in ("image", "image_url", "input_image") or isinstance(b.get("inlineData"), dict)))]
                    if not non_img:
                        continue
                    prompt_msgs.append({**m, "content": non_img})
                else:
                    prompt_msgs.append(m)
                last_u_idx = len(prompt_msgs) - 1
        user_turns = prompt_msgs[:last_u_idx + 1] if last_u_idx >= 0 else []
        if user_turns:
            raw_in = user_turns
            th = []
            for m in user_turns:
                nm = {k: _resolve_att(m[k]) for k in ("role", "content", "name") if k in m and m[k] is not None}
                try:
                    th.append(hashlib.sha256(json.dumps(nm, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest())
                except (TypeError, ValueError, RecursionError):
                    th.append(hashlib.sha256(ascii(nm).encode("ascii")).hexdigest())
            msg_turn_hashes = (tuple(th),)
    raw_choices = sample.get("choices") if isinstance(sample.get("choices"), list) and sample.get("choices") else None
    extra_sig = {}
    if raw_choices is not None:
        extra_sig["choices"] = raw_choices
    if media_sig:
        extra_sig["media"] = media_sig
    if extra_sig:
        try:
            in_extra_hash = hashlib.sha256(json.dumps(extra_sig, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest()
        except (TypeError, ValueError, RecursionError):
            in_extra_hash = hashlib.sha256(ascii(extra_sig).encode("ascii")).hexdigest()
    else:
        in_extra_hash = ""
    if sample.get("_kb_input_hash"):
        in_hash, in_hash_kind = sample["_kb_input_hash"], "kb"
    elif (raw_in is not None and (not isinstance(raw_in, str) or raw_in.strip() != "")) or raw_choices is not None or media_sig:
        # Strip per-run ChatMessage IDs/metadata so identical chat conversations hash identically across runs,
        # resolve attachment:// refs to content digests, and include Inspect sample.choices and standalone image fields.
        if isinstance(raw_in, list) and raw_in and all(isinstance(m, dict) and "role" in m for m in raw_in):
            norm_in = [
                {k: _resolve_att(m[k]) for k in ("role", "content", "tool_calls", "tool_call_id", "function", "name") if k in m and m[k] is not None}
                for m in raw_in
            ]
        else:
            norm_in = _resolve_att(raw_in)
        if raw_choices is not None or media_sig:
            hash_obj = {"input": norm_in, **extra_sig}
        else:
            hash_obj = norm_in
        try:
            in_hash = hashlib.sha256(json.dumps(hash_obj, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest()
        except (TypeError, ValueError, RecursionError):
            in_hash = hashlib.sha256(ascii(hash_obj).encode("ascii")).hexdigest()
        in_hash_kind = "inspect"
    else:
        in_hash, in_hash_kind = "", ""
    # Filter structured Inspect model_fallbacks records so fallbacks on a separate judge/subagent model do not blame the subject model.
    mf_raw = sample.get("model_fallbacks")
    if isinstance(mf_raw, list) and mf_raw and all(isinstance(e, dict) for e in mf_raw) and subj_models:
        mf_hit = any(
            (orig := e.get("original_model") or e.get("requested_model") or e.get("model")) is None
            or any(_models_match(sm, orig) for sm in subj_models)
            for e in mf_raw
        )
    else:
        mf_hit = _truthy_flag(mf_raw)
    def _first_img_ref():
        def _res(u):
            if not isinstance(u, str) or not u.strip():
                return None
            u = u.strip()
            if u.startswith("attachment://") and u[13:] in att_map:
                v = att_map[u[13:]]
                return v.strip() if isinstance(v, str) and v.strip() else None
            return u
        for src_d in (sample, meta):
            for k in ("image_data_uri", "image_path", "image", "source_image"):
                v = src_d.get(k)
                if isinstance(v, dict):
                    v = v.get("file") or v.get("media") or v.get("url")
                if (u := _res(v)):
                    return u
            for k in ("image_paths", "images"):
                vs = src_d.get(k)
                if isinstance(vs, list) and vs:
                    v0 = vs[0].get("file") or vs[0].get("media") or vs[0].get("url") if isinstance(vs[0], dict) else vs[0]
                    if (u := _res(v0)):
                        return u
        def _scan_blk(b):
            if not isinstance(b, dict):
                return None
            if isinstance(b.get("inlineData"), dict):
                idat = b["inlineData"]
                if isinstance(idat.get("data"), str) and idat["data"].strip():
                    mime = str(idat.get("mimeType") or "image/png")
                    if mime.startswith("image/"):
                        return f"data:{mime};base64,{idat['data'].strip()}"
            if b.get("type") in ("image", "image_url", "input_image"):
                for k in ("image", "image_url", "url", "file"):
                    v = b.get(k)
                    if isinstance(v, dict):
                        v = v.get("url") or v.get("file")
                    if (u := _res(v)):
                        return u
                if isinstance(b.get("source"), dict) and isinstance(b["source"].get("data"), str):
                    mime = str(b["source"].get("media_type") or "image/png")
                    if mime.startswith("image/"):
                        return f"data:{mime};base64,{b['source']['data'].strip()}"
            return None
        for seq in (sample.get("input"), sample.get("messages")):
            if not isinstance(seq, list):
                continue
            for m in seq:
                if not isinstance(m, dict):
                    continue
                if str(m.get("role") or "").strip().lower() in ("assistant", "model", "tool", "function"):
                    break
                if (u := _scan_blk(m)):
                    return u
                if isinstance(m.get("content"), list):
                    for b in m["content"]:
                        if (u := _scan_blk(b)):
                            return u
        return None
    img_ref = _first_img_ref()
    return {"id": sid, "display_id": sid or f"row-{idx}", "input": _preview(sample.get("input", sample.get("prompt", ""))),
            "_kb_input_hash": sample.get("_kb_input_hash"), "input_hash": in_hash, "input_hash_kind": in_hash_kind,
            "input_turn_hashes": sample.get("_kb_turn_hashes") or msg_turn_hashes, "input_extra_hash": in_extra_hash,
            "targets": targets, "target": targets[0] if len(targets) == 1 else (" | ".join(targets) if targets else None),
            "answer": answer, "score": score_val, "reply": str(reply), "thinking": thinking_txt, "image_ref": img_ref,
            "has_reply_key": has_reply_key, "has_tool_calls": has_tool_calls,
            "found_scorer": found, "missing_scorer": missing_sc, "scorer_name": sc_name, "score_reason": sc_reason, "no_answer_field": bool(sample.get("no_answer_field")),
            "family": str(fam) if fam else None, "split": str(sp) if (sp := sample.get("split") or meta.get("split")) else None, "pair_id": None if pid is None else str(pid),
            "finish_reason": stop, "limit_truncated": limit_trunc, "tok_limit_truncated": tok_limit_trunc, "error": err_str,
            "actual_model": sample.get("actual_model") or sample.get("response_model") or out.get("model") or sample.get("model"), "requested_model": sample.get("requested_model"),
            "fallback": mf_hit or any(_truthy_flag(v) for v in (out.get("fallback"), sample.get("fallback"))),
            "output_tokens": out_tok, "peak_output_tokens": eff_peak_tok, "final_output_tokens": None if "peak_output_tokens" in sample else single_out_tok, "event_usage": ev_usage,
            "reasoning_tokens": _usage_num(usage, mu, sample, "reasoning_tokens", subject_models=subj_models), "cost_usd": _cost_usd(usage, mu, sample), "has_reasoning_block": has_reas_blk,
            "max_tokens": sample_cap, "n_jpeg": n_jpeg, "n_png": n_png, "n_lossless_src": n_lossless, "lossless_paths": lossless_paths}


def _unpack_dict(d):
    if _is_kb(d): return d, _kb_leaves(d)
    if "samples" in d or "rows" in d: return d, (d["samples"] if "samples" in d else d["rows"])
    if isinstance(d.get("report"), dict) and isinstance(d["report"].get("per_item"), list): return d, d["report"]["per_item"]
    raise SystemExit("Unrecognized eval log JSON structure (expected samples, rows, report.per_item, or Kaggle taskVersion)")


def _read_path(path):
    if not path.is_file(): raise SystemExit(f"Eval log not found: {path}")
    try:
        if path.suffix.lower() == ".eval" or zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as zf:
                infos = sorted(enumerate(zf.infolist()), key=lambda pair: (pair[1].filename, pair[0]))
                samp_infos = [info for _, info in infos if info.filename.startswith("samples/") and info.filename.endswith(".json")]
                hdr_infos = [info for _, info in infos if info.filename == "header.json"]
                has_journal = any(info.filename.startswith("_journal/") for _, info in infos)
                if samp_infos or hdr_infos or has_journal:
                    dup_entries = sorted({name for name, cnt in collections.Counter(i.filename for i in samp_infos + hdr_infos).items() if cnt > 1})
                    if hdr_infos:
                        raw_hdr = json.loads(zf.read(hdr_infos[-1]))
                        hdr = dict(raw_hdr) if isinstance(raw_hdr, dict) else {"status": "invalid_header"}
                    else:
                        hdr = {"status": "incomplete"}
                    if dup_entries:
                        hdr["_dup_zip_entries"] = dup_entries
                    return hdr, [json.loads(zf.read(info)) for info in samp_infos]
                kb_infos = [info for _, info in infos if not info.filename.startswith("__MACOSX/") and not Path(info.filename).name.startswith("._") and info.filename.endswith(".run.json")]
                if (kbs := [json.loads(zf.read(info)) for info in kb_infos]):
                    dup_entries = sorted({name for name, cnt in collections.Counter(i.filename for i in kb_infos).items() if cnt > 1})
                    if not all(isinstance(d, dict) for d in kbs): raise SystemExit(f"Kaggle .run.json in {path} must be a JSON object")
                    slugs = [s for d in kbs if isinstance(d.get("modelVersion"), dict) and isinstance(s := d["modelVersion"].get("slug"), str) and s.strip()]
                    distinct_slugs = list(dict.fromkeys(slugs))
                    hdr = dict(kbs[0]) if len(kbs) == 1 else {"modelVersion": kbs[0].get("modelVersion"), "state": next((d["state"] for d in kbs if d.get("state") and not _kb_completed(d["state"])), "BENCHMARK_TASK_RUN_STATE_COMPLETED"), "errorMessage": next((d["errorMessage"] for d in kbs if d.get("errorMessage")), None)}
                    if dup_entries:
                        hdr["_dup_zip_entries"] = dup_entries
                    flat = []
                    for d in kbs:
                        d_slug = d["modelVersion"].get("slug") if isinstance(d.get("modelVersion"), dict) and isinstance(d["modelVersion"].get("slug"), str) else None
                        for lf in _unpack_dict(d)[1]:
                            if len(distinct_slugs) > 1 and isinstance(lf, dict):
                                flat.append({**lf, "_zip_model": d_slug, "_zip_requested_model": distinct_slugs[0]})
                            else:
                                flat.append(lf)
                    return hdr, flat
                return {}, []
        text = path.read_text(encoding="utf-8")
        return ({}, [json.loads(ln) for ln in text.split("\n") if ln.strip()]) if path.suffix.lower() == ".jsonl" else (_unpack_dict(data) if isinstance(data := json.loads(text), dict) else ({}, data))
    except SystemExit:
        raise
    except NotImplementedError as error:
        raise SystemExit(
            f"Cannot read eval log {path}: {error} "
            f"(zstd-compressed Inspect .eval archives require Python 3.14+; current Python is {sys.version_info.major}.{sys.version_info.minor})"
        ) from None
    except Exception as error:
        raise SystemExit(f"Cannot read eval log {path}: {error}") from None


def load_log(source, *, scorer=None, model=None):
    """Load Inspect .eval, Kaggle Benchmarks .run.json/.zip, report.per_item JSON, .jsonl, or dict/list."""
    if isinstance(source, dict): hdr, raw = _unpack_dict(source); src, default_model = source.get("source", "<memory>"), "model"
    elif isinstance(source, list): hdr, raw, src, default_model = {}, source, "<memory>", "model"
    else: hdr, raw = _read_path(path := Path(source)); src, default_model = str(path), path.stem
    if not isinstance(raw, list): raise SystemExit(f"Eval log {src} samples must be a list")
    # Preserve parent Kaggle failure statuses before expanding nested subruns from .jsonl lines or JSON arrays.
    h = dict(hdr) if isinstance(hdr, dict) else {}
    if any(_is_kb(r) and isinstance(r.get("subruns"), list) for r in raw if isinstance(r, dict)):
        kb_parents = [r for r in raw if isinstance(r, dict) and _is_kb(r)]
        if not h.get("errorMessage"):
            if (perr := next((r["errorMessage"] for r in kb_parents if r.get("errorMessage")), None)):
                h["errorMessage"] = perr
        if not h.get("state") or _kb_completed(h.get("state")):
            if (pbad := next((r["state"] for r in kb_parents if r.get("state") and not _kb_completed(r["state"])), None)):
                h["state"] = pbad
        raw = [lf for r in raw for lf in (_kb_leaves(r) if _is_kb(r) else [r])]
    ev, rep, summ, plan, mv, res_hdr = (h.get(k) if isinstance(h.get(k), dict) else {} for k in ("eval", "report", "summary", "plan", "modelVersion", "results"))
    gcfg, pcfg = (ev.get("model_generate_config") if isinstance(ev.get("model_generate_config"), dict) else {}), (plan.get("config") if isinstance(plan.get("config"), dict) else {})
    req_model = model or h.get("requested_model") or h.get("model") or ev.get("model") or rep.get("model") or summ.get("model") or mv.get("slug")
    # Disambiguate local checkpoints when eval.model is a generic placeholder like "hf/local" and eval.model_args supplies model_path/checkpoint.
    model_args = ev.get("model_args") if isinstance(ev.get("model_args"), dict) else {}
    local_ckpt = next((str(model_args[k]).strip() for k in ("model_path", "checkpoint", "adapter_path", "lora_path", "model") if isinstance(model_args.get(k), str) and model_args[k].strip()), None)
    model_identity = None
    if req_model and local_ckpt:
        _, req_base, _ = _norm_model_parts(str(req_model))
        if req_base in ("local", "default_model"):
            model_identity = f"{req_model}::{local_ckpt}"
    _cap_keys = ("max_tokens", "maxTokens", "max_output_tokens", "max_completion_tokens")
    # Inspect merges plan.config on top of eval.model_generate_config (task config takes precedence over model default config).
    _cap_srcs = (pcfg, gcfg, ev.get("config") if isinstance(ev.get("config"), dict) else {}, h, rep, summ)
    max_tok = next((v for src_d in _cap_srcs for k in _cap_keys if (v := _num(src_d.get(k))) is not None and v > 0), None)
    top_act = h.get("actual_model") or h.get("response_model") or rep.get("actual_model") or rep.get("response_model") or summ.get("actual_model")
    top_jpeg = any(str(d.get("image_format") or d.get("image_encoding") or "").lower() in ("jpg", "jpeg") or d.get("jpeg_quality") is not None for d in (h, ev, rep, summ))
    reas_cfg = any(str(c.get(k) or "").strip().lower() not in ("", "none", "off", "disabled", "false", "0") for c in (gcfg, pcfg) for k in ("reasoning_effort", "reasoning_mode")) or any((_num(c.get("reasoning_tokens")) or 0) > 0 for c in (gcfg, pcfg))
    kb_st = str(h.get("state") or "")
    herr = h.get("error") if h.get("error") is not None else h.get("errorMessage")
    has_hdr_err = (
        herr is not None and herr is not False
        and not (isinstance(herr, (int, float)) and not isinstance(herr, bool) and herr == 0)
        and (not isinstance(herr, str) or herr.strip() != "")
    )
    tot_s, comp_s = _num(res_hdr.get("total_samples")), _num(res_hdr.get("completed_samples"))
    es_obj = res_hdr.get("early_stopping") if isinstance(res_hdr.get("early_stopping"), dict) else {}
    n_early = len(es_obj["early_stops"]) if isinstance(es_obj.get("early_stops"), list) else 0
    eff_tot_s = max(0, int(tot_s) - n_early) if tot_s is not None else None
    count_incomplete = (
        (eff_tot_s is not None and ((comp_s is not None and comp_s < eff_tot_s) or len(raw) < eff_tot_s))
        or (comp_s is not None and len(raw) < int(comp_s))
    )
    if has_hdr_err:
        status = "error"
    elif h.get("_dup_zip_entries"):
        status = f"corrupt_archive (duplicate entries: {', '.join(h['_dup_zip_entries'][:3])})"
    elif count_incomplete:
        actual_done = min(len(raw), int(comp_s)) if comp_s is not None else len(raw)
        expected_tot = eff_tot_s if eff_tot_s is not None else int(comp_s)
        status = f"incomplete ({actual_done}/{expected_tot})"
    elif "status" in h and h["status"] is not None:
        raw_st = h["status"]
        status = str(raw_st) if not isinstance(raw_st, str) else raw_st
    else:
        status = "success" if _kb_completed(kb_st) else kb_st.lower()

    # Select one deterministic log-wide scorer name so JSON key ordering never flips scores across runs.
    all_scorer_names = sorted({k for r in raw if isinstance(r, dict) and isinstance(r.get("scores"), dict) for k in r["scores"]})
    chosen_scorer = scorer or (all_scorer_names[0] if all_scorer_names else None)
    explicit_sc = scorer is not None
    rows = [_extract_sample(r, i, chosen_scorer, h.get("raw_preds"), h.get("finish_reasons"), explicit_scorer=explicit_sc, run_model=req_model) for i, r in enumerate(raw)]
    # Strip trailing UUID / 8-hex Kaggle per-run suffix only when doing so does not collapse distinct prompts/media (or empty-prompt items) in the same run.
    if any(_is_kb(r) for r in raw if isinstance(r, dict)):
        by_st = collections.defaultdict(list)
        for r in rows:
            if r["id"]:
                by_st[_KB_ANY_SUFFIX_RE.sub("", r["id"])].append(r)
        collides = any(
            len(rs) > 1 and (
                any(not (r.get("_kb_input_hash") or "") for r in rs)
                or any(not _inputs_compatible(rs[0], other) for other in rs[1:])
            )
            for rs in by_st.values()
        )
        if not collides:
            for r in rows:
                if r["id"]:
                    r["id"] = _KB_ANY_SUFFIX_RE.sub("", r["id"])
                    r["display_id"] = r["id"] or r["display_id"]
    if explicit_sc and rows and not any(r["found_scorer"] for r in rows):
        raise SystemExit(f"Scorer {scorer!r} not found in any sample of {src}")
    return {"model": str(req_model or default_model), "requested_model": str(req_model) if req_model else None, "actual_model": str(top_act) if top_act else None,
            "model_identity": model_identity,
            "source": src, "status": status, "scorer_name": chosen_scorer, "all_scorers": all_scorer_names,
            "max_tokens": max_tok, "reasoning_configured": reas_cfg, "top_jpeg": top_jpeg, "rows": rows}


def _is_truncated(r):
    if r.get("limit_truncated") or _is_trunc_reason(r["finish_reason"]): return True
    low = r["reply"].lower()
    return any((pos := low.rfind(op)) != -1 and pos > low.rfind(cl) and (r["finish_reason"] != "stop" or low.lstrip().startswith(op) or ("\n" + op) in low)
               for op, cl in _REASONING_TAGS)


def _same_targets_list(a, b):
    if len(a) != len(b):
        return False
    if len(a) == 1:
        return _scalar_eq(a[0], b[0], case_sensitive_strings=True)
    used = [False] * len(b)
    for x in a:
        idx = next((i for i, y in enumerate(b) if not used[i] and _scalar_eq(x, y, case_sensitive_strings=True)), None)
        if idx is None:
            return False
        used[idx] = True
    return True


def _binom_upper_p(k, n, p):
    if k <= 0 or p >= 1.0: return 1.0
    if k > n or p <= 0.0: return 0.0
    lg_n, lp, lq = math.lgamma(n + 1), math.log(p), math.log(1.0 - p)
    terms = [lg_n - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq for i in range(k, n + 1)]
    return min(1.0, math.exp(m := max(terms)) * sum(math.exp(t - m) for t in terms))


def _inputs_compatible(ra, rb):
    """True when two rows represent the same task prompt (prefix-compatible on multi-turn Kaggle/messages logs)."""
    ha, hb = ra.get("input_hash") or "", rb.get("input_hash") or ""
    if not ha or not hb:
        return True
    ka, kb = ra.get("input_hash_kind") or "", rb.get("input_hash_kind") or ""
    if ka != kb:
        return True
    if ha == hb:
        return True
    if (ra.get("input_extra_hash") or "") != (rb.get("input_extra_hash") or ""):
        return False
    if ka == "kb":
        ta, tb = ra.get("input_turn_hashes") or (), rb.get("input_turn_hashes") or ()
        if ta and tb and len(ta) == len(tb):
            return all(
                bool(ca) and bool(cb) and ca[:min(len(ca), len(cb))] == cb[:min(len(ca), len(cb))]
                for ca, cb in zip(ta, tb)
            )
    return False


def _collapse_epochs(rows):
    grouped, unkeyed, out = collections.defaultdict(list), [], []
    # Scope epoch aggregation by (id, family, split) so reused IDs across families or core/flip never merge.
    for r in rows:
        (grouped[(r["id"], r.get("family"), r.get("split"))] if r["id"] else unkeyed).append(r)
    for g in grouped.values():
        if len(g) == 1:
            out.append(g[0])
            continue
        # Drop explicitly excluded epochs first so they neither vote nor poison the collapsed row's score_reason;
        # keep explicitly zeroed epochs (even when sample.error is still attached) so zeroed scores count accurately.
        non_excl = [r for r in g if not _is_excluded(r)]
        if not non_excl:
            out.append({**g[0], "score": None, "score_reason": "excluded"})
            continue
        ok_g = [r for r in non_excl if r["error"] is None or (_is_zeroed(r) and r["score"] is not None)] or non_excl
        usable_g = [r for r in ok_g if not _is_scorer_failed(r)] or ok_g
        non_ref_g = [r for r in usable_g if not _is_refusal(r)]
        ans_pool = non_ref_g or usable_g
        valid_ans = [r for r in ans_pool if not _is_truncated(r)] or ans_pool
        ans_rows = [r for r in valid_ans if _has_ans(r)]
        # Detect conflicting targets or prompts across rows sharing the same (id, family, split) key (order-independent for multi-targets).
        t_lists = [r["targets"] for r in non_excl if r.get("targets")]
        target_conflict = len(t_lists) >= 2 and any(not _same_targets_list(t_lists[0], tv) for tv in t_lists[1:])
        in_rows = [r for r in non_excl if r.get("input_hash")]
        input_conflict = len(in_rows) >= 2 and any(
            not _inputs_compatible(in_rows[a], in_rows[b])
            for a in range(len(in_rows)) for b in range(a + 1, len(in_rows))
        )
        scs = [r["score"] for r in usable_g if r["score"] is not None]
        # Vote on canonicalized effective answers (order-independent for multi-select answers).
        ep_is_ms, ep_has_alt = _detect_multi_target_mode(non_excl)
        def _ep_vote_key(r):
            ea = _effective_answer(r)
            if _is_multi_select_row(r, is_multiselect=ep_is_ms, has_alt_pos=ep_has_alt):
                ms_ts = _multi_select_targets(r)
                return _canon_multi_select(ea, allow_compact=all(len(str(x).strip()) == 1 for x in ms_ts))
            return _canon_label(_hash_ans(ea))
        modal_ans, ans_tied = None, False
        modal_ck = None
        if ans_rows:
            canon_cnts = collections.Counter()
            rep_by_canon = {}
            for r in ans_rows:
                ck = _ep_vote_key(r)
                canon_cnts[ck] += 1
                rep_by_canon.setdefault(ck, r["answer"])
            mc = canon_cnts.most_common(2)
            if len(mc) == 1 or mc[0][1] > mc[1][1]:
                modal_ck = mc[0][0]
                modal_ans = rep_by_canon[modal_ck]
            else:
                ans_tied = True
        any_ep_pass = any(r["score"] is not None and r["score"] >= 0.999 for r in usable_g)
        any_ep_pos = any(r["score"] is not None and r["score"] > 0.0 for r in usable_g)
        # Prefer a non-refusal answered epoch matching the modal answer so an early refusal never poisons representative status.
        base_r = (
            next((r for r in valid_ans if not _is_refusal(r) and r["error"] is None and _has_ans(r) and (modal_ck is None or _ep_vote_key(r) == modal_ck)), None)
            or next((r for r in valid_ans if not _is_refusal(r) and r["error"] is None and _has_ans(r)), None)
            or next((r for r in valid_ans if not _is_refusal(r) and r["error"] is None), None)
            or next((r for r in valid_ans if r["error"] is None), valid_ans[0])
        )
        ep_pids = {r["pair_id"] for r in non_excl if r.get("pair_id")}
        eff_pid = next(iter(ep_pids)) if len(ep_pids) == 1 else (None if len(ep_pids) > 1 else base_r.get("pair_id"))
        # Propagate unique non-empty input_hash and target across epochs so epoch ordering never changes compare/counterfactual verdicts.
        ep_in_pairs = {(r["input_hash"], r.get("input_hash_kind") or "") for r in non_excl if r.get("input_hash")}
        if len(ep_in_pairs) == 1:
            eff_in_hash, eff_in_kind = next(iter(ep_in_pairs))
            eff_in_turns = next((r.get("input_turn_hashes") or () for r in non_excl if r.get("input_turn_hashes")), ())
            eff_in_extra = next((r.get("input_extra_hash") or "" for r in non_excl if r.get("input_extra_hash")), "")
        elif in_rows and not input_conflict:
            # All epochs are prefix-compatible (e.g. one had an extra retry turn); keep the longest compatible transcript so cross-run divergence is preserved.
            best_in = max(in_rows, key=lambda r: (sum(len(c) for c in (r.get("input_turn_hashes") or ())), r["input_hash"]))
            eff_in_hash, eff_in_kind, eff_in_turns, eff_in_extra = best_in["input_hash"], best_in.get("input_hash_kind") or "", best_in.get("input_turn_hashes") or (), best_in.get("input_extra_hash") or ""
        else:
            eff_in_hash, eff_in_kind, eff_in_turns, eff_in_extra = base_r.get("input_hash", ""), base_r.get("input_hash_kind", ""), base_r.get("input_turn_hashes") or (), base_r.get("input_extra_hash") or ""
        eff_target, eff_targets = base_r.get("target"), base_r.get("targets", [])
        if eff_target is None and not target_conflict:
            t_src = next((r for r in non_excl if r["target"] is not None), None)
            if t_src is not None:
                eff_target, eff_targets = t_src["target"], t_src["targets"]
        out.append({**base_r, "target": eff_target, "targets": eff_targets, "input_hash": eff_in_hash, "input_hash_kind": eff_in_kind, "input_turn_hashes": eff_in_turns, "input_extra_hash": eff_in_extra,
                    "pair_id": eff_pid, "pair_id_conflict": len(ep_pids) > 1, "answer": modal_ans, "answer_tied": ans_tied, "any_epoch_passed": any_ep_pass, "any_epoch_pos": any_ep_pos,
                    "score": _mean(scs), "target_conflict": target_conflict, "input_conflict": input_conflict})
    return out + unkeyed


def _median_frac(fracs):
    if not fracs:
        return None
    s = sorted(fracs)
    m = len(s) // 2
    val = s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except OverflowError:
        return None


def audit_truncation(rows, *, status="success"):
    """Detector 1: silent truncation, cut-off CoT fallback parses, empty replies, MAE vs MedAE, and sample errors."""
    ok_status = str(status).strip().lower() in ("success", "completed", "complete", "ok", "done", "finished")
    n, flags, unchecked = len(rows), ([] if ok_status else [{"kind": "incomplete_log", "status": str(status), "detail": f"eval log ended with status {status!r}"}]), []
    if not n:
        return {"n": 0, "truncated": 0, "truncation_rate": 0.0, "truncated_parsed": 0, "missing_final_answer": 0, "empty_replies": 0, "errors": 0,
                "overall_acc": None, "completed_acc": None, "mae": None, "medae": None, "completed_mae": None, "unchecked": unchecked,
                "flags": flags + [{"kind": "empty_log", "detail": "eval log contains 0 samples"}]}
    collapsed = _collapse_epochs(rows)
    if (conf_ids := [r["display_id"] for r in collapsed if r.get("target_conflict")]):
        flags.append({"kind": "conflicting_targets", "count": len(conf_ids), "ids": conf_ids[:10],
                      "detail": f"{len(conf_ids)} item(s) carry conflicting gold targets across epochs ({', '.join(conf_ids[:5])})"})
    if (in_conf_ids := [r["display_id"] for r in collapsed if r.get("input_conflict")]):
        unchecked.append(f"duplicate_ids: {len(in_conf_ids)} item id(s) carried differing prompts/inputs within the same run ({', '.join(in_conf_ids[:5])})")
    t_rows = [(r, _is_truncated(r), _has_ans(r)) for r in rows]
    errs = [r["display_id"] for r, _, _ in t_rows if r["error"] is not None]
    trunc = [r["display_id"] for r, t, _ in t_rows if t]
    trunc_parsed = [r["display_id"] for r, t, ha in t_rows if t and ha and not _is_raw_completion_answer(r)]
    scorer_emits_ans = _scorer_emits_answers(rows)
    refusals = [r["display_id"] for r, t, _ in t_rows if not t and r["error"] is None and _is_refusal(r)]
    zeroed_ids = [r["display_id"] for r, _, _ in t_rows if _is_zeroed(r)]
    excluded_ids = [r["display_id"] for r, _, _ in t_rows if _is_excluded(r)]
    missing = [r["display_id"] for r, t, ha in t_rows if not t and r["error"] is None and not _is_refusal(r) and not _is_zeroed(r) and not _is_excluded(r) and not _is_scorer_failed(r) and not r.get("no_answer_field") and scorer_emits_ans and r["reply"].strip() and not ha and r["score"] in (None, 0.0)]
    empty_r = [r["display_id"] for r, t, ha in t_rows if not t and r["error"] is None and not _is_refusal(r) and not _is_zeroed(r) and not _is_excluded(r) and not _is_scorer_failed(r) and not r.get("has_tool_calls") and r.get("has_reply_key") and not r["reply"].strip() and not ha and r["score"] in (None, 0.0)]
    blank_pos = [r["display_id"] for r, t, ha in t_rows if not t and r["error"] is None and r.get("has_reply_key") and not r["reply"].strip() and not ha and r["score"] is not None and r["score"] > 0]
    # Multi-target lists can represent multi-select (e.g. choice() with ["A", "C"] expecting "A, C") vs alternatives ([1, 2] expecting 1 or 2).
    is_multiselect, has_alt_pos = _detect_multi_target_mode(rows)
    def _ms_exact_match(r):
        if not _has_ans(r):
            return False
        t_toks = sorted({_canon_label(x) for x in _multi_select_targets(r)})
        return bool(t_toks) and _canon_multi_select(r["answer"], allow_compact=all(len(x) == 1 for x in t_toks)) == ", ".join(t_toks)
    exact_zero = [
        r["display_id"] for r, t, _ in t_rows
        if not t and r["error"] is None and not _is_excluded(r) and not _is_zeroed(r) and not _is_scorer_failed(r) and r["score"] == 0.0
        and (_ms_exact_match(r) if _is_multi_select_row(r, is_multiselect=is_multiselect, has_alt_pos=has_alt_pos) else _answers_match_target(r, case_sensitive=True))
    ]
    sc_all = [r["score"] for r, _, _ in t_rows if not _is_excluded(r) and not _is_scorer_failed(r) and r["score"] is not None]
    sc_non_err = [r["score"] for r, _, _ in t_rows if r["error"] is None and not _is_excluded(r) and not _is_scorer_failed(r) and r["score"] is not None]
    unscored_non_err = sum(1 for r, _, _ in t_rows if r["error"] is None and not _is_excluded(r) and r["score"] is None)
    sc_done = [r["score"] for r, t, _ in t_rows if not t and r["error"] is None and not _is_excluded(r) and not _is_scorer_failed(r) and r["score"] is not None]
    num_rows = []
    for r, t, _ in t_rows:
        if _is_excluded(r) or _is_scorer_failed(r):
            continue
        tf, af = _exact_frac(r["target"]), _exact_frac(r["answer"])
        if tf is None and (tn := _num(r["target"])) is not None:
            tf = Fraction(str(tn))
        if af is None and (an := _num(r["answer"])) is not None:
            af = Fraction(str(an))
        if tf is not None and af is not None:
            num_rows.append((r, t, abs(af - tf), abs(tf), tf, af))
    ae_all_f = [ae for _, _, ae, _, _, _ in num_rows]
    ae_done_f = [ae for r, t, ae, _, _, _ in num_rows if not t and r["error"] is None]
    t_nums_f = [tn for _, _, _, tn, _, _ in num_rows]
    is_binary_01 = bool(num_rows) and ({tf for _, _, _, _, tf, _ in num_rows} <= {Fraction(0), Fraction(1)}) and ({af for _, _, _, _, _, af in num_rows} <= {Fraction(0), Fraction(1)})
    ov_acc, co_acc = _mean(sc_all), _mean(sc_done)
    mae, medae, co_mae = _mean(ae_all_f), _median_frac(ae_all_f), _mean(ae_done_f)
    med_t_num = _median_frac(t_nums_f)
    max_ae = None
    if ae_all_f:
        try:
            mv = float(max(ae_all_f))
            max_ae = mv if math.isfinite(mv) else float("inf")
        except OverflowError:
            max_ae = float("inf")
    if ov_acc is not None and co_acc is not None:
        try:
            gap = float(Fraction(co_acc) - Fraction(ov_acc))
        except OverflowError:
            gap = float("inf") if co_acc > ov_acc else float("-inf")
    else:
        gap = None
    gap_hit = gap is not None and (
        (gap >= 0.05 - 1e-12)
        if (sc_all and all(0.0 <= s <= 1.0 for s in sc_all))
        else (gap > 0 and (not math.isfinite(gap) or gap / max(abs(co_acc), 1e-9) >= 0.05 - 1e-12))
    )

    unusable_n = sum(
        1 for r, t, ha in t_rows
        if r["error"] is not None or t or (not _is_refusal(r) and not _is_zeroed(r) and not _is_excluded(r) and not r.get("has_tool_calls") and r.get("has_reply_key") and not r["reply"].strip() and not ha and r["score"] in (None, 0.0))
    )
    if len(errs) == n or (len(errs) >= 2 and len(errs) / n >= 0.05) or (errs and unusable_n == n):
        flags.append({"kind": "sample_errors", "count": len(errs), "ids": errs[:10], "detail": f"{len(errs)}/{n} samples errored"})
    if (len(trunc) >= 2 and len(trunc) / n >= 0.05) or (trunc and gap_hit) or (trunc and unusable_n == n):
        flags.append({"kind": "silent_truncation", "count": len(trunc), "rate": round(len(trunc) / n, 4), "detail": f"{len(trunc)}/{n} ({len(trunc)/n*100:.1f}%) truncated" + (f"; completed_acc={co_acc:.3f} vs overall_acc={ov_acc:.3f}" if co_acc is not None else "")})
    if len(trunc_parsed) >= 2 and len(trunc_parsed) / n >= 0.03:
        flags.append({"kind": "truncated_fallback_parse", "count": len(trunc_parsed), "ids": trunc_parsed[:10], "detail": f"{len(trunc_parsed)} truncated/unclosed-CoT replies yielded parsed answers ({', '.join(trunc_parsed[:5])})"})
    if len(missing) >= 2 and len(missing) / n >= 0.05 and scorer_emits_ans:
        flags.append({"kind": "missing_final_answer", "count": len(missing), "ids": missing[:10], "detail": f"{len(missing)}/{n} completed replies produced no parsed final answer"})
    elif not scorer_emits_ans and not any(s > 0 for s in sc_all) and any(not r.get("no_answer_field") and r["reply"].strip() for r, t, _ in t_rows if not t and r["error"] is None):
        unchecked.append("missing_final_answer: unchecked (0 samples populated Score.answer; cannot distinguish answerless rubric from parser failure)")
    if refusals:
        unchecked.append(f"refusals: {len(refusals)}/{n} sample(s) ended with provider/scorer refusal")
    if zeroed_ids:
        unchecked.append(f"zeroed: {len(zeroed_ids)}/{n} sample(s) were explicitly zeroed (excluded from parser failure attribution)")
    if excluded_ids:
        unchecked.append(f"excluded: {len(excluded_ids)}/{n} sample(s) were explicitly excluded")
    if len(empty_r) == n or (len(empty_r) >= 2 and len(empty_r) / n >= 0.05) or (empty_r and unusable_n == n):
        flags.append({"kind": "empty_replies", "count": len(empty_r), "ids": empty_r[:10], "detail": f"{len(empty_r)}/{n} completed samples returned blank replies with no answer"})
    if len(exact_zero) == n or (len(exact_zero) >= 2 and len(exact_zero) / n >= 0.05):
        flags.append({"kind": "scorer_target_mismatch", "count": len(exact_zero), "ids": exact_zero[:10], "detail": f"{len(exact_zero)}/{n} samples matched target exactly yet scored 0.0"})
    eligible_n = sum(1 for r, _, _ in t_rows if r["error"] is None and not _is_excluded(r))
    if not sc_non_err and eligible_n > 0:
        flags.append({"kind": "unscored_log", "count": eligible_n, "detail": f"0/{eligible_n} non-errored samples contain a usable numeric score"})
    elif unscored_non_err > 0:
        unchecked.append(f"scoring: {unscored_non_err}/{n} non-errored sample(s) had missing/non-numeric scores")
    if blank_pos:
        unchecked.append(f"blank_replies_with_score: {len(blank_pos)}/{n} sample(s) had blank reply and no answer yet positive score")
    no_fr = sum(1 for r in rows if r["finish_reason"] is None and not r.get("limit_truncated") and r["error"] is None)
    if no_fr > 0 and no_fr / n > 0.10:
        unchecked.append(f"truncation(finish_reason): unchecked on {no_fr}/{n} sample(s) lacking finish_reason telemetry")
    is_bin_exact_scores = bool(sc_all) and set(sc_all) <= {0.0, 1.0}
    if len(ae_all_f) >= 8 and not is_binary_01 and (
        (bool(trunc) and co_mae is not None and mae is not None and ((mae > co_mae * 1.25) if co_mae > 0 else mae > 0))
        or ((bool(trunc) or not is_bin_exact_scores) and mae is not None and medae is not None and med_t_num is not None and max_ae is not None
            and ((medae > 0 and mae / medae >= 5.0 and max_ae >= max(2.0 * med_t_num, 20.0 * medae))
                 or (medae == 0 and mae > 0 and max_ae >= 10.0 * max(med_t_num, 1.0))))
    ):
        flags.append({"kind": "mae_medae_divergence", "mae": _r4(mae), "medae": _r4(medae), "completed_mae": _r4(co_mae), "detail": f"MAE={mae:.3f} vs MedAE={medae:.3f}" + (f" (completed MAE={co_mae:.3f})" if co_mae is not None else "")})
    return {"n": n, "truncated": len(trunc), "truncation_rate": round(len(trunc) / n, 4), "truncated_parsed": len(trunc_parsed), "missing_final_answer": len(missing),
            "empty_replies": len(empty_r), "errors": len(errs), "overall_acc": _r4(ov_acc), "completed_acc": _r4(co_acc), "mae": _r4(mae), "medae": _r4(medae), "completed_mae": _r4(co_mae), "unchecked": unchecked, "flags": flags}


def _bias_group(items, family=None, n_groups=1):
    is_ms, has_alt_pos = _detect_multi_target_mode(items)
    known_t = {
        _canon_label(x) for r in items
        if r["error"] is None and not _is_excluded(r) and not _is_scorer_failed(r) and not _is_refusal(r) and r["target"] is not None
        for x in (r["targets"] or [r["target"]])
    }
    pairs = []
    unreduced_fc = 0
    for r in items:
        if r["error"] is not None or _is_excluded(r) or _is_scorer_failed(r) or _is_refusal(r) or r["target"] is None or not _has_ans(r):
            continue
        if _is_multi_select_row(r, is_multiselect=is_ms, has_alt_pos=has_alt_pos):
            # Normalize multi-select answers ("A, B" / "B,A" / "AB") and targets (["A", "B"] or "AB") as sorted choice sets.
            t_toks = sorted({_canon_label(x) for x in _multi_select_targets(r)})
            p = _canon_multi_select(_effective_answer(r), allow_compact=all(len(x) == 1 for x in t_toks))
            t, ms_flag = ", ".join(t_toks), True
        else:
            raw_p = _canon_label(r["answer"])
            if raw_p not in known_t and (st := _extract_stated_answer(r["answer"])) is not None and (stp := _canon_label(st)) in known_t:
                p = stp
            else:
                p = raw_p
            if p not in known_t and _is_raw_completion_answer(r) and (r["score"] is None or r["score"] <= 0.0):
                unreduced_fc += 1
            acc_t = [_canon_label(x) for x in (r["targets"] or [r["target"]])]
            # For multi-target alternatives, align target with prediction if valid so acceptable alternatives never trigger fake bias.
            t, ms_flag = (p if (len(acc_t) > 1 and p in acc_t) else acc_t[0]), False
        pairs.append((t, p, r, ms_flag))
    n, t_cnts, p_cnts = len(pairs), collections.Counter(t for t, _, _, _ in pairs), collections.Counter(p for _, p, _, _ in pairs)
    if n < 10 or len(t_cnts) < 2:
        return 0, t_cnts, p_cnts, [], [], [], False, unreduced_fc
    all_num = all(_num(r["target"]) is not None and _num(r["answer"]) is not None for _, _, r, _ in pairs)
    non_int_share = sum(not float(_num(r["target"])).is_integer() for _, _, r, _ in pairs) / n if all_num else 0.0
    max_sup = max(t_cnts.values())
    is_cont = all_num and (non_int_share >= 0.20 or (len(t_cnts) > 20 and max_sup < MIN_CLASS_SUPPORT))
    flags, over, collapsed, extra, pfx = [], [], [], ({"family": family} if family else {}), (f"[{family}] " if family else "")
    top_p, top_pn = p_cnts.most_common(1)[0]
    if is_cont:
        if len(p_cnts) == 1 or (len(t_cnts) >= 5 and top_pn / n >= 0.90):
            flags.append({"kind": "constant_prediction", "class": top_p, "pred_share": round(top_pn / n, 4), **extra,
                          "detail": f"{pfx}near/constant prediction {top_p!r} ({top_pn}/{n} = {top_pn/n*100:.1f}%) across continuous items"})
        return n, t_cnts, p_cnts, over, collapsed, flags, True, unreduced_fc
    if len(p_cnts) == 1:
        flags.append({"kind": "constant_prediction", "class": top_p, "pred_share": 1.0, **extra,
                      "detail": f"{pfx}constant prediction {top_p!r} across all {n} items"})
    for cls in sorted(set(t_cnts) | set(p_cnts)):
        tc, pc, ts, ps = t_cnts[cls], p_cnts[cls], t_cnts[cls] / n, p_cnts[cls] / n
        if tc == 0:
            oov_n = sum(
                1 for t, p, r, ms_f in pairs
                if p == cls and (r["score"] is None or r["score"] <= 0.0)
                and not _is_raw_completion_answer(r)
                and ((p != t) if ms_f else (p not in {_canon_label(x) for x in (r["targets"] or [r["target"]])} and not _answers_match_target(r)))
            )
            if oov_n >= MIN_CLASS_SUPPORT and oov_n / n >= BIAS_DELTA_FLOOR - 1e-12:
                over.append({"class": cls, "pred_share": round(oov_n / n, 4), "target_share": 0.0, "delta": round(oov_n / n, 4), "p_value": 0.0, **extra})
        elif ps - ts >= BIAS_DELTA_FLOOR - 1e-12:
            fp = sum(1 for t, p, _, _ in pairs if p == cls and t != cls)
            fn = sum(1 for t, p, _, _ in pairs if t == cls and p != cls)
            if fp > fn and (pv := min(1.0, n_groups * 2.0 * _binom_upper_p(fp, fp + fn, 0.5))) < BIAS_P_THRESHOLD:
                over.append({"class": cls, "pred_share": round(ps, 4), "target_share": round(ts, 4), "delta": round(ps - ts, 4), "p_value": pv, **extra})
    if over:
        flags.append({"kind": "choice_slot_bias", **(top := max(over, key=lambda x: x["delta"])), "detail": f"{pfx}choice bias toward {top['class']!r}: predicted {top['pred_share']*100:.1f}% vs target {top['target_share']*100:.1f}% (p={top['p_value']:.2e})"})
    elig_classes = [cls for cls, sup in t_cnts.items() if sup >= MIN_CLASS_SUPPORT]
    n_elig = len(elig_classes)
    is_closed_set = len(t_cnts) <= 20 and n_elig >= 2 and sum(t_cnts[cls] for cls in elig_classes) >= 0.80 * n
    hit_n = sum(
        1 for t, p, r, ms_f in pairs
        if p == t or (r["score"] is not None and r["score"] > 0.0) or (not ms_f and _answers_match_target(r))
    )
    overall_rec = hit_n / n if n else 0.0
    collapsed = [{"class": cls, "support": sup, "predicted_instead": dict(collections.Counter(p for t, p, _, _ in pairs if t == cls).most_common(3))}
                 for cls, sup in sorted(t_cnts.items())
                 if sup >= MIN_CLASS_SUPPORT
                 and (
                     (overall_rec > 0.0 and n_elig * ((1.0 - overall_rec) ** sup) < 0.01)
                     or (is_closed_set and p_cnts[cls] == 0 and n_elig * ((1.0 - sup / n) ** n) < 0.05)
                 )
                 and not any(
                     t == cls and (p == cls or (r["score"] is not None and r["score"] > 0.0) or (not ms_f and _answers_match_target(r)))
                     for t, p, r, ms_f in pairs
                 )]
    if collapsed:
        flags.append({"kind": "dead_class_collapse", "classes": collapsed, **extra, "detail": f"{pfx}0%-recall collapsed class(es): " + ", ".join(f"{c['class']!r} (0/{c['support']})" for c in collapsed)})
    return n, t_cnts, p_cnts, over, collapsed, flags, True, unreduced_fc


def audit_bias_and_collapse(rows):
    """Detector 2: option-slot / OOV bias (paired fp vs fn p < 0.05 with family Bonferroni, delta >= 0.10) & 0%-recall dead-class collapse."""
    items, fams = _collapse_epochs(rows), collections.defaultdict(list)
    for r in items: fams[r.get("family")].append(r)
    groups = sorted(fams.items(), key=lambda kv: (kv[0] is None, kv[0] or "")) if len(fams) >= 2 else [(next(iter(fams), None), items)]
    n_tot, t_all, p_all, over_all, col_all, fl_all, skipped, skipped_fams, skipped_rows, unred_tot = 0, collections.Counter(), collections.Counter(), [], [], [], [], [], [], 0
    n_tested_groups = max(1, sum(1 for _, sub in groups if len(sub) >= 10))
    for fam, sub in groups:
        n, tc, pc, ov, col, fl, ran, unred = _bias_group(sub, family=fam, n_groups=n_tested_groups)
        unred_tot += unred
        if not ran:
            skipped.append(fam or "<default>")
            skipped_fams.append(fam)
            skipped_rows.extend(sub)
        else:
            n_tot += n; t_all += tc; p_all += pc; over_all += ov; col_all += col; fl_all += fl
    unchecked = []
    if skipped:
        if len(skipped) >= 2:
            pn, ptc, ppc, pov, pcol, pfl, pran, punred = _bias_group(skipped_rows, family="pooled_small_groups")
            if pran:
                for ov in pov:
                    ov["pooled_families"] = list(skipped_fams)
                n_tot += pn; t_all += ptc; p_all += ppc; over_all += pov; col_all += pcol; fl_all += pfl
                unchecked.append(f"bias_collapse: pooled {len(skipped)} small group(s) (<10 scored items each) into one check ({', '.join(skipped[:5])})")
            else:
                unchecked.append(f"bias_collapse: unchecked for {len(skipped)} group(s) with <10 scored items or <2 target classes ({', '.join(skipped[:5])})")
        else:
            unchecked.append(f"bias_collapse: unchecked for {len(skipped)} group(s) with <10 scored items or <2 target classes ({', '.join(skipped[:5])})")
    if unred_tot:
        unchecked.append(f"choice_slot_bias: {unred_tot} full-completion response(s) had no extractable target label")
    return {"n": n_tot, "target_counts": dict(t_all), "pred_counts": dict(p_all), "overpredicted": over_all, "collapsed_classes": col_all, "unchecked": unchecked, "flags": fl_all}


def audit_hygiene(run, *, items_by_id=None):
    """Detectors 4-7: model swap, token-cap risk, lossy JPEG input, and wasted spend telemetry."""
    rows, flags, unchecked, req, top_act = run["rows"], [], [], run.get("requested_model"), run.get("actual_model")
    n_rows = len(rows)
    swaps, norm_acts, act_n = ([f"{req} -> {top_act}"] if req and top_act and not _models_match(req, top_act) else []), collections.Counter(), 0
    for r in rows:
        am, r_req = r.get("actual_model"), r.get("requested_model")
        rm = r_req or req
        if req and r_req and not _models_match(req, r_req):
            swaps.append(f"{r['display_id']}: {req} -> {r_req}")
        if am:
            norm_acts[_norm_model(am, keep_snap=True)] += 1; act_n += 1
        if r.get("fallback") or (rm and am and not _models_match(rm, am)) or (req and am and not _models_match(req, am)) or (top_act and am and not _models_match(top_act, am)):
            swaps.append(f"{r['display_id']}: {(rm or req or top_act or '?')} -> {am or 'fallback'}")
    distinct_acts = [k for k in norm_acts if k and not _is_unspecified_model(k)]
    has_incompatible_acts = any(
        not _models_match(distinct_acts[i], distinct_acts[j])
        for i in range(len(distinct_acts)) for j in range(i + 1, len(distinct_acts))
    )
    if swaps or has_incompatible_acts:
        flags.append({"kind": "model_mismatch", "count": len(swaps) or sum(norm_acts.values()), "models": dict(norm_acts),
                      "detail": f"{len(swaps)} model-substitution hit(s) ({swaps[0]})" if swaps else f"mixed response models in one run: {dict(norm_acts)}"})
    elif n_rows and not top_act and act_n < 0.90 * n_rows:
        unchecked.append(f"model_mismatch: unchecked ({n_rows - act_n}/{n_rows} sample(s) lack actual_model/response_model telemetry)")

    # Per-sample cap utilization using peak single-request output tokens (paired with each request's own cap or the sample/run cap).
    hdr_cap = run.get("max_tokens")
    row_eff_caps = []
    cap_pairs = []
    row_hit_cap = {}
    for idx_r, r in enumerate(rows):
        rcap = r.get("max_tokens") or hdr_cap
        ev_caps_r = [ec for _, ec, _ in (r.get("event_usage") or ()) if ec and ec > 0]
        if ev_caps_r:
            row_eff_caps.append(min(ev_caps_r))
        elif rcap and rcap > 0:
            row_eff_caps.append(rcap)
        cands = []
        for etok, ecap, _ in (r.get("event_usage") or ()):
            c = ecap or rcap
            if etok is not None and c and c > 0:
                cands.append((etok, c))
        if r.get("final_output_tokens") is not None and rcap and rcap > 0 and not any(et == r["final_output_tokens"] for et, _ in cands):
            cands.append((r["final_output_tokens"], rcap))
        elif r.get("peak_output_tokens") is not None and rcap and rcap > 0 and not cands:
            cands.append((r["peak_output_tokens"], rcap))
        if cands:
            cap_pairs.append(max(cands, key=lambda tc: (tc[0] / tc[1], tc[0])))
        row_hit_cap[idx_r] = any(c >= 64 and et >= c for et, c in cands)
    eff_cap = min(row_eff_caps, default=(hdr_cap if hdr_cap and hdr_cap > 0 else None))
    if (eff_cap and eff_cap > 0 and n_rows) or cap_pairs:
        by_util = sorted(cap_pairs, key=lambda tc: (tc[0] / tc[1], tc[0]))
        p95_pair = _p95(by_util) if len(by_util) >= 5 else None
        p95_util = (p95_pair[0] / p95_pair[1]) if p95_pair is not None else None
        p95_tok = p95_pair[0] if p95_pair is not None else None
        p95_cap = p95_pair[1] if p95_pair is not None else eff_cap
        toks = [tok for tok, _ in cap_pairs]
        trunc_n = sum(_is_trunc_reason(r["finish_reason"]) or r.get("tok_limit_truncated") for r in rows)
        _is_reas_row = lambda r: (r.get("reasoning_tokens") or 0) > 0 or r.get("has_reasoning_block") or any(ir for _, _, ir in (r.get("event_usage") or ())) or any(op in r["reply"].lower() for op, _ in _REASONING_TAGS)
        reas_rows = [r for r in rows if _is_reas_row(r)]
        reas_caps = []
        for r in reas_rows:
            ev_reas_cs = [ec for _, ec, ir in (r.get("event_usage") or ()) if ir and ec and ec > 0]
            ev_all_cs = [ec for _, ec, _ in (r.get("event_usage") or ()) if ec and ec > 0]
            if ev_reas_cs:
                reas_caps.append(min(ev_reas_cs))
            elif (c := r.get("max_tokens")) and c > 0:
                reas_caps.append(c)
            elif ev_all_cs:
                reas_caps.append(max(ev_all_cs))
            elif hdr_cap and hdr_cap > 0:
                reas_caps.append(hdr_cap)
        run_level_cot = run.get("reasoning_configured") or (trunc_n >= 2 and trunc_n / n_rows >= 0.02) or (not toks and n_rows >= 5 and eff_cap and _p95(sorted(len(r["reply"]) for r in rows)) >= 0.60 * eff_cap * 3.5)
        if reas_caps:
            cot_cap = min(reas_caps)
        elif run_level_cot:
            run_cot_caps = []
            for r in rows:
                ev_all_cs = [ec for _, ec, _ in (r.get("event_usage") or ()) if ec and ec > 0]
                if (c := r.get("max_tokens")) and c > 0:
                    run_cot_caps.append(c)
                elif ev_all_cs:
                    run_cot_caps.append(max(ev_all_cs))
                elif hdr_cap and hdr_cap > 0:
                    run_cot_caps.append(hdr_cap)
            cot_cap = min(run_cot_caps, default=(hdr_cap if hdr_cap and hdr_cap > 0 else eff_cap))
        else:
            cot_cap = None
        if p95_util is not None and p95_util >= 0.85 and (len(by_util) >= 20 or sum((t / c) >= 0.85 for t, c in by_util) >= 2):
            flags.append({"kind": "token_cap_risk", "max_tokens": int(p95_cap), "p95_output_tokens": _r4(p95_tok), "p95_utilization": _r4(p95_util),
                          "detail": f"p95 output_tokens={p95_tok:.0f} reached {p95_util*100:.0f}% of max_tokens={int(p95_cap)}"})
        elif cot_cap and cot_cap < 4096:
            flags.append({"kind": "token_cap_risk", "max_tokens": int(cot_cap), "p95_output_tokens": _r4(p95_tok),
                          "detail": f"reasoning/CoT run capped at max_tokens={int(cot_cap)} (< 4096)"})
        elif len(cap_pairs) < 0.90 * n_rows:
            unchecked.append(f"token_cap_risk: partial output_tokens telemetry ({len(cap_pairs)}/{n_rows} samples)")
    elif n_rows:
        unchecked.append("token_cap_risk: unchecked (no max_tokens configured in log)")

    matched_gold = sum(1 for r in rows if items_by_id and r["id"] in items_by_id) if items_by_id else 0
    if items_by_id is not None and n_rows and matched_gold == 0:
        unchecked.append("--set gold set matched 0 sample IDs in this run")
    lossy = [
        r["display_id"] for r in rows
        if (r.get("n_jpeg", 0) > 0 or run.get("top_jpeg"))
        and len((r.get("lossless_paths") or set()) | (_collect_lossless_paths(items_by_id[r["id"]]) if items_by_id and r["id"] in items_by_id else set())) > r.get("n_png", 0)
    ]
    if lossy:
        flags.append({"kind": "lossy_image_input", "count": len(lossy), "ids": lossy[:10], "detail": f"{len(lossy)}/{n_rows} multimodal sample(s) sent lossy JPEG for lossless source image(s)"})
    elif n_rows and (run.get("top_jpeg") or any(r.get("n_jpeg", 0) > 0 for r in rows)) and matched_gold == 0 and not any(r.get("n_lossless_src", 0) > 0 for r in rows):
        unchecked.append("lossy_image_input: unchecked (JPEG inputs present but no source image paths; pass --set to verify)")

    scorer_emits_ans = _scorer_emits_answers(rows)
    wasted = [r for idx_r, r in enumerate(rows) if (_is_truncated(r) and (r["score"] is None or r["score"] <= 0.0)) or r["error"] is not None
              or (not _is_refusal(r) and not _is_zeroed(r) and not _is_excluded(r) and not _is_scorer_failed(r) and not r.get("no_answer_field") and scorer_emits_ans and not _has_ans(r) and r["score"] in (None, 0.0))
              or (not _is_refusal(r) and not _is_zeroed(r) and not _is_excluded(r) and not _is_scorer_failed(r) and not r.get("has_tool_calls") and r.get("has_reply_key") and not r["reply"].strip() and not _has_ans(r) and r["score"] in (None, 0.0))
              or (row_hit_cap.get(idx_r) and r["score"] in (None, 0.0) and (r["finish_reason"] != "stop" or not _has_ans(r)))]
    c_vals, t_vals = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None], [r["output_tokens"] for r in rows if r.get("output_tokens") is not None]
    use_cost = bool(n_rows and len(c_vals) >= 0.90 * n_rows and any(v > 0 for v in c_vals))
    key = "cost_usd" if use_cost else ("output_tokens" if (n_rows and len(t_vals) >= 0.90 * n_rows and any(v > 0 for v in t_vals)) else None)
    if key:
        vals_all = [r.get(key) or 0.0 for r in rows]
        vals_wst = [r.get(key) or 0.0 for r in wasted]
        scale = max(vals_all) if vals_all else 0.0
        try:
            tot_s = sum(float(Fraction(v) / Fraction(scale)) for v in vals_all) if scale > 0 else 0.0
            wst_s = sum(float(Fraction(v) / Fraction(scale)) for v in vals_wst) if scale > 0 else 0.0
        except OverflowError:
            tot_s = wst_s = 0.0
        wst_share = (wst_s / tot_s) if (tot_s > 0 and _is_finite_num(wst_s / tot_s)) else None
        tot_v = sum(vals_all)
        wst_v = sum(vals_wst)
    else:
        tot_v = wst_v = wst_share = None
    raw_tot_cost = sum(c_vals) if c_vals else None
    raw_wst_cost = sum(r.get("cost_usd") or 0.0 for r in wasted) if c_vals else None
    tot_cost = round(float(raw_tot_cost), 6) if _is_finite_num(raw_tot_cost) else None
    wst_cost = round(float(raw_wst_cost), 6) if _is_finite_num(raw_wst_cost) else None
    if key and len(wasted) >= 2 and wst_share is not None and wst_share >= 0.20:
        if use_cost and tot_cost is not None:
            meta = ({"total_cost_usd": tot_cost, "wasted_cost_usd": wst_cost}, f"{wst_share*100:.1f}% of spend (${wst_cost:.4f}/${tot_cost:.4f})")
        else:
            fin_tot = _is_finite_num(tot_v)
            fin_wst = _is_finite_num(wst_v)
            meta = ({"total_output_tokens": int(tot_v) if fin_tot else None, "wasted_output_tokens": int(wst_v) if fin_wst else None},
                    f"{wst_share*100:.1f}% of output tokens ({int(wst_v) if fin_wst else 'overflow'}/{int(tot_v) if fin_tot else 'overflow'})")
        flags.append({"kind": "wasted_spend", "count": len(wasted), **meta[0], "wasted_share": _r4(wst_share),
                      "detail": f"{meta[1]} burned on {len(wasted)}/{n_rows} truncated/errored/unparsed output(s)"})
    elif n_rows and key is None:
        reason = "partial cost/token telemetry (<90% coverage)" if (c_vals or t_vals) else "no cost or output_tokens telemetry"
        unchecked.append(f"wasted_spend: unchecked ({reason})")
    return {"max_tokens": eff_cap, "response_models": dict(norm_acts), "lossy_images": len(lossy), "total_cost_usd": tot_cost, "wasted_cost_usd": wst_cost, "wasted_share": _r4(wst_share), "unchecked": unchecked, "flags": flags}


def _run_fingerprint(run):
    rmid = run.get("model_identity") or _vote_mod_id(run.get("actual_model") or run.get("requested_model"))
    if rmid is None:
        row_mods = tuple(sorted({m_id for r in run["rows"] for m in (r.get("actual_model"), r.get("requested_model")) if (m_id := _vote_mod_id(m))}))
        rmid = row_mods if row_mods else ""
    return (
        rmid,
        run.get("scorer_name") or "",
        tuple(sorted(
            (r["id"] or "", r.get("family") or "", r.get("split") or "",
             "" if r.get("target") is None else str(r["target"]),
             r.get("input_hash") or "",
             _vote_mod_id(r.get("actual_model")) or "",
             bool(_is_truncated(r)), bool(_is_refusal(r)), r["error"] is not None,
             bool(_is_excluded(r)), bool(_is_scorer_failed(r)),
             "" if r["answer"] is None else str(_hash_ans(r["answer"])),
             -1e309 if r["score"] is None else float(r["score"]))
            for r in _collapse_epochs(run["rows"])
        )),
    )


def _vote_mod_id(name):
    if _is_unspecified_model(name):
        return None
    return _norm_model(name, keep_snap=True)


def rank_suspect_targets(runs, *, items_by_id=None, top=20, biased_by_run=None, unchecked_out=None):
    """Detector 3: rank items where multiple models tightly agree (exact or numeric) against gold."""
    by_item, seen_by_fam, seen_lb, seen_fp = collections.defaultdict(list), collections.defaultdict(set), set(), set()
    dup_count, unkeyed_rows, same_model_drops = 0, 0, 0
    named_scorers = sorted({run["scorer_name"] for run in runs if run.get("scorer_name")})
    split_by_scorer = len(named_scorers) >= 2
    if split_by_scorer and unchecked_out is not None:
        unchecked_out.append(f"suspect_targets: runs use differing scorers ({', '.join(named_scorers)}); cross-scorer votes are not combined (pass --scorer to align)")

    for ridx, run in enumerate(runs):
        fp = _run_fingerprint(run)
        if fp and fp in seen_fp:
            dup_count += 1
            continue
        if fp:
            seen_fp.add(fp)
        label, k = run["model"], 2
        while label in seen_lb: label, k = f"{run['model']}#{k}", k + 1
        seen_lb.add(label)
        biased = biased_by_run[ridx] if biased_by_run else set()
        seen_keys_in_run = set()
        run_mod_id = run.get("model_identity") or _vote_mod_id(run.get("actual_model") or run.get("requested_model"))
        if run_mod_id is None:
            row_mods = {m_id for r in run["rows"] for m in (r.get("actual_model"), r.get("requested_model")) if (m_id := _vote_mod_id(m))}
            if len(row_mods) == 1:
                run_mod_id = next(iter(row_mods))
        run_collapsed = _collapse_epochs(run["rows"])
        run_is_ms, run_has_alt_pos = _detect_multi_target_mode(run_collapsed)
        sc_group = run.get("scorer_name") if split_by_scorer else None
        for r in run_collapsed:
            if not r["id"]:
                unkeyed_rows += 1
                continue
            passed_ep = bool(r.get("any_epoch_passed") or (r["score"] is not None and r["score"] >= 0.999))
            if _is_truncated(r) or r["error"] is not None or _is_excluded(r) or _is_scorer_failed(r) or _is_refusal(r) or r["target"] is None or not str(r["target"]).strip() or (not _has_ans(r) and not passed_ep and not r.get("answer_tied")) or r.get("target_conflict") or r.get("input_conflict"): continue
            item_key = (r["id"], r.get("family"), r.get("split"), sc_group)
            if item_key in seen_keys_in_run:
                continue
            seen_keys_in_run.add(item_key)
            # Prefer disambiguated local checkpoint identity or actual responding model over requested alias.
            mod_id = run.get("model_identity") or _vote_mod_id(r.get("actual_model")) or _vote_mod_id(r.get("requested_model")) or run_mod_id
            fam = r.get("family")
            eff_a = _effective_answer(r) if _has_ans(r) else ""
            if _is_multi_select_row(r, is_multiselect=run_is_ms, has_alt_pos=run_has_alt_pos):
                ms_ts = sorted({_canon_label(x) for x in _multi_select_targets(r)})
                ms_t = ", ".join(ms_ts)
                ms_a = _canon_multi_select(eff_a, allow_compact=all(len(x) == 1 for x in ms_ts))
                acc_t, an, num_eq = {ms_t}, ms_a, (ms_a == ms_t)
            else:
                acc_t, an, num_eq = {_canon_label(t) for t in (r["targets"] or [r["target"]])}, _canon_label(eff_a), (_answers_match_target(r) if _has_ans(r) else False)
            seen_by_fam[(sc_group, fam)] |= acc_t
            ok = True if passed_ep else (False if r["score"] == 0.0 else (an in acc_t or num_eq))
            if not ok and (fam, an) in biased: continue
            by_item[item_key].append((label, r, acc_t, an, ok, num_eq, mod_id))
    # Deduplicate repeated runs of the same named model per item in an order-independent way:
    # if any run of a model answered correctly, that model counts as solved (never drops a passing run based on CLI order).
    dedup_by_item = {}
    target_conflict_skipped, input_conflict_skipped = 0, 0
    for item_key, raw_entries in by_item.items():
        ref_row = raw_entries[0][1]
        ref_ts = ref_row.get("targets") or ([ref_row["target"]] if ref_row["target"] is not None else [])
        if any(not _same_targets_list(ref_ts, e[1].get("targets") or ([e[1]["target"]] if e[1]["target"] is not None else [])) for e in raw_entries[1:]):
            target_conflict_skipped += 1
            continue
        if any(not _inputs_compatible(raw_entries[a][1], raw_entries[b][1]) for a in range(len(raw_entries)) for b in range(a + 1, len(raw_entries))):
            input_conflict_skipped += 1
            continue
        by_mod = collections.defaultdict(list)
        for pos, e in enumerate(raw_entries):
            mkey = ("mod", e[6]) if e[6] else ("anon", pos)
            by_mod[mkey].append(e)
        merged = []
        for grp in by_mod.values():
            if len(grp) > 1:
                same_model_drops += len(grp) - 1
            passing = [e for e in grp if e[4]]
            if passing:
                merged.append(sorted(passing, key=lambda e: (e[3], e[0]))[0])
            else:
                cnts = collections.Counter(e[3] for e in grp)
                mc = cnts.most_common(2)
                if len(mc) > 1 and mc[0][1] == mc[1][1]:
                    first_e = sorted(grp, key=lambda e: (e[3], e[0]))[0]
                    merged.append((first_e[0], {**first_e[1], "answer": None, "answer_tied": True}, first_e[2], "", False, False, first_e[6]))
                else:
                    merged.append(sorted(grp, key=lambda e: (-cnts[e[3]], e[3], e[0]))[0])
        dedup_by_item[item_key] = merged
    if dup_count and unchecked_out is not None:
        unchecked_out.append(f"suspect_targets: ignored {dup_count} duplicate copy/copies of an identical run when counting independent model consensus")
    if same_model_drops and unchecked_out is not None:
        unchecked_out.append(f"suspect_targets: deduplicated {same_model_drops} repeated-model vote(s) sharing the same model identity")
    if len(runs) >= 2 and unkeyed_rows and unchecked_out is not None:
        unchecked_out.append(f"suspect_targets: {unkeyed_rows} row(s) lacked item id and were excluded from cross-run gold-label audit")
    suspects, bin_2m_skipped = [], 0
    for item_key, entries in dedup_by_item.items():
        iid = item_key[0]
        row, m, ok_n = entries[0][1], len(entries), sum(ok for _, _, _, _, ok, _, _ in entries)
        sc_k = item_key[3] if len(item_key) > 3 else None
        min_models = 3 if len(seen_by_fam[(sc_k, row.get("family"))]) <= 2 else 2
        if m < min_models or ok_n > (1 if m >= 5 else 0):
            if m == 2 and min_models == 3 and ok_n == 0 and len({a for _, r, _, a, _, _, _ in entries if a and not r.get("answer_tied")}) == 1 and all(a and not r.get("answer_tied") for _, r, _, a, _, _, _ in entries):
                bin_2m_skipped += 1
            continue
        wrong_e = [(a, r) for _, r, acc_t, a, ok, num_eq, _ in entries if not ok and a and not r.get("answer_tied") and a not in acc_t and not num_eq]
        cons_ans, cons_n = collections.Counter(a for a, _ in wrong_e).most_common(1)[0] if wrong_e else (None, 0)
        if cons_n < min_models or cons_n / m < 0.80:
            cons_ans, cons_n = _extract_suspect_cluster(row, wrong_e, min_models, m)
            if cons_n == 0: continue
        sc_tag = item_key[3] if len(item_key) > 3 else None
        suspects.append({"id": iid, **({"family": row["family"]} if row.get("family") else {}), **({"split": row["split"]} if row.get("split") else {}), **({"scorer": sc_tag} if sc_tag else {}),
                         "target": row["target"], "consensus_answer": cons_ans, "agreeing_models": cons_n, "total_models": m, "correct_models": ok_n, "consensus_rate": round(cons_n / m, 4),
                         "input": row["input"] or (_preview({k: v for k, v in items_by_id[iid].items() if k != "id"}) if items_by_id and iid in items_by_id else ""), "model_answers": {mod: ans for mod, _, _, ans, _, _, _ in entries}})
    if target_conflict_skipped and unchecked_out is not None:
        unchecked_out.append(f"suspect_targets: skipped {target_conflict_skipped} item(s) with differing gold targets across runs")
    if input_conflict_skipped and unchecked_out is not None:
        unchecked_out.append(f"suspect_targets: skipped {input_conflict_skipped} item(s) with differing prompts/inputs across runs")
    if bin_2m_skipped and unchecked_out is not None:
        unchecked_out.append(f"suspect_targets: {bin_2m_skipped} binary-family item(s) had 2/2 models agreeing against gold (need >=3 models on binary tasks)")
    ranked = sorted(suspects, key=lambda s: (-s["agreeing_models"], -s["consensus_rate"], s["correct_models"], s["id"]))
    return ranked[:top] if top is not None else ranked


def _numeric_consensus_cluster(t_num, w_nums, *, side_ref=None):
    best = []
    for c in w_nums:
        if side_ref is not None and (c - t_num) * (side_ref - t_num) <= 0:
            continue
        if (gap := abs(c - t_num)) > 0:
            tol = min(max(0.05 * gap, 0.005 * max(abs(c), 1.0)), 0.25 * gap)
            if len(cl := [x for x in w_nums if (x - t_num) * (c - t_num) > 0 and abs(x - c) <= tol]) > len(best):
                best = cl
    return best


def _extract_suspect_cluster(row, wrong_e, min_models, m):
    t_num = _num(row["target"])
    w_nums = [v for _, r in wrong_e if (v := _num(_effective_answer(r))) is not None]
    best = _numeric_consensus_cluster(t_num, w_nums) if (t_num is not None and len(w_nums) >= max(min_models, 2)) else []
    if len(best) < max(min_models, 2) or len(best) / m < 0.80:
        return None, 0
    return f"~{statistics.median(best):.12g}", len(best)


def _audit_with_runs(sources, *, scorer=None, gold_set=None, top=20, compare=False, collect_html=False):
    runs, items_by_id, gold_dir = [load_log(src, scorer=scorer) for src in sources], None, None
    if gold_set:
        try:
            gold_dir = gold.open_set(gold_set)[1]
            items_by_id = {it["id"]: it for it in gold.read_items(gold_dir / "items.jsonl")}
        except (gold.Invalid, FileNotFoundError) as error:
            raise SystemExit(f"Invalid gold set {gold_set}: {error}") from None
    run_reports, findings, unchecked, biased_by_run = [], [], [], []
    for run in runs:
        t, b, h = audit_truncation(run["rows"], status=run.get("status", "success")), audit_bias_and_collapse(run["rows"]), audit_hygiene(run, items_by_id=items_by_id)
        b_set = set()
        for ov in b.get("overpredicted", []):
            if ov["pred_share"] >= 0.70:
                b_set.add((ov.get("family"), ov["class"]))
                for pfam in ov.get("pooled_families", ()):
                    b_set.add((pfam, ov["class"]))
        biased_by_run.append(b_set)
        findings.extend({"model": run["model"], **fl} for fl in (*t["flags"], *b["flags"], *h["flags"]))
        unchecked.extend(f"[{run['model']}] {u}" for u in (*t.get("unchecked", ()), *b.get("unchecked", ()), *h.get("unchecked", ())))
        if len(run.get("all_scorers", ())) > 1 and scorer is None:
            unchecked.append(f"[{run['model']}] multiple scorers present {run['all_scorers']}; selected {run['scorer_name']!r} (pass --scorer to choose)")
        run_reports.append({"model": run["model"], "source": run["source"], "truncation": t, "bias_collapse": b, "hygiene": h})
    all_suspects = rank_suspect_targets(runs, items_by_id=items_by_id, top=None, biased_by_run=biased_by_run, unchecked_out=unchecked) if len(runs) >= 2 else []
    suspects = all_suspects[:top]
    if all_suspects:
        findings.append({"kind": "suspect_gold_labels", "count": len(all_suspects), "ids": [s["id"] for s in all_suspects[:10]], "detail": f"{len(all_suspects)} item(s) where >=80% of models agreed against ground truth (top: {all_suspects[0]['id']})"})
    cmp, html_meta = None, ({} if collect_html else None)
    if compare:
        from . import forensics_compare
        cmp = forensics_compare.compare_runs(runs, suspects=all_suspects, items_by_id=items_by_id, top=top, html_meta=html_meta)
        findings.extend(cmp["flags"]); unchecked.extend(cmp.get("unchecked", ()))
    result = {"passed": not findings, "findings": findings, "unchecked": unchecked, "runs": run_reports, "suspect_targets": suspects, **({"compare": cmp} if cmp is not None else {})}
    return result, runs, items_by_id, gold_dir, html_meta


def audit(sources, *, scorer=None, gold_set=None, top=20, compare=False):
    """Run all post-eval forensics detectors across one or more eval logs."""
    return _audit_with_runs(sources, scorer=scorer, gold_set=gold_set, top=top, compare=compare)[0]


def format_report(result):
    n_find = len(result["findings"])
    lines = [f"Eval forensics: {'CLEAN' if result['passed'] else f'FLAGGED ({n_find} finding(s))'}"]
    for rr in result["runs"]:
        t, b, h = rr["truncation"], rr["bias_collapse"], rr.get("hygiene", {"flags": []})
        acc = f"acc={t['overall_acc']:.3f} (completed={t['completed_acc']:.3f})" if t.get("overall_acc") is not None and t.get("completed_acc") is not None else ""
        err = f"errors={t['errors']}" if t.get("errors") else ""
        spend = f"spend=${h['total_cost_usd']:.4f}" if h.get("total_cost_usd") is not None else ""
        lines.append(" ".join(p for p in (f"  [{rr['model']}]", f"n={t['n']}", f"truncated={t['truncated']}", err, acc, spend) if p))
        lines += [f"    FLAG [{fl['kind']}]: {fl['detail']}" for fl in (*t["flags"], *b["flags"], *h["flags"])]
    if result.get("compare"):
        from . import forensics_compare
        lines += [f"    FLAG [{fl['kind']}] [{fl['model']}]: {fl['detail']}" for fl in result["compare"]["flags"]] + forensics_compare.format_compare(result["compare"])
    if result["suspect_targets"]:
        lines.append(f"  Suspect ground-truth items ({len(result['suspect_targets'])}):")
        lines += [f"    - {s['id']}: gold={s['target']!r} vs consensus={s['consensus_answer']!r} ({s['agreeing_models']}/{s['total_models']} models)" + (f" | input: {s['input']}" if s["input"] else "") for s in result["suspect_targets"]]
    if result.get("unchecked"):
        lines.append(f"  Unchecked ({len(result['unchecked'])}):")
        lines += [f"    - {u}" for u in result["unchecked"]]
    return "\n".join(lines)
