"""Zero-trainer-change training telemetry parser and pathology auditor."""

import ast
import json
import math
import re
import statistics
import time
from pathlib import Path

_INF_NAN_RE = re.compile(r"(?<![A-Za-z0-9_])([+-]?(?:nan|inf|infinity))(?![A-Za-z0-9_])", re.I)
_MLX_VLM_START_RE = re.compile(r"Starting training\.\.\.,\s*iterations:\s*(\d+)", re.I)
_MLX_VLM_ITER_RE = re.compile(r"^\s*Training\s*\(\s*iteration\s+(\d+)\s*\)\s*:", re.I)
_MLX_VLM_MEASURE_RE = re.compile(r"^\s*Step\s+(\d+)\s*:\s*measure\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?nan|[+-]?inf)\b", re.I)
_MLX_LM_TRAIN_RE = re.compile(
    r"^\s*Iter\s+(\d+)\s*:\s*Train\s+loss\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?nan|[+-]?inf)"
    r"(?:.*?Learning\s+Rate\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?))?"
    r"(?:.*?It/sec\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?))?"
    r"(?:.*?Tokens/sec\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?))?"
    r"(?:.*?Peak\s+mem\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(GB|GiB|MB|MiB)?)?",
    re.I,
)
_MLX_LM_VAL_RE = re.compile(
    r"^\s*Iter\s+(\d+)\s*:\s*Val\s+loss\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?nan|[+-]?inf)"
    r"(?:.*?Val\s+took\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)s)?",
    re.I,
)
_EP_PREFIX_RE = re.compile(
    r"(?:^|\s|\]|\|)(?:epoch|ep)\s*[:=#]?\s*(\d+)(?:\s*/\s*(\d+))?(?=\s|$|\||:|,|;)",
    re.I,
)
_STEP_PREFIX_RE = re.compile(
    r"(?:^|\s|\]|\|)(?:step|iter|iteration|global_step)\s*[:=#]?\s*(\d+)(?:\s*/\s*(\d+))?(?=\s|$|\||:|,|;)",
    re.I,
)
_KV_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])((?:(?:train|tr|val|valid|validation|eval|test)\s+)?[A-Za-z][A-Za-z0-9_.-]{0,40})\s*[:=]\s*([+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?%?|[+-]?(?:nan|inf|infinity))(?![A-Za-z0-9_])",
    re.I,
)
_BARE_SEC_RE = re.compile(r"(?:^|[\s|])(\d+(?:\.\d+)?)s(?:\s*$|\s*\||\s*[\)\]])")
_BEST_MARK_RE = re.compile(r"\*best\*|\bnew\s+best\b|\bsaved\s+best\b|\(best\)|\[best\]", re.I)
_NAN_MSG_RE = re.compile(r"\b(?:nan|inf)\s+(?:loss|grad|gradient)\b|\b(?:loss|grad_norm|gradient)\s*(?:is|=|:)\s*(?:nan|[+-]?inf)\b", re.I)
_PHASE_TAG_RE = re.compile(r"^\s*\[([A-Za-z][A-Za-z0-9_.-]{1,47})\]\s*")
_LOG_LEVEL_TAGS = frozenset({"info", "debug", "warn", "warning", "error", "critical", "trace", "stdout", "stderr"})

_TRAIN_LOSS_KEYS = frozenset({"train_loss", "tr_loss", "tr", "loss", "train/loss", "training_loss"})
_VAL_LOSS_KEYS = frozenset({"val_loss", "eval_loss", "valid_loss", "vl", "val", "val/loss", "validation_loss"})
_LR_KEYS = frozenset({"lr", "learning_rate", "train/lr", "train/learning_rate"})
_SEC_KEYS = frozenset({"sec", "secs", "seconds", "epoch_s", "epoch_sec", "step_s", "step_sec", "step_time", "epoch_time", "dt", "duration_s", "wall_s"})
_ELAPSED_KEYS = frozenset({"elapsed_s", "elapsed", "elapsed_sec", "total_s", "time_s", "wall_time_s"})
_ITS_KEYS = frozenset({"it_s", "it_sec", "its", "iterations_per_second", "steps_per_second", "train_steps_per_second"})
_TOKS_KEYS = frozenset({"tok_s", "tok_sec", "tokens_per_second", "processed_tokens_per_second"})
_MEM_KEYS = frozenset({"peak_memory", "peak_mem", "peak_memory_gb", "peak_mem_gb", "mem_gb", "gpu_mem_gb", "max_mem_gb"})
_AXIS_KEYS = frozenset({"epoch", "ep", "step", "iter", "iteration", "global_step"})
_NON_METRIC_KEYS = _TRAIN_LOSS_KEYS | _VAL_LOSS_KEYS | _LR_KEYS | _SEC_KEYS | _ELAPSED_KEYS | _ITS_KEYS | _TOKS_KEYS | _MEM_KEYS | _AXIS_KEYS | frozenset({
    "trained_tokens", "train_num_tokens", "train_num_padded_tokens", "train_num_processed_tokens",
    "train_num_sequences", "train_num_vision_tokens", "samples", "n", "count", "batch", "batch_size",
})
_LOWER_BETTER_TOKENS = ("loss", "mae", "rmse", "mse", "err", "error", "wer", "cer", "perplexity", "ppl", "nll", "brier", "ece", "fp", "fpr", "fnr", "bias")
_HIGHER_BETTER_TOKENS = ("acc", "accuracy", "f1", "iou", "map", "fmap", "auroc", "auc", "ap", "r2", "pearson", "spearman", "kendall", "kappa", "score", "recall", "precision", "measure", "exact", "bleu", "rouge")
_DICT_METRIC_TOKENS = frozenset(_LOWER_BETTER_TOKENS + _HIGHER_BETTER_TOKENS + ("grad_norm",))
_SPACED_SPLIT_PREFIX_RE = re.compile(r"^(?:train|tr|val|valid|validation|eval|test)\s+(.+)$", re.I)
_STRUCTURAL_REMAINDERS = _AXIS_KEYS | _LR_KEYS | _SEC_KEYS | _ELAPSED_KEYS | _ITS_KEYS | _TOKS_KEYS | _MEM_KEYS | frozenset({"time", "batch", "batch_size", "samples", "n", "count"})


def _normalize_kv_key(k):
    """Normalize a parsed KV key; strip split prefixes before structural keys like 'Train Epoch' or 'Train lr'."""
    s = k.strip()
    if (m := _SPACED_SPLIT_PREFIX_RE.match(s)):
        rem = re.sub(r"\s+", "_", m.group(1).strip())
        if rem.lower() in _STRUCTURAL_REMAINDERS:
            return rem, rem.lower()
    norm_k = re.sub(r"\s+", "_", s)
    return norm_k, norm_k.lower()


_GB_TO_GIB = 1e9 / (1024**3)
_UNQUOTED_NONFINITE_RE = re.compile(r"(?<=[:\[,\s])([+-]?(?:nan|inf|infinity))(?=\s*[,}\]])", re.I)


def _safe_parse_dict(chunk):
    """Parse JSON or Python-literal dict safely, preserving unquoted nan/inf tokens."""
    try:
        obj = json.loads(chunk)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    sanitized = _UNQUOTED_NONFINITE_RE.sub(lambda m: f"'{m.group(1)}'", chunk)
    try:
        obj = ast.literal_eval(sanitized)
        return obj if isinstance(obj, dict) else None
    except (ValueError, SyntaxError):
        return None


def _to_float(val):
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        s = val.strip().rstrip("%").replace(",", "")
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _r(val, nd=4):
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), nd)


def _metric_higher_is_better(name, values=()):
    low = str(name or "").lower()
    if low == "measure":
        return True
    parts = [p for p in re.split(r"[^a-z0-9]+", low) if p]
    for tok in _LOWER_BETTER_TOKENS:
        if tok in parts or low.endswith(tok):
            return False
    for tok in _HIGHER_BETTER_TOKENS:
        if tok in parts or low.endswith(tok):
            return True
    if values and all(v < 0 for v in values if math.isfinite(v)):
        return True
    return True


def _resolve_target(spec, *, runs_root=None):
    """Resolve a run id (or unique suffix/prefix), run directory, log file, or in-memory dict."""
    if isinstance(spec, dict):
        return {"kind": "memory", "data": spec}
    p = Path(spec)
    if p.exists():
        if p.is_dir():
            return {"kind": "dir", "path": p.resolve()}
        return {"kind": "file", "path": p.resolve()}
    if runs_root is not None:
        rd = Path(runs_root)
        exact = rd / str(spec)
        if exact.is_dir():
            return {"kind": "dir", "path": exact.resolve()}
        if rd.is_dir():
            needle = str(spec)
            matches = [
                d for d in sorted(rd.iterdir(), key=lambda x: x.name)
                if d.is_dir() and (d.name.startswith(needle) or d.name.endswith(needle))
            ]
            if len(matches) == 1:
                return {"kind": "dir", "path": matches[0].resolve()}
            if len(matches) > 1:
                names = ", ".join(m.name for m in matches[:5])
                raise FileNotFoundError(f"Ambiguous run id {spec!r}; matches: {names}")
    raise FileNotFoundError(f"Run or log not found: {spec}")


def _read_json_safe(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None


def _extract_kv_from_dict(d):
    """Normalize a JSONL / HuggingFace / trailing-dict record into canonical telemetry fields."""
    if not isinstance(d, dict):
        return None
    lower_map = {str(k).strip().lower(): (str(k).strip(), v) for k, v in d.items()}
    ep_v = None
    for ak in ("epoch", "ep"):
        if ak in lower_map:
            v = _to_float(lower_map[ak][1])
            if v is not None and math.isfinite(v):
                ep_v = v
                break
    st_v = None
    for ak in ("step", "global_step", "iter", "iteration"):
        if ak in lower_map:
            v = _to_float(lower_map[ak][1])
            if v is not None and math.isfinite(v):
                st_v = v
                break
    x, x_kind = (ep_v, "epoch") if ep_v is not None else ((st_v, "step") if st_v is not None else (None, None))

    rec = {
        "x": x, "x_kind": x_kind, "_step": st_v,
        "train_loss": None, "val_loss": None, "lr": None,
        "sec": None, "elapsed_s": None, "it_s": None, "tok_s": None, "mem_gb": None,
        "metrics": {}, "best_marked": False, "phase": None,
    }
    if "train_runtime" in lower_map or "train_samples_per_second" in lower_map:
        # HuggingFace final run summary dict reports whole-run average train_loss; skip only when all numeric values are finite.
        has_nonfinite = any((v := _to_float(rv)) is not None and not math.isfinite(v) for _, rv in lower_map.values())
        if not has_nonfinite:
            return None
    has_signal = False
    for lk, (orig_k, raw_v) in lower_map.items():
        if lk in _AXIS_KEYS:
            continue
        if lk in ("best", "is_best", "new_best") and raw_v is True:
            rec["best_marked"] = True
            continue
        v = _to_float(raw_v)
        if v is None:
            continue
        if lk in _TRAIN_LOSS_KEYS:
            if rec["train_loss"] is None or not math.isfinite(v):
                rec["train_loss"] = v
            has_signal = True
        elif lk in _VAL_LOSS_KEYS:
            if rec["val_loss"] is None or not math.isfinite(v):
                rec["val_loss"] = v
            has_signal = True
        elif lk in _LR_KEYS and rec["lr"] is None:
            rec["lr"] = v
        elif lk in _SEC_KEYS and rec["sec"] is None:
            rec["sec"] = v
        elif lk in _ELAPSED_KEYS and rec["elapsed_s"] is None:
            rec["elapsed_s"] = v
        elif lk in _ITS_KEYS and rec["it_s"] is None:
            rec["it_s"] = v
        elif lk in _TOKS_KEYS and rec["tok_s"] is None:
            rec["tok_s"] = v
        elif lk in _MEM_KEYS and rec["mem_gb"] is None:
            rec["mem_gb"] = v
        elif lk not in _NON_METRIC_KEYS:
            lk_parts = [p for p in re.split(r"[^a-z0-9]+", lk) if p]
            if (
                not math.isfinite(v)
                or lk.startswith(("val_", "eval_", "valid_", "train_", "test_"))
                or lk in _DICT_METRIC_TOKENS
                or "grad_norm" in lk
                or any(p in _DICT_METRIC_TOKENS for p in lk_parts)
            ):
                rec["metrics"][orig_k] = v
                has_signal = True
    if rec["val_loss"] is None:
        vl_cands = [v for k, v in rec["metrics"].items() if re.match(r"^(?:val|eval|valid)_.+_loss$", k, re.I)]
        if len(vl_cands) == 1:
            rec["val_loss"] = vl_cands[0]
            has_signal = True
    if not has_signal and rec["x"] is None:
        return None
    if not has_signal and not (rec["lr"] is not None or rec["sec"] is not None or rec["elapsed_s"] is not None or rec["mem_gb"] is not None):
        return None
    return rec


def _parse_trailing_dict(line):
    idx = line.find("{")
    ridx = line.rfind("}")
    if idx < 0 or ridx <= idx:
        return None, line
    obj = _safe_parse_dict(line[idx:ridx + 1])
    if obj is None:
        return None, line
    return obj, (line[:idx] + " " + line[ridx + 1:]).strip()


def _parse_log_text(text, *, train_json=None):
    """Extract ordered training points, val measures, and explicit NaN/error hints from raw log text."""
    lines = text.splitlines()
    epoch_pts = []
    step_pts = []
    measures = []
    nan_mentions = []
    last_error_line = None

    # MLX-VLM multi-line segment state (honor out/train.json resumed_from step offset)
    resumed_from = 0
    if isinstance(train_json, dict) and isinstance(train_json.get("resumed_from"), (int, float)) and not isinstance(train_json.get("resumed_from"), bool) and train_json["resumed_from"] > 0:
        resumed_from = int(train_json["resumed_from"])
    seg_offset = resumed_from
    seg_last_iter = 0
    in_mlx_block = None  # current dict being populated for Training (iteration N):
    in_mlx_lines_left = 0

    def _flush_mlx():
        nonlocal in_mlx_block, in_mlx_lines_left
        if in_mlx_block is not None:
            step_pts.append(in_mlx_block)
            in_mlx_block = None
            in_mlx_lines_left = 0

    for line_no, raw_line in enumerate(lines, 1):
        line = raw_line.replace("\r", "\n").splitlines()[-1].strip() if "\r" in raw_line else raw_line.strip()
        if not line:
            _flush_mlx()
            continue

        if re.match(r"^(?:[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)|AssertionError|Killed|Segmentation fault)\s*:", line):
            last_error_line = line[:240]

        if _NAN_MSG_RE.search(line):
            nan_mentions.append({"line": line_no, "text": line[:180]})

        # 1. MLX-VLM segment header ("Starting training..., iterations: 256")
        if (m := _MLX_VLM_START_RE.search(line)):
            _flush_mlx()
            if seg_last_iter > 0:
                seg_offset += seg_last_iter
                seg_last_iter = 0
            continue

        # 2. MLX-VLM multi-line block ("Training (iteration 20):")
        if (m := _MLX_VLM_ITER_RE.match(line)):
            _flush_mlx()
            it = int(m.group(1))
            if it < seg_last_iter:
                seg_offset += seg_last_iter
            seg_last_iter = it
            in_mlx_block = {
                "x": float(seg_offset + it), "x_kind": "step",
                "train_loss": None, "val_loss": None, "lr": None,
                "sec": None, "elapsed_s": None, "it_s": None, "tok_s": None, "mem_gb": None,
                "metrics": {}, "best_marked": False, "phase": None,
            }
            in_mlx_lines_left = 6
            continue

        if in_mlx_block is not None:
            kvs = _KV_RE.findall(line)
            if kvs and in_mlx_lines_left > 0:
                parsed_any = False
                for k, v_str in kvs:
                    norm_k, lk = _normalize_kv_key(k)
                    v = _to_float(v_str)
                    if v is None:
                        continue
                    parsed_any = True
                    if lk in _TRAIN_LOSS_KEYS and (in_mlx_block["train_loss"] is None or not math.isfinite(v)):
                        in_mlx_block["train_loss"] = v
                    elif lk in _VAL_LOSS_KEYS and (in_mlx_block["val_loss"] is None or not math.isfinite(v)):
                        in_mlx_block["val_loss"] = v
                    elif lk in _LR_KEYS:
                        in_mlx_block["lr"] = v
                    elif lk in _ITS_KEYS:
                        in_mlx_block["it_s"] = v
                    elif lk in _TOKS_KEYS:
                        if lk == "processed_tokens_per_second" or in_mlx_block["tok_s"] is None:
                            in_mlx_block["tok_s"] = v
                    elif lk in _MEM_KEYS:
                        in_mlx_block["mem_gb"] = v * _GB_TO_GIB if math.isfinite(v) else v
                    elif lk not in _NON_METRIC_KEYS and lk != "time":
                        in_mlx_block["metrics"][norm_k] = v
                in_mlx_lines_left -= 1
                if parsed_any:
                    continue
            _flush_mlx()

        # 3. MLX-VLM / recipe measure line ("Step 256: measure 0.408")
        if (m := _MLX_VLM_MEASURE_RE.match(line)):
            mv = _to_float(m.group(2))
            if mv is not None:
                measures.append((float(int(m.group(1))), mv))
            continue

        # 4. MLX-LM single-line Train / Val
        if (m := _MLX_LM_TRAIN_RE.match(line)):
            mem_v = _to_float(m.group(6))
            unit = (m.group(7) or "").lower()
            if mem_v is not None and math.isfinite(mem_v):
                if unit == "mib":
                    mem_v /= 1024.0
                elif unit == "mb":
                    mem_v = (mem_v * 1e6) / (1024**3)
                elif unit in ("", "gb"):
                    mem_v *= _GB_TO_GIB
            step_pts.append({
                "x": float(int(m.group(1))), "x_kind": "step",
                "train_loss": _to_float(m.group(2)), "val_loss": None,
                "lr": _to_float(m.group(3)), "sec": None, "elapsed_s": None,
                "it_s": _to_float(m.group(4)), "tok_s": _to_float(m.group(5)),
                "mem_gb": mem_v, "metrics": {}, "best_marked": False, "phase": None,
            })
            continue
        if (m := _MLX_LM_VAL_RE.match(line)):
            step_pts.append({
                "x": float(int(m.group(1))), "x_kind": "step",
                "train_loss": None, "val_loss": _to_float(m.group(2)),
                "lr": None, "sec": None, "elapsed_s": None,
                "it_s": None, "tok_s": None, "mem_gb": None,
                "metrics": {}, "best_marked": False, "phase": None,
            })
            continue

        # 5. Standalone or log-prefixed JSONL / HuggingFace Python-dict line (e.g. `INFO {"step": 1, "loss": ...}`)
        if line.endswith("}") and "{" in line:
            br = line.find("{")
            prefix = line[:br].strip()
            if br == 0 or (not _EP_PREFIX_RE.search(prefix) and not _STEP_PREFIX_RE.search(prefix)):
                obj = _safe_parse_dict(line[br:])
                if isinstance(obj, dict):
                    rec = _extract_kv_from_dict(obj)
                    if rec is not None:
                        if rec["x_kind"] == "epoch":
                            epoch_pts.append(rec)
                        elif rec["x_kind"] == "step":
                            step_pts.append(rec)
                        elif rec["train_loss"] is not None or rec["val_loss"] is not None or any(not math.isfinite(mv) for mv in rec["metrics"].values()):
                            rec["x"] = float(len(step_pts) + 1)
                            rec["x_kind"] = "step"
                            step_pts.append(rec)
                    continue

        # 6. Generic PyTorch / custom epoch or step KV line
        ep_m = _EP_PREFIX_RE.search(line)
        st_m = _STEP_PREFIX_RE.search(line)
        if not ep_m and not st_m:
            continue

        phase = None
        if (pm := _PHASE_TAG_RE.match(line)) and pm.group(1).lower() not in _LOG_LEVEL_TAGS:
            phase = pm.group(1)

        trailing_dict, clean_line = _parse_trailing_dict(line)
        kvs = _KV_RE.findall(clean_line)
        if not kvs and not trailing_dict:
            continue

        # If BOTH `ep 01` AND `step 25/200` appear on the same line, it is a sub-epoch step line, not an epoch summary!
        is_sub_step = bool(ep_m and st_m)
        if ep_m and not is_sub_step:
            x, x_kind = float(int(ep_m.group(1))), "epoch"
        else:
            x, x_kind = float(int(st_m.group(1))), "step"

        rec = {
            "x": x, "x_kind": x_kind,
            "train_loss": None, "val_loss": None, "lr": None,
            "sec": None, "elapsed_s": None, "it_s": None, "tok_s": None, "mem_gb": None,
            "metrics": {}, "best_marked": bool(_BEST_MARK_RE.search(clean_line)), "phase": phase,
        }
        has_sig = False
        for k, v_str in kvs:
            norm_k, lk = _normalize_kv_key(k)
            v = _to_float(v_str)
            if v is None:
                continue
            if lk in _TRAIN_LOSS_KEYS and (rec["train_loss"] is None or not math.isfinite(v)):
                rec["train_loss"] = v
                has_sig = True
            elif lk in _VAL_LOSS_KEYS and (rec["val_loss"] is None or not math.isfinite(v)):
                rec["val_loss"] = v
                has_sig = True
            elif lk in _LR_KEYS and rec["lr"] is None:
                rec["lr"] = v
            elif lk in _SEC_KEYS and rec["sec"] is None:
                rec["sec"] = v
            elif lk in _ELAPSED_KEYS and rec["elapsed_s"] is None:
                rec["elapsed_s"] = v
            elif lk in _ITS_KEYS and rec["it_s"] is None:
                rec["it_s"] = v
            elif lk in _TOKS_KEYS and rec["tok_s"] is None:
                rec["tok_s"] = v
            elif lk in _MEM_KEYS and rec["mem_gb"] is None:
                rec["mem_gb"] = v
            elif lk not in _NON_METRIC_KEYS and lk != "time":
                rec["metrics"][norm_k] = v
                has_sig = True

        if trailing_dict:
            td_rec = _extract_kv_from_dict(trailing_dict)
            if td_rec is not None:
                if rec["train_loss"] is None and td_rec["train_loss"] is not None:
                    rec["train_loss"] = td_rec["train_loss"]
                    has_sig = True
                if rec["val_loss"] is None and td_rec["val_loss"] is not None:
                    rec["val_loss"] = td_rec["val_loss"]
                    has_sig = True
                if rec["lr"] is None and td_rec["lr"] is not None:
                    rec["lr"] = td_rec["lr"]
                if rec["sec"] is None and td_rec["sec"] is not None:
                    rec["sec"] = td_rec["sec"]
                for mk, mv in td_rec["metrics"].items():
                    rec["metrics"].setdefault(mk, mv)
                    has_sig = True
            for mk, mv in trailing_dict.items():
                fv = _to_float(mv)
                if fv is not None and str(mk).lower() not in _NON_METRIC_KEYS:
                    rec["metrics"].setdefault(str(mk), fv)
                    has_sig = True

        if rec["sec"] is None and rec["elapsed_s"] is None:
            if (sm := _BARE_SEC_RE.search(clean_line)):
                rec["sec"] = _to_float(sm.group(1))

        if not has_sig:
            continue
        if x_kind == "epoch":
            epoch_pts.append(rec)
        else:
            if is_sub_step and ep_m:
                # Encode monotonic sub-step index only if used as fallback
                rec["_ep"] = int(ep_m.group(1))
            step_pts.append(rec)

    _flush_mlx()

    # Merge out/train.json measures if present and not already captured from log
    if isinstance(train_json, dict) and isinstance(train_json.get("measures"), list):
        seen_m = {(int(round(st)), round(v, 8)) for st, v in measures if math.isfinite(v)}
        for pair in train_json["measures"]:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                sx, sv = _to_float(pair[0]), _to_float(pair[1])
                if sx is not None and sv is not None and math.isfinite(sx):
                    key = (int(round(sx)), round(sv, 8)) if math.isfinite(sv) else None
                    if key is None or key not in seen_m:
                        measures.append((sx, sv))
                        if key is not None:
                            seen_m.add(key)

    # Capture non-finite values across ALL parsed points (both epoch and step series, before any series/phase selection).
    all_nonfinite = []
    for pt in (*epoch_pts, *step_pts):
        for fld in ("train_loss", "val_loss"):
            if pt[fld] is not None and not math.isfinite(pt[fld]):
                all_nonfinite.append((pt["x"], pt["x_kind"] or "step", fld, str(pt[fld])))
        for mk, mv in pt["metrics"].items():
            if not math.isfinite(mv):
                all_nonfinite.append((pt["x"], pt["x_kind"] or "step", mk, str(mv)))
    for mx, mv in measures:
        if not math.isfinite(mv):
            all_nonfinite.append((mx, "step", "measure", str(mv)))

    # If epoch records contain multiple distinct steps per epoch (e.g. JSONL logging both epoch and step, with optional stepless epoch-end val_loss), use step axis.
    if epoch_pts:
        steps_by_ep = {}
        for pt in epoch_pts:
            st_v = pt.get("_step")
            if st_v is not None:
                steps_by_ep.setdefault((pt.get("phase"), pt["x"]), set()).add(st_v)
        if any(len(s) > 1 for s in steps_by_ep.values()):
            last_step = 0.0
            converted = []
            for pt in epoch_pts:
                st_v = pt.get("_step")
                if st_v is not None:
                    pt["x"] = st_v
                    pt["x_kind"] = "step"
                    last_step = st_v
                    converted.append(pt)
                else:
                    ep_steps = steps_by_ep.get((pt.get("phase"), pt["x"]))
                    pt["x"] = max(ep_steps) if ep_steps else (last_step if last_step > 0 else pt["x"])
                    pt["x_kind"] = "step"
                    converted.append(pt)
            step_pts = converted + step_pts
            epoch_pts = []

    # Choose primary series: prefer epoch summaries when available (>=2 epochs or no step series), else step series.
    if epoch_pts and (len(epoch_pts) >= 2 or not step_pts):
        raw_series = epoch_pts
        x_kind = "epoch"
    else:
        raw_series = step_pts
        x_kind = "step" if step_pts else ("epoch" if epoch_pts else "step")

    # Merge consecutive records at the same (phase, x) (e.g., HF train + eval lines at same epoch, or MLX-LM train + val at same iter)
    merged = []
    for pt in raw_series:
        if merged and merged[-1]["x"] == pt["x"] and merged[-1]["phase"] == pt["phase"]:
            prev = merged[-1]
            for fld in ("train_loss", "val_loss", "lr", "sec", "elapsed_s", "it_s", "tok_s", "mem_gb"):
                if pt[fld] is not None and (prev[fld] is None or not math.isfinite(pt[fld]) or (math.isfinite(prev[fld]) and fld in ("train_loss", "val_loss", "lr", "mem_gb", "elapsed_s"))):
                    prev[fld] = pt[fld]
            prev["best_marked"] = prev["best_marked"] or pt["best_marked"]
            prev["metrics"].update(pt["metrics"])
        else:
            merged.append(dict(pt, metrics=dict(pt["metrics"])))

    # Attach recipe/log `measure` points onto matching steps (or insert measure-only points cleanly)
    if measures:
        by_x = {pt["x"]: pt for pt in merged}
        for mx, mv in measures:
            if mx in by_x:
                by_x[mx]["metrics"]["measure"] = mv
            else:
                pt = {
                    "x": mx, "x_kind": x_kind,
                    "train_loss": None, "val_loss": None, "lr": None,
                    "sec": None, "elapsed_s": None, "it_s": None, "tok_s": None, "mem_gb": None,
                    "metrics": {"measure": mv}, "best_marked": False, "phase": None,
                }
                merged.append(pt)
                by_x[mx] = pt
        merged.sort(key=lambda r: r["x"])

    # If multiple named phases exist in one log, keep the longest phase (or all if unnamed), recording phase count.
    phases = [pt["phase"] for pt in merged if pt.get("phase")]
    uniq_phases = list(dict.fromkeys(phases))
    active_phase = None
    if len(uniq_phases) > 1:
        counts = {ph: sum(1 for pt in merged if pt.get("phase") == ph) for ph in uniq_phases}
        if max(counts.values()) >= 2:
            active_phase = max(uniq_phases, key=lambda ph: (counts[ph], uniq_phases.index(ph)))
            merged = [pt for pt in merged if pt.get("phase") == active_phase]
        else:
            uniq_phases = []

    # Derive per-unit duration from cumulative elapsed_s (normalized by step/epoch delta dx so changing log frequency never fakes throttling).
    prev_el, prev_x = None, None
    for pt in merged:
        if pt["sec"] is None and pt["elapsed_s"] is not None and math.isfinite(pt["elapsed_s"]):
            if prev_el is None:
                dx = pt["x"] if (pt["x"] is not None and pt["x"] > 0) else 1.0
                pt["sec"] = (pt["elapsed_s"] / dx) if pt["elapsed_s"] > 0 else None
            else:
                dt = pt["elapsed_s"] - prev_el
                dx = (pt["x"] - prev_x) if (prev_x is not None and pt["x"] is not None) else 1.0
                if dt > 0 and dx > 0:
                    pt["sec"] = dt / dx
            prev_el, prev_x = pt["elapsed_s"], pt["x"]
        elif pt["elapsed_s"] is not None and math.isfinite(pt["elapsed_s"]):
            prev_el, prev_x = pt["elapsed_s"], pt["x"]

    return {
        "x_kind": x_kind,
        "points": merged,
        "all_nonfinite": all_nonfinite,
        "nan_mentions": nan_mentions,
        "last_error": last_error_line,
        "phases": uniq_phases,
        "active_phase": active_phase,
    }


def _load_run(spec, *, runs_root=None):
    """Load run metadata + parsed training telemetry from a ModelLab run dir, log file, or in-memory dict."""
    resolved = _resolve_target(spec, runs_root=runs_root)
    if resolved["kind"] == "memory":
        d = resolved["data"]
        train_json = d.get("train_json")
        if "points" in d:
            pts = [
                {
                    "x": float(p.get("x", p.get("epoch", p.get("step", idx + 1)))),
                    "x_kind": p.get("x_kind", "epoch" if "epoch" in p else "step"),
                    "train_loss": _to_float(p.get("train_loss")),
                    "val_loss": _to_float(p.get("val_loss")),
                    "lr": _to_float(p.get("lr")),
                    "sec": _to_float(p.get("sec")),
                    "elapsed_s": _to_float(p.get("elapsed_s")),
                    "it_s": _to_float(p.get("it_s")),
                    "tok_s": _to_float(p.get("tok_s")),
                    "mem_gb": _to_float(p.get("mem_gb")),
                    "metrics": {str(k): v for k, raw in (p.get("metrics") or {}).items() if (v := _to_float(raw)) is not None},
                    "best_marked": bool(p.get("best_marked", False)),
                    "phase": p.get("phase"),
                }
                for idx, p in enumerate(d["points"])
            ]
            parsed = {
                "x_kind": d.get("x_kind") or (pts[0]["x_kind"] if pts else "step"),
                "points": pts,
                "nan_mentions": list(d.get("nan_mentions", [])),
                "last_error": d.get("last_error"),
                "phases": [],
                "active_phase": None,
            }
        else:
            parsed = _parse_log_text(str(d.get("log") or ""), train_json=train_json)
        return {
            "id": str(d.get("id") or d.get("name") or "run"),
            "name": str(d.get("name") or d.get("id") or "run"),
            "source": "<memory>",
            "run_meta": d.get("run_json") or {},
            "status": d.get("status") or {},
            "live": d.get("live") or {},
            "guard_stop": d.get("guard_stop"),
            "train_json": train_json,
            "parsed": parsed,
        }

    if resolved["kind"] == "dir":
        rdir = resolved["path"]
        run_meta = _read_json_safe(rdir / "run.json") or {}
        status = _read_json_safe(rdir / "status.json") or {}
        live = _read_json_safe(rdir / "live.json") or {}
        guard_stop = _read_json_safe(rdir / "guard-stop")
        train_json = _read_json_safe(rdir / "out" / "train.json") or _read_json_safe(rdir / "train.json")
        chunks = []
        for cand in (rdir / "metrics.jsonl", rdir / "events.jsonl", rdir / "out" / "metrics.jsonl", rdir / "out" / "events.jsonl"):
            if cand.is_file():
                try:
                    chunks.append(cand.read_text(encoding="utf-8", errors="replace"))
                except OSError:
                    pass
        for cand in (rdir / "log", rdir / "stdout.log"):
            if cand.is_file():
                try:
                    chunks.append(cand.read_text(encoding="utf-8", errors="replace"))
                except OSError:
                    pass
                break
        parsed = _parse_log_text("\n".join(chunks), train_json=train_json)
        return {
            "id": str(run_meta.get("id") or rdir.name),
            "name": str(run_meta.get("name") or rdir.name),
            "source": str(rdir),
            "run_meta": run_meta,
            "status": status,
            "live": live,
            "guard_stop": guard_stop,
            "train_json": train_json,
            "parsed": parsed,
        }

    fpath = resolved["path"]
    train_json = None
    text = ""
    if fpath.name == "train.json":
        train_json = _read_json_safe(fpath)
    else:
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError as err:
            raise FileNotFoundError(f"Cannot read {fpath}: {err}")
    parsed = _parse_log_text(text, train_json=train_json)
    return {
        "id": fpath.stem,
        "name": fpath.parent.name if fpath.name in ("log", "stdout.log", "metrics.jsonl", "events.jsonl") else fpath.stem,
        "source": str(fpath),
        "run_meta": {},
        "status": {},
        "live": {},
        "guard_stop": None,
        "train_json": train_json,
        "parsed": parsed,
    }


def _choose_primary_metric(points, requested=None):
    """Pick the primary validation/evaluation metric name and direction (higher_is_better)."""
    if requested:
        vals = [
            pt["val_loss"] if requested == "val_loss" else (pt["train_loss"] if requested == "train_loss" else pt["metrics"].get(requested))
            for pt in points
        ]
        finite = [v for v in vals if v is not None and math.isfinite(v)]
        if finite:
            hib = False if requested in ("val_loss", "train_loss") else _metric_higher_is_better(requested, finite)
            return requested, hib
        return requested, _metric_higher_is_better(requested)

    # Prefer `measure` (modellab.recipe), then `val_loss`, then a val_* metric, then any F1/IoU/acc/mAP metric
    all_keys = {}
    for pt in points:
        for k, v in pt["metrics"].items():
            if math.isfinite(v):
                all_keys.setdefault(k, []).append(v)
    if "measure" in all_keys:
        return "measure", True
    if any(pt["val_loss"] is not None and math.isfinite(pt["val_loss"]) for pt in points):
        return "val_loss", False
    val_keys = [k for k in all_keys if k.lower().startswith(("val_", "eval_", "valid_"))]
    if val_keys:
        # Prefer headline score (f1/acc/map/iou/auc) over loss/fp if available
        ranked = sorted(val_keys, key=lambda k: (0 if any(t in k.lower() for t in ("f1", "acc", "map", "iou", "auc", "score")) else 1, k))
        best_k = ranked[0]
        return best_k, _metric_higher_is_better(best_k, all_keys[best_k])
    if all_keys:
        ranked = sorted(all_keys, key=lambda k: (0 if any(t in k.lower() for t in ("f1", "acc", "map", "iou", "auc", "score")) else 1, k))
        best_k = ranked[0]
        return best_k, _metric_higher_is_better(best_k, all_keys[best_k])
    return None, False


def _metric_series(points, name):
    out = []
    for pt in points:
        if name == "val_loss":
            v = pt["val_loss"]
        elif name == "train_loss":
            v = pt["train_loss"]
        else:
            v = pt["metrics"].get(name)
        if v is not None:
            out.append((pt["x"], v))
    return out


def _analyze_run(loaded, *, metric=None):
    """Run all provable training pathology checks on one loaded run."""
    run_meta = loaded["run_meta"]
    status = loaded["status"]
    live = loaded["live"]
    guard_stop = loaded["guard_stop"]
    train_json = loaded["train_json"]
    parsed = loaded["parsed"]
    pts = parsed["points"]
    x_kind = parsed["x_kind"]
    label = loaded["name"]

    flags = []
    unchecked = []
    anomalies = []  # [{"x": float, "kind": str, "detail": str}]

    state = status.get("state")
    exit_code = status.get("exit_code")
    reason = status.get("reason")
    started = status.get("started")
    ended = status.get("ended")
    wall_s = (ended - started) if (isinstance(started, (int, float)) and isinstance(ended, (int, float)) and ended >= started) else None
    if wall_s is None and isinstance(started, (int, float)) and state == "running":
        wall_s = max(0.0, time.time() - started)
    if wall_s is None and isinstance(train_json, dict) and isinstance(train_json.get("seconds"), (int, float)):
        wall_s = float(train_json["seconds"])

    budget_bytes = run_meta.get("budget")
    peak_bytes = status.get("peak") or live.get("peak") or live.get("footprint")
    log_mems = [(pt["x"], pt["mem_gb"]) for pt in pts if pt["mem_gb"] is not None and math.isfinite(pt["mem_gb"]) and pt["mem_gb"] > 0]
    peak_gb = (peak_bytes / (1024**3)) if isinstance(peak_bytes, (int, float)) and peak_bytes > 0 else None
    if log_mems:
        log_peak_gb = max(v for _, v in log_mems)
        peak_gb = max(peak_gb, log_peak_gb) if peak_gb is not None else log_peak_gb
    if peak_gb is None and isinstance(train_json, dict) and isinstance(train_json.get("peak_memory_gb"), (int, float)):
        # modellab.recipe reports decimal GB (bytes / 1e9); convert to GiB to match budget_bytes / 1024**3.
        peak_gb = float(train_json["peak_memory_gb"]) * _GB_TO_GIB
    budget_gb = (budget_bytes / (1024**3)) if isinstance(budget_bytes, (int, float)) and budget_bytes > 0 else None
    peak_budget_ratio = (peak_gb / budget_gb) if (peak_gb is not None and budget_gb is not None and budget_gb > 0) else None
    shared_gpu = status.get("shared_gpu") if isinstance(status.get("shared_gpu"), dict) else None

    if state in ("running", "queued"):
        unchecked.append(f"[{label}] run is still {state}; terminal checks reflect progress so far")

    if parsed["phases"] and len(parsed["phases"]) > 1:
        unchecked.append(f"[{label}] multiple training stages detected ({', '.join(parsed['phases'])}); audited primary stage {parsed['active_phase']!r}")

    # 1. Run crash / OOM / guard-stop
    if guard_stop and isinstance(guard_stop, dict) and guard_stop.get("kind") in ("memory short", "disk short"):
        flags.append({
            "run": label, "kind": "oom_killed" if guard_stop["kind"] == "memory short" else "disk_killed",
            "severity": "critical",
            "detail": f"stopped by guard ({guard_stop['kind']}): {guard_stop.get('reason') or 'limit exceeded'}",
        })
    elif state in ("killed", "error") or (isinstance(exit_code, int) and exit_code != 0 and state != "stopped"):
        err_tail = f" — {parsed['last_error']}" if parsed["last_error"] else ""
        flags.append({
            "run": label, "kind": "run_failed", "severity": "critical",
            "detail": f"state={state or 'exited'} exit_code={exit_code}" + (f" ({reason})" if reason else "") + err_tail,
        })

    # 2. NaN / Inf loss or metric (check both all parsed series and final points so step-level NaNs are never dropped)
    nonfinite_hits = list(parsed.get("all_nonfinite") or [])
    if not nonfinite_hits:
        for pt in pts:
            for fld in ("train_loss", "val_loss"):
                if pt[fld] is not None and not math.isfinite(pt[fld]):
                    nonfinite_hits.append((pt["x"], x_kind, fld, str(pt[fld])))
            for mk, mv in pt["metrics"].items():
                if not math.isfinite(mv):
                    nonfinite_hits.append((pt["x"], x_kind, mk, str(mv)))
    if nonfinite_hits or parsed["nan_mentions"]:
        if nonfinite_hits:
            fx, fxk, ff, fv = nonfinite_hits[0]
            anomalies.append({"x": fx, "kind": "nan_or_inf_loss", "detail": f"{ff}={fv} at {fxk} {fx:g}"})
            detail = f"{len(nonfinite_hits)} non-finite value(s); first: {ff}={fv} at {fxk} {fx:g}"
        else:
            nm = parsed["nan_mentions"][0]
            detail = f"non-finite loss/gradient logged at line {nm['line']}: {nm['text']}"
        flags.append({"run": label, "kind": "nan_or_inf_loss", "severity": "critical", "detail": detail})

    # 3. Memory ceiling near-OOM & memory leak growth
    if peak_budget_ratio is not None:
        if peak_budget_ratio >= 0.90:
            flags.append({
                "run": label, "kind": "memory_ceiling_risk", "severity": "high",
                "peak_gb": _r(peak_gb, 2), "budget_gb": _r(budget_gb, 2), "ratio": _r(peak_budget_ratio, 3),
                "detail": f"peak memory {peak_gb:.2f} GiB reached {peak_budget_ratio * 100:.1f}% of {budget_gb:.2f} GiB budget",
            })
    elif peak_gb is None:
        unchecked.append(f"[{label}] no peak memory telemetry found; RAM ceiling check skipped")
    else:
        unchecked.append(f"[{label}] no memory budget recorded; RAM ceiling ratio unchecked (peak={peak_gb:.2f} GiB)")

    if len(log_mems) >= 8:
        warm = max(2, len(log_mems) // 5)
        post = log_mems[warm:]
        if len(post) >= 6:
            m_start = statistics.median(v for _, v in post[:3])
            m_end = statistics.median(v for _, v in post[-3:])
            non_dec = sum(1 for a, b in zip(post, post[1:]) if b[1] >= a[1] - 1e-6)
            strict_inc = sum(1 for a, b in zip(post, post[1:]) if b[1] > a[1] + 1e-4)
            min_inc = max(3, int(math.ceil((len(post) - 1) * 0.40)))
            if m_start > 0 and (m_end - m_start) >= 1.5 and (m_end / m_start) >= 1.25 and non_dec / (len(post) - 1) >= 0.70 and strict_inc >= min_inc:
                anomalies.append({"x": post[-1][0], "kind": "memory_leak_growth", "detail": f"mem grew {m_start:.2f} -> {m_end:.2f} GiB"})
                flags.append({
                    "run": label, "kind": "memory_leak_growth", "severity": "high",
                    "start_gb": _r(m_start, 2), "end_gb": _r(m_end, 2),
                    "detail": f"post-warmup peak memory grew steadily from {m_start:.2f} GiB to {m_end:.2f} GiB (+{(m_end / m_start - 1) * 100:.0f}%)",
                })

    # 4. Step / epoch time throttling (>= 1.5x sustained slowdown post-warmup)
    dur_series = []
    dur_unit = "s"
    for pt in pts:
        if pt["sec"] is not None and math.isfinite(pt["sec"]) and pt["sec"] > 0:
            dur_series.append((pt["x"], pt["sec"]))
    if len(dur_series) < 4:
        its_series = [(pt["x"], 1.0 / pt["it_s"]) for pt in pts if pt["it_s"] is not None and math.isfinite(pt["it_s"]) and pt["it_s"] > 0]
        if len(its_series) >= 4:
            dur_series = its_series
            dur_unit = "s/it"

    med_dur = None
    slowdown_ratio = None
    if len(dur_series) >= 5:
        med_dur = statistics.median(v for _, v in dur_series)
        # Skip index 0 (JIT/MPS/Metal compile warmup) when establishing baseline, unless index 0 was faster
        post_warm = dur_series[1:]
        k_base = max(2, min(5, len(post_warm) // 3))
        early_med = statistics.median(v for _, v in post_warm[:k_base])
        p25 = sorted(v for _, v in post_warm)[max(0, len(post_warm) // 4)]
        baseline = min(early_med, p25) if early_med > 0 and p25 > 0 else max(early_med, p25)
        tail_k = max(3, len(post_warm) // 4)
        tail_med = statistics.median(v for _, v in post_warm[-tail_k:])
        min_delta = 2.0 if (x_kind == "epoch" and dur_unit == "s" and baseline >= 1.0) else 0.05
        # Also detect any >=3 consecutive slow steps at >= 1.5x baseline (catching mid-run throttling/contention)
        consec_run, best_consec = [], []
        for sx, sv in post_warm:
            if baseline > 0 and sv >= 1.5 * baseline and (sv - baseline >= min_delta or dur_unit == "s/it"):
                consec_run.append((sx, sv))
                if len(consec_run) > len(best_consec):
                    best_consec = list(consec_run)
            else:
                consec_run = []
        ratio_tail = (tail_med / baseline) if baseline > 0 else 1.0
        ratio_consec = (statistics.median(v for _, v in best_consec) / baseline) if (len(best_consec) >= 3 and baseline > 0) else 1.0
        slowdown_ratio = max(ratio_tail, ratio_consec)
        tail_hit = ratio_tail >= 1.5 and (tail_med - baseline >= min_delta or dur_unit == "s/it")
        consec_hit = len(best_consec) >= 3 and ratio_consec >= 1.5
        if tail_hit or consec_hit:
            onset_x = best_consec[0][0] if consec_hit else post_warm[-tail_k][0]
            peak_med = statistics.median(v for _, v in best_consec) if consec_hit else tail_med
            sg_note = ""
            if shared_gpu:
                parts = []
                if shared_gpu.get("runs"):
                    parts.append(f"runs={','.join(shared_gpu['runs'][:3])}")
                if shared_gpu.get("outside"):
                    parts.append(", ".join(f"{o.get('name')} {o.get('gpu_seconds')}s" for o in shared_gpu["outside"][:2]))
                if parts:
                    sg_note = f" (shared_gpu: {'; '.join(parts)})"
            anomalies.append({"x": onset_x, "kind": "step_time_throttling", "detail": f"{slowdown_ratio:.2f}x slowdown from {x_kind} {onset_x:g}"})
            flags.append({
                "run": label, "kind": "step_time_throttling", "severity": "medium",
                "baseline_s": _r(baseline, 2), "slow_s": _r(peak_med, 2), "ratio": _r(slowdown_ratio, 2),
                "detail": f"sustained {slowdown_ratio:.2f}x slowdown ({baseline:.1f}{dur_unit} -> {peak_med:.1f}{dur_unit} starting at {x_kind} {onset_x:g}){sg_note}",
            })
    elif dur_series:
        med_dur = statistics.median(v for _, v in dur_series)
        unchecked.append(f"[{label}] only {len(dur_series)} timing point(s); throttling check needs >=5")
    else:
        unchecked.append(f"[{label}] no per-{x_kind} timing logged; throttling check skipped")

    # 5. Primary metric + Train / Val series analysis
    tr_series = [(pt["x"], pt["train_loss"]) for pt in pts if pt["train_loss"] is not None and math.isfinite(pt["train_loss"])]
    vl_series = [(pt["x"], pt["val_loss"]) for pt in pts if pt["val_loss"] is not None and math.isfinite(pt["val_loss"])]
    primary_name, primary_hib = _choose_primary_metric(pts, requested=metric)
    pm_series = [(x, v) for x, v in _metric_series(pts, primary_name) if math.isfinite(v)] if primary_name else []

    best_tr = min(tr_series, key=lambda p: p[1]) if tr_series else None
    best_vl = min(vl_series, key=lambda p: p[1]) if vl_series else None
    best_pm = (max(pm_series, key=lambda p: p[1]) if primary_hib else min(pm_series, key=lambda p: p[1])) if pm_series else None

    # 5a. Dead flatline / plateau detection (handles negative NLL losses cleanly!)
    if len(tr_series) >= 6:
        tr_vals = [v for _, v in tr_series]
        tr_span = max(tr_vals) - min(tr_vals)
        start_med = statistics.median(tr_vals[:2])
        tail_n = max(3, len(tr_vals) // 4)
        end_med = statistics.median(tr_vals[-tail_n:])
        denom = max(abs(start_med), tr_span, 1e-6)
        rel_imp = (start_med - end_med) / denom

        # Check whether validation metric improved meaningfully (avoid false plateau when val is still climbing)
        val_improved = False
        if len(pm_series) >= 4:
            p_vals = [v for _, v in pm_series]
            p_start = statistics.median(p_vals[:2])
            p_end = statistics.median(p_vals[-max(2, len(p_vals) // 4):])
            p_imp = (p_end - p_start) if primary_hib else (p_start - p_end)
            if p_imp > max(0.02 * max(abs(p_start), 1e-3), 1e-3):
                val_improved = True

        # Dead from start: < 1% total relative improvement and val did not improve
        if rel_imp < 0.01 and tr_span / denom < 0.02 and not val_improved:
            anomalies.append({"x": tr_series[0][0], "kind": "loss_plateau", "detail": f"flat train_loss ~{end_med:.4f}"})
            flags.append({
                "run": label, "kind": "loss_plateau", "severity": "high",
                "detail": f"dead flatline: train_loss stayed flat ({start_med:.4f} -> {end_med:.4f}, {rel_imp * 100:.2f}% change across {len(tr_series)} {x_kind}s)",
            })
        else:
            # Late stall: final >= 40% (and >= 6 points) flat AND primary metric (if present) had no new best in that tail
            late_n = max(6, int(math.ceil(len(tr_series) * 0.40)))
            if len(tr_series) >= late_n + 2:
                late_slice = tr_series[-late_n:]
                late_vals = [v for _, v in late_slice]
                late_spread = (max(late_vals) - min(late_vals)) / denom
                val_stalled = True
                if best_pm is not None and pm_series:
                    val_stalled = best_pm[0] <= late_slice[0][0]
                if late_spread < 0.005 and val_stalled:
                    anomalies.append({"x": late_slice[0][0], "kind": "loss_plateau", "detail": f"stalled after {x_kind} {late_slice[0][0]:g}"})
                    flags.append({
                        "run": label, "kind": "loss_plateau", "severity": "medium",
                        "detail": f"late plateau over last {late_n} {x_kind}s ({late_slice[0][0]:g}..{late_slice[-1][0]:g}): train_loss spread {late_spread * 100:.2f}% with no validation gain",
                    })
    elif tr_series:
        unchecked.append(f"[{label}] only {len(tr_series)} train_loss point(s); plateau check needs >=6")
    else:
        unchecked.append(f"[{label}] no train_loss points parsed from log")

    # 5b. Loss spike detection (post-warmup explosive jump)
    if len(tr_series) >= 6:
        best_spike = None
        for idx in range(2, len(tr_series)):
            win = [v for _, v in tr_series[max(0, idx - 5):idx]]
            loc_med = statistics.median(win)
            mads = [abs(v - loc_med) for v in win]
            mad = statistics.median(mads) if mads else 0.0
            vx, vv = tr_series[idx]
            jump = vv - loc_med
            ratio = (vv / loc_med) if loc_med > 0.05 else None
            if jump >= 0.5 and ((ratio is not None and ratio >= 3.0) or (jump >= max(5.0 * mad, 0.5) and (loc_med <= 0.05 or vv >= 2.5 * loc_med))):
                if best_spike is None or jump > best_spike[2]:
                    best_spike = (vx, vv, jump, loc_med)
        if best_spike is not None:
            sx, sv, sj, smed = best_spike
            anomalies.append({"x": sx, "kind": "loss_spike", "detail": f"spike {smed:.3f} -> {sv:.3f} at {x_kind} {sx:g}"})
            flags.append({
                "run": label, "kind": "loss_spike", "severity": "high",
                "detail": f"train_loss spiked from local median {smed:.4f} to {sv:.4f} (+{sj:.4f}) at {x_kind} {sx:g}",
            })

    # 5c. Severe train/val overfit divergence
    paired_tv = [(pt["x"], pt["train_loss"], pt["val_loss"]) for pt in pts if pt["train_loss"] is not None and pt["val_loss"] is not None and math.isfinite(pt["train_loss"]) and math.isfinite(pt["val_loss"])]
    if len(paired_tv) >= 5:
        b_idx = min(range(len(paired_tv)), key=lambda i: paired_tv[i][2])
        post_tv = paired_tv[b_idx + 1:]
        if len(post_tv) >= 3 and b_idx <= int(len(paired_tv) * 0.75):
            bx, b_tr, b_vl = paired_tv[b_idx]
            tr_span = max(p[1] for p in paired_tv) - min(p[1] for p in paired_tv)
            vl_span = max(p[2] for p in paired_tv) - min(p[2] for p in paired_tv)
            tail_k = max(2, min(4, len(post_tv)))
            end_tr = statistics.median(p[1] for p in post_tv[-tail_k:])
            end_vl = statistics.median(p[2] for p in post_tv[-tail_k:])
            tr_drop = b_tr - end_tr
            vl_rise = end_vl - b_vl
            worse_frac = sum(1 for p in post_tv if p[2] > b_vl) / len(post_tv)
            if (
                tr_drop >= max(0.05 * tr_span, 1e-4)
                and vl_rise >= max(0.10 * vl_span, 0.05 * max(abs(b_vl), 0.1))
                and worse_frac >= 0.75
            ):
                anomalies.append({"x": bx, "kind": "overfit_divergence", "detail": f"val_loss best {b_vl:.4f} at {x_kind} {bx:g}, rose to {end_vl:.4f}"})
                flags.append({
                    "run": label, "kind": "overfit_divergence", "severity": "high",
                    "best_x": bx, "best_val_loss": _r(b_vl), "tail_val_loss": _r(end_vl),
                    "detail": f"train_loss kept dropping ({b_tr:.4f} -> {end_tr:.4f}) after {x_kind} {bx:g} while val_loss rose ({b_vl:.4f} -> {end_vl:.4f})",
                })
    else:
        unchecked.append(f"[{label}] fewer than 5 paired train_loss+val_loss points; overfit divergence check skipped")

    # 5d. Best-checkpoint mismatch check (out/train.json best vs measures, or *BEST* markers vs primary metric)
    if isinstance(train_json, dict) and isinstance(train_json.get("measures"), list) and train_json["measures"]:
        valid_m = [
            (int(round(sx)), sv)
            for pair in train_json["measures"]
            if isinstance(pair, (list, tuple)) and len(pair) == 2
            and (sx := _to_float(pair[0])) is not None and math.isfinite(sx)
            and (sv := _to_float(pair[1])) is not None and math.isfinite(sv)
        ]
        best_obj = train_json.get("best") if isinstance(train_json.get("best"), dict) else None
        if valid_m:
            true_best_step, true_best_val = max(valid_m, key=lambda p: (p[1], -p[0]))
            if best_obj is None:
                flags.append({
                    "run": label, "kind": "best_checkpoint_mismatch", "severity": "high",
                    "detail": f"train.json recorded {len(valid_m)} measure(s) (best={true_best_val:.4f} at step {true_best_step}) but no best checkpoint",
                })
            else:
                rec_val = _to_float(best_obj.get("measure"))
                rec_ckpt = str(best_obj.get("checkpoint") or "")
                ckpt_m = re.search(r"step-0*(\d+)", rec_ckpt)
                rec_step = int(ckpt_m.group(1)) if ckpt_m else None
                if (rec_val is None or not math.isfinite(rec_val) or abs(rec_val - true_best_val) > 1e-6) or (rec_step is not None and rec_step != true_best_step):
                    anomalies.append({"x": float(true_best_step), "kind": "best_checkpoint_mismatch", "detail": f"best={rec_ckpt} vs step-{true_best_step}"})
                    flags.append({
                        "run": label, "kind": "best_checkpoint_mismatch", "severity": "high",
                        "detail": f"train.json best={rec_ckpt} ({rec_val}) disagrees with highest measure {true_best_val:.4f} at step {true_best_step}",
                    })
    else:
        marked = [pt for pt in pts if pt["best_marked"]]
        if marked and best_pm is not None and len(pm_series) >= 3:
            last_marked = marked[-1]
            # Flag ONLY when an explicit *BEST* mark disagrees with the user-requested --metric (since custom scripts may pick *BEST* by an aux metric)
            if metric is not None:
                lm_v = last_marked["val_loss"] if metric == "val_loss" else (last_marked["train_loss"] if metric == "train_loss" else last_marked["metrics"].get(metric))
                if lm_v is not None and math.isfinite(lm_v):
                    better = (best_pm[1] > lm_v + 1e-6) if primary_hib else (best_pm[1] < lm_v - 1e-6)
                    if better and best_pm[0] != last_marked["x"]:
                        anomalies.append({"x": best_pm[0], "kind": "best_checkpoint_mismatch", "detail": f"last *BEST* at {x_kind} {last_marked['x']:g} vs best {metric} at {best_pm[0]:g}"})
                        flags.append({
                            "run": label, "kind": "best_checkpoint_mismatch", "severity": "medium",
                            "detail": f"last *BEST* marker at {x_kind} {last_marked['x']:g} ({metric}={lm_v:.4f}) disagrees with optimal {metric}={best_pm[1]:.4f} at {x_kind} {best_pm[0]:g}",
                        })

    # Collect available auxiliary metric names
    metric_names = []
    if vl_series:
        metric_names.append("val_loss")
    for pt in pts:
        for mk, mv in pt["metrics"].items():
            if math.isfinite(mv) and mk not in metric_names:
                metric_names.append(mk)
    if any(pt["lr"] is not None and math.isfinite(pt["lr"]) for pt in pts):
        metric_names.append("lr")

    return {
        "id": loaded["id"],
        "name": label,
        "source": loaded["source"],
        "state": state or "unknown",
        "exit_code": exit_code,
        "x_kind": x_kind,
        "n_points": len(pts),
        "wall_s": _r(wall_s, 1),
        "budget_gb": _r(budget_gb, 2),
        "peak_gb": _r(peak_gb, 2),
        "peak_budget_ratio": _r(peak_budget_ratio, 3),
        "shared_gpu": shared_gpu,
        "median_step_s": _r(med_dur, 2),
        "step_unit": dur_unit,
        "slowdown_ratio": _r(slowdown_ratio, 2),
        "best_train_loss": {"x": best_tr[0], "value": _r(best_tr[1])} if best_tr else None,
        "final_train_loss": {"x": tr_series[-1][0], "value": _r(tr_series[-1][1])} if tr_series else None,
        "best_val_loss": {"x": best_vl[0], "value": _r(best_vl[1])} if best_vl else None,
        "final_val_loss": {"x": vl_series[-1][0], "value": _r(vl_series[-1][1])} if vl_series else None,
        "primary_metric": {
            "name": primary_name, "higher_is_better": primary_hib,
            "best_x": best_pm[0], "best_value": _r(best_pm[1]),
            "final_x": pm_series[-1][0], "final_value": _r(pm_series[-1][1]),
        } if (primary_name and best_pm) else None,
        "metric_names": metric_names,
        "flags": flags,
        "anomalies": anomalies,
        "unchecked": unchecked,
        "_points": pts,
    }


def _audit_with_runs(sources, *, runs_root=None, metric=None):
    if not sources:
        raise ValueError("Provide at least one run id, run directory, or log file")
    loaded = [_load_run(src, runs_root=runs_root) for src in sources]
    # Disambiguate duplicate display names
    seen, analyses = set(), []
    for item in loaded:
        lb, k = item["name"], 2
        while lb in seen:
            lb, k = f"{item['name']}#{k}", k + 1
        seen.add(lb)
        item["name"] = lb
        analyses.append(_analyze_run(item, metric=metric))

    findings = [fl for a in analyses for fl in a["flags"]]
    unchecked = [u for a in analyses for u in a["unchecked"]]

    # Build lightweight cross-run comparison summary
    shared_metrics = sorted({m for a in analyses for m in a["metric_names"]})
    cmp_metric = metric
    if cmp_metric is None:
        pms = [a["primary_metric"]["name"] for a in analyses if a["primary_metric"]]
        if pms:
            cmp_metric = max(dict.fromkeys(pms), key=lambda m: pms.count(m))

    ranking = []
    if cmp_metric:
        vals_all = []
        for a in analyses:
            ms = [(x, v) for x, v in _metric_series(a["_points"], cmp_metric) if math.isfinite(v)]
            vals_all.extend(v for _, v in ms)
        hib = False if cmp_metric in ("val_loss", "train_loss") else _metric_higher_is_better(cmp_metric, vals_all)
        for a in analyses:
            ms = [(x, v) for x, v in _metric_series(a["_points"], cmp_metric) if math.isfinite(v)]
            if ms:
                bx, bv = max(ms, key=lambda p: p[1]) if hib else min(ms, key=lambda p: p[1])
                ranking.append({"run": a["name"], "metric": cmp_metric, "best_x": bx, "best_value": _r(bv), "higher_is_better": hib})
        ranking.sort(key=lambda r: (-r["best_value"] if r["higher_is_better"] else r["best_value"]))

    public_runs = [{k: v for k, v in a.items() if k != "_points"} for a in analyses]
    result = {
        "passed": len(findings) == 0,
        "n_runs": len(analyses),
        "findings": findings,
        "unchecked": unchecked,
        "runs": public_runs,
        "comparison": {
            "primary_metric": cmp_metric,
            "shared_metrics": shared_metrics,
            "ranking": ranking,
        },
    }
    return result, analyses


def audit(sources, *, runs_root=None, metric=None):
    """Audit 1..N training runs (run IDs, directories, or logs) for provable training pathologies."""
    result, _ = _audit_with_runs(sources, runs_root=runs_root, metric=metric)
    return result


def _fmt_dur(sec):
    if sec is None:
        return "-"
    if sec < 60:
        return f"{sec:.1f}s"
    if sec < 3600:
        return f"{sec / 60:.1f}m"
    return f"{sec / 3600:.2f}h"


def format_report(result):
    verdict = "CLEAN" if result["passed"] else f"FLAGGED ({len(result['findings'])} finding(s))"
    lines = [f"ModelLab Train Forensics: {verdict} ({result['n_runs']} run(s))", ""]
    lines.append(f"{'RUN':<30} {'STATE':<8} {'PTS':>5} {'WALL':>7} {'BEST_TR':>9} {'BEST_VAL':>12} {'PEAK_RAM':>10} {'STEP':>8}  FLAGS")
    for r in result["runs"]:
        btr = f"{r['best_train_loss']['value']:.4f}" if r["best_train_loss"] else "-"
        if r["primary_metric"]:
            pm = r["primary_metric"]
            bvl = f"{pm['best_value']:.4f}@{pm['best_x']:g}"
        elif r["best_val_loss"]:
            bvl = f"{r['best_val_loss']['value']:.4f}@{r['best_val_loss']['x']:g}"
        else:
            bvl = "-"
        ram = f"{r['peak_gb']:.1f}G" if r["peak_gb"] is not None else "-"
        if r["peak_budget_ratio"] is not None:
            ram += f"({r['peak_budget_ratio'] * 100:.0f}%)"
        st = f"{r['median_step_s']:.1f}{r['step_unit']}" if r["median_step_s"] is not None else "-"
        fls = ",".join(f["kind"] for f in r["flags"]) or "clean"
        name = r["name"] if len(r["name"]) <= 30 else r["name"][:29] + "…"
        lines.append(f"{name:<30} {r['state']:<8} {r['n_points']:>5} {_fmt_dur(r['wall_s']):>7} {btr:>9} {bvl:>12} {ram:>10} {st:>8}  {fls}")

    if result["findings"]:
        lines.append("")
        lines.append("Findings:")
        for fl in result["findings"]:
            lines.append(f"  - [{fl['severity'].upper()}] {fl['run']} · {fl['kind']}: {fl['detail']}")

    ranking = (result.get("comparison") or {}).get("ranking") or []
    if len(ranking) >= 2:
        lines.append("")
        lines.append(f"Ranking by {ranking[0]['metric']} ({'higher' if ranking[0]['higher_is_better'] else 'lower'} is better):")
        for idx, rk in enumerate(ranking, 1):
            lines.append(f"  {idx}. {rk['run']}: {rk['best_value']:.4f} (at {rk['best_x']:g})")

    if result["unchecked"]:
        lines.append("")
        lines.append(f"Unchecked ({len(result['unchecked'])}):")
        for u in result["unchecked"]:
            lines.append(f"  - {u}")
    return "\n".join(lines)
