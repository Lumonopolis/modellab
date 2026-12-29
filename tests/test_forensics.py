"""Post-eval forensics: truncation/fallback-parse traps, choice bias/dead-class collapse,
cross-model suspect ground-truth ranking, and zero false positives on clean runs.
"""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from conftest import CLI
from modellab import forensics


def _write_eval_zip(path, model, samples):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("header.json", json.dumps({"status": "success", "eval": {"task": "bench", "model": model}}))
        for idx, sample in enumerate(samples):
            zf.writestr(f"samples/{sample['id']}_epoch_1.json", json.dumps({"epoch": 1, **sample}))
    return path


# --- Detector 1: Silent truncation & fallback-parse traps ---

def test_detector1_catches_silent_truncation_cutoff_cot_fallback_and_mae_medae_blowup(tmp_path):
    # 20 numeric reasoning items: 16 completed cleanly (error <= 1.0),
    # 4 cut off mid-<think> / finish_reason="length" where a naive parser extracted a bogus fallback number (0 or 999)
    # or failed to emit an answer.
    rows = []
    for i in range(20):
        if i < 16:
            rows.append({
                "id": f"n{i:02d}", "input": f"Compute value {i}", "target": str(10 + i),
                "answer": str(10 + i + (0.5 if i % 2 else 0.0)), "score": 1.0,
                "reply": f"<think>step</think> Final: {10 + i}", "finish_reason": "stop",
            })
        elif i < 19:
            rows.append({
                "id": f"n{i:02d}", "input": f"Compute value {i}", "target": str(10 + i),
                "answer": "999", "score": 0.0,  # fallback-parsed stray token from cut-off CoT!
                "reply": "<think>Step 1: let x = 999, now we divide by...",
                "finish_reason": "length" if i < 18 else "stop",  # tests both finish_reason and unclosed <think>
            })
        else:
            rows.append({
                "id": f"n{i:02d}", "input": f"Compute value {i}", "target": str(10 + i),
                "answer": "", "score": 0.0,
                "reply": "Working through the algebra...", "finish_reason": "max_tokens",
            })
    jsonl = tmp_path / "trunc.jsonl"
    jsonl.write_text("".join(json.dumps(r) + "\n" for r in rows))

    res = forensics.audit([jsonl])
    assert res["passed"] is False
    trunc = res["runs"][0]["truncation"]
    assert trunc["truncated"] == 4 and trunc["truncated_parsed"] == 3
    assert trunc["completed_acc"] == pytest.approx(1.0)
    assert trunc["overall_acc"] == pytest.approx(0.8)
    assert trunc["medae"] <= 0.5 and trunc["mae"] > 100.0
    assert trunc["completed_mae"] <= 0.5
    kinds = {f["kind"] for f in trunc["flags"]}
    assert {"silent_truncation", "truncated_fallback_parse", "mae_medae_divergence"} <= kinds


def test_detector1_catches_missing_final_answer_on_completed_replies():
    rows = [
        {"id": f"c{i}", "target": "yes", "answer": "yes" if i < 16 else "", "score": 1.0 if i < 16 else 0.0,
         "reply": "Here is my full explanation." if i >= 16 else "yes", "finish_reason": "stop"}
        for i in range(20)
    ]
    trunc = forensics.audit_truncation(forensics.load_log(rows)["rows"])
    assert trunc["missing_final_answer"] == 4
    assert any(f["kind"] == "missing_final_answer" for f in trunc["flags"])


# --- Detector 2: Choice-slot bias & dead-class collapse ---

def test_detector2_catches_choice_slot_bias_and_dead_class_collapse(tmp_path):
    # 1. 80% option-1 ("A") bias on a 50/50 task (n=40 -> 32 'A', 8 'B', p < 0.001)
    biased_samples = [
        {
            "id": f"b{i:02d}", "input": f"Pair {i}", "target": "A" if i < 20 else "B",
            "output": {"completion": "A" if i < 32 else "B", "choices": [{"stop_reason": "stop"}]},
            "scores": {"mc": {"value": "C" if (i < 20 or i >= 32) else "I", "answer": "A" if i < 32 else "B"}},
        }
        for i in range(40)
    ]
    eval_zip = _write_eval_zip(tmp_path / "biased.eval", "vlm-biased", biased_samples)
    res_bias = forensics.audit([eval_zip])
    assert res_bias["passed"] is False
    b_flags = res_bias["runs"][0]["bias_collapse"]["flags"]
    assert any(f["kind"] == "choice_slot_bias" and f["class"] == "a" and f["p_value"] < 0.01 for f in b_flags)

    # 2. Balanced 3-class task (15 a, 15 b, 15 c) where class 'c' collapses to 0% recall
    collapse_rows = (
        [{"id": f"a{i}", "target": "a", "answer": "a", "score": 1.0, "reply": "a", "finish_reason": "stop"} for i in range(15)]
        + [{"id": f"b{i}", "target": "b", "answer": "b", "score": 1.0, "reply": "b", "finish_reason": "stop"} for i in range(15)]
        + [{"id": f"c{i}", "target": "c", "answer": "a" if i < 8 else "b", "score": 0.0, "reply": "a", "finish_reason": "stop"} for i in range(15)]
    )
    res_col = forensics.audit([collapse_rows])
    assert res_col["passed"] is False
    c_flags = res_col["runs"][0]["bias_collapse"]["flags"]
    assert any(f["kind"] == "dead_class_collapse" and f["classes"][0]["class"] == "c" for f in c_flags)


# --- Detector 3: Cross-model consensus ground-truth suspect ranker ---

def test_detector3_ranks_mislabeled_gold_items_and_ignores_divergent_hard_items(tmp_path):
    # 24 4-choice items evaluated by 3 models:
    # - q00, q01: BROKEN GOLD LABELS (gold='A', all 3 models agree tightly on 'C'!) -> MUST rank #1 & #2!
    # - q02, q03: GENUINELY HARD ITEMS (gold='A', m1='B', m2='C', m3='D' — all wrong, NO consensus!) -> MUST NOT be flagged!
    # - q04..q23: normal items where models are mostly right with independent errors.
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    (gold_dir / "task.toml").write_text('[[pane]]\nfield = "prompt"\nshow = "text"\n')
    (gold_dir / "items.jsonl").write_text("".join(
        json.dumps({"id": f"q{i:02d}", "prompt": f"Question text for item {i}"}) + "\n" for i in range(24)
    ))

    opts = ["A", "B", "C", "D"]
    model_logs = []
    for m_idx, m_name in enumerate(("model-alpha", "model-beta", "model-gamma")):
        samples = []
        for i in range(24):
            iid = f"q{i:02d}"
            gold_ans = "A" if i < 4 else opts[i % 4]
            if i in (0, 1):
                pred = "C"  # unanimous consensus against broken gold 'A'!
            elif i in (2, 3):
                pred = ("B", "C", "D")[m_idx]  # all wrong, completely divergent!
            elif i == 4 + m_idx:
                pred = opts[(i + 1) % 4]  # independent single-model mistake
            else:
                pred = gold_ans
            samples.append({
                "id": iid, "target": gold_ans, "answer": pred,
                "score": 1.0 if pred == gold_ans else 0.0,
                "reply": f"Answer: {pred}", "finish_reason": "stop",
            })
        p = tmp_path / f"{m_name}.json"
        p.write_text(json.dumps({"model": m_name, "rows": samples}))
        model_logs.append(p)

    # End-to-end CLI invocation with --set to enrich suspect inputs!
    proc = subprocess.run(
        [sys.executable, "-S", CLI, "forensics", *(str(p) for p in model_logs), "--set", str(gold_dir), "--json"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 1
    payload = json.loads(proc.stdout)
    assert payload["passed"] is False
    suspects = payload["suspect_targets"]
    assert [s["id"] for s in suspects] == ["q00", "q01"]
    assert suspects[0]["consensus_answer"] == "c" and suspects[0]["agreeing_models"] == 3
    assert "Question text for item 0" in suspects[0]["input"]
    # Hard divergent items (q02, q03) are NOT flagged as suspect labels!
    assert "q02" not in {s["id"] for s in suspects} and "q03" not in {s["id"] for s in suspects}

    # Human-readable CLI output also includes suspect input text
    human = subprocess.run(
        [sys.executable, "-S", CLI, "forensics", *(str(p) for p in model_logs), "--set", str(gold_dir)],
        capture_output=True, text=True,
    )
    assert human.returncode == 1 and "q00" in human.stdout and "Question text for item 0" in human.stdout


# --- Zero-false-positive clean runs ---

def test_zero_false_positives_on_clean_balanced_skewed_numeric_and_multi_model_runs(tmp_path):
    # 1. Clean 80/20 skewed categorical run (model matches true 80/20 distribution -> NO false choice bias!)
    skewed = [
        {"id": f"s{i}", "target": "ok" if i < 40 else "defect",
         "answer": "ok" if i < 39 else ("defect" if i >= 40 else "defect"),
         "score": 1.0 if i != 39 else 0.0, "reply": "done", "finish_reason": "stop"}
        for i in range(50)
    ]
    assert forensics.audit([skewed])["passed"] is True

    # 2. Clean rare class with 2 items missed (< MIN_CLASS_SUPPORT=5 -> NO false dead-class alarm!)
    rare_ok = (
        [{"id": f"a{i}", "target": "a", "answer": "a", "score": 1.0, "reply": "a", "finish_reason": "stop"} for i in range(20)]
        + [{"id": f"b{i}", "target": "b", "answer": "b", "score": 1.0, "reply": "b", "finish_reason": "stop"} for i in range(20)]
        + [{"id": f"r{i}", "target": "rare", "answer": "a", "score": 0.0, "reply": "a", "finish_reason": "stop"} for i in range(2)]
    )
    assert forensics.audit([rare_ok])["passed"] is True

    # 3. Clean numeric run with well-behaved errors (MAE/MedAE ~ 1.2) + 1/40 truncation (2.5% < 5%, gap < 5%)
    clean_num = [
        {"id": f"k{i}", "target": str(10.0 + i),
         "answer": str(10.0 + i + (1.0 if i % 2 == 0 else 1.5)),
         "score": 0.0 if i == 39 else 1.0,
         "reply": "<think>ok</think> done" if i < 39 else "cut",
         "finish_reason": "length" if i == 39 else "stop"}
        for i in range(40)
    ]
    clean_num[39]["answer"] = ""  # parser properly abstained on the 1 truncated row!
    assert forensics.audit([clean_num])["passed"] is True

    # 4. Clean 3-model run with independent errors -> exit 0 via CLI!
    opts = ["A", "B", "C", "D"]
    logs = []
    for m_idx in range(3):
        rows = [
            {"id": f"i{i:02d}", "input": f"Q{i}", "target": opts[i % 4],
             "answer": opts[(i + 1) % 4] if i == m_idx else opts[i % 4],
             "score": 0.0 if i == m_idx else 1.0, "reply": "ok", "finish_reason": "stop"}
            for i in range(24)
        ]
        p = tmp_path / f"clean_{m_idx}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        logs.append(p)
    proc = subprocess.run([sys.executable, "-S", CLI, "forensics", *(str(p) for p in logs)],
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "CLEAN" in proc.stdout


def test_review_regressions_multiepoch_oov_zero_medae_binary_and_error_logs(tmp_path):
    # 1. --scorer NAME:KEY preserves sc['answer'] (never overwrites answer with component score 0.0!)
    dict_runs = [
        {"model": f"m{m}", "rows": [
            {"id": "q1", "target": "A",
             "scores": {"rubric": {"value": {"acc": 0.0, "fmt": 1.0}, "answer": ("B", "C", "D")[m]}},
             "reply": "r", "finish_reason": "stop"}
        ]}
        for m in range(3)
    ]
    res_dict = forensics.audit(dict_runs, scorer="rubric:acc")
    assert res_dict["suspect_targets"] == []

    # 2. Multi-epoch log aggregates per item so 5 wrong epochs of m1 + 1 right epoch of m2 do NOT fake 5/6 consensus!
    m1_5ep = {"model": "m1", "rows": [
        {"id": "q1", "epoch": e, "target": "A", "answer": "B", "score": 0.0, "reply": "B", "finish_reason": "stop"}
        for e in range(1, 6)
    ]}
    m2_1ep = {"model": "m2", "rows": [
        {"id": "q1", "epoch": 1, "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"}
    ]}
    assert forensics.rank_suspect_targets([forensics.load_log(m1_5ep), forensics.load_log(m2_1ep)]) == []

    # 3. Empty log, failed .eval header, and 100%-errored log all fail closed & format_report never crashes
    empty_res = forensics.audit([[]])
    assert empty_res["passed"] is False and "truncated=0" in forensics.format_report(empty_res)
    errored = [{"id": f"e{i}", "target": "A", "answer": "", "error": "timeout", "reply": ""} for i in range(10)]
    assert forensics.audit([errored])["passed"] is False

    # 4. MedAE == 0 / completed_MAE == 0 with truncated fallback 0 still catches mae_medae_divergence!
    zero_medae = [
        {"id": f"z{i}", "target": "20", "answer": "20" if i < 18 else "0", "score": 1.0 if i < 18 else 0.0,
         "reply": "20" if i < 18 else "cut", "finish_reason": "stop" if i < 18 else "length"}
        for i in range(20)
    ]
    z_flags = {f["kind"] for f in forensics.audit([zero_medae])["findings"]}
    assert "mae_medae_divergence" in z_flags

    # 5. Clean untruncated numeric run (18/20 within 0.1, 2/20 off by 10 on targets ~20) does NOT false-positive!
    clean_num = [
        {"id": f"c{i}", "target": "20.0", "answer": "20.1" if i < 18 else "30.0",
         "score": 1.0 if i < 18 else 0.0, "reply": "done", "finish_reason": "stop"}
        for i in range(20)
    ]
    assert forensics.audit([clean_num])["passed"] is True

    # 6. Scorers that leave Score.answer=None (like includes()/model_graded_qa()) do NOT false-flag missing_final_answer!
    no_ans_scorer = [
        {"id": f"g{i}", "target": "yes", "answer": None, "score": 1.0, "reply": "Yes, that is correct.", "finish_reason": "stop"}
        for i in range(20)
    ]
    assert forensics.audit([no_ans_scorer])["passed"] is True

    # 7. Out-of-vocabulary collapse ('none' on 80% of items) IS caught by Detector 2!
    oov = [
        {"id": f"o{i}", "target": "a" if i % 2 == 0 else "b",
         "answer": "none" if i < 32 else ("a" if i % 2 == 0 else "b"),
         "score": 0.0 if i < 32 else 1.0, "reply": "none", "finish_reason": "stop"}
        for i in range(40)
    ]
    assert any(f["kind"] == "choice_slot_bias" and f["class"] == "none" for f in forensics.audit([oov])["findings"])

    # 8. Binary 2-model task with 1 shared hard mistake does NOT false-flag suspect_gold_labels (needs >= 3 models for binary)!
    bin_a = [{"id": f"b{i}", "target": "yes" if i < 10 else "no", "answer": "no" if i == 0 else ("yes" if i < 10 else "no"),
              "score": 0.0 if i == 0 else 1.0, "reply": "ok", "finish_reason": "stop"} for i in range(20)]
    assert forensics.audit([{"model": "m1", "rows": bin_a}, {"model": "m2", "rows": bin_a}])["passed"] is True

    # 9. Malformed .eval file & invalid --set raise clean SystemExit
    bad_zip = tmp_path / "bad.eval"
    bad_zip.write_bytes(b"not a zip")
    with pytest.raises(SystemExit, match="Cannot read eval log"):
        forensics.load_log(bad_zip)


def test_harness_hygiene_model_mismatch_and_clean_snapshots(tmp_path):
    # Silent tier swap (pro -> mini) and Inspect model_fallbacks both trigger model_mismatch
    swapped = {"model": "openai/model-pro", "samples": [
        {"id": f"s{i}", "target": "A", "answer": "A", "score": 1.0, "reply": "A",
         "finish_reason": "stop", "output": {"model": "model-mini-2026-01-15"}}
        for i in range(10)
    ]}
    res = forensics.audit([swapped])
    assert not res["passed"] and any(f["kind"] == "model_mismatch" for f in res["findings"])

    # Mid-run heterogeneous routing (half model-a, half model-b) without top-level model also triggers
    mixed = [
        {"id": f"m{i}", "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop",
         "output": {"model": "model-alpha" if i < 5 else "model-beta"}}
        for i in range(10)
    ]
    assert any(f["kind"] == "model_mismatch" for f in forensics.audit([mixed])["findings"])

    # Inspect model_fallbacks triggers even if actual_model is omitted
    fb = {"model": "provider/model-large", "samples": [
        {"id": "f0", "target": "A", "answer": "A", "score": 1.0, "reply": "A",
         "finish_reason": "stop", "model_fallbacks": ["provider/model-small"]}
    ]}
    assert any(f["kind"] == "model_mismatch" for f in forensics.audit([fb])["findings"])

    # Clean provider prefix + dated snapshot, local adapter default_model, and stem-only JSON -> ZERO FP
    for req, act in [
        ("openai/gpt-4o", "gpt-4o-2024-08-06"),
        ("anthropic/claude-sonnet-4", "claude-sonnet-4-20250514"),
        ("openai-api/local/org/model-8b", "org/model-8b"),
        ("openai-api/local/default_model", "/models/org--model-8b"),
        ("google/model-pro", "models/model-pro-preview-05-06"),
    ]:
        clean = {"model": req, "samples": [
            {"id": f"c{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
             "score": 1.0, "reply": "ok", "finish_reason": "stop", "output": {"model": act}}
            for i in range(12)
        ]}
        assert forensics.audit([clean])["passed"] is True, (req, act)

    stem_only = tmp_path / "run_01.json"
    stem_only.write_text(json.dumps([
        {"id": f"u{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
         "score": 1.0, "reply": "ok", "finish_reason": "stop", "output": {"model": "model-x"}}
        for i in range(12)
    ]))
    assert forensics.audit([stem_only])["passed"] is True


def test_harness_hygiene_token_cap_risk_and_clean_classifiers():
    # 1. Reasoning/CoT run capped at max_tokens=1024 with only 2/60 length truncations (<5%) -> caught by token_cap_risk!
    choked_cot = {"model": "reasoner-v1", "max_tokens": 1024, "samples": [
        {"id": f"r{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
         "score": 1.0, "reply": "<think>step by step</think> A",
         "finish_reason": "length" if i == 0 else "stop",
         "output": {"usage": {"output_tokens": 900 if i < 5 else 420, "reasoning_tokens": 350}}}
        for i in range(40)
    ]}
    flags = {f["kind"] for f in forensics.audit([choked_cot])["findings"]}
    assert "token_cap_risk" in flags

    # 2. High-cap run (8192) where p95 output_tokens hits 90% of cap -> caught by usage saturation!
    sat = {"model": "reasoner-v2", "max_tokens": 8192, "samples": [
        {"id": f"s{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
         "score": 1.0, "reply": "A", "finish_reason": "stop",
         "output": {"usage": {"output_tokens": 7400 if i >= 18 else 2000}}}
        for i in range(20)
    ]}
    assert any(f["kind"] == "token_cap_risk" for f in forensics.audit([sat])["findings"])

    # 3. Clean direct-answer 1-word classifier with max_tokens=64 -> ZERO FP!
    direct = {"model": "direct-v1", "max_tokens": 64, "samples": [
        {"id": f"d{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
         "score": 1.0, "reply": "A" if i % 2 == 0 else "B", "finish_reason": "stop",
         "output": {"usage": {"output_tokens": 2}}}
        for i in range(20)
    ]}
    assert forensics.audit([direct])["passed"] is True

    # 4. Clean reasoning run with max_tokens=8192 and p95=2400 -> ZERO FP!
    clean_cot = {"model": "reasoner-clean", "max_tokens": 8192, "samples": [
        {"id": f"k{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
         "score": 1.0, "reply": "<think>short reasoning</think> ok", "finish_reason": "stop",
         "output": {"usage": {"output_tokens": 2400, "reasoning_tokens": 2100}}}
        for i in range(20)
    ]}
    assert forensics.audit([clean_cot])["passed"] is True


def test_harness_hygiene_lossy_image_input_and_clean_multimodal(tmp_path):
    # 1. Inspect .eval archive with attachment:// JPEG payload for .png source image -> caught!
    eval_zip = tmp_path / "lossy.eval"
    with zipfile.ZipFile(eval_zip, "w") as zf:
        zf.writestr("header.json", json.dumps({"status": "success", "eval": {"model": "vlm-a"}}))
        for i in range(10):
            zf.writestr(f"samples/{i:02d}_epoch_1.json", json.dumps({
                "id": f"img_{i:02d}",
                "input": [{"role": "user", "content": [
                    {"type": "text", "text": "Read the line chart"},
                    {"type": "image", "image": f"attachment://hash{i}"},
                ]}],
                "attachments": {f"hash{i}": "data:image/jpeg;base64,/9j/4AAQ"},
                "metadata": {"image_path": f"charts/chart_{i:02d}.png"},
                "target": "A" if i % 2 == 0 else "B",
                "scores": {"exact": {"value": "C", "answer": "A" if i % 2 == 0 else "B"}},
                "output": {"completion": "A", "choices": [{"stop_reason": "stop"}]},
            }))
    res = forensics.audit([eval_zip])
    assert not res["passed"] and any(f["kind"] == "lossy_image_input" and f["count"] == 10 for f in res["findings"])

    # 2. OpenAI image_url JPEG paired with --set gold set referencing .png -> caught!
    gset = tmp_path / "line_set"
    gset.mkdir()
    (gset / "task.toml").write_text('name = "line_set"\nversion = "1"\n[[pane]]\nid = "img"\nkind = "image"\nfield = "image"\n')
    (gset / "items.jsonl").write_text("".join(json.dumps({"id": f"p{i}", "image": f"frames/f{i}.png"}) + "\n" for i in range(10)))
    oai_log = {"model": "vlm-b", "samples": [
        {"id": f"p{i}", "input": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/"}}]}],
         "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B", "score": 1.0, "reply": "ok", "finish_reason": "stop"}
        for i in range(10)
    ]}
    assert any(f["kind"] == "lossy_image_input" for f in forensics.audit([oai_log], gold_set=gset)["findings"])

    # 3. Clean .png -> data:image/png, clean .jpg -> data:image/jpeg, and text prose mentioning both -> ZERO FP!
    clean_png = {"model": "vlm-png", "samples": [
        {"id": f"q{i}", "input": [{"role": "user", "content": [{"type": "image", "image": "data:image/png;base64,iVBOR"}]}],
         "metadata": {"image_path": f"c{i}.png"}, "target": "A" if i % 2 == 0 else "B",
         "answer": "A" if i % 2 == 0 else "B", "score": 1.0, "reply": "ok", "finish_reason": "stop"}
        for i in range(10)
    ]}
    clean_jpg = {"model": "vlm-jpg", "samples": [
        {"id": f"j{i}", "input": [{"role": "user", "content": [{"type": "image", "image": "data:image/jpeg;base64,/9j/"}]}],
         "metadata": {"image_path": f"photo_{i}.jpg"}, "target": "A" if i % 2 == 0 else "B",
         "answer": "A" if i % 2 == 0 else "B", "score": 1.0, "reply": "ok", "finish_reason": "stop"}
        for i in range(10)
    ]}
    clean_txt = {"model": "txt-only", "samples": [
        {"id": f"t{i}", "input": "Explain why data:image/jpeg smears chart.png lines",
         "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
         "score": 1.0, "reply": "ok", "finish_reason": "stop"}
        for i in range(10)
    ]}
    for log in (clean_png, clean_jpg, clean_txt):
        assert forensics.audit([log])["passed"] is True


def test_real_world_custom_report_per_family_bias_and_numeric_consensus(tmp_path):
    # 1. Custom report.per_item + raw_preds + finish_reasons JSON with multi-family bias (512 cap, 80% option-1 in one family)
    per_item, raw_preds, finish_reasons = [], {}, {}
    for i in range(40):
        gt = "route_1" if i % 2 == 0 else "route_2"
        pred = "route_1" if i < 32 else "route_2"
        per_item.append({"item_id": f"mar_{i}", "task_family": "route_choice", "ground_truth": gt, "parsed": pred, "correct": pred == gt})
        raw_preds[f"mar_{i}"] = "Let us trace step by step. " * 50 + pred
        finish_reasons[f"mar_{i}"] = "stop"
    for i in range(40):
        gt = ["north", "east", "south", "west"][i % 4]
        per_item.append({"item_id": f"dir_{i}", "task_family": "bearing", "ground_truth": gt, "parsed": gt, "correct": True})
        raw_preds[f"dir_{i}"] = gt
        finish_reasons[f"dir_{i}"] = "stop"
    custom_path = tmp_path / "custom_eval.json"
    custom_path.write_text(json.dumps({"report": {"model": "vlm-8b", "max_tokens": 512, "per_item": per_item},
                                       "raw_preds": raw_preds, "finish_reasons": finish_reasons}))
    res = forensics.audit([custom_path])
    kinds = {f["kind"] for f in res["findings"]}
    assert "token_cap_risk" in kinds
    assert any(f["kind"] == "choice_slot_bias" and f.get("family") == "route_choice" and f["class"] == "route_1" for f in res["findings"])

    # 2. Numeric consensus suspect (1475.1 vs 1489/1490/1490 across 3 models) caught; scattered hard numeric error ignored!
    num_runs = []
    for m_idx, (suspect_pred, hard_pred) in enumerate([(1489.0, 1420.0), (1490.0, 1510.0), (1490.0, 1600.0)]):
        rows = [
            {"id": "num_suspect", "task_family": "point_val", "target": "1475.1", "answer": str(suspect_pred), "score": 0.0, "reply": str(suspect_pred), "finish_reason": "stop"},
            {"id": "num_hard", "task_family": "point_val", "target": "1475.1", "answer": str(hard_pred), "score": 0.0, "reply": str(hard_pred), "finish_reason": "stop"},
        ] + [
            {"id": f"ok_{i}", "task_family": "point_val", "target": str(1000.0 + i * 10), "answer": str(1000.0 + i * 10), "score": 1.0, "reply": "ok", "finish_reason": "stop"}
            for i in range(12)
        ]
        num_runs.append({"model": f"frontier_{m_idx}", "rows": rows})
    res_num = forensics.audit(num_runs)
    assert [s["id"] for s in res_num["suspect_targets"]] == ["num_suspect"]
    assert res_num["suspect_targets"][0]["consensus_answer"] == "~1490"

    # 3. Collapsed models both predicting "A" 100% do NOT fabricate suspect ground-truth items on non-"A" targets!
    collapsed_runs = [
        {"model": f"weak_{m}", "rows": [
            {"id": f"c{i}", "target": ["A", "B", "C", "D"][i % 4], "answer": "A",
             "score": 1.0 if i % 4 == 0 else 0.0, "reply": "A", "finish_reason": "stop"}
            for i in range(20)
        ]}
        for m in range(2)
    ]
    res_col = forensics.audit(collapsed_runs)
    assert any(f["kind"] == "choice_slot_bias" for f in res_col["findings"])
    assert res_col["suspect_targets"] == []


def test_auditor_regressions_all_11_edge_cases(tmp_path):
    # 1. Single-family collapsed models MUST still suppress fake suspect_gold_labels
    sf_col = [
        {"model": f"weak_{m}", "rows": [
            {"id": f"c{i}", "task_family": "mc4", "target": ["A", "B", "C", "D"][i % 4], "answer": "A",
             "score": 1.0 if i % 4 == 0 else 0.0, "reply": "A", "finish_reason": "stop"}
            for i in range(20)
        ]}
        for m in range(2)
    ]
    assert forensics.audit(sf_col)["suspect_targets"] == []

    # 2. Mixed named families + family=None rows MUST NOT drop the unlabelled rows
    mixed_fam = (
        [{"id": f"a{i}", "task_family": "fa", "target": "x" if i % 2 == 0 else "y", "answer": "x" if i % 2 == 0 else "y", "score": 1.0, "reply": "ok", "finish_reason": "stop"} for i in range(12)]
        + [{"id": f"b{i}", "task_family": "fb", "target": "u" if i % 2 == 0 else "v", "answer": "u" if i % 2 == 0 else "v", "score": 1.0, "reply": "ok", "finish_reason": "stop"} for i in range(12)]
        + [{"id": f"n{i}", "target": "p" if i % 2 == 0 else "q", "answer": "p", "score": 1.0 if i % 2 == 0 else 0.0, "reply": "p", "finish_reason": "stop"} for i in range(20)]
    )
    res_mf = forensics.audit([mixed_fam])
    assert not res_mf["passed"] and any(f["kind"] == "choice_slot_bias" and f["class"] == "p" for f in res_mf["findings"])

    # 3. Clean non-CoT summarization (480-char replies, max_tokens=2048, 120 tok), 1/50 fluke length on max_tokens=64,
    #    and reasoning_effort="none" MUST ALL have ZERO token_cap_risk false positives!
    clean_prose = {"model": "sum-v1", "max_tokens": 2048, "samples": [
        {"id": f"s{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
         "score": 1.0, "reply": "Summary text. " * 35, "finish_reason": "stop", "output": {"usage": {"output_tokens": 120}}}
        for i in range(20)
    ]}
    fluke_1of50 = {"model": "cls-v1", "max_tokens": 64, "samples": [
        {"id": f"f{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
         "score": 1.0, "reply": "A", "finish_reason": "length" if i == 0 else "stop", "output": {"usage": {"output_tokens": 64 if i == 0 else 2}}}
        for i in range(50)
    ]}
    reas_off = {"eval": {"model": "m-off", "model_generate_config": {"max_tokens": 1024, "reasoning_effort": "none"}}, "samples": [
        {"id": f"o{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
         "score": 1.0, "reply": "A", "finish_reason": "stop", "output": {"usage": {"output_tokens": 2}}}
        for i in range(20)
    ]}
    for clean_log in (clean_prose, fluke_1of50, reas_off):
        assert forensics.audit([clean_log])["passed"] is True

    # 4. Inspect .eval header plan.config max_tokens + reasoning_effort IS read!
    plan_eval = tmp_path / "plan_cfg.eval"
    with zipfile.ZipFile(plan_eval, "w") as zf:
        zf.writestr("header.json", json.dumps({"status": "success", "eval": {"model": "m-plan", "model_generate_config": {}},
                                               "plan": {"config": {"max_tokens": 1024, "reasoning_effort": "high"}}}))
        for i in range(12):
            zf.writestr(f"samples/{i:02d}_epoch_1.json", json.dumps({
                "id": f"p{i}", "target": "A" if i % 2 == 0 else "B",
                "scores": {"exact": {"value": "C", "answer": "A" if i % 2 == 0 else "B"}},
                "output": {"completion": "A", "choices": [{"stop_reason": "stop"}], "usage": {"output_tokens": 950}},
            }))
    assert any(f["kind"] == "token_cap_risk" for f in forensics.audit([plan_eval])["findings"])

    # 5. Numerically identical "10" vs "10.0" with score=None or 0.95 MUST NOT false-flag suspect_gold_labels
    num_fmt = [
        {"model": f"m{m}", "rows": [
            {"id": f"n{i}", "target": f"{10 + i}.0", "answer": f"{10 + i}", "score": None, "reply": str(10 + i), "finish_reason": "stop"}
            for i in range(10)
        ]}
        for m in range(3)
    ]
    assert forensics.audit(num_fmt)["suspect_targets"] == []

    # 6. _models_match: trailing slash mismatch caught, o1 vs o1-preview caught, real provider snapshots clean!
    assert forensics._models_match("vllm/qwen3-8b", "/models/wrong-model/") is False
    assert forensics._models_match("openai/o1", "o1-preview-2024-09-12") is False
    for req, act in [
        ("google/gemini-2.5-pro", "gemini-2.5-pro-exp-03-25"),
        ("openai/gpt-4", "gpt-4-0613"),
        ("bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0", "claude-3-5-sonnet-20241022"),
        ("openrouter/anthropic/claude-3.5-sonnet", "claude-3-5-sonnet-20241022"),
    ]:
        assert forensics._models_match(req, act) is True, (req, act)

    # 7. lossy_image_input: unrelated .png in notes & mixed jpg+png clean; image+image_data_uri, Anthropic & Responses caught!
    clean_notes_and_mixed = {"model": "vlm-clean", "samples": [
        {"id": f"m{i}", "metadata": {"image_path": f"photo_{i}.jpg", "notes": "rendered next to icon.png"},
         "input": [{"role": "user", "content": [
             {"type": "image", "image": "data:image/jpeg;base64,/9j/"},
             {"type": "image", "image": "data:image/png;base64,iVBOR"},
         ]}],
         "files": {f"diagram_{i}.png": "ok"}, "target": "A" if i % 2 == 0 else "B",
         "answer": "A" if i % 2 == 0 else "B", "score": 1.0, "reply": "ok", "finish_reason": "stop"}
        for i in range(10)
    ]}
    assert forensics.audit([clean_notes_and_mixed])["passed"] is True

    for bad_sample in [
        {"id": "b0", "image": "charts/c0.png", "image_data_uri": "data:image/jpeg;base64,/9j/", "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"},
        {"id": "b1", "files": {"chart.png": "x"}, "input": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg"}}]}], "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"},
        {"id": "b2", "metadata": {"image_path": "line.png"}, "input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/"}]}], "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"},
    ]:
        assert any(f["kind"] == "lossy_image_input" for f in forensics.audit([[bad_sample]])["findings"]), bad_sample["id"]

    # 8. Numeric consensus across 5 models where 4/5 cluster at ~1490 and 1 wrong outlier says 200 IS caught!
    five_runs = [
        {"model": f"f{m}", "rows": [
            {"id": "pt0", "target": "1475.1", "answer": str(pred), "score": 0.0, "reply": str(pred), "finish_reason": "stop"}
        ]}
        for m, pred in enumerate([1489.0, 1490.0, 1490.0, 1490.0, 200.0])
    ]
    sus5 = forensics.audit(five_runs)["suspect_targets"]
    assert [s["id"] for s in sus5] == ["pt0"] and sus5[0]["agreeing_models"] == 4

    # 9. Nested OpenAI completion_tokens_details.reasoning_tokens triggers token_cap_risk under <4096 cap
    oai_reas = {"model": "oai-r", "max_tokens": 1024, "samples": [
        {"id": f"r{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
         "score": 1.0, "reply": "A", "finish_reason": "stop",
         "usage": {"completion_tokens": 300, "completion_tokens_details": {"reasoning_tokens": 250}}}
        for i in range(10)
    ]}
    assert any(f["kind"] == "token_cap_risk" for f in forensics.audit([oai_reas])["findings"])


def test_kaggle_benchmarks_native_loader_and_wasted_spend(tmp_path):
    def _kb_item(iid, *, model="vendor/model-flash", sender=None, passed=True, out_tok=1200, in_nano="500000", out_nano="3600000", mime="image/png", finish=None, state="BENCHMARK_TASK_RUN_STATE_COMPLETED", reply="Final answer: 42"):
        return {
            "taskVersion": {"versionNumber": 1, "name": "demo_task"},
            "modelVersion": {"slug": model},
            "state": state,
            "conversations": [
                {"id": "demo_task-00000001", "metrics": {}, "modelVersionSlug": "DEPRECATED"},
                {
                    "id": f"{iid}-a1b2c3d4",
                    "metrics": {"inputTokens": 1000, "outputTokens": out_tok,
                                "inputTokensCostNanodollars": in_nano, "outputTokensCostNanodollars": out_nano},
                    "requests": [{
                        "id": f"{iid}-a1b2c3d4-req-1",
                        **({"finishReason": finish} if finish else {}),
                        "contents": [
                            {"role": "CONTENT_ROLE_USER", "senderName": "User", "parts": [{"inlineData": {"mimeType": mime, "data": "AAAA"}}]},
                            {"role": "CONTENT_ROLE_USER", "senderName": "User", "parts": [{"text": f"Read plate {iid}"}]},
                            {"role": "CONTENT_ROLE_ASSISTANT", "senderName": sender or model, "parts": [{"text": reply}]},
                        ],
                    }],
                },
            ],
            "results": [{"type": "AGGREGATED", "booleanResult": passed}],
            "assertions": [{"expectation": f"{iid} passes", "status": "BENCHMARK_TASK_RUN_ASSERTION_STATUS_PASSED" if passed else "BENCHMARK_TASK_RUN_ASSERTION_STATUS_FAILED"}],
        }

    # 1. Clean multi-subrun Kaggle Benchmarks .run.json (including 0% accuracy without false missing_final_answer!)
    clean_kb = tmp_path / "clean.run.json"
    clean_kb.write_text(json.dumps({
        "taskVersion": {"versionNumber": 1, "name": "demo_suite"},
        "modelVersion": {"slug": "vendor/model-flash"},
        "state": "BENCHMARK_TASK_RUN_STATE_COMPLETED",
        "subruns": [_kb_item(f"item_{i:02d}", passed=(i % 3 == 0)) for i in range(12)],
    }))
    res_clean = forensics.audit([clean_kb])
    assert res_clean["passed"] is True
    assert res_clean["runs"][0]["truncation"]["missing_final_answer"] == 0
    assert res_clean["runs"][0]["hygiene"]["total_cost_usd"] == pytest.approx(12 * 0.0041, rel=1e-4)
    assert "spend=$0.0492" in forensics.format_report(res_clean)

    # 2. Thinking-model budget-burn trap in a .zip bundle of Kaggle .run.json files:
    #    66 completed items @ 1800 tok ($0.0054) + 9 cap-hit/truncated items @ 16384 tok ($0.0492) -> ~55% wasted spend!
    kb_zip = tmp_path / "kbench_bundle.zip"
    with zipfile.ZipFile(kb_zip, "w") as zf:
        for i in range(75):
            burnt = i < 9
            item = _kb_item(
                f"plate_{i:02d}", passed=not burnt,
                out_tok=16384 if burnt else 1800,
                in_nano="500000", out_nano="49152000" if burnt else "5400000",
                finish="length" if burnt else "stop",
                reply="<think>long reasoning..." if burnt else "Final answer: 1.5",
            )
            zf.writestr(f"runs/plate_{i:02d}.run.json", json.dumps(item))
    res_burn = forensics.audit([kb_zip])
    assert res_burn["passed"] is False
    kinds = {f["kind"] for f in res_burn["findings"]}
    assert {"silent_truncation", "wasted_spend"} <= kinds
    ws = next(f for f in res_burn["findings"] if f["kind"] == "wasted_spend")
    assert ws["count"] == 9 and ws["wasted_share"] > 0.50

    # 3. Kaggle .run.json silent model swap (senderName diverges) & lossy JPEG inlineData with --set .png gold set
    gset = tmp_path / "kb_set"
    gset.mkdir()
    (gset / "task.toml").write_text('name = "kb_set"\nversion = "1"\n[[pane]]\nid = "img"\nkind = "image"\nfield = "image"\n')
    (gset / "items.jsonl").write_text(json.dumps({"id": "plate_00", "image": "plates/plate_00.png"}) + "\n")
    bad_kb = tmp_path / "bad.run.json"
    bad_kb.write_text(json.dumps(_kb_item("plate_00", model="vendor/model-pro", sender="vendor/model-mini", mime="image/jpeg")))
    res_bad = forensics.audit([bad_kb], gold_set=gset)
    assert {"model_mismatch", "lossy_image_input"} <= {f["kind"] for f in res_bad["findings"]}

    # 4. Token-only wasted_spend (no dollar cost fields) catches 25%+ wasted tokens, while 1/20 fluke & clean wrong answers stay CLEAN!
    tok_burn = {"model": "local-reasoner", "max_tokens": 16384, "samples": [
        {"id": f"t{i}", "target": "A" if i % 2 == 0 else "B", "answer": "" if i < 4 else ("A" if i % 2 == 0 else "B"),
         "score": 0.0 if i < 4 else 1.0, "reply": "cut" if i < 4 else "ok", "finish_reason": "stop",
         "output": {"usage": {"output_tokens": 16384 if i < 4 else 1000}}}
        for i in range(20)
    ]}
    assert any(f["kind"] == "wasted_spend" and f["wasted_share"] > 0.70 for f in forensics.audit([tok_burn])["findings"])

    clean_wrong_spend = {"model": "paid-clean", "max_tokens": 8192, "samples": [
        {"id": f"w{i}", "target": "A" if i % 2 == 0 else "B", "answer": "B" if i < 6 else ("A" if i % 2 == 0 else "B"),
         "score": 0.0 if i < 6 else 1.0, "reply": "ok", "finish_reason": "stop", "cost_usd": 0.01}
        for i in range(20)
    ]}
    assert not any(f["kind"] == "wasted_spend" for f in forensics.audit([clean_wrong_spend])["findings"])

    # 5. Regression tests for all Kaggle & spend audit catches:
    #    - input_cost + output_cost (no UnboundLocalError!)
    assert forensics.audit([{"model": "m", "samples": [{"id": "1", "score": 1.0, "reply": "ok", "input_cost": 0.01, "output_cost": 0.02}]}])["runs"][0]["hygiene"]["total_cost_usd"] == pytest.approx(0.03)
    #    - totalCostNanodollars + split nanodollars do NOT double-count
    no_dbl = forensics.audit([{"model": "m", "samples": [{"id": "1", "score": 1.0, "reply": "ok", "inputTokensCostNanodollars": "500000", "outputTokensCostNanodollars": "3600000", "totalCostNanodollars": "4100000"}]}])
    assert no_dbl["runs"][0]["hygiene"]["total_cost_usd"] == pytest.approx(0.0041)
    #    - Passing score-only run & passing multi-turn Kaggle run hitting summed cap -> ZERO wasted_spend FP
    assert forensics.audit([[{"id": f"s{i}", "score": 1.0, "finish_reason": "stop", "cost_usd": 0.01} for i in range(5)]])["passed"] is True
    #    - Free/local cost_usd=0.0 still falls back to output_tokens wasted_spend
    free_burn = [{"id": f"f{i}", "score": 0.0 if i < 5 else 1.0, "reply": "x", "finish_reason": "length" if i < 5 else "stop",
                  "cost_usd": 0.0, "output_tokens": 16384 if i < 5 else 100} for i in range(10)]
    assert any(f["kind"] == "wasted_spend" for f in forensics.audit([free_burn])["findings"])
    #    - Protobuf FINISH_REASON_MAX_TOKENS, Turn-2 truncation, booleanResult=None fallback to numericResult, nested/empty subruns, & __MACOSX zip entries
    kb_multi = _kb_item("mt0", passed=True)
    kb_multi["results"] = [{"booleanResult": None, "numericResult": {"value": 0.92}}]
    kb_multi["conversations"][1]["requests"].append({
        "id": "mt0-req-2", "finishReason": "FINISH_REASON_MAX_TOKENS",
        "contents": [{"role": "CONTENT_ROLE_ASSISTANT", "senderName": "vendor/model-other", "parts": [{"text": "cut"}]}],
    })
    res_mt = forensics.audit([kb_multi])
    assert res_mt["runs"][0]["truncation"]["truncated"] == 1
    assert res_mt["runs"][0]["truncation"]["overall_acc"] == pytest.approx(0.92)
    assert any(f["kind"] == "model_mismatch" for f in res_mt["findings"])
    empty_suite = {"taskVersion": {"name": "s"}, "modelVersion": {"slug": "v/m"}, "state": "BENCHMARK_TASK_RUN_STATE_COMPLETED", "subruns": []}
    assert any(f["kind"] == "empty_log" for f in forensics.audit([empty_suite])["findings"])
    mac_zip = tmp_path / "mac_bundle.zip"
    with zipfile.ZipFile(mac_zip, "w") as zf:
        zf.writestr("__MACOSX/._a.run.json", b"\x00\x05\x16\x07\xff")
        zf.writestr("a.run.json", json.dumps(_kb_item("ok0", passed=True)))
    assert forensics.audit([mac_zip])["passed"] is True


def test_differential_compare_mcnemar_universal_counterfactual_and_format_penalty(tmp_path):
    # 1. Exact paired McNemar: Model A vs B with 12/1 discordant pairs (p=0.00342 sig), B vs C with 4/2 (p=0.6875 ns)
    def _mk_run(name, passes, *, wrong_map=None, drop_json_id=None, flip_carry=0):
        rows = []
        for i in range(20):
            iid = f"q{i:02d}"
            ok = i in passes
            target = ["A", "B", "C", "D"][i % 4]
            ans = target if ok else (wrong_map[iid] if wrong_map and iid in wrong_map else ["B", "C", "D", "A"][i % 4])
            rows.append({"id": iid, "target": target, "answer": ans, "score": 1.0 if ok else 0.0, "reply": ans, "finish_reason": "stop"})
        # Add 1 structured JSON item where drop_json_id simulates a strict-prefix parser failure on valid fenced JSON
        j_target = '{"x": 0.2825, "y": 16.82, "slope": 0.75}'
        if drop_json_id:
            rows.append({"id": "json_0", "target": j_target, "answer": None, "score": 0.0,
                         "reply": '```json\n{"x": 0.29, "y": 17.0, "slope": 0.75}\n```', "finish_reason": "stop"})
        else:
            rows.append({"id": "json_0", "target": j_target, "answer": j_target, "score": 1.0, "reply": j_target, "finish_reason": "stop"})
        # Add 6 paired shifted counterfactuals linked to q00..q05
        for i in range(6):
            core_t = ["A", "B", "C", "D"][i % 4]
            flip_t = ["B", "C", "D", "A"][i % 4]
            carry = i < flip_carry
            rows.append({"id": f"flip_{i:02d}", "split": "convention_flip", "paired_source_id": f"q{i:02d}",
                         "target": flip_t, "answer": core_t if carry else flip_t, "score": 0.0 if carry else 1.0,
                         "reply": core_t if carry else flip_t, "finish_reason": "stop"})
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps({"model": name, "samples": rows}))
        return p

    # q18: all 3 models fail with unanimous consensus "D" (likely_gt_bug); q19: all 3 fail with divergent answers (universal_hard)
    p_a = _mk_run("model-a", set(range(18)), wrong_map={"q18": "D", "q19": "B"}, flip_carry=0)
    p_b = _mk_run("model-b", set(range(6)) | {17}, wrong_map={"q18": "D", "q19": "C"}, drop_json_id=True, flip_carry=4)
    p_c = _mk_run("model-c", set(range(4)) | {6, 7}, wrong_map={"q18": "D", "q19": "D"}, flip_carry=1)

    res = forensics.audit([p_a, p_b, p_c], compare=True)
    cmp = res["compare"]

    # McNemar exact p-values
    ab = next(x for x in cmp["mcnemar"] if x["model_a"] == "model-a" and x["model_b"] == "model-b")
    bc = next(x for x in cmp["mcnemar"] if x["model_a"] == "model-b" and x["model_b"] == "model-c")
    assert ab["significant"] is True and ab["p_value"] < 0.01
    assert bc["significant"] is False and bc["p_value"] > 0.05

    # Universal-failure GT audit queue: q18 ranked #1 as likely_gt_bug, q19 ranked #2 as universal_hard
    uf = cmp["universal_failures"]
    assert [u["id"] for u in uf[:2]] == ["q18", "q19"]
    assert uf[0]["bucket"] == "likely_gt_bug" and uf[1]["bucket"] == "universal_hard"

    # Counterfactual / convention-flip regression & unshifted carry-over
    cf_b = cmp["counterfactuals"]["model-b"]
    assert cf_b["n_paired"] == 6 and cf_b["carryover_count"] == 4 and cf_b["carryover_rate"] == pytest.approx(4 / 6, rel=1e-3)
    assert cmp["counterfactuals"]["model-a"]["carryover_count"] == 0

    # Format-penalty vs reasoning-failure detector catches json_0 ONLY on model-b (+1 recoverable)
    fp_b = cmp["format_penalties"]["model-b"]
    assert len(fp_b["format_penalties"]) == 1 and fp_b["format_penalties"][0]["id"] == "json_0"
    assert fp_b["recoverable_correct"] == 1 and fp_b["parser_score_loss"] == pytest.approx(1 / 27, rel=1e-3)
    assert cmp["format_penalties"]["model-a"]["format_penalties"] == []

    # CLI --compare renders all sections cleanly
    proc = subprocess.run([sys.executable, "-S", CLI, "forensics", "--compare", str(p_a), str(p_b), str(p_c)],
                          capture_output=True, text=True)
    assert proc.returncode == 1
    assert "Pairwise McNemar" in proc.stdout and "Paired counterfactual" in proc.stdout and "Universal-failure GT audit queue" in proc.stdout and "format_penalty" in proc.stdout

    # Numeric JSON unshifted carry-over (e.g. Hz -> rad/s unit flip ignored by model) IS caught!
    json_cf = [
        {"id": "c0", "target": '{"freq": 500.0}', "answer": '{"freq": 502.0}', "score": 1.0, "reply": "ok", "finish_reason": "stop"},
        {"id": "f0", "paired_source_id": "c0", "target": '{"freq": 3141.6}', "answer": '{"freq": 505.0}', "score": 0.0, "reply": "ok", "finish_reason": "stop"},
    ]
    res_jcf = forensics.audit([json_cf], compare=True)
    assert res_jcf["compare"]["counterfactuals"]["model"]["carryover_count"] == 1

    # Scalar format penalty (\boxed{42} dropped by prefix parser) caught; genuine wrong reasoning reply NOT flagged!
    scalar_fp = [
        {"id": "s0", "target": "42", "answer": "42", "score": 1.0, "reply": "42", "finish_reason": "stop"},
        {"id": "s1", "target": "42", "answer": None, "score": 0.0, "reply": "Therefore the result is \\boxed{42}.", "finish_reason": "stop"},
        {"id": "s2", "target": "42", "answer": None, "score": 0.0, "reply": "Therefore the result is \\boxed{99}.", "finish_reason": "stop"},
    ]
    res_sfp = forensics.audit([scalar_fp], compare=True)
    assert [x["id"] for x in res_sfp["compare"]["format_penalties"]["model"]["format_penalties"]] == ["s1"]


def test_differential_auditor_regressions_all_14_edge_cases():
    # 1. Multi-epoch & partial scores: 0.75 vs 0.0 -> p < 0.001 (NOT universal failure!); 0.95 vs 1.0/0.0 -> NOT reversed!
    m_a = {"model": "ma", "rows": [{"id": f"i{i}", "epoch": e, "target": "A", "answer": "A", "score": 1.0 if e < 3 else 0.0, "reply": "A", "finish_reason": "stop"} for i in range(20) for e in range(4)]}
    m_b = {"model": "mb", "rows": [{"id": f"i{i}", "epoch": e, "target": "A", "answer": "B", "score": 0.0, "reply": "B", "finish_reason": "stop"} for i in range(20) for e in range(4)]}
    res_ep = forensics.audit([m_a, m_b], compare=True)["compare"]
    assert res_ep["mcnemar"][0]["a_only"] == 20 and res_ep["mcnemar"][0]["significant"] is True
    assert res_ep["universal_failures"] == []
    p_a = {"model": "pa", "rows": [{"id": f"p{i}", "target": "A", "answer": "A", "score": 0.95, "reply": "A", "finish_reason": "stop"} for i in range(20)]}
    p_b = {"model": "pb", "rows": [{"id": f"p{i}", "target": "A", "answer": "A", "score": 1.0 if i < 10 else 0.0, "reply": "A", "finish_reason": "stop"} for i in range(20)]}
    res_part = forensics.audit([p_a, p_b], compare=True)["compare"]["mcnemar"][0]
    assert res_part["a_only"] == 10 and res_part["b_only"] == 10 and res_part["significant"] is False

    # 2. Total 0%-parsed parser failure IS caught by audit_format_penalties
    all_drop = [{"id": f"d{i}", "target": '{"x": 1.0}', "answer": None, "score": 0.0, "reply": '```json\n{"x": 1.0}\n```', "finish_reason": "stop"} for i in range(5)]
    assert forensics.audit([all_drop], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 5

    # 3. Unscored paired counterfactuals do NOT crash format_report
    unscored_cf = [
        {"id": 0, "target": "A", "answer": "A", "score": None, "reply": "A", "finish_reason": "stop"},
        {"id": 1, "paired_source_id": 0, "target": "B", "answer": "A", "score": None, "reply": "A", "finish_reason": "stop"},
    ]
    res_ucf = forensics.audit([unscored_cf], compare=True)
    assert res_ucf["compare"]["counterfactuals"]["model"]["carryover_count"] == 1
    assert "unscored" in forensics.format_report(res_ucf)

    # 4. Wrong string/missing JSON key, wrong final scalar after draft, <THINK> uppercase, and wrong JSON value -> ZERO FP!
    no_fp_rows = [
        {"id": "ok", "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"},
        {"id": "j_bad_str", "target": '{"label": "malignant", "conf": 0.9}', "answer": None, "score": 0.0, "reply": '```json\n{"label": "benign", "conf": 0.9}\n```', "finish_reason": "stop"},
        {"id": "j_miss_k", "target": '{"x": 1.0, "y": 999.0}', "answer": None, "score": 0.0, "reply": '```json\n{"x": 1.0}\n```', "finish_reason": "stop"},
        {"id": "j_bad_val", "target": '{"x": 1.0}', "answer": None, "score": 0.0, "reply": '```json\n{"x": 999.0}\n```', "finish_reason": "stop"},
        {"id": "s_draft", "target": "A", "answer": None, "score": 0.0, "reply": "Initially one might think the answer is A.\nAfter checking, the final answer is B.", "finish_reason": "stop"},
        {"id": "s_box2", "target": "42", "answer": None, "score": 0.0, "reply": "Intermediate \\boxed{42}, doubled gives \\boxed{84}.", "finish_reason": "stop"},
        {"id": "s_think", "target": "42", "answer": None, "score": 0.0, "reply": "<THINK>maybe 42</THINK>\nFinal answer: 99", "finish_reason": "stop"},
        {"id": "j_think", "target": '{"x": 1.0}', "answer": None, "score": 0.0, "reply": '<think>{"x": 1.0}</think>\nSorry, cannot solve.', "finish_reason": "stop"},
    ]
    assert forensics.audit([no_fp_rows], compare=True)["compare"]["format_penalties"]["model"]["format_penalties"] == []

    # 5. Outer nested JSON object & nested \boxed{\text{B}} ARE recovered!
    nested_ok = [
        {"id": "n1", "target": '{"x": 1.0, "meta": {"unit": "Hz"}}', "answer": None, "score": 0.0, "reply": 'Result: {"x": 1.0, "meta": {"unit": "Hz"}}', "finish_reason": "stop"},
        {"id": "n2", "target": "B", "answer": None, "score": 0.0, "reply": "Therefore \\boxed{\\text{B}}.", "finish_reason": "stop"},
    ]
    assert [x["id"] for x in forensics.audit([nested_ok], compare=True)["compare"]["format_penalties"]["model"]["format_penalties"]] == ["n1", "n2"]

    # 6. Shared-group pair_id, mutual pair_id dedup, canonical JSON invariant target, native dict zero-target & categorical carry-over
    grp_cf = [
        {"id": "g0_c", "split": "core", "pair_id": "grp0", "target": '{"a": 1, "b": 2.0}', "answer": '{"a": 1, "b": 2.0}', "score": 1.0, "reply": "ok", "finish_reason": "stop"},
        {"id": "g0_f", "split": "convention_flip", "pair_id": "grp0", "target": '{"b": 2, "a": 1}', "answer": '{"a": 1, "b": 2.0}', "score": 1.0, "reply": "ok", "finish_reason": "stop"},
        {"id": "m0", "split": "core", "pair_id": "m1", "target": {"offset": 0.0, "dir": "left"}, "answer": {"offset": 0.0, "dir": "left"}, "score": 1.0, "reply": "ok", "finish_reason": "stop"},
        {"id": "m1", "split": "flip", "pair_id": "m0", "target": {"offset": 10.0, "dir": "right"}, "answer": {"offset": 0.01, "dir": "left"}, "score": 0.0, "reply": "ok", "finish_reason": "stop"},
    ]
    cf_res = forensics.audit([grp_cf], compare=True)["compare"]["counterfactuals"]["model"]
    assert cf_res["n_paired"] == 2 and cf_res["n_invariant"] == 1 and cf_res["n_shifted"] == 1 and cf_res["carryover_count"] == 1

    # 7. Duplicate model label collision ["m", "m#2", "m"] produces 3 unique labels
    dup_runs = [{"model": name, "rows": [{"id": "q0", "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"}]} for name in ("m", "m#2", "m")]
    assert len(forensics.audit(dup_runs, compare=True)["compare"]["format_penalties"]) == 3


def test_adversarial_forensics_traps_blank_replies_unchecked_dict_scores_and_counterfactual_flag(tmp_path):
    # 1. 100% blank replies (reply="", answer="", score=0.0, finish_reason="stop") MUST NOT return CLEAN!
    blanks = [{"id": f"b{i}", "target": "A", "answer": "", "score": 0.0, "reply": "", "finish_reason": "stop"} for i in range(15)]
    res_blank = forensics.audit([blanks])
    assert res_blank["passed"] is False and any(f["kind"] == "empty_replies" for f in res_blank["findings"])

    # 2. Dict error without "message" key is NOT silently erased
    err_dict = [{"id": f"e{i}", "target": "A", "answer": "", "error": {"code": 429, "type": "rate_limit"}, "reply": ""} for i in range(5)]
    assert any(f["kind"] == "sample_errors" for f in forensics.audit([err_dict])["findings"])

    # 3. Multi-metric scores dict without :key or wrong :key fails loudly instead of silently returning score=None
    multi_sc = [{"id": "m0", "target": "A", "scores": {"judge": {"value": {"acc": 1.0, "fmt": 0.0}, "answer": "A"}}, "reply": "A"}]
    with pytest.raises(SystemExit, match="multiple metrics"):
        forensics.load_log(multi_sc)
    with pytest.raises(SystemExit, match="no sub-metric"):
        forensics.load_log(multi_sc, scorer="judge:typo")

    # 4. Partial cost telemetry (<90%) sets wasted_share=None (NEVER 0.0!) and emits unchecked note
    partial_cost = [
        {"id": f"c{i}", "target": "A", "answer": "A" if i < 15 else "", "score": 1.0 if i < 15 else 0.0,
         "reply": "ok" if i < 15 else "cut", "finish_reason": "stop" if i < 15 else "length",
         **({"cost_usd": 10.0} if i >= 15 else {})}
        for i in range(20)
    ]
    res_pc = forensics.audit([partial_cost])
    assert res_pc["runs"][0]["hygiene"]["wasted_share"] is None
    assert any("wasted_spend: unchecked" in u for u in res_pc["unchecked"])

    # 5. Discrete binary task with 1 stray float answer still catches bias; constant continuous regression caught!
    stray_float = (
        [{"id": f"d{i}", "target": "0" if i < 10 else "1", "answer": "1.5" if i == 0 else "0",
          "score": 1.0 if 0 < i < 10 else 0.0, "reply": "0", "finish_reason": "stop"} for i in range(20)]
    )
    assert any(f["kind"] == "choice_slot_bias" for f in forensics.audit([stray_float])["findings"])
    const_cont = [{"id": f"r{i}", "target": f"{i * 1.3 + 0.5:.2f}", "answer": "5.0", "score": 0.0, "reply": "5.0", "finish_reason": "stop"} for i in range(15)]
    assert any(f["kind"] == "constant_prediction" for f in forensics.audit([const_cont])["findings"])

    # 6. Small families (<10 items each) pool together to catch collapse when >=10 total; truly <10 total emits unchecked
    small_fams = [
        {"id": f"f{fam}_{i}", "family": f"fam_{fam}", "target": "A" if i % 2 == 0 else "B", "answer": "A",
         "score": 1.0 if i % 2 == 0 else 0.0, "reply": "A", "finish_reason": "stop"}
        for fam in range(3) for i in range(6)
    ]
    res_sf = forensics.audit([small_fams])
    assert res_sf["runs"][0]["bias_collapse"]["n"] == 18 and res_sf["passed"] is False
    assert any("bias_collapse: pooled 3 small group(s)" in u for u in res_sf["unchecked"])
    tiny_fam = small_fams[:6]
    res_tf = forensics.audit([tiny_fam])
    assert res_tf["runs"][0]["bias_collapse"]["n"] == 0
    assert any("bias_collapse: unchecked" in u for u in res_tf["unchecked"])

    # 7. Multi-target ("A" | "B") & numeric-equivalent ("10.0" vs "10") do NOT false-fire OOV choice_slot_bias
    multi_tgt = [{"id": f"mt{i}", "target": ["A", "B"] if i % 2 == 0 else ["C", "D"], "answer": "B" if i % 2 == 0 else "D",
                  "score": 1.0, "reply": "ok", "finish_reason": "stop"} for i in range(20)]
    assert forensics.audit([multi_tgt])["passed"] is True

    # 8. OpenAI max_output_tokens + Anthropic thinking block + fallback="false" + explicit None id + dict answer + unknown dict schema
    oai_ant = {"model": "m", "max_output_tokens": 1024, "samples": [
        {"id": None, "sample_id": f"s{i}", "target": "A" if i % 2 == 0 else "B", "answer": {"choice": "A" if i % 2 == 0 else "B"},
         "score": 1.0, "fallback": "false", "output": {"choices": [{"stop_reason": "stop", "message": {"content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "A"}]}}]}}
        for i in range(12)
    ]}
    res_oa = forensics.audit([oai_ant])
    assert any(f["kind"] == "token_cap_risk" for f in res_oa["findings"])
    assert not any(f["kind"] == "model_mismatch" for f in res_oa["findings"])
    with pytest.raises(SystemExit, match="Unrecognized eval log JSON structure"):
        forensics.load_log({"predictions": []})

    # 9. _scan_images does not double-count PNG + scans unreferenced attachments
    dbl_png = {"id": "img0", "files": {"a.png": "1", "b.png": "2"},
               "input": [{"role": "user", "content": [
                   {"type": "image", "image": {"media_type": "image/png", "url": "data:image/png;base64,AAA"}},
                   {"type": "image", "image": "attachment://ref1"},
               ]}],
               "attachments": {"ref1": "data:image/jpeg;base64,/9j/", "extra": "data:image/jpeg;base64,/9j/"},
               "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"}
    assert any(f["kind"] == "lossy_image_input" for f in forensics.audit([[dbl_png]])["findings"])

    # 10. Counterfactual 100% collapse emits counterfactual_regression flag (fails closed!), non_flip not treated as flip,
    #     recover_answer picks later \boxed vs Answer, rejects "answer is not", strict zero tolerance in JSON, sign_test label
    cf_collapse = []
    for i in range(10):
        cf_collapse.append({"id": f"c{i}", "split": "non_flip", "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"})
        cf_collapse.append({"id": f"f{i}", "split": "flip", "paired_source_id": f"c{i}", "target": "B", "answer": "A", "score": 0.0, "reply": "A", "finish_reason": "stop"})
    res_cfc = forensics.audit([cf_collapse], compare=True)
    assert res_cfc["passed"] is False and any(f["kind"] == "counterfactual_regression" for f in res_cfc["findings"])
    assert res_cfc["compare"]["counterfactuals"]["model"]["core_acc"] == pytest.approx(1.0)
    assert res_cfc["compare"]["counterfactuals"]["model"]["flip_acc"] == pytest.approx(0.0)

    # _recover_answer edge cases: boxed followed by different final answer, "answer is not X", zero target off by 0.09
    rec_traps = [
        {"id": "ok", "target": "42", "answer": "42", "score": 1.0, "reply": "42", "finish_reason": "stop"},
        {"id": "box_then_ans", "target": "42", "answer": None, "score": 0.0, "reply": "First \\boxed{42}, wait — Final answer: 99", "finish_reason": "stop"},
        {"id": "neg_ans", "target": "42", "answer": None, "score": 0.0, "reply": "The answer is not 42.", "finish_reason": "stop"},
        {"id": "zero_bad", "target": '{"x": 0.0}', "answer": None, "score": 0.0, "reply": '```json\n{"x": 0.09}\n```', "finish_reason": "stop"},
    ]
    assert forensics.audit([rec_traps], compare=True)["compare"]["format_penalties"]["model"]["format_penalties"] == []


def test_planted_defect_mutation_battery_forensics_and_compare(tmp_path):
    # 1. Explicit "answer": None with boolean "parsed": False MUST NOT turn into answer="false"!
    parsed_flag = [
        {"id": f"k{i}", "family": "fam", "target": '{"x": 1.0}', "answer": None, "parsed": False,
         "score": 0.0, "reply": "", "finish_reason": "length"}
        for i in range(15)
    ]
    r_pf = forensics.audit([parsed_flag])
    assert r_pf["runs"][0]["truncation"]["truncated_parsed"] == 0
    assert not any(f["kind"] == "choice_slot_bias" for f in r_pf["findings"])

    # 2. Completely unscored log, broken scorer (answer==target with score=0), "N" grade, header error,
    #    empty error object {}, interrupted .eval without header.json, and partial results.completed_samples -> ALL caught!
    bad_sc = [{"id": f"u{i}", "target": "A", "answer": "A", "score": "bad", "reply": "A", "finish_reason": "stop"} for i in range(10)]
    assert any(f["kind"] == "unscored_log" for f in forensics.audit([bad_sc])["findings"])

    broken_sc = [{"id": f"z{i}", "target": "A", "answer": "A", "score": 0.0, "reply": "A", "finish_reason": "stop"} for i in range(10)]
    assert any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([broken_sc])["findings"])

    n_grade = [{"id": f"n{i}", "target": "A", "answer": "A", "score": "C" if i < 5 else "N", "reply": "A", "finish_reason": "stop"} for i in range(10)]
    assert forensics.audit([n_grade])["runs"][0]["truncation"]["overall_acc"] == pytest.approx(0.5)

    hdr_err = {"model": "m", "error": {"message": "fatal"}, "rows": [{"id": "0", "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"}]}
    assert any(f["kind"] == "incomplete_log" for f in forensics.audit([hdr_err])["findings"])

    empty_err = [{"id": f"e{i}", "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop", "error": {}} for i in range(5)]
    assert any(f["kind"] == "sample_errors" for f in forensics.audit([empty_err])["findings"])

    interrupted = tmp_path / "interrupted.eval"
    with zipfile.ZipFile(interrupted, "w") as zf:
        zf.writestr("_journal/start.json", "{}")
        zf.writestr("samples/q0_epoch_1.json", json.dumps({"id": "q0", "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"}))
    assert any(f["kind"] == "incomplete_log" for f in forensics.audit([interrupted])["findings"])

    # 3. Deterministic scorer selection independent of dict key order; explicit --scorer never leaks top-level score
    run_ab = {"model": "m1", "rows": [{"id": f"q{i}", "target": "A", "scores": {"a": {"value": 1}, "b": {"value": 0}}, "reply": "A", "finish_reason": "stop"} for i in range(10)]}
    run_ba = {"model": "m2", "rows": [{"id": f"q{i}", "target": "A", "scores": {"b": {"value": 0}, "a": {"value": 1}}, "reply": "A", "finish_reason": "stop"} for i in range(10)]}
    cmp_ab = forensics.audit([run_ab, run_ba], compare=True)["compare"]["mcnemar"][0]
    assert cmp_ab["delta"] == pytest.approx(0.0) and cmp_ab["significant"] is False
    mix_sc = [{"id": f"q{i}", "target": "A", "score": 0, "reply": "A", "finish_reason": "stop", **({"scores": {"s": {"value": 1}}} if i == 0 else {})} for i in range(10)]
    assert forensics.audit([mix_sc], scorer="s")["runs"][0]["truncation"]["overall_acc"] == pytest.approx(1.0)

    # 4. Contradictory finish_reason, sample limit token, unclosed <thinking>, totally unusable 2-row run,
    #    12-class discrete collapse, constant categorical/continuous, per-sample caps, org mismatch, pinned snapshot mismatch
    contra = [{"id": f"c{i}", "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop",
               "output": {"choices": [{"stop_reason": "FinishReason.MAX_TOKENS"}]}} for i in range(10)]
    assert any(f["kind"] == "silent_truncation" for f in forensics.audit([contra])["findings"])
    lim_tok = [{"id": f"l{i}", "target": "A", "answer": "A", "score": 0.0, "reply": "<thinking>cut", "finish_reason": "stop", "limit": {"type": "token"}} for i in range(10)]
    assert any(f["kind"] == "silent_truncation" for f in forensics.audit([lim_tok])["findings"])
    unusable2 = [{"id": "0", "target": "A", "answer": None, "score": 0, "reply": "", "error": "timeout"},
                 {"id": "1", "target": "B", "answer": None, "score": 0, "reply": ""}]
    assert forensics.audit([unusable2])["passed"] is False

    cls12 = [{"id": f"i{i}", "target": str(i % 12), "answer": str(i % 12 or 1), "score": int(i % 12 != 0), "reply": "x", "finish_reason": "stop"} for i in range(60)]
    assert any(f["kind"] == "dead_class_collapse" for f in forensics.audit([cls12])["findings"])
    const16 = [{"id": f"k{i}", "target": "A" if i < 16 else "B", "answer": "A", "score": int(i < 16), "reply": "A", "finish_reason": "stop"} for i in range(20)]
    assert any(f["kind"] == "constant_prediction" for f in forensics.audit([const16])["findings"])

    assert forensics._models_match("org-a/foo", "org-b/foo") is False
    assert forensics._models_match("gpt-4o-2024-08-06", "gpt-4o-2024-05-13") is False
    assert forensics._models_match("bedrock/us.anthropic.claude-3-5-sonnet-20241022-v2:0", "claude-3-5-sonnet-20241022") is True
    assert forensics._models_match("openrouter/qwen/qwen3-8b:free", "qwen3-8b") is True

    # Per-sample cap exhaustion & heterogeneous cap (no 1000% false alarm!)
    tight_sample = {"model": "m", "actual_model": "m", "max_tokens": 8192, "rows": [
        {"id": f"s{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B", "score": 1.0,
         "reply": "ok", "finish_reason": "stop", "max_tokens": 100, "output_tokens": 100} for i in range(10)
    ]}
    assert any(f["kind"] == "token_cap_risk" for f in forensics.audit([tight_sample])["findings"])
    het_clean = {"model": "m", "actual_model": "m", "rows": [
        {"id": f"h{i}", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B", "score": 1.0,
         "reply": "ok", "finish_reason": "stop", "max_tokens": 10 if i == 0 else 1000, "output_tokens": 1 if i == 0 else 100} for i in range(10)
    ]}
    assert not any(f["kind"] == "token_cap_risk" for f in forensics.audit([het_clean])["findings"])

    # 5. Reused IDs across families don't hide collapse; duplicate log copies don't fake 3-model consensus;
    #    multi-target alternating ["A", "B"] doesn't false-fire choice_slot_bias; unused PNG attachment doesn't hide JPEG
    reused_fam = (
        [{"id": f"q{i}", "family": "f1", "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B", "score": 1.0, "reply": "ok", "finish_reason": "stop"} for i in range(20)]
        + [{"id": f"q{i}", "family": "f2", "target": "A" if i % 2 == 0 else "B", "answer": "A", "score": int(i % 2 == 0), "reply": "A", "finish_reason": "stop"} for i in range(20)]
    )
    assert any(f["kind"] == "dead_class_collapse" and f.get("family") == "f2" for f in forensics.audit([reused_fam])["findings"])

    one_err = {"model": "m", "rows": [{"id": "q0", "target": "A", "answer": "Z", "score": 0.0, "reply": "Z", "finish_reason": "stop"}]}
    assert forensics.audit([one_err, one_err, one_err])["suspect_targets"] == []

    alt_mt = [{"id": f"m{i}", "target": "A" if i % 2 == 0 else ["A", "B"], "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"} for i in range(20)]
    assert not any(f["kind"] == "choice_slot_bias" for f in forensics.audit([alt_mt])["findings"])

    unused_png = [{"id": "0", "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop",
                   "image_path": "a.png", "image": "data:image/jpeg;base64,x", "attachments": {"unused": "data:image/png;base64,x"}}]
    assert any(f["kind"] == "lossy_image_input" for f in forensics.audit([unused_png])["findings"])

    # 6. Counterfactual mutual core/variant direction, 1-core + 2-flip groups, unscored invariant retention=None,
    #    unrounded delta threshold, universal agreement <= 1.0, target-mismatched McNemar excluded, and recovery fixes!
    mut_cf = [
        {"id": str(i), "pair_id": str(i ^ 1), "split": "core" if i % 2 == 0 else "variant",
         "target": str(i // 2), "answer": str(i // 2), "score": int(i % 2 == 0), "reply": "x", "finish_reason": "stop"}
        for i in range(12)
    ]
    r_mcf = forensics.audit([mut_cf], compare=True)
    assert r_mcf["compare"]["counterfactuals"]["model"]["delta"] == pytest.approx(-1.0)
    assert any(f["kind"] == "counterfactual_regression" for f in r_mcf["findings"])

    grp3 = [
        {"id": f"g{i}", "pair_id": f"p{i // 3}", "split": "core" if i % 3 == 0 else "flip",
         "target": str(i // 3), "answer": str(i // 3), "score": int(i % 3 == 0), "reply": "x", "finish_reason": "stop"}
        for i in range(18)
    ]
    r_g3 = forensics.audit([grp3], compare=True)
    assert r_g3["compare"]["counterfactuals"]["model"]["n_paired"] == 12
    assert any(f["kind"] == "counterfactual_regression" for f in r_g3["findings"])

    # Unrounded threshold: delta=-0.14996 must NOT falsely trigger delta <= -0.15!
    near_thr = [
        {"id": f"c{i}", "split": "core", "target": "A", "answer": "A", "score": 1.0, "reply": "A", "finish_reason": "stop"} for i in range(6)
    ] + [
        {"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": "A", "answer": "A", "score": 0.85004, "reply": "A", "finish_reason": "stop"} for i in range(6)
    ]
    assert not any(f["kind"] == "counterfactual_regression" for f in forensics.audit([near_thr], compare=True)["findings"])

    # Recovery: Final answer: \boxed{42}., (B), 1,000 recovered; .5 != 5, 2**53+1 != 2**53, wrong answer rejected,
    #           later bare JSON overrides earlier fenced draft, partial-credit 0.75 recovers 0.25 (not 1.0), deep brace no RecursionError!
    rec_good = [
        {"id": "ok", "target": "42", "answer": "42", "score": 1.0, "reply": "42", "finish_reason": "stop"},
        {"id": "box_dot", "target": "42", "answer": None, "score": 0.0, "reply": r"Final answer: \boxed{42}.", "finish_reason": "stop"},
        {"id": "paren_b", "target": "B", "answer": None, "score": 0.0, "reply": "Answer: (B)", "finish_reason": "stop"},
        {"id": "comma_num", "target": "1000", "answer": None, "score": 0.0, "reply": "Answer: 1,000", "finish_reason": "stop"},
        {"id": "partial_75", "target": "42", "answer": None, "score": 0.75, "reply": "Answer: 42", "finish_reason": "stop"},
    ]
    fp_g = forensics.audit([rec_good], compare=True)["compare"]["format_penalties"]["model"]
    assert {x["id"] for x in fp_g["format_penalties"]} == {"box_dot", "paren_b", "comma_num", "partial_75"}
    assert fp_g["parser_score_loss"] == pytest.approx(3.25 / 5, rel=1e-3)

    rec_bad = [
        {"id": "ok", "target": "5", "answer": "5", "score": 1.0, "reply": "5", "finish_reason": "stop"},
        {"id": "dot5", "target": "5", "answer": None, "score": 0.0, "reply": "Answer: .5", "finish_reason": "stop"},
        {"id": "big_int", "target": "9007199254740992", "answer": None, "score": 0.0, "reply": "Answer: 9007199254740993", "finish_reason": "stop"},
        {"id": "wrong_ans", "target": "42", "answer": None, "score": 0.0, "reply": "A common wrong answer is 42\nSo I conclude it is 43.", "finish_reason": "stop"},
        {"id": "draft_json", "target": '{"x": 1}', "answer": None, "score": 0.0, "reply": '```json\n{"x": 1}\n```\nFinal: {"x": 99}', "finish_reason": "stop"},
        {"id": "deep_json", "target": '{"a": 1}', "answer": None, "score": 0.0, "reply": '{"a":' * 5000, "finish_reason": "stop"},
    ]
    assert forensics.audit([rec_bad], compare=True)["compare"]["format_penalties"]["model"]["format_penalties"] == []

    # Crash guards: Kaggle non-list conversations, 10**400 score, 1e308 tokens/scores JSON serializable!
    kb_bad = {"taskVersion": {"name": "t"}, "conversations": 1, "state": "BENCHMARK_TASK_RUN_STATE_COMPLETED"}
    assert forensics.audit([kb_bad])["passed"] is False
    big_json = forensics.audit([[{"id": f"b{i}", "target": "A", "answer": "A", "score": 1e308, "output_tokens": 1e308, "reply": "A", "finish_reason": "stop", **({"error": "e"} if i < 2 else {})} for i in range(6)]])
    json.dumps(big_json, allow_nan=False)
    assert forensics.audit([[{"id": "0", "score": 10**400, "reply": "x", "finish_reason": "stop"}]])["passed"] is False


def test_forensics_and_compare_pass3_convergence_regressions(tmp_path):
    # 1. Fingerprint sorting with None answer/family no crash; suspect_targets scoped by (id, family, split)
    r_fp = forensics.audit([[{"score": 1, "answer": "a"}, {"score": 0}], [{"score": 1, "answer": "a"}]])
    assert r_fp["passed"] is True
    fam_dup = [[{"id": "1", "family": f, "answer": "b", "target": "a", "score": 0, "reply": "b", "finish_reason": "stop"} for f in "xyz"],
               [{"id": "2", "score": 1, "answer": "a", "reply": "a", "finish_reason": "stop"}]]
    assert forensics.audit(fam_dup)["suspect_targets"] == []

    # 2. error=False / header error="" / score-only exports / multi-target partial match / plain numeric scores / U+2028 JSONL
    clean20 = [{"id": str(i), "target": "A" if i % 2 == 0 else "B", "answer": "A" if i % 2 == 0 else "B",
                "score": 1, "reply": "ok", "finish_reason": "stop", "error": False} for i in range(20)]
    assert forensics.audit([{"error": "", "samples": clean20}])["passed"] is True
    score_only = [{"id": str(i), "target": "A", "score": 1 if i < 18 else 0} for i in range(20)]
    assert not any(f["kind"] == "empty_replies" for f in forensics.audit([score_only])["findings"])
    mt_part = [{"id": str(i), "target": ["A", "B"], "answer": "A, B" if i < 18 else "A",
                "score": 1 if i < 18 else 0, "reply": "ok", "finish_reason": "stop"} for i in range(20)]
    assert not any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([mt_part])["findings"])
    plain_sc = [{"id": str(i), "target": "A", "answer": "A", "scores": {"acc": 1.0}, "reply": "A", "finish_reason": "stop"} for i in range(10)]
    assert not any(f["kind"] == "unscored_log" for f in forensics.audit([plain_sc])["findings"])
    u2028_p = tmp_path / "u2028.jsonl"
    u2028_p.write_text('{"id": "0", "target": "A", "answer": "A", "score": 1, "reply": "a\u2028b", "finish_reason": "stop"}\n', encoding="utf-8")
    assert forensics.audit([u2028_p])["passed"] is True

    # 3. Incomplete counts override status="success"; NOT_COMPLETED; empty subruns leaf; 8-digit Kaggle IDs; multi-model zip; time limit
    inc = {"status": "success", "results": {"total_samples": 2, "completed_samples": 1}, "samples": [{"score": 1, "answer": "a"}]}
    assert any(f["kind"] == "incomplete_log" for f in forensics.audit([inc])["findings"])
    not_comp = {"taskVersion": {}, "state": "NOT_COMPLETED", "results": [{"booleanResult": True}],
                "conversations": [{"requests": [{"contents": [{"role": "MODEL", "parts": [{"text": "x"}]}]}]}]}
    assert forensics.audit([not_comp])["passed"] is False
    empty_sub_leaf = {"taskVersion": {}, "state": "COMPLETED", "subruns": [], "results": [{"booleanResult": True}],
                      "conversations": [{"requests": [{"contents": [{"role": "MODEL", "parts": [{"text": "x"}]}]}]}]}
    assert forensics.audit([empty_sub_leaf])["passed"] is True
    kb_8dig = [
        {"taskVersion": {}, "state": "COMPLETED", "results": [{"booleanResult": True}],
         "conversations": [{"id": "q-00000001", "requests": [{"contents": [{"role": "MODEL", "parts": [{"text": "x"}]}]}]}]},
        {"taskVersion": {}, "state": "COMPLETED", "results": [{"booleanResult": False}],
         "conversations": [{"id": "q-00000002", "requests": [{"contents": [{"role": "MODEL", "parts": [{"text": "y"}]}]}]}]},
    ]
    assert len(forensics._collapse_epochs(forensics.load_log(kb_8dig)["rows"])) == 2
    mm_zip = tmp_path / "two_models.zip"
    with zipfile.ZipFile(mm_zip, "w") as zf:
        zf.writestr("a.run.json", json.dumps({"taskVersion": {}, "modelVersion": {"slug": "openai/gpt-4o"}, "state": "COMPLETED",
                                              "results": [{"booleanResult": True}], "conversations": [{"id": "c1", "requests": [{"contents": [{"role": "MODEL", "parts": [{"text": "x"}]}]}]}]}))
        zf.writestr("b.run.json", json.dumps({"taskVersion": {}, "modelVersion": {"slug": "anthropic/claude-x"}, "state": "COMPLETED",
                                              "results": [{"booleanResult": False}], "conversations": [{"id": "c1", "requests": [{"contents": [{"role": "MODEL", "parts": [{"text": "y"}]}]}]}]}))
    assert any(f["kind"] == "model_mismatch" for f in forensics.audit([mm_zip])["findings"])
    t_lim = [{"id": str(i), "target": "ABCD"[i % 4], "answer": "ABCD"[i % 4], "score": 1 if i < 12 else 0,
              "reply": "x", "finish_reason": "stop", **({"limit": {"type": "time", "limit": 60}} if i >= 12 else {})} for i in range(20)]
    assert any(f["kind"] == "silent_truncation" for f in forensics.audit([t_lim])["findings"])

    # 4. Exact means (1*49 == 1.0, 1*19+0 == 0.95 -> 5pp truncation hit), exact 2**53 MAE/scalar_eq, repeated-ID unusable, scored errors hiding unscored
    assert forensics._mean([1.0] * 49) == 1.0
    gap5 = [{"score": 1, "answer": "a", "reply": "a", "finish_reason": "stop"} for _ in range(19)] + [{"score": 0, "finish_reason": "length", "reply": "cut"}]
    assert any(f["kind"] == "silent_truncation" for f in forensics.audit([gap5])["findings"])
    assert forensics.audit([[{"score": 0, "target": 2**53, "answer": 2**53 + 1}]])["runs"][0]["truncation"]["mae"] == pytest.approx(1.0)
    assert not any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([[{"score": 0, "answer": str(2**53 + 1), "target": f"{2**53}.0"}]])["findings"])
    assert forensics.audit([[{"id": "1", "error": "x"}, {"id": "1", "finish_reason": "length", "score": 0}]])["passed"] is False
    assert any(f["kind"] == "unscored_log" for f in forensics.audit([[{"id": "1", "score": 1, "answer": "a", "error": "x"}, {"id": "2", "answer": "b", "finish_reason": "stop"}]])["findings"])

    # 5. Model matching (global., claude-sonnet-4-0 alias, v1:0 vs v2:0, mixed snapshots), per-sample cap < header cap, multi-turn peak vs sum
    assert forensics._models_match("anthropic/bedrock/global.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5-20250929") is True
    assert forensics._models_match("anthropic/claude-sonnet-4-0", "claude-sonnet-4-20250514") is True
    assert forensics._models_match("m-v1:0", "m-v2:0") is False
    mixed_snaps = [{"actual_model": "m-2025-01-01", "score": 1, "answer": "a"}, {"actual_model": "m-2026-01-01", "score": 1, "answer": "a"}]
    assert any(f["kind"] == "model_mismatch" for f in forensics.audit([mixed_snaps])["findings"])
    tight_reas = {"max_tokens": 8192, "samples": [{"max_tokens": 100, "output_tokens": 10, "thinking_trace": "x", "answer": "a", "score": 1}]}
    assert any(f["kind"] == "token_cap_risk" for f in forensics.audit([tight_reas])["findings"])
    mt_req = {"metrics": {"outputTokens": 2300}, "contents": [{"role": "MODEL", "parts": [{"text": "x"}]}]}
    mt_kb = [{"taskVersion": {}, "state": "COMPLETED", "maxTokens": 5000, "results": [{"booleanResult": True}],
              "conversations": [{"requests": [mt_req, mt_req]}]} for _ in range(5)]
    assert not any(f["kind"] == "token_cap_risk" for f in forensics.audit([mt_kb])["findings"])

    # 6. Compare: 15pp counterfactual hit, 1-core-to-6-flips NOT falsely significant, unpaired flips unchecked, bool/multi-target carryover,
    #    reordered targets, differing-target universal exclusion, superseded answer & int year JSON recovery, extreme 1e308 formatting/JSON!
    cf40 = [{"id": f"{i}{x}", "pair_id": str(i), "split": x, "answer": "a", "score": int(x == "core" or i >= 6)}
            for i in range(40) for x in ("core", "flip")]
    assert any(f["kind"] == "counterfactual_regression" for f in forensics.audit([cf40], compare=True)["findings"])
    one_core_6 = [{"id": "a", "score": 1, "answer": "x"}] + [{"id": str(i), "counterfactual_of": "a", "score": 0, "answer": "x"} for i in range(6)]
    assert not any(f["kind"] == "counterfactual_regression" for f in forensics.audit([one_core_6], compare=True)["findings"])
    unpaired = [{"id": f"f{i}", "split": "flip", "counterfactual_of": f"missing{i}", "score": 0, "answer": "x"} for i in range(10)]
    assert any("matched 0 core" in u for u in forensics.audit([unpaired], compare=True)["unchecked"])
    bool_co = [{"id": f"c{i}", "pair_id": f"p{i}", "split": "core", "target": True, "answer": True, "score": 1} for i in range(5)] + [
        {"id": f"f{i}", "pair_id": f"p{i}", "split": "flip", "target": False, "answer": True, "score": 0} for i in range(5)
    ]
    assert forensics.audit([bool_co], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 5
    mt_co = [{"id": f"c{i}", "pair_id": f"p{i}", "split": "core", "target": ["0", f"x{i}"], "answer": "0", "score": 1} for i in range(5)] + [
        {"id": f"f{i}", "pair_id": f"p{i}", "split": "flip", "target": ["50", f"y{i}"], "answer": "0", "score": 0} for i in range(5)
    ]
    assert forensics.audit([mt_co], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 5
    assert len(forensics.audit([[{"id": "1", "target": ["a", "b"], "answer": "a", "score": 1}],
                                [{"id": "1", "target": ["b", "a"], "answer": "a", "score": 1}]], compare=True)["compare"]["mcnemar"]) == 1
    assert forensics.audit([[{"id": "1", "answer": "c", "target": "a", "score": 0}],
                            [{"id": "1", "answer": "c", "target": "b", "score": 0}]], compare=True)["compare"]["universal_failures"] == []
    assert forensics.audit([[{"id": "1", "score": 0, "target": 42, "reply": "Answer: 42. Final answer: 7"}]], compare=True)["compare"]["format_penalties"]["model"]["format_penalties"] == []
    assert forensics.audit([[{"id": "1", "score": 0, "target": '{"year": 1950}', "answer": None, "reply": '{"year": 2020}'}]], compare=True)["compare"]["format_penalties"]["model"]["format_penalties"] == []
    ext_cmp = forensics.audit([[{"id": "1", "score": 1e308}], [{"id": "1", "score": -1e308}]], compare=True)
    assert "overflow" in forensics.format_report(ext_cmp)
    neg_rec = forensics.audit([[{"score": -1e308, "reply": "a", "target": "a"}, {"score": -1e308, "reply": "a", "target": "a"}]], compare=True)
    json.dumps(neg_rec, allow_nan=False)


def test_forensics_and_compare_pass4_convergence_regressions(tmp_path):
    # 1. Float 0.1 == string target "0.1", dict == dict, 1000000000000000.1 MAE==0, and 1e-999999999 instant (no hang!)
    assert any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([[{"target": 0.1, "answer": 0.1, "score": 0}]])["findings"])
    assert any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([[{"target": {"a": 1}, "answer": {"a": 1}, "score": 0}]])["findings"])
    assert forensics.audit([[{"target": 1000000000000000.1, "answer": 1000000000000000.1, "score": 1}]])["runs"][0]["truncation"]["mae"] == 0.0
    assert forensics.audit([[{"target": "1", "answer": "1e-999999999", "score": 0}]])["runs"][0]["truncation"]["mae"] == pytest.approx(1.0)

    # 2. Failed Kaggle empty-subruns leaf preserved; malformed list slug in zip handled; -latest alias & mixed v1:0/v2:0 & header vs sample actual_model
    kb_fail_leaf = {"taskVersion": {}, "subruns": [
        {"taskVersion": {}, "state": "FAILED", "subruns": []},
        {"taskVersion": {}, "state": "COMPLETED", "results": [{"booleanResult": True}]},
    ]}
    assert forensics.audit([kb_fail_leaf])["runs"][0]["truncation"]["errors"] == 1
    bad_slug_zip = tmp_path / "bad_slug.zip"
    with zipfile.ZipFile(bad_slug_zip, "w") as zf:
        zf.writestr("x.run.json", json.dumps({"taskVersion": {}, "modelVersion": {"slug": ["m"]}, "state": "COMPLETED", "results": [{"booleanResult": True}]}))
    assert forensics.audit([bad_slug_zip])["passed"] is True
    assert forensics._models_match("anthropic/claude-3-5-sonnet-latest", "claude-3-5-sonnet-20241022") is True
    assert any(f["kind"] == "model_mismatch" for f in forensics.audit([[{"score": 1, "actual_model": "m-v1:0"}, {"score": 1, "actual_model": "m-v2:0"}]])["findings"])
    assert any(f["kind"] == "model_mismatch" for f in forensics.audit([{"actual_model": "a", "samples": [{"score": 1, "actual_model": "b"}]}])["findings"])

    # 3. Alternative target [1,2] exact-zero caught; PNG in both input & messages not double-counted; reasoning-only not credited;
    #    numeric reply 0 not blank; colon in scorer name works; 0/1 labels don't trigger mae_medae_divergence; 0.95 score not 0%-recall; 1 == 1.0
    assert any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([[{"target": [1, 2], "answer": 1, "score": 0}]])["findings"])
    dup_png = [{"id": f"p{i}", "metadata": {"image_paths": ["a.png", "b.png"]},
                "input": [{"role": "user", "content": [{"type": "image", "image": "data:image/png;base64,x"}, {"type": "image", "image": "data:image/jpeg;base64,y"}]}],
                "messages": [{"role": "user", "content": [{"type": "image", "image": "data:image/png;base64,x"}, {"type": "image", "image": "data:image/jpeg;base64,y"}]}],
                "target": "A", "answer": "A", "score": 1, "reply": "A", "finish_reason": "stop"} for i in range(3)]
    assert any(f["kind"] == "lossy_image_input" for f in forensics.audit([dup_png])["findings"])
    reas_only = [{"target": 1, "score": 0, "output": {"completion": "", "choices": [{"message": {"content": [{"type": "reasoning", "reasoning": "1"}]}}]}}]
    assert forensics.audit([reas_only], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    assert forensics.audit([[{"reply": 0, "score": 0}]])["runs"][0]["truncation"]["empty_replies"] == 0
    colon_sc = [{"id": f"c{i}", "target": "A", "answer": "A", "scores": {"judge:accuracy": {"value": 1}}, "reply": "A", "finish_reason": "stop"} for i in range(5)]
    assert forensics.audit([colon_sc], scorer="judge:accuracy")["runs"][0]["truncation"]["overall_acc"] == pytest.approx(1.0)
    bin_mae = [{"id": f"b{i}", "target": 1 if i < 20 else 0, "answer": (0 if i == 0 else (1 if i < 20 else 0)), "score": 0 if i == 0 else 1, "reply": "x", "finish_reason": "stop"} for i in range(100)]
    assert not any(f["kind"] == "mae_medae_divergence" for f in forensics.audit([bin_mae])["findings"])
    soft_rec = [{"id": f"s{i}", "target": "yes" if i % 2 == 0 else "no", "answer": f"text {i}", "score": 0.95, "reply": "ok", "finish_reason": "stop"} for i in range(12)]
    assert not any(f["kind"] == "dead_class_collapse" for f in forensics.audit([soft_rec])["findings"])
    int_flt = [{"id": f"f{i}", "target": i % 2, "answer": float(1 - (i % 2)) if i < 30 else float(i % 2), "score": 0 if i < 30 else 1, "reply": "x", "finish_reason": "stop"} for i in range(100)]
    assert not any(f["kind"] == "choice_slot_bias" for f in forensics.audit([int_flt])["findings"])

    # 4. Exact 10pp bias floor; unrelated sample max_tokens doesn't blame reasoning sample; gap overflow guard;
    #    incompatible gold targets excluded in suspect_targets; full-precision median consensus
    bias_10 = [{"target": "A" if i < 500 else "B", "answer": "A" if i < 600 else "B", "score": int(i < 500 or i >= 600), "reply": "x", "finish_reason": "stop"} for i in range(1000)]
    assert any(f["kind"] == "choice_slot_bias" for f in forensics.audit([bias_10])["findings"])
    iso_cap = [{"score": 1, "max_tokens": 100, "output_tokens": 1}, {"score": 1, "max_tokens": 8000, "reasoning_tokens": 1, "output_tokens": 1}]
    assert not any(f["kind"] == "token_cap_risk" for f in forensics.audit([iso_cap])["findings"])
    ov_gap = [{"score": 1.7e308}] + [{"score": -1.7e308, "finish_reason": "length"}] * 2
    assert any(f["kind"] == "silent_truncation" for f in forensics.audit([ov_gap])["findings"])
    diff_gold = [{"model": str(i), "samples": [{"id": "1", "target": i, "answer": 4, "score": 0}]} for i in range(3)]
    assert forensics.audit(diff_gold)["suspect_targets"] == []
    hi_med = [{"model": str(i), "samples": [{"id": "1", "target": 1234570, "answer": 1234566 if i != 1 else 1234565, "score": 0}]} for i in range(3)]
    assert forensics.audit(hi_med)["suspect_targets"][0]["consensus_answer"] == "~1234566"

    # 5. Compare: directed_flip overrides split="test", same-ID core/flip & cross-family flip dedup, exact sign_test on 1e-10,
    #    regression direction check (improvement never triggers regression), universal agreement strictly within scored models,
    #    The final answer is: / **Answer**: recovered, retracted answers NOT recovered, epoch target conflict excluded!
    dir_test = [{"id": f"c{i}", "target": "1", "answer": "1", "score": 1} for i in range(10)] + [
        {"id": f"f{i}", "counterfactual_of": f"c{i}", "split": "test", "target": "2", "answer": "1", "score": 0} for i in range(10)
    ]
    assert any(f["kind"] == "counterfactual_regression" for f in forensics.audit([dir_test], compare=True)["findings"])
    same_id_cf = [{"id": "x", "split": "core", "target": 1, "answer": 1, "score": 1},
                  {"id": "x", "split": "flip", "counterfactual_of": "x", "target": 2, "answer": 1, "score": 0}]
    assert forensics.audit([same_id_cf], compare=True)["compare"]["counterfactuals"]["model"]["n_paired"] == 1
    fam_cf = [{"id": "a", "score": 1}, {"id": "b", "family": "x", "counterfactual_of": "a", "score": 0},
              {"id": "b", "family": "y", "counterfactual_of": "a", "score": 1}]
    assert forensics.audit([fam_cf], compare=True)["compare"]["counterfactuals"]["model"]["n_paired"] == 2
    tiny_diff = forensics.audit([[{"id": str(i), "score": 0} for i in range(6)], [{"id": str(i), "score": 1e-10} for i in range(6)]], compare=True)
    assert tiny_diff["compare"]["mcnemar"][0]["significant"] is True and tiny_diff["compare"]["universal_failures"] == []
    opp_dir = ([{"id": str(i), "score": 0} for i in range(8)]
               + [{"id": str(i + 10), "score": 0.01, "counterfactual_of": str(i)} for i in range(8)]
               + [{"id": "8", "score": 1}] + [{"id": str(i + 20), "score": 0, "counterfactual_of": "8"} for i in range(2)])
    assert not any(f["kind"] == "counterfactual_regression" for f in forensics.audit([opp_dir], compare=True)["findings"])
    uni_sc = [{"model": str(i), "samples": [{"id": "1", "target": 1, "answer": 5 if i == 0 else 4, "score": 0 if i < 2 else None}]} for i in range(5)]
    assert forensics.audit(uni_sc, compare=True)["compare"]["universal_failures"][0]["agreement_rate"] == pytest.approx(0.5)
    fmt_ok = [{"id": "a", "target": "42", "answer": None, "score": 0, "reply": "The final answer is: 42"},
              {"id": "b", "target": "42", "answer": None, "score": 0, "reply": "**Answer**: 42"}]
    assert forensics.audit([fmt_ok], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 2
    fmt_ret = [{"id": "a", "target": "1", "answer": None, "score": 0, "reply": "Answer: 1\nFinal answer is not 1. It is 2."},
               {"id": "b", "target": "42", "answer": None, "score": 0, "reply": "The answer is 42. Actually no, it is 43."}]
    assert forensics.audit([fmt_ret], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    ep_conf = [[{"id": "1", "target": 1, "score": 1}, {"id": "1", "target": 2, "score": 0}], [{"id": "1", "target": 1, "score": 1}]]
    assert forensics.audit(ep_conf, compare=True)["compare"]["mcnemar"] == []


def test_forensics_and_compare_pass5_convergence_regressions(tmp_path):
    # 1. Invalid header.json (null), Kaggle parent errorMessage with subruns, Kaggle subruns in JSONL/array,
    #    nested output.finish_reason, conflicting single-run targets, completed status aliases ("ok"/"done"/null), non-finite status JSON safe!
    bad_hdr = tmp_path / "null_hdr.eval"
    with zipfile.ZipFile(bad_hdr, "w") as zf:
        zf.writestr("header.json", "null")
        zf.writestr("samples/1.json", '{"score": 1}')
    assert forensics.audit([bad_hdr])["passed"] is False

    kb_par_err = {"taskVersion": {}, "state": "COMPLETED", "errorMessage": "failure",
                  "subruns": [{"taskVersion": {}, "state": "COMPLETED", "results": [{"booleanResult": True}]}]}
    assert forensics.audit([kb_par_err])["passed"] is False

    kb_arr = [{"taskVersion": {}, "state": "COMPLETED", "conversations": [], "subruns": [
        {"taskVersion": {}, "state": "ERRORED", "conversations": []},
        {"taskVersion": {}, "state": "ERRORED", "conversations": []},
        {"taskVersion": {}, "state": "COMPLETED", "results": [{"booleanResult": True}]},
    ]}]
    assert any(f["kind"] == "sample_errors" for f in forensics.audit([kb_arr])["findings"])

    assert forensics.audit([[{"score": 1, "output": {"finish_reason": "length", "completion": "x"}}]])["runs"][0]["truncation"]["truncated"] == 1
    assert any(f["kind"] == "conflicting_targets" for f in forensics.audit([[{"id": "1", "score": 1, "target": 1, "answer": 1}, {"id": "1", "score": 1, "target": 2, "answer": 2}]])["findings"])
    for st in ("ok", "done", "complete", "finished", None):
        assert forensics.audit([{"status": st, "samples": [{"id": str(i), "score": 1, "answer": "a", "finish_reason": "stop", "reply": "a"} for i in range(5)]}])["passed"] is True
    json.dumps(forensics.audit([{"status": float("inf"), "samples": [{"score": 1}]}]), allow_nan=False)

    # 2. Exact MAE/MedAE without overflow on 1e308, exact int score 2**53+1 vs 2**53, exact paired delta (1e16 vs 1e16+0.5), nonzero 1e-326 != 0
    tr_big = forensics.audit([[{"score": 0, "target": -1e308, "answer": 1e308}, {"score": 1, "target": 0, "answer": 0}]])["runs"][0]["truncation"]
    assert tr_big["mae"] == pytest.approx(1e308) and tr_big["medae"] == pytest.approx(1e308)
    assert forensics.audit([[{"score": 0, "target": 0, "answer": 1e308}, {"score": 0, "target": 0, "answer": 1e308}]])["runs"][0]["truncation"]["medae"] == pytest.approx(1e308)
    m_int = forensics.audit([[{"id": "1", "score": 2**53 + 1}], [{"id": "1", "score": 2**53}]], compare=True)["compare"]["mcnemar"][0]
    assert m_int["delta"] == pytest.approx(1.0) and m_int["a_only"] == 1
    m_pair = forensics.audit([[{"id": "0", "score": 10**16}, {"id": "1", "score": 1}], [{"id": "0", "score": 10**16}, {"id": "1", "score": 0}]], compare=True)["compare"]["mcnemar"][0]
    assert m_pair["delta"] == pytest.approx(0.5)
    assert not any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([[{"score": 0, "target": 0, "answer": "1e-326"}]])["findings"])

    # 3. Clean pinned-model + alias error row no false model_mismatch; p95 token_cap_risk matches its own sample's cap;
    #    repeated runs of same named model don't fake 3 votes; ".5" != "5"; {"x": 5} == {"x": 5.0}; deep nested metadata/dicts no RecursionError
    pin_ok = {"model": "openai/gpt-4o", "samples": [{"id": f"i{i}", "score": 1, "answer": "a", "finish_reason": "stop", "reply": "a",
                                                     "actual_model": "openai/gpt-4o" if i == 0 else "gpt-4o-2024-08-06"} for i in range(10)]}
    assert not any(f["kind"] == "model_mismatch" for f in forensics.audit([pin_ok])["findings"])
    het_p95 = [{"score": 1, "output_tokens": 1000, "max_tokens": 10000}] + [{"score": 1, "output_tokens": 90, "max_tokens": 100}] * 4
    tcap = [f for f in forensics.audit([het_p95])["findings"] if f["kind"] == "token_cap_risk"][0]
    assert tcap["p95_output_tokens"] == 90.0 and tcap["max_tokens"] == 100
    rep_same = [{"model": "m", "samples": [{"id": "1", "score": 0, "target": 0, "answer": 1}, {"id": str(i + 2), "score": 1}]} for i in range(3)]
    assert forensics.audit(rep_same)["suspect_targets"] == []
    dot5 = [{"model": f"m{i}", "samples": [{"id": "1", "target": "5", "answer": ".5", "score": 0}] + [{"id": f"ok{j}", "target": str(j), "answer": str(j), "score": 1} for j in range(5)]} for i in range(3)]
    assert len(forensics.audit(dot5)["suspect_targets"]) == 1
    json_eq = [{"model": f"m{i}", "samples": [{"id": "1", "target": {"x": 7}, "answer": {"x": 5 if i < 2 else 5.0}, "score": 0}] + [{"id": f"ok{j}", "target": str(j), "answer": str(j), "score": 1} for j in range(5)]} for i in range(4)]
    assert forensics.audit(json_eq)["suspect_targets"][0]["agreeing_models"] == 4
    deep_d = 1
    for _ in range(500):
        deep_d = {"x": deep_d}
    assert any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([[{"score": 0, "answer": deep_d, "target": deep_d}]])["findings"])
    deep_l = 1
    for _ in range(900):
        deep_l = [deep_l]
    assert forensics.audit([[{"id": "1", "score": 1, "metadata": {"image": deep_l}}]])["passed"] is True

    # 4. Compare: numeric cluster agreement in universal_failures matches suspect_targets; retracted \boxed{} rejected;
    #    two missing-core flips never fabricated as a pair; unmatched flips still reported when 1 pair matches!
    num_cl = [{"model": str(i), "samples": [{"id": "1", "score": 0, "target": 0, "answer": 100 + i}]} for i in range(3)]
    u_cl = forensics.audit(num_cl, compare=True)["compare"]["universal_failures"][0]
    assert u_cl["agreeing_models"] == 3 and u_cl["agreement_rate"] == pytest.approx(1.0)
    assert forensics.audit([[{"score": 0, "target": 1, "reply": r"\boxed{1}. Actually, I choose 2."}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    two_flips = [{"id": str(2 * i + j), "split": "flip", "counterfactual_of": f"missing{i}", "score": 1 - j} for i in range(6) for j in range(2)]
    assert forensics.audit([two_flips], compare=True)["compare"]["counterfactuals"] == {}
    mix_unm = [{"id": "c0", "score": 1}, {"id": "f0", "pair_id": "c0", "score": 1}] + [{"id": f"f{i}", "pair_id": f"missing{i}", "score": 0} for i in range(1, 10)]
    assert any("9 row(s) carried pair_id/flip metadata" in u for u in forensics.audit([mix_unm], compare=True)["unchecked"])


def test_forensics_pass6_convergence_regressions(tmp_path):
    # 1. Duplicate ZIP entries fail closed and preserve failed sample; malformed Kaggle subruns & deep subruns raise SystemExit;
    #    per-row requested_model contradicting run header triggers model_mismatch; finish_reason="error" counted as error;
    #    missing selected scorer never falls back to unrelated standalone score.
    dup_zip = tmp_path / "dup.eval"
    with zipfile.ZipFile(dup_zip, "w") as zf:
        zf.writestr("header.json", json.dumps({"status": "success", "results": {"total_samples": 2, "completed_samples": 2}}))
        zf.writestr("samples/1.json", json.dumps({"id": 1, "error": "bad"}))
        zf.writestr("samples/1.json", json.dumps({"id": 1, "score": 1}))
    r_dup = forensics.audit([dup_zip])
    assert r_dup["passed"] is False and r_dup["runs"][0]["truncation"]["errors"] == 1

    bad_kb = {"taskVersion": {}, "subruns": [{"taskVersion": {}, "state": "COMPLETED", "results": [{"booleanResult": True}]}, None]}
    with pytest.raises(SystemExit, match="Malformed Kaggle subrun"):
        forensics.audit([bad_kb])
    deep_kb = {"taskVersion": {}, "state": "COMPLETED", "results": [{"booleanResult": True}]}
    for _ in range(120):
        deep_kb = {"taskVersion": {}, "subruns": [deep_kb]}
    with pytest.raises(SystemExit, match="maximum depth"):
        forensics.audit([deep_kb])

    r_mod = forensics.audit([{"model": "a", "rows": [{"requested_model": "b", "actual_model": "b", "score": 1}]}])
    assert r_mod["passed"] is False and any(f["kind"] == "model_mismatch" for f in r_mod["findings"])

    r_err_fr = forensics.audit([[{"score": 0, "finish_reason": "error", "reply": "partial", "answer": 1}]])
    assert r_err_fr["passed"] is False and r_err_fr["runs"][0]["truncation"]["errors"] == 1

    r_mis_sc = forensics.audit([[{"id": 1, "scores": {"a": 1}}, {"id": 2, "score": 1, "scores": {"b": 0}}]])
    assert any("missing/non-numeric scores" in u for u in r_mis_sc["unchecked"])

    # 2. Precision & exact arithmetic: stringified int scores, _canon_label exact decimal (no fake consensus on 1.00000000000000001),
    #    10**308 cost/token/nanos aggregates never raise OverflowError, exact counterfactual delta on 2**53+1 vs 2**53, unrounded mcnemar_p < 0.05
    cf_str_int = [{"id": 1, "score": "9007199254740993"}, {"id": 2, "pair_id": 1, "score": "9007199254740992"}]
    cf_s = forensics.audit([cf_str_int], compare=True)["compare"]["counterfactuals"]["model"]
    assert cf_s["delta"] == pytest.approx(-1.0) and cf_s["core_gt_flip"] == 1 and cf_s["test"] == "sign_test"

    cf_int = [{"id": 1, "score": 9007199254740993}, {"id": 2, "pair_id": 1, "score": 9007199254740992}]
    assert forensics.audit([cf_int], compare=True)["compare"]["counterfactuals"]["model"]["delta"] == pytest.approx(-1.0)
    # Unrounded mcnemar_p = 0.04999965 < 0.05 (rounds to 0.050000) still fires counterfactual_regression!
    border_rows = []
    for i in range(15626):
        border_rows.append({"id": i, "score": int(i < 7936)})
        border_rows.append({"id": 20000 + i, "pair_id": i, "score": 0 if i < 7936 else 0.01})
    r_border = forensics.audit([border_rows], compare=True)
    assert r_border["passed"] is False and any(f["kind"] == "counterfactual_regression" for f in r_border["findings"])

    near_one = [
        {"model": m, "rows": [{"id": 1, "target": 1, "answer": a, "score": 0}]}
        for m, a in zip("abc", ["1.00000000000000001", "0.99999999999999999", "1.00000000000000002"])
    ]
    assert forensics.audit(near_one)["suspect_targets"] == []

    big_cost = [{"score": 1, "cost_usd": 10**308}] * 2
    assert forensics.audit([big_cost])["passed"] is True
    big_tok = [{"score": 1, "output_tokens": 10**308, "finish_reason": "length"}] * 2
    assert forensics.audit([big_tok])["passed"] is False
    big_co = [
        {"id": "c", "split": "core", "pair_id": "g", "target": {"v": 10**308}, "answer": {"v": 10**308}, "score": 1},
        {"id": "f", "split": "flip", "pair_id": "g", "target": {"v": -10**308}, "answer": {"v": 10**308}, "score": 0},
    ]
    assert forensics.audit([big_co], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 1

    # 3. False-red elimination: row-level model dedup in suspect_targets, unkeyed suspect_targets note, duplicate run dedup in universal_failures,
    #    ambiguous-direction pairs excluded from directional regression, Kaggle multi-turn per-request peak_output_tokens,
    #    exact-match math 1 wrong answer (4x) no false mae_medae_divergence!
    row_mod_dups = [
        {"rows": [{"id": 1, "target": 1, "answer": 2, "score": 0, "requested_model": "x", "actual_model": "x"}, {"id": 10 + i, "score": 1}]}
        for i in range(3)
    ]
    assert forensics.audit(row_mod_dups)["suspect_targets"] == []
    unkeyed_multi = [[{"target": 1, "answer": 2, "score": 0}], [{"target": 1, "answer": 2, "score": 0}], [{"target": 1, "answer": 2, "score": 0}]]
    assert any("lacked item id" in u for u in forensics.audit(unkeyed_multi)["unchecked"])

    dup_univ = {"model": "x", "rows": [{"id": 1, "target": 1, "answer": 2, "score": 0}]}
    assert forensics.audit([dup_univ, dup_univ], compare=True)["compare"]["universal_failures"] == []

    amb_pairs = [{"id": 2 * i + j, "pair_id": f"g{i}", "score": 1 - j} for i in range(6) for j in range(2)]
    r_amb = forensics.audit([amb_pairs], compare=True)
    assert r_amb["passed"] is True and not any(f["kind"] == "counterfactual_regression" for f in r_amb["findings"])
    assert any("excluded from directional regression" in u for u in r_amb["unchecked"])

    kb_mt = {
        "taskVersion": {"name": "t"}, "state": "COMPLETED", "maxTokens": 4096,
        "subruns": [{
            "taskVersion": {"name": f"t{i}"}, "state": "COMPLETED", "maxTokens": 4096,
            "results": [{"booleanResult": True}],
            "conversations": [{
                "id": f"c{i}", "metrics": {"outputTokens": 4000},
                "requests": [{"metrics": {"outputTokens": 1000}, "finishReason": "STOP"} for _ in range(4)],
            }],
        } for i in range(6)],
    }
    assert not any(f["kind"] == "token_cap_risk" for f in forensics.audit([kb_mt])["findings"])

    math_1err = [{"id": f"m{i}", "target": "46", "answer": "46" if i < 9 else "230", "score": 1.0 if i < 9 else 0.0, "finish_reason": "stop", "reply": "ok"} for i in range(10)]
    assert not any(f["kind"] == "mae_medae_divergence" for f in forensics.audit([math_1err])["findings"])

    # 4. Format recovery: retracted boxed/JSON rejected, hypothetical contradiction rejected, comma/paren target & nested dict/list _val_eq match!
    assert forensics.audit([[{"score": 0, "target": 1, "reply": r"Answer: \boxed{1}. Actually, I choose 2."}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    assert forensics.audit([[{"score": 0, "target": {"x": 1}, "reply": '{"x":1} Actually, I choose 2.'}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    assert forensics.audit([[{"score": 0, "target": 5, "reply": "Suppose the answer is 5\nThat gives a contradiction, so x = 7."}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    assert forensics.audit([[{"score": 0, "target": "1,234", "reply": "Answer: 1,234"}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 1
    assert forensics.audit([[{"score": 0, "target": "(A)", "reply": "Answer: (A)"}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 1
    assert forensics.audit([[{"score": 0, "target": {"loc": {"x": 1, "y": 2}, "v": [1, 2]}, "reply": '{"loc": {"y": 2, "x": 1}, "v": [1.0, 2.0]}'}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 1

    # 5. Final audit regressions: shared numeric pair_id vs id collision, actual_model dedup vs default_model wildcard,
    #    report.per_item targets list, Vertex @date == -date snapshot, Kaggle parent ERRORED vs COMPLETED children,
    #    per-row model column detection, negated boxed/answer, multi-select partial answer, and B)/####/(B) formats.
    num_pid = [{"id": i, "pair_id": i // 2, "split": ["core", "flip"][i % 2], "score": 1 - i % 2, "target": "A", "answer": ["A", "B"][i % 2]} for i in range(12)]
    r_npid = forensics.audit([num_pid], compare=True)
    assert r_npid["compare"]["counterfactuals"]["model"]["n_paired"] == 6
    assert any(f["kind"] == "counterfactual_regression" for f in r_npid["findings"])

    same_act = [{"model": m, "rows": [{"id": 1, "target": "A", "answer": "B", "score": 0, "requested_model": m, "actual_model": "shared"}]} for m in ("m1", "m2", "m3")]
    assert forensics.audit(same_act)["suspect_targets"] == []
    def_runs = [{"model": "openai-api/local/default_model", "rows": [{"id": "0", "target": "3", "answer": "4", "score": 0, "actual_model": "default_model"}] + [{"id": str(j), "target": str(j), "answer": str(j if j != i + 1 else 99), "score": 1 if j != i + 1 else 0, "actual_model": "default_model"} for j in range(1, 10)]} for i in range(3)]
    assert len(forensics.audit(def_runs)["suspect_targets"]) == 1

    rep_mt = {"model": "a", "report": {"per_item": [{"id": i, "target": "NYC | New York City", "targets": ["NYC", "New York City"], "score": 1, "answer": "NYC"} for i in range(6)]}}
    smp_mt = {"model": "b", "samples": [{"id": i, "target": ["NYC", "New York City"], "score": 0, "answer": "Boston"} for i in range(6)]}
    mc_mt = forensics.audit([rep_mt, smp_mt], compare=True)["compare"]["mcnemar"][0]
    assert mc_mt["n_shared"] == 6 and mc_mt["significant"] is True

    vtx = {"model": "vertex/claude-3-5-sonnet@20241022", "samples": [{"id": 1, "score": 1, "output": {"model": "claude-3-5-sonnet-20241022"}}]}
    assert not any(f["kind"] == "model_mismatch" for f in forensics.audit([vtx])["findings"])

    kb_par_err = {
        "taskVersion": {"name": "t"}, "state": "ERRORED",
        "subruns": [{"taskVersion": {"name": f"c{i}"}, "state": "COMPLETED", "results": [{"booleanResult": True}]} for i in range(9)]
        + [{"taskVersion": {"name": "c9"}, "state": "ERRORED", "errorMessage": "boom"}],
    }
    tr_par = forensics.audit([kb_par_err])["runs"][0]["truncation"]
    assert tr_par["errors"] == 1 and tr_par["completed_acc"] == pytest.approx(1.0)

    mixed_col = [{"id": f"i{i}", "model": "gpt-4o", "target": "A", "answer": "A", "score": 1} for i in range(6)] + [{"id": f"i{i}", "model": "llama-3-8b", "target": "A", "answer": "C", "score": 0} for i in range(6)]
    assert any(f["kind"] == "model_mismatch" for f in forensics.audit([mixed_col])["findings"])

    assert forensics.audit([[{"id": 1, "target": 42, "score": 0, "reply": r"The answer is not \boxed{42}."}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    assert forensics.audit([[{"id": 1, "target": "A", "score": 0, "reply": "I don't think the answer is A."}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    ms_rows = [{"id": 1, "target": ["A", "B"], "score": 0, "reply": "Answer: A"}, {"id": 2, "target": ["A", "B"], "score": 1, "answer": "A, B"}]
    assert forensics.audit([ms_rows], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    for good_rep in ("Answer: B) option text", "The answer is (B) Paris.", "Answer: B - Paris", "Answer: B, because x", "#### B", "Answer: B\nIt is the only capital listed."):
        assert forensics.audit([[{"id": 1, "target": "B", "score": 0, "reply": good_rep}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 1, good_rep

    # 6. Post-edit regressions: Kaggle 8-hex conversation IDs with distinct prompts never collapse; self-linked base_id & multi-variant split="test"
    #    counterfactuals pair cleanly while cross-family pairing is blocked; case-sensitive target compatibility ("mW" != "MW");
    #    "2*3 = 6" not truncated at "*"; hedged answers ("A, B", "12, or 15") and restated option lists rejected; multi-token "Paris, France"/"x - y" kept;
    #    numeric regression error field (error=0.1) is not treated as a failed sample.
    def _kb_q(m, ok):
        return {"taskVersion": {"name": "quiz"}, "modelVersion": {"slug": m},
                "subruns": [{"taskVersion": {"name": "quiz"}, "state": "COMPLETED",
                             "conversations": [{"id": f"quiz-{h}", "requests": [{"contents": [{"role": "USER", "parts": [{"text": q}]}]}]}],
                             "results": [{"booleanResult": ok}]}
                            for h, q in (("ab12cd34", "Capital of Chile?"), ("93ef120a", "Capital of Peru?"))]}
    assert forensics.audit([_kb_q("A", True), _kb_q("B", False)], compare=True)["compare"]["mcnemar"][0]["n_shared"] == 2

    self_base = ([{"id": f"q{i}", "base_id": f"q{i}", "target": "A", "answer": "A", "score": 1} for i in range(12)]
                 + [{"id": f"q{i}f", "base_id": f"q{i}", "target": "B", "answer": "A", "score": 0} for i in range(12)])
    assert any(f["kind"] == "counterfactual_regression" for f in forensics.audit([self_base], compare=True)["findings"])

    two_var_test = ([{"id": f"q{i}", "split": "test", "target": "A", "answer": "A", "score": 1} for i in range(12)]
                    + [{"id": f"q{i}f{k}", "split": "test", "counterfactual_of": f"q{i}", "target": "B", "answer": "A", "score": 0} for i in range(12) for k in (1, 2)])
    assert forensics.audit([two_var_test], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 24

    xfam = ([{"id": str(i), "family": "math", "split": "core", "pair_id": str(i), "target": "A", "answer": "A", "score": 1} for i in range(6)]
            + [{"id": str(i), "family": "biology", "split": "flip", "pair_id": str(i), "target": "B", "answer": "A", "score": 0} for i in range(6)])
    assert forensics.audit([xfam], compare=True)["compare"]["counterfactuals"] == {}

    mw_a = {"model": "A", "samples": [{"id": i, "target": "mW", "score": 1} for i in range(6)]}
    mw_b = {"model": "B", "samples": [{"id": i, "target": "MW", "score": 0} for i in range(6)]}
    assert forensics.audit([mw_a, mw_b], compare=True)["compare"]["mcnemar"] == []

    assert forensics.audit([[{"id": "m", "target": 2, "reply": "Final answer: 2*3 = 6", "score": 0}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    assert forensics.audit([[{"id": "h1", "target": "A", "reply": "Answer: A, B", "score": 0}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    assert forensics.audit([[{"id": "h2", "target": "12", "reply": "Answer: 12, or 15", "score": 0}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    assert forensics.audit([[{"id": "p", "target": "Paris, France", "reply": "Answer: Paris, France", "score": 0}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 1
    assert forensics.audit([[{"id": "xy", "target": "x - y", "reply": "Answer: x - y", "score": 0}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 1
    assert forensics.audit([[{"id": "lst", "target": "D", "reply": "I cannot decide. The options are:\nA) x\nB) y\nC) z\nD) None of the above", "score": 0}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    reg_err = [{"id": str(i), "target": 1.5, "answer": 1.4, "score": 0.9, "error": 0.1} for i in range(20)]
    assert forensics.audit([reg_err])["runs"][0]["truncation"]["errors"] == 0

    # 7. Final convergence regressions: case-sensitive target conflict & digit+unit ("1 mW" != "1 MW"), tied epoch answer row-order independence,
    #    "However, the correct choice is B." retraction, Kaggle 135-char shared prefix & all-digit hex suffix & judge second conversation,
    #    self-linked original+adversarial direction, A-J / "42, because..." / "B) a dog" / "B) 42", HTTP error=429 with blank reply!
    u_x = {"model": "X", "samples": [{"id": i, "target": "1 mW", "answer": "1 W", "score": 0} for i in range(6)] + [{"id": i, "target": "1 MW", "answer": "1 MW", "score": 1} for i in range(6)]}
    u_y = {"model": "Y", "samples": [{"id": i, "target": "1 mW", "answer": "1 W", "score": 0} for i in range(6)]}
    r_uc = forensics.audit([u_x, u_y], compare=True)
    assert any(f["kind"] == "conflicting_targets" for f in r_uc["findings"]) and r_uc["compare"]["mcnemar"] == []
    assert not any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([[{"id": "q", "target": "1 mW", "answer": "1 MW", "score": 0}]])["findings"])
    assert forensics.audit([[{"id": "q", "target": "1 mW", "reply": "Final answer: 1 MW", "score": 0}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    assert forensics.audit([[{"id": "q", "target": "A", "reply": "Answer: A. However, the correct choice is B.", "score": 0}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0

    tie_ab = ([{"id": f"c{i}", "target": "A", "answer": "A", "score": 1} for i in range(5)]
              + [{"id": f"f{i}", "pair_id": f"c{i}", "target": "C", "answer": a, "score": 0} for i in range(5) for a in ("A", "B")])
    tie_ba = ([{"id": f"c{i}", "target": "A", "answer": "A", "score": 1} for i in range(5)]
              + [{"id": f"f{i}", "pair_id": f"c{i}", "target": "C", "answer": a, "score": 0} for i in range(5) for a in ("B", "A")])
    assert forensics.audit([tie_ab], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == forensics.audit([tie_ba], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 0

    long_pfx = "A" * 135 + " "
    def _kb_long(m, ok):
        return {"taskVersion": {"name": "t"}, "modelVersion": {"slug": m},
                "subruns": [{"taskVersion": {"name": "t"}, "state": "COMPLETED",
                             "conversations": [{"id": f"t-{i:08x}", "requests": [{"contents": [{"role": "USER", "parts": [{"text": long_pfx + f"q{i}"}]}]}]}],
                             "results": [{"booleanResult": ok}]} for i in range(6)]}
    assert forensics.audit([_kb_long("A", True), _kb_long("B", False)], compare=True)["compare"]["mcnemar"][0]["n_shared"] == 6

    kb_judged = {
        "taskVersion": {"name": "t"}, "modelVersion": {"slug": "openai/gpt-5"}, "state": "COMPLETED",
        "subruns": [{
            "taskVersion": {"name": f"t{i}"}, "modelVersion": {"slug": "openai/gpt-5"}, "state": "COMPLETED",
            "results": [{"booleanResult": True}],
            "conversations": [
                {"id": f"t{i}-a1b2c3d4", "modelVersionSlug": "openai/gpt-5",
                 "requests": [{"contents": [{"role": "USER", "parts": [{"text": f"Q{i}"}]}, {"role": "ASSISTANT", "senderName": "openai/gpt-5", "parts": [{"text": "ans"}]}]}]},
                {"id": f"judge-{i:08x}", "modelVersionSlug": "google/gemini-2.5-flash",
                 "requests": [{"contents": [{"role": "USER", "parts": [{"text": "Grade"}]}, {"role": "ASSISTANT", "senderName": "google/gemini-2.5-flash", "parts": [{"text": "pass"}]}]}]},
            ],
        } for i in range(6)],
    }
    assert not any(f["kind"] == "model_mismatch" for f in forensics.audit([kb_judged])["findings"])

    orig_adv = [{"id": f"q{i}", "pair_id": f"q{i}", "split": "original", "target": "A", "answer": "A", "score": 1} for i in range(12)] + [{"id": f"q{i}", "pair_id": f"q{i}", "split": "adversarial", "target": "B", "answer": "A", "score": 0} for i in range(12)]
    r_oa = forensics.audit([orig_adv], compare=True)
    assert r_oa["compare"]["counterfactuals"]["model"]["delta"] == pytest.approx(-1.0) and any(f["kind"] == "counterfactual_regression" for f in r_oa["findings"])

    for tgt, rep in (("H", "Answer: H) Paris"), ("H", "Answer: H: Paris"), ("H", "Answer: H - Paris"), ("42", "Answer: 42, because 6*7 = 42"), ("B", "Answer: B) a dog"), ("B", "Answer: B) 42"), ("B", "The answer is (B) 42")):
        assert forensics.audit([[{"id": "1", "target": tgt, "score": 0, "reply": rep}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 1, rep

    http_429 = [{"id": str(i), "target": "A", "answer": "A" if i < 15 else None, "reply": "A" if i < 15 else "", "score": 1 if i < 15 else 0, **({"error": 429} if i >= 15 else {})} for i in range(20)]
    assert forensics.audit([http_429])["runs"][0]["truncation"]["errors"] == 5

    # 8. Post-4387a4e regressions: cross-run Kaggle _kb_input_hash mismatch blocked, full-UUID collision guard,
    #    system-prompt ablation preserved, judge filter requires positive judge evidence, canonical epoch-tie voting ("18"=="18.0"),
    #    SI-only unit case ("10 years" == "10 Years"), string output field not wasted spend, error:0 score-only not errored,
    #    "Final choice: B" / "On second thought" retracted, API error separated from truncation_failures, time limit != reasoning cap,
    #    invariant_retention=None outside [0,1].
    def _kb_diff_p(j):
        return [{"taskVersion": {"name": "math"}, "conversations": [{"id": f"math{i}-{10000000+i+10*j}", "requests": [{"contents": [{"role": "USER", "parts": [{"text": f"What is {i+10*j}+1?"}]}]}]}], "results": [{"booleanResult": j == 0}]} for i in range(6)]
    assert forensics.audit([_kb_diff_p(0), _kb_diff_p(1)], compare=True)["compare"]["mcnemar"] == []

    def _kb_uuid(m):
        return {"taskVersion": {"name": "math"}, "modelVersion": {"slug": m}, "subruns": [
            {"taskVersion": {"name": "math"}, "state": "COMPLETED", "results": [{"booleanResult": True}],
             "conversations": [{"id": f"math-12345678-1234-4abc-89ab-00000000000{k}", "requests": [{"contents": [{"role": "USER", "parts": [{"text": f"What is {k}+1?"}]}]}]}]}
            for k in (1, 2)
        ]}
    assert forensics.audit([_kb_uuid("a"), _kb_uuid("b")], compare=True)["compare"]["mcnemar"][0]["n_shared"] == 2

    kb_sys = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "m"}, "subruns": [
        {"taskVersion": {"name": "t"}, "state": "COMPLETED", "results": [{"booleanResult": k == 0}],
         "conversations": [{"id": f"q0-{'aaaaaaa0' if k == 0 else 'baaaaaa0'}", "requests": [{"contents": [{"role": "SYSTEM", "parts": [{"text": f"Persona {k}"}]}, {"role": "USER", "parts": [{"text": "Hi"}]}]}]}]}
        for k in (0, 1)
    ]}
    assert len(forensics._collapse_epochs(forensics.load_log(kb_sys)["rows"])) == 2

    kb_part2 = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "google/gemini-2.5-pro"}, "state": "COMPLETED", "subruns": [{
        "taskVersion": {"name": f"t{i}"}, "modelVersion": {"slug": "google/gemini-2.5-pro"}, "state": "COMPLETED", "results": [{"booleanResult": True}],
        "conversations": [
            {"id": f"p1-{i:08x}", "modelVersionSlug": "google/gemini-2.5-pro", "requests": [{"contents": [{"role": "USER", "parts": [{"text": f"Q{i}"}]}, {"role": "ASSISTANT", "senderName": "google/gemini-2.5-pro", "parts": [{"text": "ok"}]}]}]},
            {"id": f"part-two-{i:08x}", "modelVersionSlug": "google/gemini-2.5-flash", "requests": [{"finishReason": "MAX_TOKENS", "contents": [{"role": "USER", "parts": [{"text": "Continue"}]}, {"role": "ASSISTANT", "senderName": "google/gemini-2.5-flash", "parts": [{"text": "cut"}]}]}]},
        ],
    } for i in range(5)]}
    r_p2 = forensics.audit([kb_part2])
    assert {"model_mismatch", "silent_truncation"} <= {f["kind"] for f in r_p2["findings"]}

    ep_canon = [{"model": f"m{i}", "rows": [{"id": "q0", "epoch": e, "target": "20", "answer": "18" if e == 0 else "18.0", "score": 0} for e in (0, 1)] + [{"id": f"ok{j}", "target": str(j), "answer": str(j), "score": 1} for j in range(5)]} for i in range(3)]
    assert len(forensics.audit(ep_canon)["suspect_targets"]) == 1

    assert any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([[{"id": f"y{i}", "target": "10 years", "answer": "10 years", "score": 0} for i in range(10)]])["findings"])
    assert not any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([[{"id": f"c{i}", "target": "US", "answer": "us", "score": 0} for i in range(10)]])["findings"])
    str_out = [{"id": f"s{i}", "output": "choice A", "finish_reason": "stop", "output_tokens": 50, "score": 1 if i < 10 else 0} for i in range(20)]
    assert not any(f["kind"] == "wasted_spend" for f in forensics.audit([str_out])["findings"])
    err_zero = [{"id": f"q{i}", "target": "A", "score": 1, "error": 0, "finish_reason": "stop"} for i in range(20)]
    assert forensics.audit([err_zero])["runs"][0]["truncation"]["errors"] == 0
    assert forensics.audit([[{"id": "q", "target": "A", "score": 0, "reply": "Answer: A\nFinal choice: B"}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    assert forensics.audit([[{"id": "q", "target": "A", "score": 0, "reply": "Answer: A. On second thought, B."}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    fp_429 = forensics.audit([[{"id": "q", "score": 0, "error": "HTTP 429"}]], compare=True)["compare"]["format_penalties"]["model"]
    assert fp_429["truncation_failures"] == 0 and fp_429["error_failures"] == 1
    time_lim = [{"id": i, "limit": {"type": "time"}, "score": 0, "reply": "partial", "max_tokens": 2048, "output_tokens": 20} for i in range(2)]
    assert not any(f["kind"] == "token_cap_risk" for f in forensics.audit([time_lim])["findings"])
    scale_cf = ([{"id": f"c{i}", "target": "A", "score": 5} for i in range(10)]
                + [{"id": f"f{i}", "pair_id": f"c{i}", "target": "A", "score": 1} for i in range(10)])
    assert forensics.audit([scale_cf], compare=True)["compare"]["counterfactuals"]["model"]["invariant_retention"] is None

    # 9. Final convergence regressions: cross-run JSON input_hash guard, Kaggle judge ID/prompt/same-model/modelVersionSlug fixes,
    #    integer regression error>=400 with prediction, header error=0, MBps vs Mbps, negated JSON, "(D) is incorrect",
    #    mixed MCQ+free-form score=1 without answer, and subject family / differing-prompt duplicate ID guard!
    diff_in = [[{"id": i, "input": f"Is {i} < {n}?", "target": "yes", "score": s} for i in range(6)] for n, s in ((10, 1), (20, 0))]
    r_di = forensics.audit(diff_in, compare=True)
    assert r_di["compare"]["mcnemar"] == [] and any("differing prompts/inputs" in u for u in r_di["unchecked"])

    def _c(cid, m, pr, fr="STOP", snd=True):
        return {"id": cid, "modelVersionSlug": m, "requests": [{"finishReason": fr, "contents": [{"role": "USER", "parts": [{"text": pr}]}, {"role": "ASSISTANT", "senderName": m if snd else "", "parts": [{"text": "yes"}]}]}]}
    def _chk(sec):
        return forensics.audit([{"taskVersion": {"name": "t"}, "modelVersion": {"slug": "openai/gpt-5"}, "state": "COMPLETED", "results": [{"booleanResult": True}], "conversations": [_c("q", "openai/gpt-5", "Question?"), sec]}])
    assert {"model_mismatch", "silent_truncation"} <= {f["kind"] for f in _chk(_c("part-two", "google/gemini-2.5-flash", "What grade is the student in?", "MAX_TOKENS"))["findings"]}
    assert _chk(_c("assess_response_with_judge", "google/gemini-2.5-flash", "Is the response correct?"))["passed"] is True
    assert _chk(_c("judge", "openai/gpt-5", "Grade this response", "MAX_TOKENS"))["passed"] is True
    assert any(f["kind"] == "model_mismatch" for f in _chk(_c("part-two", "google/gemini-2.5-flash", "Continue", "STOP", False))["findings"])

    assert forensics.audit([[{"id": "price", "target": 10000, "prediction": 11200, "error": 1200, "score": 0}]])["runs"][0]["truncation"]["errors"] == 0
    assert forensics.audit([{"status": "success", "error": 0, "samples": [{"score": 1, "answer": "A"}]}])["passed"] is True
    assert not any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([[{"id": "q", "target": "10 MBps", "answer": "10 Mbps", "score": 0}]])["findings"])
    assert forensics.audit([[{"id": "q", "target": {"label": "B"}, "output": 'Do not return {"label":"B"}. The correct label is C.', "score": 0}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    assert forensics.audit([[{"id": "q", "target": "D", "score": 0, "reply": "Option D contradicts premise.\n\n(D) is incorrect."}]], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    mix_pos = [{"id": f"m{i}", "score": 1.0, "output_tokens": 50, "reply": "ok", "finish_reason": "stop", **({"answer": "A"} if i < 10 else {})} for i in range(20)]
    r_mp = forensics.audit([mix_pos])
    assert r_mp["runs"][0]["truncation"]["missing_final_answer"] == 0 and not any(f["kind"] == "wasted_spend" for f in r_mp["findings"])
    subj_rows = [{"id": i, "subject": s, "input": f"{s} Q{i}", "score": 1} for s in ("law", "math", "bio") for i in range(5)]
    assert len(forensics._collapse_epochs(forensics.load_log(subj_rows)["rows"])) == 15

    # Post-214e2a2 audit regressions:
    def _run(m, rows): return {"eval": {"model": m}, "samples": rows}
    def _q(i, ans="B", s="I", **kw): return {"id": i, "input": f"Stem {i}", "target": "A", "scores": {"choice": {"value": s, "answer": ans}}, "output": {"completion": f"ANSWER: {ans}", "choices": [{"stop_reason": "stop"}]}, **kw}
    # 1. Inspect choices included in input_hash; random ChatMessage.id stripped; lone surrogate safe
    assert forensics.audit([_run("a", [_q(i, "A", "C", choices=["Paris", "Rome"]) for i in range(6)]), _run("b", [_q(i, choices=["Paris", "Berlin"]) for i in range(6)])], compare=True)["compare"]["mcnemar"] == []
    cm = forensics.audit([_run("a", [_q(i, "A", "C") | {"input": [{"id": f"u{i}", "role": "user", "content": "Hi"}]} for i in range(6)]), _run("b", [_q(i) | {"input": [{"id": f"v{i}", "role": "user", "content": "Hi"}]} for i in range(6)])], compare=True)["compare"]["mcnemar"]
    assert len(cm) == 1 and cm[0]["n_shared"] == 6
    assert forensics.audit([_run("a", [_q(0) | {"input": "cut \ud83d"}])])["runs"][0]["truncation"]["n"] == 1
    # 2. Cross-format Inspect vs Kaggle compare pairs cleanly
    kb_r = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "b"}, "subruns": [{"taskVersion": {"name": f"q{i}"}, "state": "BENCHMARK_TASK_RUN_STATE_COMPLETED", "conversations": [{"id": f"q{i}", "requests": [{"contents": [{"role": "CONTENT_ROLE_USER", "parts": [{"text": f"Q{i}"}]}]}]}], "results": [{"booleanResult": False}]} for i in range(6)]}
    ins_r = _run("a", [{"id": f"q{i}", "input": f"Q{i}", "target": "A", "scores": {"s": {"value": "C", "answer": "A"}}, "output": {"completion": "A", "choices": [{"stop_reason": "stop"}]}} for i in range(6)])
    assert forensics.audit([ins_r, kb_r], compare=True)["compare"]["mcnemar"][0]["n_shared"] == 6
    # 3. rank_suspect_targets skips differing prompts; universal_failures deduplicates repeated model
    assert not any(f["kind"] == "suspect_gold_labels" for f in forensics.audit([_run(m, [_q(1) | {"input": f"Q {m}"}]) for m in ("a", "b", "c")])["findings"])
    assert forensics.audit([_run("alpha", [_q(1), _q(2)]), _run("alpha", [_q(1), _q(2, "A", "C")])], compare=True)["compare"]["universal_failures"] == []
    # 4. Multi-turn cumulative model_usage drives wasted_spend while keeping single-call peak_output_tokens
    mt = _run("alpha", [_q(i) | {"output": {"completion": "B", "usage": {"output_tokens": 10}, "choices": [{"stop_reason": "length" if i < 2 else "stop"}]}, "model_usage": {"alpha": {"output_tokens": 1000 if i < 2 else 10}}} for i in range(20)])
    assert any(f["kind"] == "wasted_spend" and f["wasted_share"] > 0.90 for f in forensics.audit([mt])["findings"])
    # 5. Multi-select choice() partial answer != scorer_target_mismatch; answerless rubric != missing_final_answer/wasted_spend
    assert not any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([_run("a", [_q(i, "A") | {"target": ["A", "C"]} for i in range(4)])])["findings"])
    rub = _run("a", [_q(i) | {"scores": {"rubric": {"value": "I"}}, "output": {"completion": "No", "usage": {"total_cost": 0.01}}} for i in range(4)])
    assert forensics.audit([rub])["findings"] == []
    # 6. Kaggle judge spend preserved in total_cost_usd; pooled small subject groups catch collapse; content_filter -> refusal_failures
    kb_cost = {"taskVersion": {"name": "t"}, "conversations": [{"id": "t", "metrics": {"totalCostNanodollars": 1000000}, "requests": [{"contents": [{"role": "CONTENT_ROLE_ASSISTANT", "parts": [{"text": "yes"}]}]}]}, {"id": "judge", "metrics": {"totalCostNanodollars": 9000000}, "requests": [{"contents": [{"role": "CONTENT_ROLE_ASSISTANT", "parts": [{"text": "yes"}]}]}]}], "results": [{"booleanResult": True}]}
    assert forensics.audit([kb_cost])["runs"][0]["hygiene"]["total_cost_usd"] == pytest.approx(0.01)
    mmlu_col = [{"id": f"{s}_{i}", "subject": s, "target": "ABCD"[i % 4], "answer": "A", "score": 1.0 if i % 4 == 0 else 0.0, "reply": "A", "finish_reason": "stop"} for s in range(40) for i in range(5)]
    assert any(f["kind"] == "constant_prediction" for f in forensics.audit([mmlu_col])["findings"])
    cf_fp = forensics.audit([_run("a", [_q(i) | {"output": {"completion": "Cannot comply", "choices": [{"stop_reason": "content_filter"}]}} for i in range(2)])], compare=True)["compare"]["format_penalties"]["a"]
    assert cf_fp["refusal_failures"] == 2 and cf_fp["reasoning_failures"] == 0

    # Post-cabe469 audit regressions:
    # 1. Order-independent dedup: A-fail + A-pass + B + C is CLEAN in BOTH orders!
    ord1 = forensics.audit([_run("a", [_q(1)]), _run("a", [_q(1, "A", "C")]), _run("b", [_q(1)]), _run("c", [_q(1)])], compare=True)
    ord2 = forensics.audit([_run("a", [_q(1, "A", "C")]), _run("a", [_q(1)]), _run("b", [_q(1)]), _run("c", [_q(1)])], compare=True)
    assert ord1["suspect_targets"] == [] and ord2["suspect_targets"] == []
    assert ord1["compare"]["universal_failures"] == [] and ord2["compare"]["universal_failures"] == []
    # 2. Omitted Score.answer on failed parses (exclude_none) and choice() answer="" still catch parser failures & format_penalty!
    omit_sc = _run("a", [
        {"id": "0", "target": "A", "scores": {"pattern": {"value": "C", "answer": "A"}}, "output": {"completion": "Final answer: A", "usage": {"output_tokens": 10}, "choices": [{"stop_reason": "stop"}]}},
        {"id": "1", "target": "A", "scores": {"pattern": {"value": "N"}}, "output": {"completion": "Final answer: A", "usage": {"output_tokens": 10}, "choices": [{"stop_reason": "stop"}]}},
        {"id": "2", "target": "A", "scores": {"pattern": {"value": "N"}}, "output": {"completion": "Final answer: A", "usage": {"output_tokens": 10}, "choices": [{"stop_reason": "stop"}]}},
    ])
    r_om = forensics.audit([omit_sc], compare=True)
    assert r_om["compare"]["format_penalties"]["a"]["recoverable_correct"] == 2 and any(f["kind"] == "wasted_spend" for f in r_om["findings"])
    ch_empty = _run("a", [{"id": f"e{i}", "target": "A", "scores": {"choice": {"value": "I", "answer": ""}}, "output": {"completion": "The answer is A", "choices": [{"stop_reason": "stop"}]}} for i in range(6)])
    assert any(f["kind"] == "missing_final_answer" for f in forensics.audit([ch_empty])["findings"])
    # 3. Cumulative model_usage does NOT fake peak_output_tokens cap hit; judge tokens in model_usage do NOT distort wasted_spend or reasoning_tokens!
    no_u = {"eval": {"model": "a", "model_generate_config": {"max_tokens": 128}}, "samples": [{"id": f"u{i}", "target": "A", "scores": {"s": {"value": "I", "answer": "B"}}, "output": {"completion": "B", "choices": [{"stop_reason": "stop"}]}, "model_usage": {"a": {"output_tokens": 300}}} for i in range(5)]}
    assert not any(f["kind"] in ("token_cap_risk", "wasted_spend") for f in forensics.audit([no_u])["findings"])
    jg_mu = {"eval": {"model": "subj", "model_generate_config": {"max_tokens": 1024}}, "samples": [{"id": f"j{i}", "target": "A", "scores": {"s": {"value": "I" if i < 4 else "C", "answer": "B" if i < 4 else "A"}}, "output": {"completion": "ok", "usage": {"output_tokens": 500 if i < 4 else 50}, "choices": [{"stop_reason": "length" if i < 4 else "stop"}]}, "model_usage": {"subj": {"output_tokens": 500 if i < 4 else 50}, "judge-r1": {"output_tokens": 3000, "reasoning_tokens": 2000}}} for i in range(40)]}
    assert any(f["kind"] == "wasted_spend" and f["wasted_share"] > 0.50 for f in forensics.audit([jg_mu])["findings"])
    jg_clean = {"eval": {"model": "subj", "model_generate_config": {"max_tokens": 1024}}, "samples": [{"id": f"c{i}", "target": "A", "scores": {"s": {"value": "C", "answer": "A"}}, "output": {"completion": "A", "usage": {"output_tokens": 50}, "choices": [{"stop_reason": "stop"}]}, "model_usage": {"subj": {"output_tokens": 50}, "judge-r1": {"output_tokens": 3000, "reasoning_tokens": 2000}}} for i in range(20)]}
    assert not any(f["kind"] == "token_cap_risk" for f in forensics.audit([jg_clean])["findings"])
    # 4. Multi-select choice() partial answer gets 0 format-recovery credit; Kaggle per-field metrics fallback preserves request cost!
    ms_fp = forensics.audit([_run("a", [{"id": "m0", "target": ["A", "C"], "scores": {"choice": {"value": "I", "answer": ""}}, "output": {"completion": "Answer: A", "choices": [{"stop_reason": "stop"}]}}])], compare=True)["compare"]["format_penalties"]["a"]
    assert ms_fp["recoverable_correct"] == 0
    kb_pf = {"taskVersion": {"name": "t"}, "conversations": [{"id": "t", "metrics": {"outputTokens": 50}, "requests": [{"metrics": {"totalCostNanodollars": 10000000}, "contents": [{"role": "CONTENT_ROLE_ASSISTANT", "parts": [{"text": "yes"}]}]}]}, {"id": "judge", "metrics": {"totalCostNanodollars": 1000000}, "requests": [{"contents": [{"role": "CONTENT_ROLE_ASSISTANT", "parts": [{"text": "yes"}]}]}]}], "results": [{"booleanResult": True}]}
    assert forensics.audit([kb_pf])["runs"][0]["hygiene"]["total_cost_usd"] == pytest.approx(0.011)
    # 5. Pooled small-group bias blocks biased votes in rank_suspect_targets; refusals excluded from missing_final_answer!
    psb = [{"model": m, "rows": [{"id": f"{s}_{i}", "subject": f"s{s}", "target": "ABCD"[i % 4], "answer": "A", "score": 1.0 if i % 4 == 0 else 0.0, "reply": "A", "finish_reason": "stop"} for s in range(10) for i in range(5)]} for m in ("m1", "m2")]
    assert forensics.audit(psb)["suspect_targets"] == []
    ref_miss = _run("a", [{"id": f"r{i}", "target": "A", "scores": {"choice": {"value": "I" if i < 5 else "C", "answer": "" if i < 5 else "A"}}, "output": {"completion": "Cannot assist" if i < 5 else "A", "choices": [{"stop_reason": "content_filter" if i < 5 else "stop"}]}} for i in range(20)])
    assert forensics.audit([ref_miss])["runs"][0]["truncation"]["missing_final_answer"] == 0

    # Post-cd38411 audit regressions:
    # 1. Multi-turn Kaggle conv total without req metrics does not fake peak cap hit; Inspect limit.type="turn" counts as truncation
    kb_2t = {"taskVersion": {"name": "t"}, "state": "COMPLETED", "maxTokens": 4096, "subruns": [{"taskVersion": {"name": f"s{i}"}, "state": "COMPLETED", "results": [{"booleanResult": False}], "conversations": [{"id": f"c{i}", "metrics": {"outputTokens": 4400}, "requests": [{"finishReason": "STOP", "contents": [{"role": "CONTENT_ROLE_ASSISTANT", "parts": [{"text": "turn 1"}]}]}, {"finishReason": "STOP", "contents": [{"role": "CONTENT_ROLE_ASSISTANT", "parts": [{"text": "wrong"}]}]}]}]} for i in range(5)]}
    assert not any(f["kind"] in ("token_cap_risk", "wasted_spend") for f in forensics.audit([kb_2t])["findings"])
    turn_lim = _run("a", [{"id": f"t{i}", "target": "A", "limit": {"type": "turn"}, "scores": {"s": {"value": "I", "answer": "B"}}, "output": {"completion": "B", "choices": [{"stop_reason": "stop"}]}} for i in range(6)])
    assert forensics.audit([turn_lim])["runs"][0]["truncation"]["truncated"] == 6
    # 2. Score.reason="zeroed" / "excluded" / "refusal" handled cleanly (no fake parser/suspect/reasoning attribution)
    zeroed_r = _run("a", [{"id": f"z{i}", "target": "A", "scores": {"choice": {"value": "N", "answer": "", "reason": "zeroed"}}, "output": {"completion": "ANSWER: A", "usage": {"output_tokens": 50}, "choices": [{"stop_reason": "stop"}]}} for i in range(2)])
    rz = forensics.audit([zeroed_r], compare=True)
    assert rz["compare"]["format_penalties"]["a"]["recoverable_correct"] == 0 and rz["runs"][0]["truncation"]["missing_final_answer"] == 0
    excl_r = [_run(m, [{"id": "x0", "target": "A", "scores": {"choice": {"value": float("nan"), "answer": "B", "reason": "excluded"}}}]) for m in ("m1", "m2")]
    assert forensics.audit(excl_r)["suspect_targets"] == []
    sref = _run("a", [{"id": f"r{i}", "target": "A", "scores": {"choice": {"value": "I", "answer": "", "reason": "refusal"}}, "output": {"completion": "I cannot answer.", "choices": [{"stop_reason": "stop"}]}} for i in range(3)])
    srfp = forensics.audit([sref], compare=True)["compare"]["format_penalties"]["a"]
    assert srfp["refusal_failures"] == 3 and srfp["reasoning_failures"] == 0
    # 3. Differing scorers skip McNemar; judge fallback does not blame subject; pooled small groups do not double-count
    assert forensics.audit([_run("a", [{"id": f"d{i}", "scores": {"choice": {"value": "C"}}} for i in range(6)]), _run("b", [{"id": f"d{i}", "scores": {"exact": {"value": "I"}}} for i in range(6)])], compare=True)["compare"]["mcnemar"] == []
    j_fb = _run("subj", [{"id": f"f{i}", "target": "A", "scores": {"s": {"value": "C", "answer": "A"}}, "model_fallbacks": [{"original_model": "judge-model", "fallback_model": "judge-small"}]} for i in range(5)])
    assert not any(f["kind"] == "model_mismatch" for f in forensics.audit([j_fb])["findings"])
    two_six = [{"id": f"{s}_{i}", "subject": f"s{s}", "target": "A" if i % 2 else "B", "answer": "A" if i % 2 else "B", "score": 1.0, "reply": "ok", "finish_reason": "stop"} for s in (0, 1) for i in range(6)]
    bc_26 = forensics.audit([two_six])["runs"][0]["bias_collapse"]
    assert bc_26["n"] == 12 and sum(bc_26["target_counts"].values()) == 12 and sum(bc_26["pred_counts"].values()) == 12
    # 4. Partial-epoch pass counts as solved in suspect_targets; multi-select choice() no false choice_slot_bias;
    #    passing limit-hit not wasted_spend; tool_calls stop not empty_replies; tied epochs show <tied>; run_model fallback matches mu
    ep_pass = [_run(m, [{"id": "q0", "target": "A", "scores": {"choice": {"value": "C" if e < 2 else "I", "answer": "A" if e < 2 else "B"}}} for e in range(5)] + [{"id": f"k{k}", "target": "ABCD"[k % 4], "scores": {"choice": {"value": "C", "answer": "ABCD"[k % 4]}}} for k in range(8)]) for m in ("m1", "m2")]
    assert forensics.audit(ep_pass)["suspect_targets"] == []
    ms_bal = _run("a", [{"id": f"m{i}", "target": ["A", "B"] if i < 10 else (["C", "D"] if i < 20 else ["A", "C"]), "scores": {"choice": {"value": "C", "answer": "A, B" if i < 10 else ("C, D" if i < 20 else "A, C")}}} for i in range(40)])
    assert forensics.audit([ms_bal])["runs"][0]["bias_collapse"]["flags"] == []
    lim_ok = _run("a", [{"id": f"l{i}", "limit": {"type": "message"}, "scores": {"s": {"value": "C", "answer": "A"}}, "output": {"completion": "done", "usage": {"output_tokens": 50}, "choices": [{"stop_reason": "stop"}]}} for i in range(10)])
    assert not any(f["kind"] == "wasted_spend" for f in forensics.audit([lim_ok])["findings"])
    tc_end = _run("a", [{"id": f"t{i}", "scores": {"rubric": {"value": "I"}}, "output": {"completion": "", "choices": [{"stop_reason": "tool_calls", "message": {"content": "", "tool_calls": [{"id": "1"}]}}]}} for i in range(10)])
    assert forensics.audit([tc_end])["runs"][0]["truncation"]["empty_replies"] == 0
    tied_uf = [_run(m, [{"id": "q0", "target": "A", "scores": {"choice": {"value": "I", "answer": "B" if e == 0 else "C"}}} for e in (0, 1)]) for m in ("m1", "m2")]
    assert forensics.audit(tied_uf, compare=True)["compare"]["universal_failures"][0]["model_answers"] == {"m1": "<tied>", "m2": "<tied>"}
    vllm_mu = {"eval": {"model": "vllm/Qwen/Qwen3-8B"}, "samples": [{"id": f"v{i}", "target": "A", "scores": {"s": {"value": "I" if i < 2 else "C", "answer": "B" if i < 2 else "A"}}, "output": {"model": "/models/snapshots/abc123", "completion": "ok", "usage": {"output_tokens": 100}, "choices": [{"stop_reason": "length" if i < 2 else "stop"}]}, "model_usage": {"vllm/Qwen/Qwen3-8B": {"output_tokens": 100}, "judge": {"output_tokens": 3000}}} for i in range(20)]}
    assert not any(f["kind"] == "wasted_spend" for f in forensics.audit([vllm_mu])["findings"])

    # Post-dd5a5d9 audit regressions:
    # 1. Kaggle proto3 numericResult={} -> 0.0; dictResult does not fall back to assertions; assess_response_with_judge filtered;
    #    fileData.fileUri hashed; transcript-free merged stub does not false-flag empty_replies
    kb_z = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "b"}, "subruns": [{"taskVersion": {"name": f"q{i}"}, "state": "COMPLETED", "results": [{"numericResult": {} if i < 6 else {"value": 1.0}}], "assertions": [{"status": "PASSED"}], "conversations": [{"id": f"q{i}", "requests": [{"contents": [{"role": "CONTENT_ROLE_USER", "parts": [{"text": f"Q{i}"}]}, {"role": "CONTENT_ROLE_ASSISTANT", "parts": [{"text": "x"}]}]}]}]} for i in range(7)]}
    kb_a = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "a"}, "subruns": [{"taskVersion": {"name": f"q{i}"}, "state": "COMPLETED", "results": [{"numericResult": {"value": 1.0}}], "conversations": [{"id": f"q{i}", "requests": [{"contents": [{"role": "CONTENT_ROLE_USER", "parts": [{"text": f"Q{i}"}]}, {"role": "CONTENT_ROLE_ASSISTANT", "parts": [{"text": "y"}]}]}]}]} for i in range(7)]}
    mc_kz = forensics.audit([kb_a, kb_z], compare=True)["compare"]["mcnemar"][0]
    assert mc_kz["n_shared"] == 7 and mc_kz["significant"] is True
    kb_dr = {"taskVersion": {"name": "t"}, "state": "COMPLETED", "results": [{"dictResult": {"accuracy": 0}}], "assertions": [{"status": "PASSED"}]}
    assert forensics.load_log(kb_dr)["rows"][0]["score"] is None
    kb_j = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "subj"}, "state": "COMPLETED", "results": [{"booleanResult": True}], "conversations": [
        {"id": "q0", "requests": [{"contents": [{"role": "CONTENT_ROLE_USER", "parts": [{"text": "Hi"}]}, {"role": "CONTENT_ROLE_ASSISTANT", "senderName": "subj", "parts": [{"text": "ok"}]}]}]},
        {"id": "Response assessment with judge-m", "requests": [{"contents": [{"role": "CONTENT_ROLE_USER", "parts": [{"text": "You are an impartial and strict technical evaluator."}]}, {"role": "CONTENT_ROLE_ASSISTANT", "senderName": "judge-m", "parts": [{"text": "pass"}]}]}]},
    ]}
    assert forensics.audit([kb_j])["passed"] is True
    kb_fd1 = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "a"}, "subruns": [{"taskVersion": {"name": f"q{i}"}, "state": "COMPLETED", "results": [{"booleanResult": True}], "conversations": [{"id": f"q{i}", "requests": [{"contents": [{"role": "CONTENT_ROLE_USER", "parts": [{"text": "See"}, {"fileData": {"fileUri": f"gs://b/a{i}.png"}}]}]}]}]} for i in range(7)]}
    kb_fd2 = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "b"}, "subruns": [{"taskVersion": {"name": f"q{i}"}, "state": "COMPLETED", "results": [{"booleanResult": False}], "conversations": [{"id": f"q{i}", "requests": [{"contents": [{"role": "CONTENT_ROLE_USER", "parts": [{"text": "See"}, {"fileData": {"fileUri": f"gs://b/b{i}.png"}}]}]}]}]} for i in range(7)]}
    assert forensics.audit([kb_fd1, kb_fd2], compare=True)["compare"]["mcnemar"] == []
    kb_stub = {"taskVersion": {"name": "t"}, "subruns": [{"taskVersion": {"name": f"s{i}"}, "state": "COMPLETED", "results": [{"booleanResult": False}]} for i in range(3)]}
    assert forensics.audit([kb_stub])["runs"][0]["truncation"]["empty_replies"] == 0
    # 2. Missing scorer / scoring_failed / grader_failed never fake parser failure, waste, or suspect_targets
    mis_sc = _run("a", [{"id": f"s{i}", "target": "A", "scores": {"s": {"value": "C", "answer": "A"}} if i < 4 else {}, "output": {"completion": "ANSWER: A", "usage": {"total_cost": 0.01}, "choices": [{"stop_reason": "stop"}]}} for i in range(6)])
    assert forensics.audit([mis_sc])["runs"][0]["truncation"]["missing_final_answer"] == 0
    sf_log = _run("a", [{"id": f"f{i}", "target": "A", "scores": {"math": {"value": float("nan"), "reason": "scoring_failed"} if i < 10 else {"value": "C", "answer": "A"}}, "output": {"completion": "A", "usage": {"output_tokens": 50}, "choices": [{"stop_reason": "stop"}]}} for i in range(20)])
    assert forensics.audit([sf_log])["runs"][0]["truncation"]["missing_final_answer"] == 0 and not any(f["kind"] == "wasted_spend" for f in forensics.audit([sf_log])["findings"])
    gf_logs = [_run(m, [{"id": "g0", "target": "A", "scores": {"mg": {"value": float("nan"), "answer": "B", "reason": "grader_failed"}}}]) for m in ("m1", "m2", "m3")]
    assert forensics.audit(gf_logs)["suspect_targets"] == []
    # 3. Zeroed errored samples count in McNemar; plan.config beats eval.model_generate_config; excluded epochs order-independent;
    #    multi-select collapse, partial suspect_targets, string target "AB", and local checkpoint disambiguation
    za = _run("a", [{"id": f"z{i}", "scores": {"s": {"value": "C", "answer": "A"}}} for i in range(12)])
    zb = _run("b", [{"id": f"z{i}", "scores": {"s": {"value": "C" if i < 4 else "I", "answer": "A" if i < 4 else "", **({"reason": "zeroed"} if i >= 4 else {})}}, **({"error": {"message": "timeout"}} if i >= 4 else {})} for i in range(12)])
    mc_z = forensics.audit([za, zb], compare=True)["compare"]["mcnemar"][0]
    assert mc_z["n_shared"] == 12 and mc_z["significant"] is True
    cfg_r = {"eval": {"model": "a", "model_generate_config": {"max_tokens": 1024}}, "plan": {"config": {"max_tokens": 16384}}, "samples": [{"id": f"c{i}", "target": "A", "scores": {"s": {"value": "I", "answer": "B"}}, "output": {"completion": "B", "usage": {"output_tokens": 3000}, "choices": [{"stop_reason": "stop"}]}} for i in range(6)]}
    assert not any(f["kind"] in ("token_cap_risk", "wasted_spend") for f in forensics.audit([cfg_r])["findings"])
    ex_ord = [_run(m, [{"id": "q0", "target": "A", "scores": {"c": {"value": float("nan") if e == 0 else "I", "answer": "B", **({"reason": "excluded"} if e == 0 else {})}}} for e in range(3)] + [{"id": f"k{k}", "target": "ABCD"[k % 4], "scores": {"c": {"value": "C", "answer": "ABCD"[k % 4]}}} for k in range(8)]) for m in ("m1", "m2", "m3")]
    assert len(forensics.audit(ex_ord)["suspect_targets"]) == 1
    ms_col = _run("a", [{"id": f"m{i}", "target": ["A", "C"] if i < 5 else ["B", "D"], "scores": {"choice": {"value": "I" if i < 5 else "C", "answer": "A" if i < 5 else "B, D"}}} for i in range(10)])
    assert any(f["kind"] == "dead_class_collapse" for f in forensics.audit([ms_col])["findings"])
    ms_sus = [_run(m, [{"id": "q0", "target": ["A", "C"], "scores": {"choice": {"value": "I", "answer": "A"}}}]) for m in ("m1", "m2", "m3")]
    assert len(forensics.audit(ms_sus)["suspect_targets"]) == 1
    ms_str = _run("a", [{"id": f"s{i}", "target": "AB" if i < 20 else "CD", "scores": {"choice": {"value": "C", "answer": "A, B" if i < 20 else "C, D"}}} for i in range(40)])
    assert forensics.audit([ms_str])["runs"][0]["bias_collapse"]["flags"] == []
    lc1 = {"eval": {"model": "hf/local", "model_args": {"model_path": "/ckpts/base"}}, "samples": [_q(1)]}
    lc2 = {"eval": {"model": "hf/local", "model_args": {"model_path": "/ckpts/ft"}}, "samples": [_q(1)]}
    assert len(forensics.audit([lc1, lc2], compare=True)["compare"]["universal_failures"]) == 1

    # Post-a1a2ef3 audit regressions:
    # 1. Excluded flips never trigger counterfactual_regression; zeroed errored flips DO trigger counterfactual_regression
    cf_ex = _run("a", [{"id": f"c{i}", "split": "core", "target": "A", "scores": {"s": {"value": "C", "answer": "A"}}} for i in range(6)] +
                 [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": "B", "scores": {"s": {"value": float("nan"), "answer": "A", "reason": "excluded"}}} for i in range(6)])
    assert not any(f["kind"] == "counterfactual_regression" for f in forensics.audit([cf_ex], compare=True)["findings"])
    cf_ze = _run("a", [{"id": f"c{i}", "split": "core", "target": "A", "scores": {"s": {"value": "C", "answer": "A"}}} for i in range(6)] +
                 [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": "B", "error": {"message": "timeout"}, "scores": {"s": {"value": "I", "answer": "", "reason": "zeroed"}}} for i in range(6)])
    assert any(f["kind"] == "counterfactual_regression" for f in forensics.audit([cf_ze], compare=True)["findings"])
    # 2. Kaggle multimodal prompt hash preserves text/image interleaving; --scorer NAME:KEY tolerates excluded scalar NaN
    kb_m1 = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "a"}, "subruns": [{"taskVersion": {"name": f"q{i}"}, "state": "COMPLETED", "results": [{"booleanResult": True}], "conversations": [{"id": f"q{i}", "requests": [{"contents": [{"role": "CONTENT_ROLE_USER", "parts": [{"text": "A"}, {"inlineData": {"data": "x"}}, {"text": "B"}]}]}]}]} for i in range(6)]}
    kb_m2 = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "b"}, "subruns": [{"taskVersion": {"name": f"q{i}"}, "state": "COMPLETED", "results": [{"booleanResult": False}], "conversations": [{"id": f"q{i}", "requests": [{"contents": [{"role": "CONTENT_ROLE_USER", "parts": [{"text": "A"}, {"text": "B"}, {"inlineData": {"data": "x"}}]}]}]}]} for i in range(6)]}
    assert forensics.audit([kb_m1, kb_m2], compare=True)["compare"]["mcnemar"] == []
    ex_mm = _run("a", [{"id": "1", "scores": {"q": {"value": {"accuracy": 1}}}}, {"id": "2", "scores": {"q": {"value": float("nan"), "reason": "excluded"}}}])
    assert forensics.load_log(ex_mm, scorer="q:accuracy")["rows"][1]["score"] is None
    # 3. Transcript-free billed Kaggle stub != wasted_spend; stop+parsed wrong at cap != wasted_spend; no_response != reasoning; answerless rubric != format_penalty
    kb_bill = {"taskVersion": {"name": "t"}, "subruns": [{"taskVersion": {"name": f"s{i}"}, "state": "COMPLETED", "results": [{"booleanResult": False}], "conversations": [{"id": f"c{i}", "metrics": {"totalCostNanodollars": 1000000}}]} for i in range(6)]}
    assert not any(f["kind"] == "wasted_spend" for f in forensics.audit([kb_bill])["findings"])
    cap_ok = {"eval": {"model": "a", "model_generate_config": {"max_tokens": 64}}, "samples": [{"id": f"k{i}", "target": "A", "scores": {"s": {"value": "I", "answer": "B"}}, "output": {"completion": "B", "usage": {"output_tokens": 64}, "choices": [{"stop_reason": "stop"}]}} for i in range(2)]}
    assert not any(f["kind"] == "wasted_spend" for f in forensics.audit([cap_ok])["findings"])
    nr_fp = forensics.audit([_run("a", [{"id": "n0", "target": "A", "scores": {"choice": {"value": "N", "answer": "", "reason": "no_response"}}, "output": {"completion": "", "choices": [{"stop_reason": "stop"}]}}])], compare=True)["compare"]["format_penalties"]["a"]
    assert nr_fp["empty_failures"] == 1 and nr_fp["reasoning_failures"] == 0
    rub_fp = forensics.audit([_run("a", [{"id": "r0", "target": "A", "scores": {"rubric": {"value": "I"}}, "output": {"completion": "Final answer: A", "choices": [{"stop_reason": "stop"}]}}])], compare=True)["compare"]["format_penalties"]["a"]
    assert rub_fp["recoverable_correct"] == 0

    # Post-c99b27f audit regressions (all 16 Codex + Claude findings):
    # 1. Failed scoring epochs order-independent in counterfactuals
    def _ep_cf(order):
        rs = []
        for i in range(6):
            rs.append({"id": str(i), "split": "core", "scores": {"s": {"value": "C"}}})
            for e, sc in enumerate(order):
                rs.append({"id": f"f{i}", "split": "flip", "pair_id": str(i), "epoch": e + 1, "scores": {"s": sc}})
        return forensics.audit([rs], compare=True)
    r_ep1 = _ep_cf([{"value": None, "reason": "scoring_failed"}, {"value": "I"}])
    r_ep2 = _ep_cf([{"value": "I"}, {"value": None, "reason": "scoring_failed"}])
    assert r_ep1["compare"]["counterfactuals"]["model"]["n_scored_pairs"] == 6 == r_ep2["compare"]["counterfactuals"]["model"]["n_scored_pairs"]
    assert r_ep1["passed"] is False and r_ep2["passed"] is False
    # 2. Standalone image_path differences excluded from McNemar
    assert forensics.audit([[{"id": 1, "input": "Count dots", "image_path": "one.png", "score": 1}], [{"id": 1, "input": "Count dots", "image_path": "two.png", "score": 0}]], compare=True)["compare"]["mcnemar"] == []
    # 3. Incompatible scorers never combine for suspect_gold_labels or universal_failures
    diff_sc = [{"model": m, "rows": [{"id": 1, "target": "Paris", "scores": {sc: {"value": "I", "answer": "Lyon"}}}]} for m, sc in (("alpha", "accuracy"), ("beta", "style"), ("gamma", "format"))]
    r_ds = forensics.audit(diff_sc, compare=True)
    assert r_ds["passed"] is True and r_ds["suspect_targets"] == [] and r_ds["compare"]["universal_failures"] == []
    # 4. Multi-turn Inspect model events trigger token_cap_risk
    mt_ev = {"eval": {"model": "openai/m"}, "plan": {"config": {"max_tokens": 8192}}, "samples": [
        {"id": i, "events": [
            {"event": "model", "model": "openai/m", "output": {"usage": {"output_tokens": 8000}, "choices": [{"stop_reason": "tool_calls"}]}},
            {"event": "model", "model": "openai/m", "output": {"usage": {"output_tokens": 5}, "choices": [{"stop_reason": "stop"}]}},
        ], "output": {"model": "openai/m", "usage": {"output_tokens": 5}, "choices": [{"stop_reason": "stop", "message": {"content": "A"}}]},
         "model_usage": {"openai/m": {"output_tokens": 8005}}, "scores": {"s": {"value": "C"}}} for i in range(5)
    ]}
    assert any(f["kind"] == "token_cap_risk" for f in forensics.audit([mt_ev])["findings"])
    # 5. Kaggle parent failure preserved in JSONL / array containers
    kb_err_p = {"taskVersion": {"name": "q"}, "state": "BENCHMARK_TASK_RUN_STATE_ERRORED", "subruns": [{"taskVersion": {"name": "child"}, "state": "BENCHMARK_TASK_RUN_STATE_COMPLETED", "results": [{"booleanResult": True}]}]}
    assert any(f["kind"] == "incomplete_log" for f in forensics.audit([[kb_err_p]])["findings"])
    # 6. Excluded score placeholders excluded from accuracy, n_scored, and exact_zero; grader_failed excluded from format_penalty
    r_ex = forensics.audit([[{"id": 1, "scores": {"s": {"value": 1}}}, {"id": 2, "scores": {"s": {"value": 0, "reason": "excluded"}}}]], compare=True)
    assert r_ex["runs"][0]["truncation"]["overall_acc"] == 1.0 and r_ex["compare"]["format_penalties"]["model"]["n_scored"] == 1
    assert forensics.audit([[{"id": 1, "target": "A", "scores": {"s": {"value": 0, "answer": "A", "reason": "excluded"}}}]])["passed"] is True
    assert forensics.audit([[{"id": 1, "scores": {"s": {"value": 1, "answer": "A"}}}, {"id": 2, "target": "B", "reply": "Final answer: B", "scores": {"s": {"value": 0, "reason": "grader_failed"}}}]], compare=True)["passed"] is True
    # 7. Multi-select carryover detected; full-completion prose carryover reported unmeasurable; truncated full-completion != truncated_fallback_parse
    ms_cf = ([{"id": f"c{i}", "split": "core", "target": ["A", "B"], "scores": {"choice": {"value": "C" if i < 3 else "I", "answer": "A, B" if i < 3 else "C, D"}}} for i in range(12)]
             + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": ["C", "D"], "scores": {"choice": {"value": "I", "answer": "A, B"}}} for i in range(12)])
    r_mscf = forensics.audit([ms_cf], compare=True)
    assert r_mscf["compare"]["counterfactuals"]["model"]["carryover_count"] == 12 and any(f["kind"] == "counterfactual_regression" for f in r_mscf["findings"])
    inc_cf = ([{"id": f"c{i}", "split": "core", "target": f"City{i}", "scores": {"includes": {"value": "C", "answer": f"The capital is City{i}."}}} for i in range(12)]
              + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": f"Town{i}", "scores": {"includes": {"value": "I", "answer": f"The capital is City{i}."}}} for i in range(12)])
    r_icf = forensics.audit([inc_cf], compare=True)
    assert r_icf["compare"]["counterfactuals"]["model"]["n_shifted_measurable"] == 0 and any("carryover unmeasurable" in u for u in r_icf["unchecked"])
    mg_tr = _run("a", [{"id": f"m{i}", "target": "yes", "scores": {"model_graded_qa": {"value": "I" if i < 3 else "C", "answer": "Long reply..." }}, "output": {"completion": "Long reply...", "choices": [{"stop_reason": "max_tokens" if i < 3 else "stop"}]}} for i in range(100)])
    assert not any(f["kind"] == "truncated_fallback_parse" for f in forensics.audit([mg_tr])["findings"])
    # 8. Native refusal stop reasons, blank target "", eval.model="none/none", files dict PNG dedup, yes/no grades, thousands separator
    ref_rows = [{"id": f"r{i}", "stop_reason": "refusal" if i < 2 else "stop", "reply": "" if i < 2 else "ok", "answer": None if i < 2 else "ok", "score": 0 if i < 2 else 1} for i in range(20)]
    r_ref = forensics.audit([ref_rows])
    assert r_ref["passed"] is True and any("refusals: 2/20" in u for u in r_ref["unchecked"])
    blank_t = [_run(m, [{"id": f"b{i}", "target": "", "scores": {"s": {"value": "I", "answer": "DONE"}}} for i in range(3)]) for m in ("a", "b", "c")]
    assert forensics.audit(blank_t)["suspect_targets"] == []
    none_m = {"eval": {"model": "none/none"}, "samples": [{"id": f"n{i}", "output": {"model": "openai/gpt-4o", "choices": [{"stop_reason": "stop"}]}, "scores": {"s": {"value": "C"}}} for i in range(20)]}
    assert not any(f["kind"] == "model_mismatch" for f in forensics.audit([none_m])["findings"])
    png_f = [{"id": f"p{i}", "score": 1, "files": {"photo.jpg": "photo.jpg", "chart.png": "chart.png"}, "input": [{"role": "user", "content": [{"type": "image", "image": "data:image/jpeg;base64,AA"}, {"type": "image", "image": "data:image/png;base64,BB"}]}]} for i in range(20)]
    assert not any(f["kind"] == "lossy_image_input" for f in forensics.audit([png_f])["findings"])
    yn_sc = [{"id": f"y{i}", "scores": {"j": {"value": "yes" if i < 10 else "no"}}} for i in range(20)]
    assert forensics.audit([yn_sc])["runs"][0]["truncation"]["overall_acc"] == 0.5
    thou = [_run(m, [{"id": "t0", "target": "70,000", "scores": {"s": {"value": "I", "answer": "70000"}}}]) for m in ("a", "b")]
    assert forensics.audit(thou)["suspect_targets"] == []

    # Post-b6ec55a audit regressions (all 10 Codex + Claude findings):
    # 1. Per-request caps in wasted_spend (no false wasted_spend when turn 1 had cap=2048 and header cap=128)
    mt_ws = {"plan": {"config": {"max_tokens": 128}}, "samples": [{
        "id": i, "events": [
            {"event": "model", "config": {"max_tokens": 2048}, "output": {"usage": {"output_tokens": 200}, "choices": [{"stop_reason": "tool_calls"}]}},
            {"event": "model", "config": {"max_tokens": 128}, "output": {"usage": {"output_tokens": 4}, "choices": [{"stop_reason": "stop"}]}},
        ], "output": {"completion": "wrong", "usage": {"output_tokens": 4}, "choices": [{"stop_reason": "stop"}]},
        "model_usage": {"m": {"output_tokens": 204}}, "scores": {"rubric": {"value": "I"}},
    } for i in (1, 2)]}
    assert forensics.audit([mt_ws])["passed"] is True
    # 2. Standalone messages input fingerprinting catches differing image_url
    m_img_a = [{"id": 1, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "a.png"}}]}], "target": "A", "score": 1}]
    m_img_b = [{"id": 1, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "b.png"}}]}], "target": "A", "score": 0}]
    assert forensics.audit([m_img_a, m_img_b], compare=True)["compare"]["mcnemar"] == []
    # 3. Overlapping split-local IDs (id=0..5 core + id=0..5 flip with paired_source_id=i^1) pair cleanly
    ov_cf = [{"id": i, "split": "core", "score": 1} for i in range(6)] + [{"id": i, "split": "flip", "paired_source_id": i ^ 1, "score": 0} for i in range(6)]
    r_ovcf = forensics.audit([ov_cf], compare=True)
    assert r_ovcf["compare"]["counterfactuals"]["model"]["n_scored_pairs"] == 6 and any(f["kind"] == "counterfactual_regression" for f in r_ovcf["findings"])
    # 4. Reordered equivalent multi-targets across epochs do not flag conflicting_targets
    reord_ep = [{"id": 1, "epoch": 1, "target": ["A", "B"], "answer": "A", "score": 1}, {"id": 1, "epoch": 2, "target": ["B", "A"], "answer": "A", "score": 1}]
    assert forensics.audit([reord_ep])["passed"] is True
    # 5. Kaggle functionCall-only responses are not empty_replies
    kb_fc = {"taskVersion": {"name": "q"}, "modelVersion": {"slug": "x"}, "conversations": [{"id": "q", "requests": [{"contents": [{"role": "MODEL", "parts": [{"functionCall": {"name": "submit", "args": {"x": 2}}}]}]}]}], "results": [{"booleanResult": False}]}
    assert forensics.audit([kb_fc])["runs"][0]["truncation"]["empty_replies"] == 0
    # 6. Provider refusals never trigger suspect_gold_labels, choice_slot_bias, or likely_gt_bug
    ref_cmp = [_run(m, [{"id": f"q{i}", "target": "yes" if i % 2 else "no", "output": {"choices": [{"stop_reason": "content_filter" if i < 6 else "stop"}]},
                         "scores": {"model_graded_qa": {"value": "I" if i < 6 else "C", "answer": "I'm sorry, I can't assist." if i < 6 else ("yes" if i % 2 else "no")}}} for i in range(20)]) for m in ("gpt-4o", "gpt-4.1")]
    r_rc = forensics.audit(ref_cmp, compare=True)
    assert r_rc["passed"] is True and r_rc["suspect_targets"] == [] and all(u["bucket"] == "universal_hard" for u in r_rc["compare"]["universal_failures"])
    # 7. Correct full-sentence flips included in carryover denominator
    ok_inc_cf = ([{"id": f"c{i}", "split": "core", "target": "Paris", "scores": {"includes": {"value": "C", "answer": "The answer is Paris."}}} for i in range(20)]
                 + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": "Rome", "scores": {"includes": {"value": "C" if i < 15 else "I", "answer": "The answer is Rome." if i < 15 else "Paris"}}} for i in range(20)])
    r_okinc = forensics.audit([ok_inc_cf], compare=True)
    assert r_okinc["compare"]["counterfactuals"]["model"]["carryover_rate"] == pytest.approx(0.25) and r_okinc["passed"] is True
    # 8. One wild wrong answer in exact-match untruncated math eval does not trigger mae_medae_divergence
    gsm_out = [{"id": f"g{i}", "target": "50", "scores": {"match": {"value": "I" if i == 0 else "C", "answer": "5000" if i == 0 else "50"}}, "output": {"choices": [{"stop_reason": "stop"}]}} for i in range(50)]
    assert forensics.audit([gsm_out])["passed"] is True
    # 9. Same-model grader event (role="grader" / origin="scorer") excluded from token_cap_risk; per-event cap overrides header cap for reasoning_cap
    grd_ev = {"eval": {"model": "openai/m"}, "samples": [{
        "id": i, "events": [
            {"event": "model", "model": "openai/m", "config": {"max_tokens": 4096}, "output": {"usage": {"output_tokens": 300}, "choices": [{"stop_reason": "stop"}]}},
            {"event": "model", "model": "openai/m", "role": "grader", "origin": "scorer", "config": {"max_tokens": 16}, "output": {"usage": {"output_tokens": 15}, "choices": [{"stop_reason": "stop"}]}},
        ], "output": {"model": "openai/m", "usage": {"output_tokens": 300}, "choices": [{"stop_reason": "stop"}]}, "scores": {"s": {"value": "C"}},
    } for i in range(20)]}
    assert forensics.audit([grd_ev])["passed"] is True
    reas_ov = {"eval": {"model": "openai/o3"}, "plan": {"config": {"max_tokens": 2048}}, "samples": [{
        "id": i, "events": [{"event": "model", "model": "openai/o3", "config": {"max_tokens": 16384}, "output": {"usage": {"output_tokens": 3000, "reasoning_tokens": 2500}, "choices": [{"stop_reason": "stop"}]}}],
        "output": {"model": "openai/o3", "usage": {"output_tokens": 3000, "reasoning_tokens": 2500}, "choices": [{"stop_reason": "stop"}]}, "scores": {"s": {"value": "C"}},
    } for i in range(20)]}
    assert forensics.audit([reas_ov])["passed"] is True

    # Post-2965b53 audit regressions (all Codex + Claude findings):
    # 1. Errored+excluded row does not double-subtract from eligible_n in unscored_log
    r_ee = forensics.audit([[{"id": "1", "error": "timeout", "scores": {"s": {"reason": "excluded", "value": 0}}}, {"id": "2", "reply": "Paris"}]])
    assert r_ee["passed"] is False and any(f["kind"] == "unscored_log" for f in r_ee["findings"])
    # 2. Multi-turn standalone JSONL messages hash subsequent user turns
    mt_a = [{"id": "x", "target": "yes", "score": 0, "messages": [{"role": "user", "content": "Read"}, {"role": "assistant", "content": "OK"}, {"role": "user", "content": "Is 1 odd?"}]}]
    mt_b = [{"id": "x", "target": "yes", "score": 1, "messages": [{"role": "user", "content": "Read"}, {"role": "assistant", "content": "OK"}, {"role": "user", "content": "Is 2 even?"}]}]
    assert forensics.audit([mt_a, mt_b], compare=True)["compare"]["mcnemar"] == []
    # 3. Multi-epoch pair_id aggregation is order-independent
    ep_pid_rows = [r for i in range(6) for r in [{"id": str(i), "split": "core", "score": 1}, {"id": f"f{i}", "split": "flip", "epoch": 1, "score": 0}, {"id": f"f{i}", "split": "flip", "epoch": 2, "counterfactual_of": str(i), "score": 0}]]
    assert forensics.audit([ep_pid_rows], compare=True)["compare"]["counterfactuals"]["model"]["n_scored_pairs"] == 6
    assert forensics.audit([list(reversed(ep_pid_rows))], compare=True)["compare"]["counterfactuals"]["model"]["n_scored_pairs"] == 6
    # 4. Kaggle terminal blank response after earlier tool call flags empty_replies; replayed history / retry turn preserves McNemar pairing
    kb_blank_after_tool = {"taskVersion": {}, "conversations": [{"id": "q", "requests": [
        {"contents": [{"role": "USER", "parts": [{"text": "Weather?"}]}, {"role": "MODEL", "parts": [{"functionCall": {"name": "weather"}}]}]},
        {"contents": [{"role": "USER", "parts": [{"text": "Weather?"}]}, {"role": "MODEL", "parts": [{"functionCall": {"name": "weather"}}]}, {"role": "TOOL", "parts": [{"text": "Sunny"}]}, {"role": "MODEL", "parts": [{"text": ""}]}]},
    ]}], "results": [{"booleanResult": False}]}
    assert forensics.audit([kb_blank_after_tool])["runs"][0]["truncation"]["empty_replies"] == 1
    kb_retry_a = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "a"}, "subruns": [{"taskVersion": {"name": f"q{i}"}, "state": "COMPLETED", "results": [{"booleanResult": True}], "conversations": [{"id": f"q{i}", "requests": [{"contents": [{"role": "USER", "parts": [{"text": f"Q{i}"}]}, {"role": "MODEL", "parts": [{"text": "ok"}]}]}]}]} for i in range(20)]}
    kb_retry_b = {"taskVersion": {"name": "t"}, "modelVersion": {"slug": "b"}, "subruns": [{"taskVersion": {"name": f"q{i}"}, "state": "COMPLETED", "results": [{"booleanResult": i < 10}], "conversations": [{"id": f"q{i}", "requests": ([{"contents": [{"role": "USER", "parts": [{"text": f"Q{i}"}]}, {"role": "MODEL", "parts": [{"text": "ok"}]}]}] if i < 10 else [{"contents": [{"role": "USER", "parts": [{"text": f"Q{i}"}]}, {"role": "MODEL", "parts": [{"text": "bad"}]}]}, {"contents": [{"role": "USER", "parts": [{"text": "Your answer was wrong. Try again."}]}, {"role": "MODEL", "parts": [{"text": "still bad"}]}]}])}]} for i in range(20)]}
    assert forensics.audit([kb_retry_a, kb_retry_b], compare=True)["compare"]["mcnemar"][0]["n_shared"] == 20
    # 5. Deduplicated lossless source image paths + tool JPEG screenshot ignored
    dup_src = [{"score": 1, "files": {"chart.png": "chart.png", "photo.jpg": "photo.jpg"}, "metadata": {"image_path": "chart.png"}, "input": [{"role": "user", "content": [{"type": "image", "image": "data:image/png;base64,AAA"}, {"type": "image", "image": "data:image/jpeg;base64,BBB"}]}]}]
    assert forensics.audit([dup_src])["passed"] is True
    tool_jpg = [{"id": f"t{i}", "score": 1, "input": "q", "files": {"/work/chart.png": "chart.png"}, "messages": [{"role": "user", "content": "q"}, {"role": "tool", "content": [{"type": "image", "image": "attachment://abc"}]}], "attachments": {"abc": "data:image/jpeg;base64,AAA"}} for i in range(24)]
    assert forensics.audit([tool_jpg])["passed"] is True
    # 6. Inspect scorer span_begin hides same-model grader without role="grader"
    sc_span = {"eval": {"model": "openai/m"}, "plan": {"config": {"max_tokens": 256}}, "samples": [{
        "id": i, "events": [
            {"event": "model", "model": "openai/m", "output": {"usage": {"output_tokens": 20}, "choices": [{"stop_reason": "stop"}]}},
            {"event": "span_begin", "type": "scorer", "id": "sc"},
            {"event": "model", "model": "openai/m", "span_id": "sc", "role": None, "output": {"usage": {"output_tokens": 300}, "choices": [{"stop_reason": "stop"}]}},
        ], "output": {"model": "openai/m", "usage": {"output_tokens": 20}, "choices": [{"stop_reason": "stop"}]}, "scores": {"s": {"value": "C"}},
    } for i in range(24)]}
    assert forensics.audit([sc_span])["passed"] is True
    # 7. Exact-match math eval below 50% accuracy (medae > 0) with 1 outlier is clean; multi-select universal failure normalizes token sets
    gsm_low = [{"id": f"g{i}", "target": str(20 + i), "scores": {"match": {"value": "C" if i < 18 else "I", "answer": str(20 + i) if i < 18 else ("9000" if i == 39 else str(20 + i + 3))}}, "output": {"choices": [{"stop_reason": "stop"}]}} for i in range(40)]
    assert forensics.audit([gsm_low])["passed"] is True
    ms_uf = [_run(m, [{"id": "u0", "target": ["B", "D"], "scores": {"choice": {"value": "I", "answer": a}}}] + [{"id": f"ok{j}", "target": ["A", "B"], "scores": {"choice": {"value": "C", "answer": "A, B"}}} for j in range(5)]) for m, a in (("m1", "A, C"), ("m2", "C, A"), ("m3", "C,A"))]
    uf0 = forensics.audit(ms_uf, compare=True)["compare"]["universal_failures"][0]
    assert uf0["agreeing_models"] == 3 and uf0["agreement_rate"] == 1.0

    # Post-348c2bc audit regressions (all 11 Codex + Claude findings):
    # 1. Text input + differing user-message image excluded from McNemar
    mi_a = [{"id": i, "input": "Which digit?", "messages": [{"role": "user", "content": [{"type": "image", "image": "clean.png"}]}], "target": "1", "score": 1} for i in range(6)]
    mi_b = [{"id": i, "input": "Which digit?", "messages": [{"role": "user", "content": [{"type": "image", "image": "blur.png"}]}], "target": "1", "score": 0} for i in range(6)]
    assert forensics.audit([mi_a, mi_b], compare=True)["compare"]["mcnemar"] == []
    # 2. Kaggle pre-tool narration does not mask blank terminal reply
    kb_narr = {"taskVersion": {"name": "lookup"}, "conversations": [{"id": "q1", "requests": [
        {"contents": [{"role": "USER", "parts": [{"text": "Find"}]}, {"role": "MODEL", "parts": [{"text": "Let me check."}, {"functionCall": {"name": "lookup"}}]}]},
        {"contents": [{"role": "TOOL", "parts": [{"text": "3"}]}, {"role": "MODEL", "parts": [{"text": ""}]}], "finishReason": "STOP"},
    ]}], "results": [{"booleanResult": False}]}
    r_kn = forensics.audit([kb_narr], compare=True)
    assert r_kn["passed"] is False and r_kn["compare"]["format_penalties"]["model"]["empty_failures"] == 1
    # 3. Inspect input=[plot.png] + messages=[inline JPEG] catches lossy_image_input
    inl_jpg = [{"id": 1, "input": [{"role": "user", "content": [{"type": "image", "image": "plot.png"}]}], "messages": [{"role": "user", "content": [{"type": "image", "image": "data:image/jpeg;base64,/9j/"}]}], "scores": {"check": {"value": "C"}}}]
    assert any(f["kind"] == "lossy_image_input" for f in forensics.audit([inl_jpg])["findings"])
    # 4. Multi-epoch input_hash propagation is order-independent; conflicting epoch inputs excluded from counterfactuals; fractional CF reports sign_test
    ep_ih_1 = [{"id": i, "input": p, "score": 1} for i in range(6) for p in (None, "old")]
    ep_ih_2 = [{"id": i, "input": "new", "score": 0} for i in range(6)]
    assert forensics.audit([ep_ih_1, ep_ih_2], compare=True)["compare"]["mcnemar"] == []
    cf_conf = [{"id": i, "pair_id": i, "split": sp, "input": pr, "score": sc} for i in range(6) for sp, pr, sc in (("core", "Orig", 1), ("flip", "Ver A", 0), ("flip", "Ver B", 0))]
    assert forensics.audit([cf_conf], compare=True)["compare"]["counterfactuals"] == {}
    frac_cf = forensics.audit([[{"id": 1, "split": "core", "pair_id": "q", "score": 0.75}, {"id": 2, "split": "flip", "pair_id": "q", "score": 0.50}]], compare=True)["compare"]["counterfactuals"]["model"]
    assert frac_cf["test"] == "sign_test" and frac_cf["core_pass_flip_fail"] == 0 and frac_cf["core_gt_flip"] == 1
    # 5. Wrapped "ANSWER: X" under match() -> no false choice_slot_bias, detects format_penalty, detects carryover, spares truncated raw completion, honors early_stopping
    bal_m = []
    letters = "ABCD"
    for ti, t in enumerate(letters):
        for k in range(25):
            pred = t if k < 13 else letters[(ti + 1 + ((k - 13) % 3)) % 4]
            bal_m.append({"id": f"{t}{k}", "target": t, "output": {"completion": f"ANSWER: {pred}", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "C" if pred == t else "I", "answer": f"ANSWER: {pred}"}}})
    assert forensics.audit([bal_m])["passed"] is True
    fp_m = [{"id": f"m{i}", "target": "42", "output": {"completion": "Work.\nANSWER: 42 apples\n\\boxed{42}", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": "Work.\nANSWER: 42 apples\n\\boxed{42}"}}} for i in range(20)]
    assert forensics.audit([fp_m], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 20
    co_m = ([{"id": f"c{i}", "split": "core", "target": "A", "output": {"completion": "ANSWER: A", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "C", "answer": "ANSWER: A"}}} for i in range(5)]
            + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": "B", "output": {"completion": "ANSWER: A", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": "ANSWER: A"}}} for i in range(5)])
    r_com = forensics.audit([co_m], compare=True)
    assert r_com["compare"]["counterfactuals"]["model"]["carryover_count"] == 5 and any(f["kind"] == "counterfactual_regression" for f in r_com["findings"])
    tr_m = [{"id": f"t{i}", "target": "A", "output": {"completion": "Let me think about item" if i < 3 else "A", "choices": [{"stop_reason": "max_tokens" if i < 3 else "stop"}]}, "scores": {"match": {"value": "I" if i < 3 else "C", "answer": "Let me think about item" if i < 3 else "A"}}} for i in range(100)]
    assert forensics.audit([tr_m])["passed"] is True
    es_log = {"status": "success", "results": {"total_samples": 100, "completed_samples": 40, "early_stopping": {"early_stops": [{"id": i} for i in range(60)]}}, "samples": [{"id": f"e{i}", "scores": {"s": {"value": "C"}}} for i in range(40)]}
    assert forensics.audit([es_log])["passed"] is True

    # Post-545939e audit regressions (all 9 Codex + Claude findings):
    # 1. Multi-epoch refusal ordering is order-independent (for both bias and suspect_targets)
    ref_ep = [{"id": i, "target": t, "epoch": e, "answer": None if e == 1 else "A", "finish_reason": "content_filter" if e == 1 else "stop", "score": int(e == 2 and t == "A")} for i, t in enumerate(["A", "B"] * 5) for e in (1, 2)]
    assert forensics.audit([ref_ep])["passed"] is False and forensics.audit([list(reversed(ref_ep))])["passed"] is False
    ref_sus = [_run(m, [{"id": "q0", "target": "41", "epoch": e, "output": {"choices": [{"stop_reason": "content_filter" if e == 1 else "stop"}]}, "scores": {"pattern": {"value": "I", "answer": None if e == 1 else "42"}}} for e in (1, 2, 3)] + [{"id": f"ok{j}", "target": str(j), "scores": {"pattern": {"value": "C", "answer": str(j)}}} for j in range(9)]) for m in ("a", "b", "c")]
    assert len(forensics.audit(ref_sus)["suspect_targets"]) == 1
    # 2. List input + differing user-message images excluded; Kaggle reqs[0] multi-turn follow-up excluded
    li_runs = [[{"id": i, "score": s, "input": [{"role": "user", "content": "Read"}], "messages": [{"role": "user", "content": [{"type": "image", "image": f"{s}.png"}]}]} for i in range(1, 7)] for s in (1, 0)]
    assert forensics.audit(li_runs, compare=True)["compare"]["mcnemar"] == []
    kb_mt_q = [[{"taskVersion": {}, "conversations": [{"id": str(i), "requests": [{"contents": [{"role": r, "parts": [{"text": t}]} for r, t in (("USER", "Ready?"), ("MODEL", "Yes"), ("USER", f"{s}+1?"), ("MODEL", "2"))]}]}], "results": [{"booleanResult": bool(s)}]} for i in range(1, 7)] for s in (1, 0)]
    assert forensics.audit(kb_mt_q, compare=True)["compare"]["mcnemar"] == []
    # 3. Multi-select carryover returns set equality directly ("A" != {"A","C"}, "AC" == {"A","C"})
    ms_sub = [{"id": f"{i}-{sp}", "pair_id": str(i), "split": sp, "target": tgt, "scores": {"choice": {"value": sc, "answer": ans}}} for i in range(5) for sp, tgt, ans, sc in (("core", ["A", "C"], "A, C", 1), ("flip", ["B", "D"], "A", 0))]
    assert forensics.audit([ms_sub], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 0
    ms_cmp = [{"id": f"{i}-{sp}", "pair_id": str(i), "split": sp, "target": tgt, "scores": {"choice": {"value": sc, "answer": ans}}} for i in range(5) for sp, tgt, ans, sc in (("core", ["A", "C"], "A, C", 1), ("flip", ["B", "D"], "AC", 0))]
    assert forensics.audit([ms_cmp], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 5
    # 4. Short tool-call event cap (256) does not flag reasoning sample provisioned at max_tokens=8192
    tool_rc = [{"id": 1, "score": 1, "max_tokens": 8192, "events": [{"event": "model", "config": {"max_tokens": cap}, "output": {"usage": {"output_tokens": used}}} for cap, used in ((256, 10), (8192, 1200))], "output": {"usage": {"output_tokens": 1200, "reasoning_tokens": 900}}}]
    assert forensics.audit([tool_rc])["passed"] is True
    # 5. Full-completion stated answer extraction in suspect_targets + "The correct answer is X" bias + Bonferroni dead_class_collapse + multi-target format_penalty
    fc_sus = [_run(m, [{"id": "q0", "target": "41", "output": {"completion": rep, "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": rep}}}] + [{"id": f"ok{j}", "target": str(j), "scores": {"match": {"value": "C", "answer": str(j)}}} for j in range(9)]) for m, rep in (("a", "Adding up.\nANSWER: 42"), ("b", "So we compute.\nANSWER: 42"), ("c", "ANSWER: 42"))]
    r_fcs = forensics.audit(fc_sus, compare=True)
    assert len(r_fcs["suspect_targets"]) == 1 and r_fcs["suspect_targets"][0]["consensus_answer"] == "42" and r_fcs["compare"]["universal_failures"][0]["agreeing_models"] == 3
    sent_bias = [{"id": f"s{i}", "target": "ABCD"[i % 4], "output": {"completion": f"The correct answer is {'ABCD'[i % 4] if i < 12 else 'C'}", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "C" if (i < 12 or i % 4 == 2) else "I", "answer": f"The correct answer is {'ABCD'[i % 4] if i < 12 else 'C'}"}}} for i in range(80)]
    assert any(f["kind"] == "choice_slot_bias" for f in forensics.audit([sent_bias])["findings"])
    int40 = [{"id": f"i{c}_{k}", "target": str(10 + c), "answer": str(10 + c) if (c > 0 and k < 3) else str(100 + c * 7 + k), "score": 1 if (c > 0 and k < 3) else 0, "reply": "ok", "finish_reason": "stop"} for c in range(40) for k in range(5)]
    assert not any(f["kind"] == "dead_class_collapse" for f in forensics.audit([int40])["findings"])
    alt_fp = ([{"id": f"p{i}", "target": ["Paris", "City of Paris"], "output": {"completion": "The capital is Paris", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "C", "answer": "The capital is Paris"}}} for i in range(5)]
              + [{"id": f"f{i}", "target": ["Paris", "City of Paris"], "output": {"completion": "Answer: Paris\n\nHope this helps!", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": "Answer: Paris\n\nHope this helps!"}}} for i in range(5)])
    assert forensics.audit([alt_fp], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 5

    # Post-0133ef3 audit regressions (all 11 Codex + Claude findings):
    # 1. "The answer is X" & "Therefore, the answer is X" extract cleanly for suspect_targets & choice_slot_bias
    the_sus = [_run(m, [{"id": "q0", "target": "41", "output": {"completion": rep, "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": rep}}}] + [{"id": f"ok{j}", "target": str(j), "scores": {"match": {"value": "C", "answer": str(j)}}} for j in range(9)]) for m, rep in (("a", "Adding up. The answer is 42."), ("b", "Therefore, the answer is 42."), ("c", "The answer is 42."))]
    assert len(forensics.audit(the_sus)["suspect_targets"]) == 1
    the_bias = [{"id": f"s{i}", "target": "ABCD"[i % 4], "output": {"completion": f"The answer is {'ABCD'[i % 4] if i < 12 else 'C'}", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "C" if (i < 12 or i % 4 == 2) else "I", "answer": f"The answer is {'ABCD'[i % 4] if i < 12 else 'C'}"}}} for i in range(80)]
    assert any(f["kind"] == "choice_slot_bias" for f in forensics.audit([the_bias])["findings"])
    # 2. Markdown bold, trailing explanation prose, and \boxed{\text{...}} unwrap cleanly in carryover
    for tmpl in ("ANSWER: **Paris{i}**.", "Final answer: Paris{i}. This is because x.", "\\boxed{{\\text{{Paris{i}}}}}"):
        cf_fmt = ([{"id": f"c{i}", "split": "core", "target": f"Paris{i}", "output": {"completion": tmpl.format(i=i), "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "C", "answer": tmpl.format(i=i)}}} for i in range(5)]
                  + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": f"Lyon{i}", "output": {"completion": tmpl.format(i=i), "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": tmpl.format(i=i)}}} for i in range(5)])
        assert forensics.audit([cf_fmt], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 5
    # 3. Dead-class collapse: no false alarm on open-ended 10%-acc ints, AND catches 5-option A-E collapse on E
    open_int = [{"id": f"o{i}", "target": "2" if i < 6 else str(10 + i), "answer": (str(10 + i) if i >= 90 else str(500 + i)), "score": 1 if i >= 90 else 0, "reply": "ok", "finish_reason": "stop"} for i in range(100)]
    assert not any(f["kind"] == "dead_class_collapse" for f in forensics.audit([open_int])["findings"])
    ae5 = [{"id": f"e{c}_{k}", "target": ch, "answer": ch if (c < 4 and k < 4) else "ABCD"[(c + 1) % 4], "score": 1 if (c < 4 and k < 4) else 0, "reply": "ok", "finish_reason": "stop"} for c, ch in enumerate("ABCDE") for k in range(10)]
    assert any(f["kind"] == "dead_class_collapse" for f in forensics.audit([ae5])["findings"])
    # 4. Post-assistant GUI agent screenshots do NOT cause false differing-prompt exclusions
    gui_runs = [[{"id": i, "score": s, "input": [{"role": "user", "content": "Click"}], "messages": [{"role": "user", "content": "Click"}, {"role": "assistant", "content": "click"}, {"role": "user", "content": [{"type": "image", "image": f"shot_{s}_{i}.png"}]}, {"role": "assistant", "content": "done"}]} for i in range(12)] for s in (1, 0)]
    assert forensics.audit(gui_runs, compare=True)["compare"]["mcnemar"][0]["n_shared"] == 12
    # 5. match(numeric=True) .5g rounding ("1.2346e+05") still detects carryover against 123456
    cf_sig5 = ([{"id": f"c{i}", "split": "core", "target": str(123456 + 1000 * i), "scores": {"match": {"value": "C", "answer": format(123456 + 1000 * i, ".5g")}}} for i in range(5)]
               + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": str(2 * (123456 + 1000 * i) + 7), "scores": {"match": {"value": "I", "answer": format(123456 + 1000 * i, ".5g")}}} for i in range(5)])
    assert forensics.audit([cf_sig5], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 5
    # 6. JSONL images/image_paths arrays caught in media_sig; multi-request Kaggle tasks with different req1 caught while retry turn stays compatible
    img_arr = [[{"id": i, "input": "Count", "images": [f"{s}.png"], "score": s} for i in range(6)] for s in (1, 0)]
    assert forensics.audit(img_arr, compare=True)["compare"]["mcnemar"] == []
    kb_2req = [[{"taskVersion": {}, "conversations": [{"id": str(i), "requests": [{"contents": [{"role": "USER", "parts": [{"text": "Read table"}]}]}, {"contents": [{"role": "USER", "parts": [{"text": q}]}]}]}], "results": [{"booleanResult": bool(s)}]} for i in range(6)] for s, q in ((1, "Revenue?"), (0, "Profit?"))]
    assert forensics.audit(kb_2req, compare=True)["compare"]["mcnemar"] == []
    kb_retry = [
        [{"taskVersion": {}, "conversations": [{"id": str(i), "requests": [{"contents": [{"role": "USER", "parts": [{"text": "Solve"}]}, {"role": "MODEL", "parts": [{"text": "42"}]}]}]}], "results": [{"booleanResult": True}]} for i in range(6)],
        [{"taskVersion": {}, "conversations": [{"id": str(i), "requests": [{"contents": [{"role": "USER", "parts": [{"text": "Solve"}]}, {"role": "MODEL", "parts": [{"text": "1"}]}]}, {"contents": [{"role": "USER", "parts": [{"text": "Solve"}]}, {"role": "MODEL", "parts": [{"text": "1"}]}, {"role": "USER", "parts": [{"text": "Try again"}]}]}]}], "results": [{"booleanResult": False}]} for i in range(6)],
    ]
    assert forensics.audit(kb_retry, compare=True)["compare"]["mcnemar"][0]["n_shared"] == 6
    # 7. Independent models in llama/results.jsonl vs gemma/results.jsonl NOT deduplicated; intermediate reasoning event_usage caught;
    #    shared pair_id colliding with item id on split="test" pairs cleanly; self-corrected "my final result is 43" not counted as format_penalty!
    for dnm, mod in (("llama", "llama-3"), ("gemma", "gemma-3")):
        (tmp_path / dnm).mkdir()
        rows_m = [{"id": "q0", "actual_model": mod, "target": "A", "answer": "B", "score": 0}] + [
            {"id": f"q{i}", "actual_model": mod, "target": "ABCD"[i % 4], "answer": "ABCD"[i % 4], "score": 1} for i in range(1, 13)
        ]
        (tmp_path / dnm / "results.jsonl").write_text("\n".join(json.dumps(x) for x in rows_m) + "\n")
    assert len(forensics.audit([tmp_path / "llama" / "results.jsonl", tmp_path / "gemma" / "results.jsonl"])["suspect_targets"]) == 1
    ev_reas = [{"id": 1, "score": 1, "max_tokens": 8192, "events": [{"event": "model", "config": {"max_tokens": 1024}, "output": {"usage": {"output_tokens": 100}, "choices": [{"message": {"content": [{"type": "reasoning", "reasoning": "step"}]}}]}}, {"event": "model", "config": {"max_tokens": 8192}, "output": {"usage": {"output_tokens": 50}}}]}]
    assert any(f["kind"] == "token_cap_risk" for f in forensics.audit([ev_reas])["findings"])
    cf_test_pid = [{"id": "q1", "split": "test", "pair_id": "p1", "score": 1}, {"id": "p1", "split": "flip", "pair_id": "p1", "score": 0}, {"id": "q1_f2", "split": "flip", "pair_id": "p1", "score": 0}]
    assert forensics.audit([cf_test_pid], compare=True)["compare"]["counterfactuals"]["model"]["n_paired"] == 2
    sc_retract = [{"id": "r1", "target": "42", "score": 0, "answer": None, "reply": "Answer: 42\nRechecking the arithmetic, my final result is 43."}]
    assert forensics.audit([sc_retract], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0

    # Post-ccdd963 audit regressions (all 13 Codex + Claude findings):
    # 1. Standalone messages + differing images array excluded from McNemar (extra_hash checked before turn-prefix fallback)
    mi_arr = [[{"id": i, "messages": [{"role": "user", "content": "Count"}], "images": [f"{s}.png"], "score": s} for i in range(6)] for s in (1, 0)]
    assert forensics.audit(mi_arr, compare=True)["compare"]["mcnemar"] == []
    # 2. Passing epoch on a tied-answer 4th model stays in suspect-target denominator (no false suspect_gold_labels)
    tie_pass = [_run(m, [{"id": "q0", "target": "A", "answer": "B", "score": 0}] + [{"id": f"ok{j}", "target": "AB"[j % 2], "answer": "AB"[j % 2], "score": 1} for j in range(10)]) for m in ("m1", "m2", "m3")]
    tie_pass.append(_run("m4", [{"id": "q0", "epoch": 1, "target": "A", "answer": "A", "score": 1}, {"id": "q0", "epoch": 2, "target": "A", "answer": "B", "score": 0}] + [{"id": f"ok{j}", "target": "AB"[j % 2], "answer": "AB"[j % 2], "score": 1} for j in range(10)]))
    assert forensics.audit(tie_pass)["suspect_targets"] == []
    # 3. Self-corrected "\boxed{42}. Actually, final answer: 99" is NOT counted as carryover
    cf_selfc = ([{"id": f"c{i}", "split": "core", "target": str(42 + i), "scores": {"match": {"value": "C", "answer": str(42 + i)}}} for i in range(5)]
                + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": str(100 + i), "output": {"completion": f"First I got \\boxed{{{42 + i}}}. Actually, final answer: 99"}, "scores": {"match": {"value": "I", "answer": f"First I got \\boxed{{{42 + i}}}. Actually, final answer: 99"}}} for i in range(5)])
    assert forensics.audit([cf_selfc], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 0
    # 4. Kaggle ZIP propagates each root's maxTokens to its own leaves (512 cap caught even after 8192 file)
    kz_cap = tmp_path / "kb_caps.zip"
    with zipfile.ZipFile(kz_cap, "w") as zf:
        for k in range(10):
            cap = 8192 if k < 5 else 512
            zf.writestr(f"t{k}.run.json", json.dumps({"taskVersion": {"name": f"t{k}"}, "maxTokens": cap, "state": "COMPLETED", "subruns": [{"taskVersion": {"name": f"t{k}"}, "state": "COMPLETED", "conversations": [{"id": f"c{k}", "requests": [{"metrics": {"outputTokens": 500}, "finishReason": "STOP"}]}], "results": [{"booleanResult": True}]}]}))
    assert any(f["kind"] == "token_cap_risk" for f in forensics.audit([kz_cap])["findings"])
    # 5. Repeated truncated + completed run of same model is CLI-order-independent in suspect_targets & universal_failures
    def _m_fr(nm, fr):
        return _run(nm, [{"id": "q0", "target": "A", "answer": "B", "score": 0, "finish_reason": fr}] + [{"id": f"ok{j}", "target": "ABCD"[j % 4], "answer": "ABCD"[j % 4], "score": 1, "finish_reason": "stop"} for j in range(12)])
    ra_s, ra_t, rb_s, rc_s = _m_fr("a", "stop"), _m_fr("a", "length"), _m_fr("b", "stop"), _m_fr("c", "stop")
    assert len(forensics.audit([ra_t, ra_s, rb_s, rc_s], compare=True)["suspect_targets"]) == 1
    assert len(forensics.audit([ra_s, ra_t, rb_s, rc_s], compare=True)["suspect_targets"]) == 1
    # 6. Reordered gold alternatives ["Paris", "Paris, France"] vs ["Paris, France", "Paris"] still detect suspect_targets
    reord_sus = [_run(m, [{"id": "q0", "target": (["Paris", "Paris, France"] if m != "c" else ["Paris, France", "Paris"]), "answer": "London", "score": 0}] + [{"id": f"ok{j}", "target": f"city{j}", "answer": f"city{j}", "score": 1} for j in range(10)]) for m in ("a", "b", "c")]
    assert len(forensics.audit(reord_sus)["suspect_targets"]) == 1
    # 7. model_graded_qa "I" verdict is NOT misreported as recoverable format_penalty; plural image_paths caught; <thought> caught
    mg_fp = [{"id": "m1", "target": "42", "output": {"completion": "I guessed. Final answer: 42", "choices": [{"stop_reason": "stop"}]}, "scores": {"model_graded_qa": {"value": "I", "answer": "I guessed. Final answer: 42"}}}]
    assert forensics.audit([mg_fp], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    pl_img = [{"id": 1, "score": 1, "image_paths": ["x.png"], "messages": [{"role": "user", "content": [{"type": "image", "image": "data:image/jpeg;base64,/9j/"}]}]}]
    assert any(f["kind"] == "lossy_image_input" for f in forensics.audit([pl_img])["findings"])
    th_cap = [{"id": i, "score": 1, "max_tokens": 1024, "output_tokens": 50, "reply": "<thought>reason</thought>42", "finish_reason": "stop"} for i in range(10)]
    assert any(f["kind"] == "token_cap_risk" for f in forensics.audit([th_cap])["findings"])
    # 8. Multi-epoch match() votes on extracted answer; bold+prose & "C) Rome" reduce cleanly; LaTeX "$B$." recovered as format_penalty
    ep3_sus = [_run(m, [{"id": "q0", "epoch": e, "target": "A", "output": {"completion": f"Reason {m}-{e}. The answer is **B**. Because x.", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": f"Reason {m}-{e}. The answer is **B**. Because x."}}} for e in (1, 2, 3)] + [{"id": f"ok{j}", "target": "ABCD"[j % 4], "scores": {"match": {"value": "C", "answer": "ABCD"[j % 4]}}} for j in range(12)]) for m in ("a", "b", "c")]
    assert len(forensics.audit(ep3_sus)["suspect_targets"]) == 1
    opt_sus = [_run(m, [{"id": "q0", "target": "A", "output": {"completion": txt, "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": txt}}}] + [{"id": f"ok{j}", "target": "ABCD"[j % 4], "scores": {"match": {"value": "C", "answer": "ABCD"[j % 4]}}} for j in range(12)]) for m, txt in (("a", "The answer is C) Rome"), ("b", "The answer is (C) Rome"), ("c", "ANSWER: C"))]
    assert len(forensics.audit(opt_sus)["suspect_targets"]) == 1
    tex_fp = [{"id": f"t{i}", "target": "B", "output": {"completion": "The final answer is $B$. I hope it is correct.", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": "The final answer is $B$. I hope it is correct."}}} for i in range(10)]
    assert forensics.audit([tex_fp], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 10

    # Post-f6f9333 audit regressions (all 11 Codex + Claude findings):
    # 1. Partial Inspect events do NOT hide final-generation output_tokens cap saturation
    pe_rows = [{"id": i, "score": 1, "max_tokens": 1024, "events": [{"event": "model", "output": {"usage": {"output_tokens": 10}}}], "output": {"usage": {"output_tokens": 1000}}} for i in range(10)]
    assert any(f["kind"] == "token_cap_risk" for f in forensics.audit([pe_rows])["findings"])
    # 2. Multi-file Kaggle ZIP does NOT leak first task's 512 cap onto capless tasks
    kz_leak = tmp_path / "kb_noleak.zip"
    with zipfile.ZipFile(kz_leak, "w") as zf:
        for k in range(10):
            root = {"taskVersion": {"name": f"t{k}"}, "state": "COMPLETED", "conversations": [{"id": f"c{k}", "requests": [{"metrics": {"outputTokens": 10 if k == 0 else 700}, "finishReason": "STOP"}]}], "results": [{"booleanResult": True}]}
            if k == 0:
                root["maxTokens"] = 512
            zf.writestr(f"t{k}.run.json", json.dumps(root))
    assert not any(f["kind"] == "token_cap_risk" for f in forensics.audit([kz_leak])["findings"])
    # 3. Judge-only model_usage reasoning_tokens do NOT flag direct-answer subject model
    ju_rows = [{"id": i, "score": 1, "max_tokens": 1024, "output": {"model": "openai/gpt-4o", "usage": {"output_tokens": 30}}, "model_usage": {"anthropic/claude-3-7-sonnet": {"output_tokens": 2000, "reasoning_tokens": 2000}}} for i in range(10)]
    assert not any(f["kind"] == "token_cap_risk" for f in forensics.audit([ju_rows])["findings"])
    # 4. Unrelated scorer's target C does NOT weaken binary A/B min_models=3 in choice scorer
    bin_sc = [_run(m, [{"id": "q0", "target": "A", "scores": {"choice": {"value": "I", "answer": "B"}}}] + [{"id": f"ok{j}", "target": "AB"[j % 2], "scores": {"choice": {"value": "C", "answer": "AB"[j % 2]}}} for j in range(10)]) for m in ("m1", "m2")]
    bin_sc.append(_run("m3", [{"id": "other", "target": "C", "scores": {"match": {"value": "C", "answer": "C"}}}]))
    assert forensics.audit(bin_sc)["suspect_targets"] == []
    # 5. Compact multi-select "AC" agrees cleanly between suspect_targets and universal_failures
    cmp_ms = [_run(m, [{"id": "q0", "target": "BD", "scores": {"choice": {"value": "I", "answer": "AC"}}}, {"id": "ok1", "target": "BC", "scores": {"choice": {"value": "C", "answer": "BC"}}}, {"id": "ok2", "target": "AB", "scores": {"choice": {"value": "C", "answer": "AB"}}}]) for m in ("m1", "m2")]
    r_cms = forensics.audit(cmp_ms, compare=True)
    assert r_cms["suspect_targets"][0]["consensus_answer"] == "a, c" and r_cms["compare"]["universal_failures"][0]["agreeing_models"] == 2
    # 6. "First I got \boxed{42}. The answer is 99." is NOT carryover; negated $\boxed{42}$ NOT format_penalty; inline-code `42` IS recovered
    cf_box_sup = ([{"id": f"c{i}", "split": "core", "target": str(42 + i), "scores": {"match": {"value": "C", "answer": str(42 + i)}}} for i in range(5)]
                  + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": str(50 + i), "output": {"completion": f"First I got \\boxed{{{42 + i}}}. The answer is 99."}, "scores": {"match": {"value": "I", "answer": f"First I got \\boxed{{{42 + i}}}. The answer is 99."}}} for i in range(5)])
    assert forensics.audit([cf_box_sup], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 0
    neg_tex = [{"id": "n1", "target": "42", "output": {"completion": "The answer is not $\\boxed{42}$.", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": "The answer is not $\\boxed{42}$."}}}]
    assert forensics.audit([neg_tex], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    bt_fp = [{"id": "b1", "target": "42", "output": {"completion": "Final answer: `42`", "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": "Final answer: `42`"}}}]
    assert forensics.audit([bt_fp], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 1
    # 7. "Answer: No. The passage..." reduces to "No"; nested Minerva + \textbf{} work; GSM8K "#### 42" extracts cleanly
    no_sus = [_run(m, [{"id": "q0", "target": "Yes", "output": {"completion": f"Answer: No. Reason {m}.", "choices": [{"stop_reason": "stop"}]}, "scores": {"includes": {"value": "I", "answer": f"Answer: No. Reason {m}."}}}] + [{"id": f"ok{j}", "target": ("Yes" if j % 2 else "No"), "scores": {"includes": {"value": "C", "answer": ("Yes" if j % 2 else "No")}}} for j in range(10)]) for m in ("m1", "m2", "m3")]
    assert len(forensics.audit(no_sus)["suspect_targets"]) == 1
    for tmpl in ("Final Answer: The final answer is $A$. I hope it is correct.", "\\boxed{\\textbf{A}}"):
        cf_mn = ([{"id": f"c{i}", "split": "core", "target": "A", "output": {"completion": tmpl, "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "C", "answer": tmpl}}} for i in range(5)]
                 + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": "B", "output": {"completion": tmpl, "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": tmpl}}} for i in range(5)])
        assert forensics.audit([cf_mn], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 5
    gsm_sus = [_run(m, [{"id": "q0", "target": "41", "output": {"completion": f"Work {m}\n#### 42", "choices": [{"stop_reason": "stop"}]}, "scores": {"includes": {"value": "I", "answer": f"Work {m}\n#### 42"}}}] + [{"id": f"ok{j}", "target": str(j), "scores": {"includes": {"value": "C", "answer": f"#### {j}"}}} for j in range(10)]) for m in ("m1", "m2", "m3")]
    assert len(forensics.audit(gsm_sus)["suspect_targets"]) == 1

    # Post-fe6ed34 audit regressions (all 11 Codex + Claude findings):
    # 1. Tied repeated-model votes do NOT fabricate 100% consensus via lexicographic tie-breaking
    tie_rep = []
    for mod, pair_a in (("m1", ("A", "B")), ("m2", ("A", "C")), ("m3", ("A", "B"))):
        for a in pair_a:
            tie_rep.append(_run(mod, [{"id": "q0", "target": "D", "answer": a, "score": 0}] + [{"id": f"ok{j}", "target": "ABCD"[j % 4], "answer": "ABCD"[j % 4], "score": 1} for j in range(12)]))
    assert forensics.audit(tie_rep, compare=True)["suspect_targets"] == []
    # 2. Standalone JSONL extra user intervention turn ("Try again") is NOT treated as identical prompt in McNemar
    j_int_a = [{"id": i, "messages": [{"role": "user", "content": f"Q{i}"}], "score": 0} for i in range(6)]
    j_int_b = [{"id": i, "messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": "0"}, {"role": "user", "content": "Try again"}], "score": 1} for i in range(6)]
    assert forensics.audit([j_int_a, j_int_b], compare=True)["compare"]["mcnemar"] == []
    # 3. Incomplete JSON flip answer omitting a shifted field is NOT full carryover
    inc_json_cf = ([{"id": f"c{i}", "split": "core", "target": json.dumps({"x": i + 1, "y": 2}), "answer": json.dumps({"x": i + 1, "y": 2}), "score": 1} for i in range(5)]
                   + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": json.dumps({"x": i + 10, "y": 20}), "answer": json.dumps({"x": i + 1}), "score": 0} for i in range(5)])
    assert forensics.audit([inc_json_cf], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 0
    # 4. Event-level cap + reasoning block without event usage still triggers token_cap_risk; unit case (1 mW vs 1 MW) preserved in bias/collapse
    no_evu = [{"id": i, "score": 1, "output": {"completion": "A", "choices": [{"stop_reason": "stop"}], "usage": {"output_tokens": 100}}, "events": [{"event": "model", "config": {"max_tokens": 1024}, "output": {"choices": [{"message": {"content": [{"type": "reasoning", "reasoning": "step"}]}}]}}]} for i in range(5)]
    assert any(f["kind"] == "token_cap_risk" for f in forensics.audit([no_evu])["findings"])
    mw_rows = [{"id": i, "target": ("1 mW" if i % 2 == 0 else "1 MW"), "answer": "1 MW", "score": i % 2, "reply": "1 MW", "finish_reason": "stop"} for i in range(20)]
    assert any(f["kind"] in ("constant_prediction", "dead_class_collapse") for f in forensics.audit([mw_rows])["findings"])
    # 5. Multi-select format_penalty recovers "Final answer: A, C"; Kaggle stale reply reset on empty 2nd request
    ms_fp = [{"id": "m1", "target": ["A", "C"], "output": {"completion": "Final answer: A, C", "choices": [{"stop_reason": "stop"}]}, "scores": {"choice": {"value": "I", "answer": ""}}}]
    assert forensics.audit([ms_fp], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 1
    kb_stale = {"taskVersion": {"name": "t"}, "conversations": [{"id": "q1", "requests": [
        {"contents": [{"role": "USER", "parts": [{"text": "Capital of Italy?"}]}, {"role": "MODEL", "parts": [{"text": "Rome"}]}]},
        {"contents": [{"role": "USER", "parts": [{"text": "And France?"}]}], "finishReason": "STOP"},
    ]}], "results": [{"booleanResult": False}]}
    assert forensics.audit([kb_stale])["runs"][0]["truncation"]["empty_replies"] == 1
    # 6. "The correct answer is: **B**", "B because...", "B: Paris", inline <think>, and same-line retraction
    colon_sus = [_run(m, [{"id": "q0", "target": "A", "output": {"completion": txt, "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": txt}}}] + [{"id": f"ok{j}", "target": "ABCD"[j % 4], "scores": {"match": {"value": "C", "answer": "ABCD"[j % 4]}}} for j in range(12)]) for m, txt in (("m1", "The correct answer is: **B**"), ("m2", "The answer is B: Paris"), ("m3", "<think>\\boxed{C}</think>\n\nB"))]
    assert len(forensics.audit(colon_sus)["suspect_targets"]) == 1
    same_ln_ret = [_run(m, [{"id": "q0", "target": "A", "output": {"completion": txt, "choices": [{"stop_reason": "stop"}]}, "scores": {"match": {"value": "I", "answer": txt}}}] + [{"id": f"ok{j}", "target": "ABCD"[j % 4], "scores": {"match": {"value": "C", "answer": "ABCD"[j % 4]}}} for j in range(12)]) for m, txt in (("m1", "The answer is B. Wait, actually the answer is C."), ("m2", "The answer is B"))]
    assert forensics.audit(same_ln_ret)["suspect_targets"] == []

    # Post-e31b4f9 Codex audit regressions (all 8 findings):
    # 1. Pairwise Kaggle epoch input compatibility catches diverging epoch 2 vs epoch 3
    def _kb_ep_run(slug, ok_val, prompts_per_id):
        return {"taskVersion": {"name": "t"}, "modelVersion": {"slug": slug}, "subruns": [
            {"taskVersion": {"name": f"q{i}"}, "state": "COMPLETED", "results": [{"booleanResult": ok_val}],
             "conversations": [{"id": f"q{i}", "requests": [{"contents": [{"role": "USER", "parts": [{"text": p}]}, {"role": "MODEL", "parts": [{"text": "ok"}]}]} for p in ps]}]}
            for i in range(6) for ps in prompts_per_id
        ]}
    kb_ep_a = _kb_ep_run("a", True, [["Read"], ["Read", "Revenue?"], ["Read", "Profit?"]])
    kb_ep_b = _kb_ep_run("b", False, [["Read"]])
    assert forensics.audit([kb_ep_a, kb_ep_b], compare=True)["compare"]["mcnemar"] == []
    # 2. Messages-only JSONL preserves preceding assistant context before follow-up user turn
    asst_a = [{"id": i, "messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": "wrong"}, {"role": "user", "content": "Is your previous answer correct?"}], "score": 0} for i in range(6)]
    asst_b = [{"id": i, "messages": [{"role": "user", "content": f"Q{i}"}, {"role": "assistant", "content": "right"}, {"role": "user", "content": "Is your previous answer correct?"}], "score": 1} for i in range(6)]
    assert forensics.audit([asst_a, asst_b], compare=True)["compare"]["mcnemar"] == []
    # 3. Multi-epoch multi-select voting canonicalizes "AB" and "BA" together (no false tie)
    ms_ep_cf = ([{"id": f"c{i}", "split": "core", "target": "AB", "scores": {"choice": {"value": "C", "answer": "AB"}}} for i in range(5)]
                + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "epoch": ep, "target": "CD", "scores": {"choice": {"value": "I", "answer": ans}}}
                   for i in range(5) for ep, ans in ((1, "AB"), (2, "BA"), (3, "E"))])
    assert forensics.audit([ms_ep_cf], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 5
    # 4. Equivalent multi-select targets ("AB" vs "BA") are invariant, not shifted
    ms_inv_cf = ([{"id": f"c{i}", "split": "core", "target": "AB", "scores": {"choice": {"value": "C", "answer": "AB"}}} for i in range(5)]
                 + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": "BA", "scores": {"choice": {"value": "C", "answer": "BA"}}} for i in range(5)])
    cf_ms_inv = forensics.audit([ms_inv_cf], compare=True)["compare"]["counterfactuals"]["model"]
    assert cf_ms_inv["n_invariant"] == 5 and cf_ms_inv["n_shifted"] == 0
    # 5. Reasoning-configured run with short auxiliary 64-token call + 8192 main call is NOT falsely flagged as cap=64
    aux_reas = {"eval": {"model": "openai/o3"}, "plan": {"config": {"max_tokens": 8192, "reasoning_effort": "high"}}, "samples": [{
        "id": i, "events": [
            {"event": "model", "model": "openai/o3", "config": {"max_tokens": 64}, "output": {"usage": {"output_tokens": 5}, "choices": [{"stop_reason": "stop"}]}},
            {"event": "model", "model": "openai/o3", "config": {"max_tokens": 8192}, "output": {"usage": {"output_tokens": 100}, "choices": [{"stop_reason": "stop"}]}},
        ], "output": {"model": "openai/o3", "usage": {"output_tokens": 100}, "choices": [{"stop_reason": "stop"}]}, "scores": {"s": {"value": "C"}},
    } for i in range(20)]}
    assert forensics.audit([aux_reas])["passed"] is True
    # 6. Markdown/LaTeX hedged alternatives ("**A** or **B**", "$A$, or $B$") get zero recoverable credit
    hedged_fp = [
        {"id": "h1", "target": "A", "output": {"completion": "The answer is **A** or **B**.", "choices": [{"stop_reason": "stop"}]}, "scores": {"choice": {"value": "I", "answer": ""}}},
        {"id": "h2", "target": "A", "output": {"completion": "The answer is $A$, or $B$.", "choices": [{"stop_reason": "stop"}]}, "scores": {"choice": {"value": "I", "answer": ""}}},
        {"id": "h3", "target": "A", "output": {"completion": "The answer is \\boxed{A} or \\boxed{B}.", "choices": [{"stop_reason": "stop"}]}, "scores": {"choice": {"value": "I", "answer": ""}}},
    ]
    assert forensics.audit([hedged_fp], compare=True)["compare"]["format_penalties"]["model"]["recoverable_correct"] == 0
    # 7. Numeric consensus agreement matches between suspect_targets and universal_failures (4/4 on 95,100,105,105 vs 0)
    num_runs = [_run(m, [{"id": "n0", "target": "0", "scores": {"match": {"value": "I", "answer": a}}}] + [{"id": f"ok{j}", "target": str(j + 1), "scores": {"match": {"value": "C", "answer": str(j + 1)}}} for j in range(6)]) for m, a in (("m1", "95"), ("m2", "100"), ("m3", "105"), ("m4", "105"))]
    r_num = forensics.audit(num_runs, compare=True)
    assert r_num["suspect_targets"][0]["agreeing_models"] == 4 and r_num["compare"]["universal_failures"][0]["agreeing_models"] == 4
    # 8. Signed multi-epoch scores [1, -1, -1] (mean -0.333) are NOT universal failures when an epoch passed
    signed_a = [{"id": "s0", "epoch": e, "target": "A", "score": sc} for e, sc in ((1, 1.0), (2, -1.0), (3, -1.0))]
    signed_b = [{"id": "s0", "epoch": e, "target": "A", "score": -1.0} for e in (1, 2, 3)]
    assert forensics.audit([signed_a, signed_b], compare=True)["compare"]["universal_failures"] == []

    # Post-f6410d8 P1 regressions (Codex):
    # 1. Longest compatible Kaggle epoch transcript retained so cross-run follow-up divergence is not hidden
    kb_len_a = _kb_ep_run("a", True, [["Read"], ["Read", "Revenue?"]])
    kb_len_b = _kb_ep_run("b", False, [["Read"], ["Read", "Profit?"]])
    assert forensics.audit([kb_len_a, kb_len_b], compare=True)["compare"]["mcnemar"] == []
    # 2. Multi-select exact set match scored 0 flags scorer_target_mismatch
    ms_zero = [{"id": "m1", "target": ["A", "C"], "scores": {"choice": {"value": "I", "answer": "AC"}}}]
    assert any(f["kind"] == "scorer_target_mismatch" for f in forensics.audit([ms_zero])["findings"])
    # 3. JSON-array multi-select answers match target cleanly (no bogus suspect_gold_labels; carryover detected)
    arr_runs = [_run(m, [{"id": "1", "target": ["A", "C"], "answer": ["A", "C"], "score": 0}]) for m in ("m1", "m2", "m3")]
    assert forensics.audit(arr_runs, compare=True)["suspect_targets"] == []
    arr_cf = ([{"id": f"c{i}", "split": "core", "target": ["A", "C"], "answer": ["A", "C"], "score": 1} for i in range(5)]
              + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": ["B", "D"], "answer": ["A", "C"], "score": 0} for i in range(5)])
    assert forensics.audit([arr_cf], compare=True)["compare"]["counterfactuals"]["model"]["carryover_count"] == 5
    # 4. Failed graders (reason="grader_failed") are excluded from choice_slot_bias
    gf_rows = ([{"id": f"ok{i}", "target": "A" if i % 2 == 0 else "B", "scores": {"s": {"value": 1, "answer": "A" if i % 2 == 0 else "B"}}} for i in range(10)]
               + [{"id": f"gf{i}", "target": "A" if i % 2 == 0 else "B", "scores": {"s": {"value": 0, "answer": "A", "reason": "grader_failed"}}} for i in range(20)])
    assert forensics.audit([gf_rows])["passed"] is True

    # Post-1b6ab31 P1 regressions (Codex):
    # 1. Renamed duplicate anonymous JSONL files do NOT fabricate 2/2 suspect_gold_labels consensus
    dup_p1, dup_p2 = tmp_path / "preds.jsonl", tmp_path / "preds-copy.jsonl"
    dup_body = "\n".join(json.dumps({"id": i, "target": t, "answer": a, "correct": t == a}) for i, (t, a) in enumerate(zip("ABC", "BBC"))) + "\n"
    dup_p1.write_text(dup_body); dup_p2.write_text(dup_body)
    assert forensics.audit([dup_p1, dup_p2])["suspect_targets"] == []
    # 2. Exact-string ZIP codes ("02100" vs "2100") scored incorrect do NOT false-flag scorer_target_mismatch
    zip_rows = [{"id": i, "target": (t := str(2100 + i).zfill(5)), "output": {"completion": (a := t.lstrip("0") if i < 2 else t), "choices": [{"stop_reason": "stop"}]}, "scores": {"exact": {"value": "C" if a == t else "I", "answer": a}}} for i in range(20)]
    assert forensics.audit([{"samples": zip_rows}])["passed"] is True
    # 3. Multi-epoch answer-tied model still counts in suspect_targets total_models denominator (2/3 < 80% -> CLEAN)
    ep_tie_sus = [
        {"model": m, "rows": [{"id": "q1", "epoch": e, "target": "A", "answer": ans, "score": 0} for e, ans in ep_ans]
         + [{"id": f"ok{j}", "epoch": 1, "target": "ABCD"[j % 4], "answer": "ABCD"[j % 4], "score": 1} for j in range(12)]}
        for m, ep_ans in (("m1", ((1, "B"), (2, "B"))), ("m2", ((1, "B"), (2, "B"))), ("m3", ((1, "C"), (2, "D"))))
    ]
    assert forensics.audit(ep_tie_sus)["suspect_targets"] == []


def test_forensics_html_workbench_offline_budget_xss_and_cli(tmp_path, capsys):
    from modellab import cli, forensics_html
    import re

    # 1. Pure-stdlib zero-CDN shell overhead strictly < 40 KB
    assert forensics_html.SHELL_OVERHEAD_BYTES < 40_000
    assert "http://" not in forensics_html._HTML_TEMPLATE and "https://" not in forensics_html._HTML_TEMPLATE

    # 2. Build realistic 2-model multimodal + <think> + XSS-probe logs with shared PNG image
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    img_path = img_dir / "chart_0.png"
    try:
        from PIL import Image
        Image.new("RGB", (64, 48), (20, 90, 160)).save(img_path)
    except ImportError:
        import base64
        img_path.write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="))

    xss = "</script><img src=x onerror=alert(1)>"
    def _mk(name, pass_ids):
        rows = []
        for i in range(10):
            ok = i in pass_ids
            tgt = "ABCD"[i % 4]
            ans = tgt if ok else "ABCD"[(i + 1) % 4]
            rows.append({
                "id": f"item_{i:02d}", "family": "chart" if i < 5 else "text", "split": "test",
                "input": f"Read item {i} {xss if i == 0 else ''}", "image_path": "chart_0.png" if i < 3 else None,
                "target": tgt, "answer": ans, "score": 1.0 if ok else 0.0,
                "reply": f"<think>step {i} {xss}</think>\nFinal answer: {ans}",
                "finish_reason": "length" if (name == "m-b" and i == 9) else "stop",
            })
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps({"model": name, "samples": rows}))
        return p

    pa = _mk("m-a", {0, 1, 2, 3, 4, 5, 6, 7})
    pb = _mk("m-b", {0, 1, 2, 8})

    # 3. Single-pass CLI with --compare --html --json keeps stdout pure JSON and writes standalone HTML
    out_html = tmp_path / "out" / "workbench.html"
    rc = cli.main(["forensics", str(pa), str(pb), "--compare", "--json", "--html", str(out_html)])
    captured = capsys.readouterr()
    assert rc in (0, 1)
    cli_json = json.loads(captured.out)
    assert cli_json["compare"]["mcnemar"][0]["a_only"] == 5 and cli_json["compare"]["mcnemar"][0]["b_only"] == 1
    assert out_html.is_file()

    html = out_html.read_text(encoding="utf-8")
    # Strict XSS escaping: raw </script> inside user data must NEVER appear inside the JSON script tag
    assert html.count("</script>") == 2
    assert "<img src=x onerror=alert(1)>" not in html
    m_data = re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', html)
    assert m_data is not None
    payload = json.loads(m_data.group(1))
    assert len(payload["thumbs"]) == 1  # deduplicated across item_00..02
    assert payload["mcnemar"][0]["ao"] == 5 and len(payload["mcnemar"][0]["ai"]) == 5
    assert payload["mcnemar"][0]["bo"] == 1 and len(payload["mcnemar"][0]["bi"]) == 1
    # <think> cleanly separated from visible completion
    it0 = next(it for it in payload["items"] if it["id"] == "item_00")
    assert "step 0" in it0["ms"][0]["th"] and "<think>" not in it0["ms"][0]["rp"]

    # 4. Non-compare --html also works cleanly on a single log (and shows Unchecked rather than Clean on tiny single runs)
    single_html = forensics_html.render_html([pa], compare=False)
    assert single_html.startswith("<!doctype html>")
    sp = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', single_html).group(1))
    assert sp["has_compare"] is False and sp["mcnemar"] == [] and sp["exec"]["sus_chk"] is False

    # 5. Post-62c9d77 Codex + Claude P1 regressions:
    # (a) Path traversal ("../../secret.png"), outside absolute path, and fake-PNG text file are NEVER embedded
    sec_dir = tmp_path / "outside"
    sec_dir.mkdir()
    secret_png = sec_dir / "secret.png"
    secret_png.write_bytes(img_path.read_bytes())
    sub_log_dir = tmp_path / "sub" / "logs"
    sub_log_dir.mkdir(parents=True)
    fake_png = sub_log_dir / "fake.png"
    fake_png.write_text("not really a png")
    trav_log = sub_log_dir / "trav.json"
    trav_log.write_text(json.dumps({"model": "m", "samples": [
        {"id": "1", "image_path": "../../outside/secret.png", "score": 1},
        {"id": "2", "image_path": str(secret_png), "score": 1},
        {"id": "3", "image_path": "fake.png", "score": 1},
    ]}))
    tp = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html([trav_log])).group(1))
    assert tp["thumbs"] == {}
    # (b) Ambiguous subdirs (images/setA/0.png vs images/setB/0.png): relative ref resolves exact file
    im_a, im_b = sub_log_dir / "images" / "setA", sub_log_dir / "images" / "setB"
    im_a.mkdir(parents=True); im_b.mkdir(parents=True)
    try:
        from PIL import Image
        Image.new("RGB", (32, 32), (200, 10, 10)).save(im_a / "0.png")
        Image.new("RGB", (32, 32), (10, 200, 10)).save(im_b / "0.png")
        ab_log = sub_log_dir / "ab.json"
        ab_log.write_text(json.dumps({"model": "m", "samples": [{"id": "a", "image_path": "setA/0.png", "score": 1}, {"id": "b", "image_path": "setB/0.png", "score": 1}]}))
        abp = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html([ab_log])).group(1))
        assert len(abp["thumbs"]) == 2 and abp["items"][0]["th"] != abp["items"][1]["th"]
    except ImportError:
        pass
    # (c) Exact Python JSON key-diff catches nested dict diff, tiny float diff, unit-case diff, missing gold key, and per-model target
    kd = forensics_html._json_key_diff({"pt": {"x": 2}, "eps": 2.2e-7, "p": "5 mW"}, {"pt": {"x": 1}, "eps": 1e-7, "p": "5 MW", "req": 1})
    kd_map = {k: (v, st) for k, v, st in kd}
    assert kd_map["pt"][1] == 0 and kd_map["eps"][1] == 0 and kd_map["p"][1] == 0 and kd_map["req"] == ("missing", -1)
    # (d) >250 discordant items ALL preserved in McNemar ai/bi matching CLI ao/bo 1:1
    big_a = {"model": "a", "samples": [{"id": f"i{i}", "target": "A", "answer": "A", "score": 1.0} for i in range(280)]}
    big_b = {"model": "b", "samples": [{"id": f"i{i}", "target": "A", "answer": "B", "score": 0.0} for i in range(280)]}
    big_p = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html([big_a, big_b], compare=True)).group(1))
    assert big_p["mcnemar"][0]["ao"] == 280 and len(big_p["mcnemar"][0]["ai"]) == 280
    # (e) Zeroed timeout errors match CLI McNemar 1:1; excluded rows excluded 1:1; multi-epoch truncated item still flagged
    zt_a = {"model": "a", "samples": [{"id": f"z{i}", "epoch": 1, "target": "A", "answer": "A", "score": 1.0} for i in range(4)]}
    zt_b = {"model": "b", "samples": [{"id": f"z{i}", "epoch": 1, "target": "A", "error": "timeout", "scores": {"s": {"value": 0.0, "reason": "zeroed"}}} for i in range(4)]}
    zt_p = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html([zt_a, zt_b], compare=True)).group(1))
    assert zt_p["mcnemar"][0]["ao"] == 4 and len(zt_p["mcnemar"][0]["ai"]) == 4
    ep_tr = {"model": "m", "samples": [{"id": "t1", "epoch": 1, "target": "A", "answer": "", "score": 0.0, "finish_reason": "length"}, {"id": "t1", "epoch": 2, "target": "A", "answer": "A", "score": 1.0, "finish_reason": "stop"}]}
    ep_p = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html([ep_tr])).group(1))
    assert "trunc" in ep_p["items"][0]["fl"]
    # (f) Same ID across core/flip splits does NOT leak suspect/universal flags; family-scoped carryover matches CLI
    sp_runs = [
        {"model": m, "samples": [
            {"id": "1", "split": "core", "target": "A", "answer": "A", "score": 1.0},
            {"id": "1", "split": "flip", "target": "B", "answer": "C", "score": 0.0},
        ] + [{"id": f"ok{j}", "split": "core", "target": "ABCD"[j % 4], "answer": "ABCD"[j % 4], "score": 1.0} for j in range(12)]}
        for m in ("m1", "m2", "m3")
    ]
    spp = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html(sp_runs, compare=True)).group(1))
    core_it = next(it for it in spp["items"] if it["id"] == "1" and it["sp"] == "core")
    flip_it = next(it for it in spp["items"] if it["id"] == "1" and it["sp"] == "flip")
    assert "suspect" not in core_it["fl"] and "uf_likely_gt_bug" not in core_it["fl"]
    assert "suspect" in flip_it["fl"] and "uf_likely_gt_bug" in flip_it["fl"]
    fam_cf = {"model": "m", "samples": [
        {"id": f"{f}_{s}", "family": f, "split": s, "pair_id": "pair1", "target": t, "answer": "A", "score": int(s == "core")}
        for f in ("math", "vision") for s, t in (("core", "A"), ("flip", "B"))
    ]}
    fcp = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html([fam_cf], compare=True)).group(1))
    assert sum("carry" in it["fl"] for it in fcp["items"]) == 2

    # 6. Post-6f74753 Codex + Claude P1 regressions:
    # (a) Nonbinary sign_test scores render exact numeric score + ">" labels (never "✓ 1" for 2.0 or "A✓ B✗")
    nb_a = {"model": "a", "samples": [{"id": f"r{i}", "target": "2", "answer": "2", "score": 2.0} for i in range(6)]}
    nb_b = {"model": "b", "samples": [{"id": f"r{i}", "target": "2", "answer": "1", "score": 1.0} for i in range(6)]}
    nb_html = forensics_html.render_html([nb_a, nb_b], compare=True)
    nb_p = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', nb_html).group(1))
    assert nb_p["mcnemar"][0]["test"] == "sign_test" and nb_p["items"][0]["ms"][0]["s"] == 2.0
    assert nb_p["runs"][0]["bin"] is False and nb_p["runs"][1]["bin"] is False
    assert "fmtCfD" in nb_html and " &gt; " in nb_html
    cf_nb = {"model": "a", "samples": [{"id": f"c{i}", "split": "core", "target": "5", "score": 5.0} for i in range(6)] + [{"id": f"f{i}", "split": "flip", "pair_id": f"c{i}", "target": "3", "score": 3.0} for i in range(6)]}
    cf_nb_p = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html([cf_nb], compare=True)).group(1))
    assert cf_nb_p["exec"]["cf_bin"] is False and cf_nb_p["exec"]["cf_d"] == pytest.approx(-2.0)
    # (b) Symlinked auto-discovered images/ dir is NEVER trusted
    sym_dir = tmp_path / "sym_case"
    sym_dir.mkdir()
    (sym_dir / "images").symlink_to(sec_dir)
    sym_log = sym_dir / "s.json"
    sym_log.write_text(json.dumps({"model": "m", "samples": [{"id": "1", "image_path": "secret.png", "score": 1}]}))
    sym_p = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html([sym_log])).group(1))
    assert sym_p["thumbs"] == {}
    # (c) Separate-folder logs reusing "1.png" stay isolated per run (even when one run's image is missing!)
    try:
        from PIL import Image
        dx, dy = tmp_path / "dir_x", tmp_path / "dir_y"
        (dx / "images").mkdir(parents=True); (dy / "images").mkdir(parents=True)
        Image.new("RGB", (24, 24), (220, 20, 20)).save(dx / "images" / "1.png")
        Image.new("RGB", (24, 24), (20, 20, 220)).save(dy / "images" / "1.png")
        Image.new("RGB", (24, 24), (20, 220, 20)).save(dy / "images" / "only_y.png")
        lx, ly = dx / "l.json", dy / "l.json"
        lx.write_text(json.dumps({"model": "x", "samples": [{"id": "ix", "image_path": "1.png", "score": 1}, {"id": "miss_x", "image_path": "only_y.png", "score": 1}]}))
        ly.write_text(json.dumps({"model": "y", "samples": [{"id": "iy", "image_path": "1.png", "score": 1}]}))
        iso_p = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html([lx, ly])).group(1))
        by_id = {it["id"]: it["th"] for it in iso_p["items"]}
        assert len(iso_p["thumbs"]) == 2 and by_id["ix"] != by_id["iy"] and by_id["miss_x"] is None
    except ImportError:
        pass
    # (d) >250 flagged items (truncated/error/recoverable/carryover) are ALL preserved above max_items
    big_tr = {"model": "m", "samples": [{"id": f"t{i}", "target": "A", "answer": "", "score": 0.0, "finish_reason": "length"} for i in range(270)]}
    tr_p = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html([big_tr])).group(1))
    assert len(tr_p["items"]) == 270
    # (e) Counterfactual card explicitly reports Unchecked when --compare was omitted
    assert "Unchecked (pass --compare)" in single_html
    # (f) Multi-scorer runs always split cards by scorer (A/A/B/B/C/C preserves UF on A&B and discordant pair on C!)
    ms_6 = [
        {"model": f"m{i}", "samples": [{"id": "q0", "input": "Q", "target": "gold", "scores": {sc: {"value": int(i == 5), "answer": "gold" if i == 5 else f"w{i}"}}}]}
        for i, sc in enumerate("AABBCC")
    ]
    ms6_p = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html(ms_6, compare=True)).group(1))
    q0_6 = [it for it in ms6_p["items"] if it["id"] == "q0"]
    assert len(q0_6) == 3 and [it.get("sc") for it in q0_6] == ["A", "B", "C"]
    c_pair = next(p for p in ms6_p["mcnemar"] if p["a"] == 4 and p["b"] == 5)
    assert c_pair["bi"] == [2] and [m["m"] for m in ms6_p["items"][2]["ms"]] == [4, 5]
    # (g) Multi-scorer n_shown_items counts unique indexed keys (never hides truncation notice when cards > total_items)
    ms_cap = [
        {"model": "a", "samples": [{"id": f"k{i}", "target": "A", "scores": {"s": {"value": 1, "answer": "A"}}} for i in range(300)]},
        {"model": "b", "samples": [{"id": f"k{i}", "target": "A", "scores": {"t": {"value": 1, "answer": "A"}}} for i in range(300)]},
    ]
    ms_cap_p = json.loads(re.search(r'<script type="application/json" id="forensics-data">([\s\S]*?)</script>', forensics_html.render_html(ms_cap, max_items=250)).group(1))
    assert ms_cap_p["n_total_items"] == 300 and ms_cap_p["n_shown_items"] == 250






