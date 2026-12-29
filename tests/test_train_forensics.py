"""Tests for `modellab train-forensics` telemetry parsing, pathology checks, CLI, and HTML comparator."""

import json
import re
import time

import pytest

from modellab import cli, train_forensics, train_forensics_html


def _make_run_dir(tmp_path, name, *, log="", status=None, run_json=None, live=None, guard_stop=None, train_json=None, metrics_jsonl=None):
    rdir = tmp_path / name
    (rdir / "out").mkdir(parents=True)
    rj = {"id": name, "name": name, "budget": 32 * 1024**3, "created": 1000.0}
    if run_json:
        rj.update(run_json)
    (rdir / "run.json").write_text(json.dumps(rj))
    sj = {"state": "exited", "exit_code": 0, "started": 1000.0, "ended": 1600.0, "peak": 8 * 1024**3}
    if status:
        sj.update(status)
    (rdir / "status.json").write_text(json.dumps(sj))
    if live is not None:
        (rdir / "live.json").write_text(json.dumps(live))
    if guard_stop is not None:
        (rdir / "guard-stop").write_text(json.dumps(guard_stop))
    if train_json is not None:
        (rdir / "out" / "train.json").write_text(json.dumps(train_json))
    if metrics_jsonl is not None:
        (rdir / "metrics.jsonl").write_text(metrics_jsonl)
    (rdir / "log").write_text(log)
    return rdir


def test_parse_all_real_formats_healthy_zero_fp(tmp_path):
    # 1. Embedded JSONL with negative NLL losses (healthy — must NOT false-flag plateau or overfit)
    jsonl_log = "\n".join([
        '{"config": {"rooms": 25}}',
        *[
            json.dumps({
                "epoch": ep,
                "train_loss": round(0.5 - 0.06 * ep, 4),
                "val_loss": round(0.2 - 0.03 * ep, 4),
                "lr": round(1e-3 * (1 - ep / 20), 6),
                "elapsed_s": round(ep * 60.0, 1),
                "val_mae": round(0.30 - 0.015 * ep, 4),
            })
            for ep in range(1, 13)
        ],
    ])
    r_jsonl = _make_run_dir(tmp_path, "run-jsonl", log=jsonl_log)

    # 2. MLX-VLM multi-segment blocks + out/train.json measures (steps accumulate monotonically across segments)
    mlx_vlm_lines = ["Prompt check passed: 200 prompts."]
    for seg in range(2):
        mlx_vlm_lines.append("Starting training..., iterations: 100")
        for it in (20, 40, 60, 80, 100):
            loss = round(0.8 - 0.0025 * (seg * 100 + it), 4)
            mlx_vlm_lines.extend([
                f"Training (iteration {it}):",
                f"train_loss={loss}, train_nll={loss}, train_token_accuracy=0.91",
                "learning_rate=2.5e-05, iterations_per_second=0.25, tokens_per_second=120.0",
                "trained_tokens=1000, peak_memory=18.5, processed_tokens_per_second=240.0",
            ])
        mlx_vlm_lines.append(f"Step {(seg + 1) * 100}: measure {0.40 + 0.05 * seg:.4f}")
    r_vlm = _make_run_dir(
        tmp_path, "run-vlm", log="\n".join(mlx_vlm_lines),
        train_json={
            "full": True, "steps": 200, "seconds": 800.0, "peak_memory_gb": 18.5,
            "latest": "step-0000200", "best": {"checkpoint": "step-0000200", "measure": 0.45},
            "measures": [[100, 0.40], [200, 0.45]],
        },
    )

    # 3. MLX-LM single-line Train + Val format
    mlx_lm_lines = []
    for it in range(10, 110, 10):
        mlx_lm_lines.append(f"Iter {it}: Train loss {2.0 - 0.012 * it:.3f}, Learning Rate 1.000e-05, It/sec 2.500, Tokens/sec 800.0, Trained Tokens {it * 100}, Peak mem 9.50 GB")
        if it % 20 == 0:
            mlx_lm_lines.append(f"Iter {it}: Val loss {2.1 - 0.011 * it:.3f}, Val took 1.200s")
    r_lm = _make_run_dir(tmp_path, "run-mlxlm", log="\n".join(mlx_lm_lines))

    # 4. Custom PyTorch epoch/step KV + trailing Python dict + sub-epoch step lines ignored in epoch summary
    pt_lines = [
        "[stage] ep 01 step 25/100 | loss=5.0000 | 10.0s",
        *[
            f"[stage] ep {ep:02d}/10 | loss={4.0 - 0.25 * ep:.4f} | 50.0s | {{'val_acc': {60 + 2.5 * ep:.2f}, 'val_f1': {0.50 + 0.03 * ep:.4f}}}"
            for ep in range(1, 11)
        ],
    ]
    r_pt = _make_run_dir(tmp_path, "run-pytorch", log="\n".join(pt_lines))

    # 5. HuggingFace Trainer dict lines
    hf_lines = "\n".join(
        f"{{'loss': {1.8 - 0.1 * ep:.3f}, 'learning_rate': 5e-05, 'epoch': {float(ep)}}}\n"
        f"{{'eval_loss': {1.9 - 0.09 * ep:.3f}, 'epoch': {float(ep)}}}"
        for ep in range(1, 9)
    )
    r_hf = _make_run_dir(tmp_path, "run-hf", log=hf_lines)

    res = train_forensics.audit([r_jsonl, r_vlm, r_lm, r_pt, r_hf])
    assert res["passed"] is True, res["findings"]
    assert res["n_runs"] == 5
    by_name = {r["name"]: r for r in res["runs"]}
    assert by_name["run-jsonl"]["n_points"] == 12 and by_name["run-jsonl"]["best_train_loss"]["value"] < 0
    assert by_name["run-vlm"]["n_points"] == 10 and by_name["run-vlm"]["primary_metric"]["best_x"] == 200.0
    assert by_name["run-mlxlm"]["n_points"] == 10 and by_name["run-mlxlm"]["best_val_loss"]["x"] == 100.0
    assert by_name["run-pytorch"]["n_points"] == 10 and by_name["run-pytorch"]["x_kind"] == "epoch"
    assert by_name["run-hf"]["n_points"] == 8 and by_name["run-hf"]["best_val_loss"]["x"] == 8.0


def test_detects_all_training_pathologies(tmp_path):
    # 1. NaN / Inf loss
    r_nan = _make_run_dir(tmp_path, "nan-run", log="\n".join([
        "Ep 01/10 | tr=1.5000 | val=1.4000 | 10.0s",
        "Ep 02/10 | tr=nan | val=1.4000 | 10.0s",
    ]))
    assert any(f["kind"] == "nan_or_inf_loss" for f in train_forensics.audit([r_nan])["findings"])

    # 2. Dead flatline plateau
    r_plat = _make_run_dir(tmp_path, "flat-run", log="\n".join(
        f"Ep {ep:02d}/10 | tr={2.3025 + 0.0001 * (ep % 2):.4f} | val={2.3030:.4f} | 10.0s"
        for ep in range(1, 11)
    ))
    assert any(f["kind"] == "loss_plateau" for f in train_forensics.audit([r_plat])["findings"])

    # 3. Severe train/val overfit divergence
    overfit_lines = []
    for ep in range(1, 15):
        tr = 2.0 - 0.12 * ep
        vl = 1.8 - 0.15 * ep if ep <= 4 else 1.2 + 0.08 * (ep - 4)
        overfit_lines.append(f"Ep {ep:02d}/14 | tr={tr:.4f} | val={vl:.4f} | 20.0s")
    r_ovf = _make_run_dir(tmp_path, "overfit-run", log="\n".join(overfit_lines))
    assert any(f["kind"] == "overfit_divergence" for f in train_forensics.audit([r_ovf])["findings"])

    # 4. Step-time thermal / GPU throttling (>= 1.5x sustained slowdown) with shared_gpu cross-reference
    throt_lines = [
        f"Ep {ep:02d}/12 | tr={2.0 - 0.1 * ep:.4f} | val={2.1 - 0.09 * ep:.4f} | {40.0 if ep <= 5 else 85.0:.1f}s"
        for ep in range(1, 13)
    ]
    r_throt = _make_run_dir(
        tmp_path, "throttle-run", log="\n".join(throt_lines),
        status={"shared_gpu": {"runs": [], "outside": [{"name": "Renderer", "gpu_seconds": 45.0}]}},
    )
    throt_f = [f for f in train_forensics.audit([r_throt])["findings"] if f["kind"] == "step_time_throttling"]
    assert len(throt_f) == 1 and "shared_gpu" in throt_f[0]["detail"]

    # 5. RAM ceiling near-OOM (>= 90% of budget) + post-warmup memory leak growth
    leak_lines = [
        f"Iter {it}: Train loss {1.5 - 0.05 * (it // 10):.3f}, It/sec 2.0, Peak mem {10.0 + 0.8 * (it // 10):.2f} GB"
        for it in range(10, 150, 10)
    ]
    r_mem = _make_run_dir(
        tmp_path, "mem-run", log="\n".join(leak_lines),
        run_json={"budget": 24 * 1024**3},
        status={"peak": int(22.5 * 1024**3)},
    )
    mem_kinds = {f["kind"] for f in train_forensics.audit([r_mem])["findings"]}
    assert {"memory_ceiling_risk", "memory_leak_growth"} <= mem_kinds

    # 6. Loss spike (sudden post-warmup explosion)
    spike_lines = [
        f"Ep {ep:02d}/10 | tr={1.0 - 0.05 * ep if ep != 6 else 4.8:.4f} | 15.0s"
        for ep in range(1, 11)
    ]
    r_spike = _make_run_dir(tmp_path, "spike-run", log="\n".join(spike_lines))
    assert any(f["kind"] == "loss_spike" for f in train_forensics.audit([r_spike])["findings"])

    # 7. Best-checkpoint mismatch in out/train.json
    r_ckpt = _make_run_dir(
        tmp_path, "ckpt-run",
        log="Step 100: measure 0.72\nStep 200: measure 0.65\n",
        train_json={
            "steps": 200, "latest": "step-0000200",
            "best": {"checkpoint": "step-0000200", "measure": 0.65},
            "measures": [[100, 0.72], [200, 0.65]],
        },
    )
    assert any(f["kind"] == "best_checkpoint_mismatch" for f in train_forensics.audit([r_ckpt])["findings"])

    # 8. OOM guard-stop + failed run traceback extraction + live running run is NOT falsely marked failed
    r_oom = _make_run_dir(tmp_path, "oom-run", guard_stop={"kind": "memory short", "reason": "footprint exceeded"})
    assert any(f["kind"] == "oom_killed" for f in train_forensics.audit([r_oom])["findings"])

    r_crash = _make_run_dir(tmp_path, "crash-run", status={"state": "exited", "exit_code": 1}, log="Traceback:\nValueError: bad shape\n")
    crash_f = [f for f in train_forensics.audit([r_crash])["findings"] if f["kind"] == "run_failed"]
    assert len(crash_f) == 1 and "ValueError: bad shape" in crash_f[0]["detail"]

    r_live = _make_run_dir(
        tmp_path, "live-run",
        status={"state": "running", "exit_code": None, "ended": None, "started": time.time() - 60},
        live={"footprint": 6 * 1024**3},
        log="\n".join(f"Ep {ep:02d}/20 | tr={1.5 - 0.1 * ep:.4f} | val={1.6 - 0.1 * ep:.4f} | 10.0s" for ep in range(1, 7)),
    )
    live_res = train_forensics.audit([r_live])
    assert live_res["passed"] is True and any("still running" in u for u in live_res["unchecked"])


def test_html_comparator_budget_xss_and_cli(tmp_path, capsys):
    # 1. Shell overhead strictly < 25 KB and zero CDN
    assert train_forensics_html.SHELL_OVERHEAD_BYTES < 25_000
    assert "http://" not in train_forensics_html._HTML_TEMPLATE
    assert "https://" not in train_forensics_html._HTML_TEMPLATE

    # 2. Multi-run comparison + XSS payload safety + CLI --json & --html
    xss = "</script><img src=x onerror=alert(1)>"
    r_a = _make_run_dir(
        tmp_path, "exp-a",
        run_json={"name": f"exp-a {xss}"},
        log="\n".join(f"Ep {ep:02d}/8 | tr={1.8 - 0.15 * ep:.4f} | val={1.9 - 0.14 * ep:.4f} F1={0.60 + 0.04 * ep:.4f} | lr=0.001 30.0s" for ep in range(1, 9)),
    )
    r_b = _make_run_dir(
        tmp_path, "exp-b",
        log="\n".join(f"Ep {ep:02d}/8 | tr={1.8 - 0.12 * ep:.4f} | val={1.9 - 0.10 * ep:.4f} F1={0.55 + 0.03 * ep:.4f} | lr=0.001 32.0s" for ep in range(1, 9)),
    )
    out_html = tmp_path / "out" / "compare.html"
    rc = cli.main(["train-forensics", str(r_a), str(r_b), "--metric", "F1", "--json", "--html", str(out_html)])
    cap = capsys.readouterr()
    assert rc == 0
    cli_j = json.loads(cap.out)
    assert cli_j["passed"] is True and cli_j["comparison"]["ranking"][0]["run"].startswith("exp-a")
    assert out_html.is_file()

    html = out_html.read_text(encoding="utf-8")
    assert html.count("</script>") == 2
    assert "<img src=x onerror=alert(1)>" not in html
    m = re.search(r'<script type="application/json" id="train-forensics-data">([\s\S]*?)</script>', html)
    assert m is not None
    payload = json.loads(m.group(1))
    assert len(payload["runs"]) == 2 and payload["def_m"] == "F1"

    # 3. Missing run exits with USAGE (2)
    rc_miss = cli.main(["train-forensics", str(tmp_path / "does-not-exist")])
    assert rc_miss == cli.USAGE


def test_post_d276ce5_codex_regressions(tmp_path):
    # 1. Stored XSS via status.json exit_code is escaped in HTML
    r_xss = _make_run_dir(tmp_path, "xss-ec", log="Ep 1 tr=1.0\nEp 2 tr=0.8\n", status={"exit_code": "<img src=x onerror=alert(1)>"})
    html = train_forensics_html.render_html([r_xss])
    assert "<img src=x onerror=alert(1)>" not in html and "esc(r.ec)" in html

    # 2. HuggingFace unquoted nan/inf dict lines are caught
    hf_nan = _make_run_dir(tmp_path, "hf-nan", log="{'loss': 1.0, 'epoch': 0.1}\n{'loss': nan, 'grad_norm': inf, 'epoch': 0.2}\n")
    assert any(f["kind"] == "nan_or_inf_loss" for f in train_forensics.audit([hf_nan])["findings"])

    # 3. JSONL records sharing an epoch with distinct steps keep step axis & catch NaN
    jl_steps = "\n".join([
        '{"epoch":1,"step":1,"loss":1.0}',
        '{"epoch":1,"step":2,"loss":"nan"}',
        '{"epoch":1,"step":3,"loss":0.3}',
    ])
    r_jls = train_forensics.audit([{"log": jl_steps}])
    assert r_jls["passed"] is False and any(f["kind"] == "nan_or_inf_loss" for f in r_jls["findings"])
    assert r_jls["runs"][0]["final_train_loss"]["value"] == pytest.approx(0.3)

    # 4. Step-level NaN is NOT suppressed when epoch summaries are chosen
    mix_nan = "Epoch 1 step 2 loss=0.8\nEpoch 1 val_loss=1.0\nEpoch 2 step 3 train_loss=nan\nEpoch 2 val_loss=0.9\n"
    assert any(f["kind"] == "nan_or_inf_loss" for f in train_forensics.audit([{"log": mix_nan}])["findings"])

    # 5. Resumed MLX-VLM run applies resumed_from offset so final loss aligns with step 200
    res_vlm = train_forensics.audit([{
        "log": "Starting training..., iterations: 100\nTraining (iteration 100):\ntrain_loss=0.2\nStep 200: measure 0.8\n",
        "train_json": {"resumed_from": 100, "steps": 200, "measures": [[100, 0.6], [200, 0.8]], "best": {"checkpoint": "step-0000200", "measure": 0.8}},
    }])
    assert res_vlm["runs"][0]["final_train_loss"]["x"] == 200.0

    # 6. Zero-MAD explosive loss spike is caught
    z_mad = "\n".join(f"Ep {i}/6 | tr={0.01 if i < 6 else 100.0} | 10.0s" for i in range(1, 7))
    assert any(f["kind"] == "loss_spike" for f in train_forensics.audit([{"log": z_mad}])["findings"])

    # 7. MLX-LM Val took Xs does NOT override constant training It/sec
    mlxlm_val = "\n".join(
        f"Iter {i * 10}: Train loss {2.0 - 0.1 * i:.2f}, It/sec 10.0\nIter {i * 10}: Val loss {2.0 - 0.08 * i:.2f}, Val took {1.0 if i <= 3 else 6.0:.1f}s"
        for i in range(1, 7)
    )
    assert not any(f["kind"] == "step_time_throttling" for f in train_forensics.audit([{"log": mlxlm_val}])["findings"])

    # 8. Changing logging frequency with constant 1s/step elapsed_s does NOT fake throttling
    freq_jl = "\n".join(json.dumps({"step": s, "elapsed_s": float(s), "loss": round(1.0 / s, 4)}) for s in (1, 2, 3, 13, 23, 33))
    assert not any(f["kind"] == "step_time_throttling" for f in train_forensics.audit([{"log": freq_jl}])["findings"])

    # 9. Decimal GB from train.json (9.1 GB = 8.475 GiB) against 10 GiB budget does NOT false-flag >=90%
    dec_gb = train_forensics.audit([{
        "log": "Step 1 loss=1.0\nStep 2 loss=0.8\n",
        "train_json": {"peak_memory_gb": 9.1},
        "run_json": {"budget": 10 * 1024**3},
    }])
    assert not any(f["kind"] == "memory_ceiling_risk" for f in dec_gb["findings"])
    assert dec_gb["runs"][0]["peak_budget_ratio"] == pytest.approx(0.848, abs=0.002)

    # 10. Post-eba8fa5 Codex regressions: -nan, duplicate alias NaN, prefixed JSONL, mixed epoch+step+val JSONL,
    #     HF train_runtime summary, sub-second step_s throttling, and HTML metric direction parity (val_wer).
    assert any(f["kind"] == "nan_or_inf_loss" for f in train_forensics.audit([{"log": "Iter 1: Train loss -nan\n"}])["findings"])
    assert any(f["kind"] == "nan_or_inf_loss" for f in train_forensics.audit([{"log": '{"step":1,"loss":1,"train_loss":"NaN"}\n'}])["findings"])
    assert any(f["kind"] == "nan_or_inf_loss" for f in train_forensics.audit([{"log": 'INFO {"step":1,"loss":"NaN"}\n'}])["findings"])
    mix_ep_st = "\n".join(json.dumps({"epoch": 1, "step": i, "loss": v}) for i, v in enumerate([1, 1, 1, 1, 1, 100], 1)) + '\n{"epoch":1,"val_loss":1}\n'
    assert any(f["kind"] == "loss_spike" for f in train_forensics.audit([{"log": mix_ep_st}])["findings"])
    hf_sum = "\n".join(f"{{'epoch':{i},'loss':{v}}}" for i, v in enumerate([1, 1, 1, 1, 1, 7], 1)) + "\n{'train_runtime':100,'train_loss':2,'epoch':6}\n"
    assert any(f["kind"] == "loss_spike" for f in train_forensics.audit([{"log": hf_sum}])["findings"])
    hf_sum_nan = '{"epoch":1,"loss":1}\n{"epoch":2,"loss":0.8}\n{"train_runtime":100,"train_loss":NaN,"epoch":2}\n'
    assert any(f["kind"] == "nan_or_inf_loss" for f in train_forensics.audit([{"log": hf_sum_nan}])["findings"])
    sub_sec = "\n".join(f"Step {i} loss={1.0 / i:.4f} step_s={0.1 if i <= 4 else 1.0}" for i in range(1, 9))
    assert any(f["kind"] == "step_time_throttling" for f in train_forensics.audit([{"log": sub_sec}])["findings"])
    wer_log = "\n".join(json.dumps({"epoch": e, "train_loss": 1.0 - 0.1 * e, "val_loss": 1.0 - 0.08 * e, "val_wer": 0.6 - 0.1 * e}) for e in range(1, 6))
    wer_html = train_forensics_html.render_html([{"log": wer_log}])
    wer_p = json.loads(re.search(r'<script type="application/json" id="train-forensics-data">([\s\S]*?)</script>', wer_html).group(1))
    assert wer_p["m_hib"]["val_wer"] is False

    # 11. Post-b0d5cd6 Claude regressions: ISO timestamp prefixes, one-time peak memory step jump,
    #     space-separated "Train Loss: ... Val Loss: ...", JSONL recall/score metrics, and unmatched finding ri guard.
    ts_log = "\n".join(
        f"[2026-12-29T10:00:{ep:02d}] epoch {ep} train_loss={2.0 - 0.15 * ep:.2f} val_loss={2.1 - 0.2 * ep if ep <= 3 else 1.5 + 0.15 * (ep - 3):.2f} sec={30 if ep <= 4 else 65}"
        for ep in range(1, 9)
    )
    ts_kinds = {f["kind"] for f in train_forensics.audit([{"log": ts_log}])["findings"]}
    assert {"overfit_divergence", "step_time_throttling"} <= ts_kinds

    one_jump = "\n".join(
        f"Iter {10 * i}: Train loss {1.5 - 0.05 * i:.3f}, Learning Rate 1e-5, It/sec 1.0, Tokens/sec 500, Peak mem {10 if i <= 5 else 14} GB"
        for i in range(1, 11)
    )
    assert not any(f["kind"] == "memory_leak_growth" for f in train_forensics.audit([{"log": one_jump}])["findings"])

    sp_kv = "\n".join([
        "Epoch 1: Val Loss: 0.70, Train Loss: 0.50, Train Acc: 0.90, Val Acc: 0.80",
        "Epoch 2: Train Loss: 0.40, Val Loss: 0.60, Train Acc: 0.92, Val Acc: 0.84",
    ])
    sp_r = train_forensics.audit([{"log": sp_kv}])["runs"][0]
    assert sp_r["best_train_loss"]["value"] == pytest.approx(0.40) and sp_r["best_val_loss"]["value"] == pytest.approx(0.60)

    rec_jl = "\n".join(json.dumps({"step": s * 10, "loss": 1.0 - 0.1 * s, "recall": 0.5 + 0.05 * s, "score": 0.4 + 0.05 * s}) for s in range(1, 7))
    rec_r = train_forensics.audit([{"log": rec_jl}], metric="recall")["runs"][0]
    assert rec_r["primary_metric"]["name"] == "recall" and rec_r["primary_metric"]["best_value"] == pytest.approx(0.8)
    assert "score" in rec_r["metric_names"]

    # Unmatched finding run name renders disabled card (ri=-1) without crashing render()
    res_one, an_one = train_forensics._audit_with_runs([{"name": "only", "log": "Ep 1 tr=1.0\nEp 2 tr=0.8\n"}])
    res_one["findings"] = [{"run": "unknown-run", "kind": "loss_spike", "severity": "high", "detail": "synthetic"}]
    unm_html = train_forensics_html.render_html(result=res_one, analyses=an_one)
    assert '"ri":-1' in unm_html and "if(i<0||!D.runs[i])return;" in unm_html

    # 12. Post-7eb894b Codex + Claude regressions: MLX-VLM spaced "Train Loss", PyTorch "Train Epoch: 1" not a metric,
    #     and JSONL "time_elapsed" not false-matched by short token "ap".
    vlm_sp = "\n".join(f"Training (iteration {i}):\n  Train Loss: {1.0 if i < 6 else 100.0}" for i in range(1, 7))
    assert any(f["kind"] == "loss_spike" for f in train_forensics.audit([{"log": vlm_sp}])["findings"])
    mnist_log = "Train Epoch: 1 [0/60000 (0%)] Loss: 2.30\nTrain Epoch: 2 [0/60000 (0%)] Loss: 0.51\n"
    mnist_r = train_forensics.audit([{"log": mnist_log}])["runs"][0]
    assert mnist_r["metric_names"] == [] and mnist_r["best_train_loss"]["value"] == pytest.approx(0.51)
    te_jl = "\n".join(json.dumps({"step": s, "train_loss": 1.0 - 0.1 * s, "time_elapsed": float(s * 10)}) for s in range(1, 6))
    assert "time_elapsed" not in train_forensics.audit([{"log": te_jl}])["runs"][0]["metric_names"]
    gn_r = train_forensics.audit([{"log": "{'loss': 1.2, 'grad_norm': 5.0, 'learning_rate': 1e-4, 'epoch': 0.5}\n"}])["runs"][0]
    assert "grad_norm" in gn_r["metric_names"]
