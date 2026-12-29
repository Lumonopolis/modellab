# Changelog

## Unreleased (0.2.0)

### Jobs, guard & CLI
- **Faster CLI startup, sheet rendering, and test suite:** `bin/modellab` runs with `python3 -S`, `modellab.cli`, `config`, `macos`, `runs`, and `__init__` lazy-load heavy modules (~4–5× faster `--help` and >2× faster `ps`), `modellab look` PNG saves use `compress_level=3` (~20× faster sheet writes), `Writes._at()` skips redundant O(n) scans, and the macOS test suite runs 5×–8× faster at full real-process fidelity.
- **Modular CLI dispatcher:** Split `modellab/cli.py` into a lean dispatcher (`< 280` lines) plus focused subcommand modules (`cli_jobs.py`, `cli_eval.py`, `cli_admin.py`) while preserving fast lazy startup.
- **Exclusive GPU mode & duty-cycle `shared_gpu` detection:** `modellab run --exclusive` runs alone among ModelLab jobs without gating outside apps. When a run overlaps another ModelLab job or an outside GPU consumer using both `>= 1.5 s` and `>= 2%` of run wall time (via IOKit `accumulatedGPUTime`), `status.json`, `ps --json`, and `wait --json` record `shared_gpu` (keeping `run.json` write-once), filtering idle macOS desktop daemon trickle on multi-hour runs.
- **Graceful `SIGTERM` on polite `"make room"` yields:** `--resumable` jobs yielding to make room for an arriving job now receive `SIGTERM` first with a bounded `yield_grace` checkpoint-save window (default `30` s in `[memory]`, validated finite `>= 0` alongside `stop_grace`), immediately escalating to `SIGKILL` if the grace expires or if memory crosses the emergency floor. Emergency memory/disk stops remain immediate `SIGKILL`.
- **Machine guard (`modellab guard`):** Optional `launchd` agent (`--install`, `--uninstall`, `--dry-run`) that watches memory outside ModelLab (~11 MB RSS) and stops this user's largest runaway outside process (`guard_least`, `guard_spare`, `guard_notify`) before macOS freezes, while sparing apps, macOS system programs, and ModelLab jobs.
- **Fail-closed cleanup (`modellab prune`):** `modellab prune [--host H] --older-than D [--dry-run] [--json]` removes finished runs older than `D` and unreferenced `<root>/work/<tag>` folders, failing closed on active, lock-held, symlinked, or corrupt runs and accounting for hard links accurately.
- **Training forensics & multi-run SVG comparator (`modellab train-forensics`):** Pure-stdlib, zero-trainer-change auditor over ModelLab run directories (`run.json`, `status.json`, `live.json`, `guard-stop`, `out/train.json`, `log`, `metrics.jsonl`/`events.jsonl`) and raw training logs (JSONL, MLX-VLM/recipe, MLX-LM, HuggingFace dict, PyTorch epoch/step lines) catching NaN/Inf loss, dead flatline/late plateaus, loss spikes, train/val overfit divergence, `>= 1.5x` step-time throttling (cross-referenced with `shared_gpu`), `>= 90%` RAM ceiling & post-warmup memory leaks, and best-checkpoint mismatches, with `--html PATH` generating a `< 25 KB` shell zero-CDN interactive SVG multi-run comparator.
- **Friendly low-RAM errors:** `modellab run` on a host whose `reserve` leaves no allowance (such as an 8 GB Mac with default `reserve`) reports how to adjust `[memory] reserve` instead of printing a negative allowance.

### Gold sets & labelling
- **Gold-set preflight audit (`modellab gold audit`):** Pure-stdlib, fast fail-closed preflight check catching malformed JSONL, duplicate item ids, within-set split and cross-set (`--against`) id/content/media SHA-256 leakage (hashing declared `task.toml` pane fields or `--key-fields` with recursive nested media resolution, `--shared-media-fields` for intentional shared references, advisory warnings for within-split calibration duplicates), missing/empty/tampered media & frozen manifest hashes (zero brittle format-guessing heuristics), malformed labels, and label-skew imbalance warnings before GPU runs start.
- **Path-prefixed tunnel support (`modellab label`):** Opt-in `--prefix PATH` and repeatable `--allow-host HOST` let `modellab label` serve behind a local reverse proxy or tunnel while staying bound strictly to `127.0.0.1`, using relative asset/API URLs, strict `Host` validation, and `Origin` checks on saves.
- **`modellab look` improvements:** Lazy `cv2` import lets Pillow-only image/text gold sets render without OpenCV, single-column square/portrait image sets fit cleanly at the default `1600x1600` size, and `sheets.md` headers report the actual rendered item count.

### Evaluation & scorer checks
- **Post-eval forensics & differential compare (`modellab forensics [--compare] [--html]`):** Pure-stdlib audit over Inspect AI `.eval` archives, Kaggle Benchmarks (`0.6.3`) `.run.json`/`.zip` bundles, `.json` (including `report.per_item` runner exports), and `.jsonl` logs detecting silent truncation & cut-off CoT fallback parses (`completed_acc` vs `overall_acc`, `MedAE` vs `MAE`), family-aware choice-slot/OOV bias (`p < 0.05` with Bonferroni, target-distribution-aware) and `0%`-recall dead-class collapse, cross-model exact & numeric consensus ground-truth suspects beside item inputs, four harness-hygiene checks (`model_mismatch`, `token_cap_risk`, `lossy_image_input`, `wasted_spend`), `--compare` differential forensics (exact paired McNemar/sign-test p-values, universal-failure GT audit queue, paired counterfactual/convention-flip regression & unshifted carry-over, and `format_penalty` vs reasoning-failure separation), and `--html report.html` self-contained offline interactive forensic workbench (executive signal strip, clickable McNemar matrix, and side-by-side multimodal/trace item autopsy).
- **Scorer-vs-human verification (`modellab scorer check`):** Checks a model judge, agent critic, or heuristic scorer (JSONL or Inspect AI `.eval` log) against human gold labels (`labels.jsonl` or `items.jsonl`) in categorical (exact agreement, balanced accuracy, macro F1, unweighted Cohen's kappa, exact nominal Krippendorff's alpha, per-class recall/precision/F1 and recall-collapse gating, paired 95% bootstrap CI vs best constant labeler) or ordinal mode (Spearman rho with 95% bootstrap CI vs constant scorer, Kendall tau-b, quadratic weighted Cohen's kappa, exact ordinal and interval Krippendorff's alpha, MAE vs constant-median MAE, scale-invariant rank gap). Adds ECE/Brier calibration (`--prob-field`, automatic on `[0, 1]` ordinal scores, `--max-ece`), stratified subgroup slice gating (`--slice-by`), and blind pairwise A/B order-swap & position-bias checks (`--swap`, `--swap-mode`, `--max-flip-rate`). Fails closed (`passed: false` in `verdict.json`, exit code `1`) and renders `disagreements/` and `sample/` sheets via `modellab look`.
- **Report epoch accounting:** `modellab report` omits unscored (`NaN`) and excluded epochs from averages, retains zeroed scores (disabling constant-answer baselines when present), refuses infinite scores and logs with no finite scores, and lists each event category separately.

### Environments & CI
- **Dependency updates:** MLX environment updated to MLX `0.32.5`, MLX-LM `0.32.2`, and MLX-VLM `0.7.12` (removing the old MLX-VLM 0.7.3 MoE router patch; `modellab serve --adapter` now works on text models via `default_model`; Qwen tokenizers stream per token). Evaluation environment updated to Inspect AI `0.3.292` and OpenAI SDK `3.59.0`. Update environments only between checkpoints, as MLX kernel changes can shift logits.
  - Project code written against MLX-VLM 0.7.3's trainer must update imports (`mlx_vlm.trainer.vlm.sft.trainer`, `mlx_vlm.trainer` helpers), handle `(loss, metrics)` returns from `vision_language_loss_fn`, set learning rate on the optimizer directly, and read updated trainer report fields (`iterations_per_second`, `trained_tokens`).
- **Continuous integration:** GitHub Actions runs the test suite on macOS Apple Silicon across Python 3.11 and 3.14 on every push to `main` and every pull request.

## 0.1.0, 2026-10-20

First public release.

- `examples/finetune_text.py` and `examples/ask.py`: a first LoRA fine-tune of a small text
  model with MLX-LM, as a guarded job, and a way to ask it with or without the adapter. The
  README walks through them.
- `modellab run` and `serve` print the run id alone on standard output; the first state goes
  to standard error.
- Documentation: a Limits section for the guard, budget guidance, and scoped claims for exact
  resume. The recipe is for vision-language models, and now says so.
- Known limit recorded: MLX-LM 0.31.3's server ignores `--adapter-path`.

## Initial import, 2026-10-20

ModelLab's code, environments, documentation and tests, imported with fresh history.
