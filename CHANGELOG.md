# Changelog

## Unreleased

- `shared_gpu` outside-process detection now requires both at least `1.5 s` of GPU time and at
  least `2%` of run wall time, filtering idle macOS desktop daemon trickle on multi-hour runs
  while still flagging material GPU contention.
- Polite `"make room"` yields for `--resumable` jobs now send `SIGTERM` first with a bounded
  `yield_grace` checkpoint-save window (default `30` s in `[memory]`), escalating immediately
  to `SIGKILL` if the grace window expires or if memory/disk crosses the emergency floor
  (emergency memory/disk pressure stops remain immediate `SIGKILL`).

- `modellab scorer check <source> --set SET --human SPEC` checks a model judge, agent critic, or
  heuristic scorer (JSONL or Inspect AI `.eval` log) against human labels (`labels.jsonl` or
  `items.jsonl`) in categorical (exact agreement, balanced accuracy, Cohen's kappa, paired 95%
  bootstrap CI vs best constant labeler) or ordinal mode (Spearman rho with 95% bootstrap CI vs
  constant scorer, Kendall tau-b, MAE vs constant-median MAE). Fails closed (`passed: false` in
  `verdict.json`, exit code 1) when no better than trivial, and renders a `disagreements/`
  contact sheet via `modellab look` showing human label vs scorer output side by side.

- `modellab run --exclusive` runs alone among ModelLab jobs (waiting for non-resumable jobs,
  asking resumable jobs to yield when not resumable, and holding off new ModelLab jobs until
  done, while never gating work outside ModelLab). When a job overlaps with another ModelLab
  run or a material outside GPU consumer (via IOKit `accumulatedGPUTime`), `status.json` and
  `ps --json` / `wait --json` record `shared_gpu` (keeping `run.json` write-once).
- `modellab label` adds opt-in `--prefix PATH` and repeatable `--allow-host HOST` for serving
  behind a local reverse proxy or tunnel while staying bound strictly to `127.0.0.1`. The page
  uses relative asset and API URLs, redirects `/prefix` to `/prefix/` without reflecting query
  strings, validates `Host` (rejecting duplicates and malformed values) and checks `Origin` on
  saves.
- `modellab prune [--host H] --older-than D [--dry-run] [--json]` removes finished run folders
  older than `D` and `<root>/work/<tag>` folders not referenced by active or kept runs. It fails
  closed on active, lock-held, corrupt or unrecognized runs, accounts for hard-linked files
  accurately across work folders, and supports `--dry-run` without touching disk.
- `modellab guard` is a machine guard for processes started outside ModelLab. Once less than
  the memory floor is available, it stops this user's largest process, if that process holds
  at least a quarter of memory (`guard_least`) and more than each ModelLab job; otherwise
  ModelLab jobs yield first, as before. It never stops an app, macOS's own programs or a
  ModelLab job's process, and when the largest process is one of those it stops nothing.
  `--dry-run` logs what it would stop; `--install` runs it as a launchd agent. New settings:
  `guard_least`, `guard_spare`, `guard_notify`. It is off until started.
- Reports omit unscored and excluded epochs from averages, retain zeroed scores even when
  the original run failed, and list each kind separately. Infinite scores and logs with no
  finite scores are refused. Zeroed scores disable the constant-answer baseline.
- MLX moves to 0.32.5 for Metal attention-gradient and allocator fixes. MLX-LM and MLX-VLM
  stay at 0.32.2 and 0.7.12. Inspect AI moves to 0.3.292 for evaluation-parser and log fixes;
  the OpenAI SDK moves to 3.59.0 to remove credentials from requests exposed by exceptions.
  Update environments only when jobs have finished; keep the previous environment when
  continuing an existing checkpoint exactly. Kernels can change results across versions.
- Continuous integration: the tests run on macOS (Apple Silicon) with Python 3.11 and 3.14
  for every pull request and every push to `main`.
- `run` on a host whose reserve leaves jobs no memory, such as an 8 GB Mac with the default
  reserve, says so and how to fix it, instead of reporting a negative allowance.
- The MLX environment moves to MLX 0.32.4, MLX-LM 0.32.2 and MLX-VLM 0.7.12; the evaluation
  environment to Inspect AI 0.3.289. Run `modellab env sync` and `modellab env sync eval` on
  every host. Results are not bit-identical across the move: MLX 0.32.3 and 0.32.4 changed its
  kernels, and a model's logits move with them.
  - The patch for MLX-VLM 0.7.3's mixture-of-experts routers is deleted: 0.7.5 carries the fix.
  - `modellab serve --adapter` now applies the adapter on text models, for requests to
    `default_model` (MLX-LM 0.32.0 fixed `--adapter-path`).
  - With Qwen's tokenizers, MLX-VLM's streamed text arrives per token. Gemma-family tokenizers
    still hold it back.
  - The recipe lets MLX-VLM choose the adapter layers. The same layers as before, in module
    order; naming them as a list gave each process different starting values.
  - Inspect AI accepts an absolute task-file path.
- Project code written against MLX-VLM 0.7.3's trainer must change:
  - `mlx_vlm.trainer.sft_trainer` is now `mlx_vlm.trainer.vlm.sft.trainer`.
    `mlx_vlm.trainer.lora` and `mlx_vlm.trainer.orpo_trainer` are gone.
  - `find_all_linear_names`, `get_peft_model`, `grad_checkpoint` and `save_adapter` come from
    `mlx_vlm.trainer`, no longer `mlx_vlm.trainer.utils`.
  - `vision_language_loss_fn` returns `(loss, metrics)`, not a scalar. A `loss` given to the
    recipe may return either.
  - `TrainingArgs` has no `learning_rate`, `warmup_steps` or `min_learning_rate`; set the
    learning rate on the optimizer.
  - The trainer's report names its fields (`iterations_per_second`); its `tokens_per_second`
    and `trained_tokens` count only the trained tokens.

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
