# ModelLab

Zero-dependency, forkable workbench for running local MLX training, serving, labelling, and evaluation safely on Apple Silicon Macs.

Built for ML engineers and coding agents running local experiments on a Mac that also handles browsers, editors, or parallel jobs. Thin pure-Python glue over maintained upstream tools ([MLX](https://github.com/ml-explore/mlx), [MLX-LM](https://github.com/ml-explore/mlx-lm), [MLX-VLM](https://github.com/ml-explore/mlx-vlm), [Inspect AI](https://inspect.aisi.org.uk/), [uv](https://docs.astral.sh/uv/)).

## Why ModelLab

- **Crash-proof memory & disk guard (`modellab run`, `modellab guard`):** Every job gets a memory budget (unified GPU buffers included) enforced both inside MLX (clamping `set_memory_limit`, `set_cache_limit`, and `set_wired_limit`, which `mlx-lm`/`mlx-vlm` otherwise raise to the maximum) and outside via `libproc` physical footprint and disk write-rate monitoring. ModelLab stops its own jobs first and never blocks desktop apps. Optional `modellab guard --install` runs as a lightweight `launchd` agent (~11 MB RSS) to stop runaway scripts started outside ModelLab before macOS freezes, with configurable webhook or command alerts (`guard_notify`).
- **Exclusive GPU benchmarks & `shared_gpu` tracking (`--exclusive`):** Run timed benchmarks alone among ModelLab jobs while never gating outside work. When another ModelLab job or a material outside GPU consumer (`>= 1.5 s` and `>= 2%` duty cycle via IOKit `accumulatedGPUTime`) overlaps a run, `status.json`, `ps --json`, and `wait --json` record `shared_gpu` (keeping `run.json` write-once).
- **Graceful resumable jobs (`--resumable`):** Long training runs step aside for higher-priority or exclusive jobs with a bounded `SIGTERM` checkpoint-save grace window (`yield_grace = 30 s`, immediately escalating to `SIGKILL` on emergency memory pressure), requeue automatically, and resume vision-language training bit-for-bit (adapter, optimizer state, data position, RNG).
- **Fast, scriptable agent control (`ps`, `wait`, `prune`):** Pure stdlib CLI with fast lazy startup. Detached jobs, `modellab wait` with reliable exit codes and `--json`, `modellab ps --json` for live state and peak memory, and fail-closed `modellab prune --older-than 14d [--dry-run]`.
- **Keep work on the data (`gold`, `label`, `look`, `report`, `scorer check`):** Content-addressed gold sets (`set@<id>`) with fast preflight `modellab gold audit` (split/cross-set leakage, duplicate rows, corrupt media, label skew), keyboard-first localhost labelling UI (with opt-in `--prefix` / `--allow-host` for reverse proxies and tunnels), `modellab look` PNG contact sheets sized for vision models (including `--blind` judging), Inspect AI evaluation reports with constant-answer baselines, and `modellab scorer check` to verify model judges or critics against human labels (paired bootstrap CIs, Krippendorff's alpha, quadratic weighted kappa, per-class recall collapse, ECE/Brier calibration, `--slice-by` subgroup checks, `--swap` pairwise position-bias checks, and `disagreements/` sheets).
- **Exact provenance & remote Macs:** Pinned Hugging Face commits with SHA-256 verification (`models.lock`), locked `uv` environments (`MLX 0.32.5`, `MLX-LM 0.32.2`, `MLX-VLM 0.7.12`, `Inspect AI 0.3.292`), per-run loaded-library checks (`libraries.jsonl`) and uncommitted code snapshots, plus SSH/offline sync to a second Apple Silicon Mac.

> [!IMPORTANT]
> **Remind agents to start MLX jobs through ModelLab, not directly.** The job guard
> protects only jobs launched with `modellab run` or `modellab serve`; a script started
> directly has no memory budget and can still freeze the Mac (`modellab guard` is a
> last-resort backstop that stops it when memory is nearly gone). Add to your project's
> `AGENTS.md` or `CLAUDE.md`:
>
> ```text
> Start every MLX job through ModelLab, never directly: `modellab run --budget <size> -- <command>`
> for training and evaluation, `modellab serve <model>` for a local endpoint. Wait for a job
> with `modellab wait <run-id>`; list jobs with `modellab ps --json`.
> ```

## Install

Needs macOS on Apple Silicon, Python 3.11 or later, and [uv](https://docs.astral.sh/uv/) (`brew install uv`); `modellab env sync` installs the Python 3.14 used by ModelLab's locked environments. ModelLab runs straight from its checkout with zero host packages installed:

```sh
git clone https://github.com/Lumonopolis/modellab.git ~/src/modellab
mkdir -p ~/.local/bin && ln -s ~/src/modellab/bin/modellab ~/.local/bin/modellab
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zprofile ;; esac
```

Open a new Terminal window if `~/.local/bin` was just added to `PATH`.

ModelLab stores runtime state (runs, environments, caches) in `~/modellab`, separate from the checkout, and models in the Hugging Face cache (`~/.cache/huggingface`). Without a config file it uses this Mac with the defaults in `config.example.toml`. To customize settings or add a second Mac:

```sh
mkdir -p ~/.config/modellab && cp ~/src/modellab/config.example.toml ~/.config/modellab/config.toml
```

## Commands

```sh
# Environments & models
modellab env sync                                             # install locked MLX environment (MLX 0.32.5)
modellab env sync eval                                        # install locked Inspect AI environment (0.3.292)
modellab models add mlx-community/SmolLM2-135M-Instruct-8bit --alias smol
modellab models pull smol                                     # download and verify SHA-256 checksums
modellab models list                                          # pinned models and pull status

# Guarded jobs & serving
modellab run --name train --budget 8G -- python train.py      # detached guarded job; prints run id
modellab run --resumable --budget 8G -- python train.py       # yields on SIGTERM (yield_grace), requeues
modellab run --exclusive --budget 8G -- python bench.py       # run alone among ModelLab jobs; notes shared_gpu
modellab run --model smol -- python -c 'import os; print(os.environ["MODELLAB_MODEL"])'
modellab serve smol --budget 2G                               # OpenAI-compatible server on 127.0.0.1
modellab wait <run-id>                                        # wait until done; exit 0 only if exit 0 (--json)
modellab ps                                                   # latest 20 + active runs (--json, --all)
modellab logs <run-id> -f
modellab train-forensics <run-a> <run-b> --html cmp.html      # audit & compare runs (NaN, overfit, throttle, RAM)
modellab stop <run-id>
modellab prune --older-than 14d --dry-run                     # fail-closed cleanup of old runs & unused work/
modellab guard --install                                      # launchd machine guard for outside runaways

# Gold sets, labelling & evaluation
modellab gold check path/to/set                               # validate task.toml, items.jsonl, media
modellab gold audit path/to/set --against path/to/train       # leakage, duplicates, corrupt media, skew
modellab gold freeze path/to/set                              # immutable version: path/to/set@<id>
modellab label path/to/set                                    # localhost labelling UI (--prefix, --allow-host)
modellab look path/to/set --outputs run/out/outputs.jsonl     # PNG sheets: items, outputs, targets
modellab look path/to/set --blind                             # blind judge view: no targets, shuffled panes
modellab colour render.jpg target.jpg                         # perceptual colour difference (CIEDE2000)
modellab report logs/x.eval --set path/to/set                 # Inspect AI log: items first, baseline check
modellab scorer check scores.jsonl --set path/to/set --human label --slice-by cohort --swap swapped.jsonl

# Remote Apple Silicon Mac (configured as host "lab2" in config.toml)
modellab host init lab2                                       # probe host and deploy ModelLab code
modellab env sync --host lab2                                 # push packages; install offline if configured
modellab models pull smol --host lab2                         # copy verified model snapshot over SSH
modellab run --host lab2 --sync ./job --model smol -- python job/train.py
modellab fetch <run-id> --host lab2                           # pull log, status and out/ back to this Mac
```

Vision-language fine-tuning scripts use the training recipe (`from modellab import recipe`): prompt-parity check against training data, timed fit step, two-checkpoint retention (latest + best), bit-exact resume, small-sample default, and automatic end-of-run `look` sheets. Text models train with MLX-LM's trainer (as in the demo below).

Two rules for every job:

- **Give a budget.** `--budget` caps the job's total footprint, GPU memory included. Start low, check `PEAK` in `modellab ps` (the full process tree as the guard saw it) and MLX's reported peak, and raise if stopped. Omitting `--budget` claims the full available allowance (RAM minus `reserve`: by default `max(8G, 15%)`, giving ~8 GB on 16 GB Macs, ~24 GB on 32 GB, ~54 GB on 64 GB, ~109 GB on 128 GB; on an 8 GB Mac set `reserve = "5G"` under `[memory]`).
- **Read job environment variables (`$MODELLAB_MODEL`, `$MODELLAB_RUN_DIR`) inside your script, not on the shell line.** Your shell expands `$` before ModelLab runs, and ModelLab launches commands without a shell.

## Documentation

- `docs/machines-and-models.md`: environments, pinned models, guarded jobs, exclusive GPU mode, `shared_gpu`, `modellab guard`, `prune`, serving, remote hosts.
- `docs/training.md`: vision-language training recipe and exact resume.
- `docs/gold-sets.md`: gold sets, `look` contact sheets, and `label` (including `--prefix` / `--allow-host`).
- `docs/evaluation.md`: Inspect AI `report` and `modellab scorer check`.
- `docs/on-the-data.md`: keeping autonomous research runs grounded on actual items and targets.
- `docs/stack.md`: adopt-or-build decisions, upstream limits, and patch policy.

## Tests

```sh
uv run --no-project --python 3.14 --with pytest --with pytest-xdist --with numpy --with pillow \
  python -m pytest -n auto --maxprocesses=4 tests
```

Tests that need an installed environment, a pulled model, Hugging Face access, or a second Mac are skipped unless `MODELLAB_TEST_MLX_ENV`, `MODELLAB_TEST_EVAL_ENV`, `MODELLAB_TEST_VLM`, `MODELLAB_TEST_HUB`, or `MODELLAB_TEST_REMOTE` is set.

## Beginner demo (tiny test run)

Fine-tunes a LoRA adapter on a 135M-parameter text model using ten questions about a fictional café, then queries it with and without the adapter (~1 GB RAM, a few minutes including model download):

```sh
cd ~/src/modellab
modellab env sync                                    # once: install locked MLX environment (~1 GB)
modellab models add mlx-community/SmolLM2-135M-Instruct-8bit --alias smol
modellab models pull smol                            # download and verify; no HF token needed
modellab run --name first-finetune --budget 4G --model smol -- python examples/finetune_text.py
modellab wait <run-id>                               # run id printed by the previous command
modellab logs <run-id>                               # training log and saved adapter path
modellab run --budget 2G --model smol -- python examples/ask.py "Where is the Copper Kettle?" \
    ~/modellab/runs/<run-id>/out/adapters
modellab wait <ask-id> && modellab logs <ask-id>
```

Without the adapter path, `ask.py` returns the base model's guess; with it, the fine-tuned answer. If `--budget 4G` exceeds your Mac's allowance, pass `--budget 1G` (the demo peaks under 1 GB). To train on your own data, copy `examples/data` with your own `train.jsonl` / `valid.jsonl` and pass the folder path after `examples/finetune_text.py`.

## License

MIT. See `LICENSE`.
