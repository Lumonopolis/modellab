# Evaluation and reports

Status, 2026-10-01: built. Step 2 of `docs/on-the-data.md`.

Inspect AI runs evaluations; ModelLab adds what makes a result readable: the items first,
then the numbers, with what a trivial answerer would have scored on the same items.

## Running an evaluation

Inspect AI lives in its own environment, pinned exactly (it is released almost daily and
its lock holds 86 packages): `modellab env sync eval`. Models are reached through
`modellab serve`, which prints an OpenAI-compatible address:

```sh
modellab serve qwen3-vl-8b-4bit                       # ready: http://127.0.0.1:<port>/v1
LOCAL_API_KEY=none <root>/envs/eval/bin/inspect eval tasks.py@my_task \
  --model openai-api/local/<model path from /v1/models> --model-base-url http://127.0.0.1:<port>/v1 \
  --log-dir logs --no-log-images
```

- Sample ids are the gold set's item ids, so results join to items.
- A text model served with `--adapter` applies it only to requests for `default_model`
  (`--model openai-api/local/default_model`). A request that names the model's path gets the
  base model, silently (MLX-LM 0.32.2). Vision servers apply it for the model's path.
- Images are given by path. `--no-log-images` (or `log_images=False`) keeps them out of the
  log; the log names the files instead.
- A scorer that reads an answer from a reply must find it wherever the reply puts it
  ("Picture A is the finished edit." answers "a"). The report shows each raw reply next to the
  parsed answer, so a scorer that misreads is seen at once.
- `inspect_ai.score()` re-scores a saved log without calling the model again.

## `modellab report`

```sh
modellab report logs/<log>.eval --set <gold set> [--scorer NAME] [--sample 24] [--seed 1] [--to folder]
```

Writes a folder:

- `sample/`: a random sample of the evaluated items, drawn by `look` beside the gold set's
  panes and targets, with `eval_target`, `eval_answer`, `eval_score` and `eval_reply` for
  each (a gold set with fields of those names is refused).
- `lowest/`: the items that scored lowest, misses first, the same way.
- `report.md`: where those sheets are, then the numbers:
  - the result with a 95% bootstrap interval (marked rough below 30 items);
  - what always giving each one answer scores on the same items, when the scorer marks an
    answer right exactly when it equals the item's one target (case, spaces and end
    punctuation aside), checked on every run of every item;
  - whether the result beats each best of these: the paired 95% interval of the difference
    must lie above zero, or the result is marked **no better than trivial** and must not
    decide results or choose training data;
  - otherwise, why there is no such baseline: several targets, graded scores, or a scorer
    (`match`, `includes`, a model judge) that can mark an answer right without it being the
    target. Compare with a baseline model's report on the same items, or check the scorer
    against human labels with `modellab scorer check`;
  - how often each target and each answer occurred;
  - failed, unscored and excluded epochs left out of the result, with their reasons;
  - zeroed epochs kept in the result, including those whose original run failed.
- `outputs.jsonl`: the items as `look` outputs, for further sheets.

Finite scores across an item's epochs are averaged. An unscored (`NaN`) epoch does not
count as zero; an excluded epoch is also omitted. Items with no finite scores are left
out of the numbers and sheets. A log with no finite scores, or any infinite score, is
refused. Zeroed scores keep the value Inspect assigned to the empty attempt. A report
with zeroed scores gives no constant-answer baseline, since those scores were changed
after evaluation.

A scorer giving several values per item is reported one value at a time:
`--scorer NAME:KEY`. The seed is recorded and makes the sample and
intervals repeatable. Each log item must carry its gold item's id (`Sample(id=...)`); a log
with ids the set lacks, or saved without samples, is refused. The folder appears only once the report is whole.

## `modellab scorer check`

Before trusting a model judge, agent critic, or heuristic scorer to evaluate models or select
training data, check how well it agrees with people on a gold set:

```sh
modellab scorer check scores.jsonl --set <gold set> --human <question-or-field> \
  [--field NAME] [--reason-field NAME] [--prob-field NAME] [--kind auto|categorical|ordinal] \
  [--labeller NAME] [--slice-by FIELD ...] [--swap swapped.jsonl] \
  [--swap-mode auto|position|canonical] [--max-flip-rate 0.20] \
  [--min-class-recall R] [--max-ece E] [--sample 24] [--seed 1] [--to folder] [--json]
modellab scorer check logs/<log>.eval --set <gold set> --human <question-or-field> \
  [--scorer NAME] [--use auto|score|answer] [--kind auto|categorical|ordinal] \
  [--slice-by FIELD ...] [--swap logs/<swapped>.eval]
```

Inputs:

- `<source>` is either a JSONL file (one JSON object per line with `id` and a scorer output field,
  defaulting to `score`, `answer`, or the sole non-reason column) or an Inspect AI `.eval` log.
  Every scored item id must exist in the gold set.
- `--human` names either a `choice`, `scale`, or `number` question in `task.toml` (read from
  `labels.jsonl`, using majority consensus across labellers for categorical questions — skipping
  ties fail-closed — and the mean for ordinal questions, or a single `--labeller`; use
  `question_id:pane` for per-pane questions) or a field in `items.jsonl`. Prefix with `labels:`
  or `item:` if both share a name.
- `--prob-field` (JSONL categorical mode) reads predicted confidence in the scorer's chosen label
  in `[0, 1]` to compute ECE, MCE, Brier score, and Brier skill score against correctness,
  requiring valid probabilities on at least `90%` of matched items. In ordinal mode, when all human
  and scorer values lie in `[0, 1]`, calibration metrics are computed automatically.
- `--allow-subset` opts in to checking a subset of human-labeled items (computing coverage over
  attempted items instead of all human-labeled items, and recording the omitted count in
  `unchecked`). By default, omitting `> 10%` of human-labeled items from the scorer source fails
  closed.
- `--slice-by FIELD` (repeatable) partitions matched items by a metadata field in `items.jsonl`
  and runs the full agreement check per cohort, failing closed when any testable subgroup collapses
  even if the aggregate CI passes.
- `--swap SOURCE` checks a blind pairwise A/B judge against a second run with candidate order
  swapped. In `position` mode (auto-detected for `A/B`, `1/2`, `left/right`, `first/second` plus
  optional ties) it un-swaps predictions into forward coordinates and computes order-flip rate,
  signed position bias (paired 95% bootstrap CI), order-consistent agreement, and swapped-order
  agreement; order-flipped items are surfaced in `disagreements/`.

Writes a folder (atomically):

- `disagreements/`: rendered via `modellab look` when any item disagrees (or flips under `--swap`),
  sorted worst first by `scorer_disagreement`, with `[human=... | scorer=...]` (and `swap=...` when
  `--swap` is given) captioned on the image sheets and `human_label`, `scorer_value`,
  `scorer_disagreement`, and `scorer_reason` in `sheets.md`.
- `sample/`: a random sample of compared items, rendered the same way.
- `verdict.json`: machine-readable pass/fail verdict (`passed`, `better_than_trivial`, `kind`,
  `n`, `disagreements`, `coverage`, `unchecked`, `failure_reasons`, `metrics`, `per_class`,
  `collapsed_classes`, `confusion`, `slices`, `swap`, `sheets`, `events`) so downstream scripts
  refuse to select training data when `passed` is `false` and see every skipped check explicitly.
- `report.md`: verdict, coverage, sheets first, then numbers, per-class recall table, calibration,
  swap bias, subgroup slices, and an explicit `Unchecked` section whenever any check was skipped.
- `outputs.jsonl`: the joined comparison fields for further `modellab look` passes.

Agreement checks fail closed (exit code `1`, `passed: false`, report still written with
`disagreements/` so you can see why):

- **Categorical** (binary or multiclass): exact agreement, balanced accuracy, macro F1, unweighted
  Cohen's kappa, exact nominal Krippendorff's alpha, per-class recall/precision/F1, confusion
  counts, and the paired 95% bootstrap interval of `(scorer - best constant labeler)` over every
  tied best constant class. Fails closed if fewer than 8 items, fewer than two human classes,
  primary coverage over all human-labeled items (or attempted items under `--allow-subset`) or
  multi-epoch survival falls below `90%`, Cohen's kappa 95% CI does not lie strictly above `0` or
  balanced accuracy 95% CI does not lie strictly above chance `1/K` (blocking all constant scorers
  and rejecting random scorers at 95% confidence without falsely rejecting high-recall judges on
  skewed datasets), or any human class with at least 5 items collapses to zero recall (or below
  `--min-class-recall`).
- **Ordinal / graded**: Spearman rank correlation (with 95% bootstrap interval against a constant
  scorer's `0.0`), tie-adjusted Kendall tau-b, quadratic weighted Cohen's kappa, exact ordinal and
  interval Krippendorff's alpha, MAE alongside constant-median MAE, and automatic ECE/Brier
  calibration when values lie in `[0, 1]` (gated when `--max-ece` is passed). Per-item
  `scorer_disagreement` is the scale-invariant normalized rank gap, so reward models and critics on
  arbitrary logit/probability scales work directly against `1..5` human grades. Fails closed if
  fewer than 6 items, primary coverage falls below `90%`, constant human or scorer values, or
  Spearman's 95% interval lower bound or Kendall tau-b does not lie strictly above zero.
- **Subgroup slices (`--slice-by`)**: fails closed if no slice passes full class-diverse testing,
  or if any testable cohort (`n >= 8` categorical or `n >= 6` ordinal) fails agreement, collapses a
  class, violates `--max-ece`, or drops to chance/collapse on a single-class or skewed (`< 6`
  non-majority items) underpowered slice. Untested slices (`insufficient`, `underpowered`,
  `single_class`) report `passed: null` and are listed in `unchecked`.
- **Pairwise order-swap (`--swap`)**: rejects comparing a file to itself; auto-detects bare
  (`A/B`, `1/2`, `left/right`, `first/second`) and prefixed (`Model A`/`Model B`,
  `Response 1`/`Response 2`) position labels plus ties (canonical mode records `position_bias` as
  `unchecked`). Fails closed if paired items `< 8`, swap coverage falls below `90%` of matched
  items, unexpected non-position tokens appear on `>= 5%` of paired items, signed position bias
  reaches `>= 0.05` and fails both its paired 95% bootstrap CI and exact two-sided sign test
  (`p < 0.05`), flip rate exceeds `--max-flip-rate` (default `0.20`), or the swapped-order run
  itself fails better-than-trivial agreement.

## `modellab forensics`

Run automatic post-eval forensics on one or more Inspect AI `.eval` archives, Kaggle Benchmarks
(`0.6.3`) `.run.json` files or `.zip` bundles, `.json` logs (including `report.per_item` runner
exports), or `.jsonl` logs (pure standard library — works even without the `eval` environment
installed):

```sh
modellab forensics logs/model_a.eval [logs/model_b.run.json ...] [--compare] [--html report.html] \
  [--scorer NAME[:KEY]] [--set <gold set>] [--top 20] [--json]
```

Exits `0` when clean and `1` when any detector raises a finding; any detector skipped due to
missing log telemetry or insufficient sample size is listed explicitly under `unchecked`:

| Detector | Flags | What it catches (and false-positive guards) |
|---|---|---|
| **1. Truncation & parse traps** | `silent_truncation`, `truncated_fallback_parse`, `missing_final_answer`, `empty_replies`, `scorer_target_mismatch`, `unscored_log`, `mae_medae_divergence`, `sample_errors`, `incomplete_log`, `empty_log` | `finish_reason`/`stop_reason` in `{"length", "max_tokens", "max_output_tokens", "max_completion_tokens", "model_length", "model_context_window_exceeded"}`, sample `limit.type`, unclosed `<think>`/`<thinking>`/`<thought>`/`<reasoning>` tags, blank completed replies, unscored runs, exact-match answers scored `0.0`, `completed_acc` vs `overall_acc`, `MAE` vs `MedAE`, cut-off CoT fallback parses, and interrupted/errored/empty logs. Spares full-completion scorers (`includes()`, `model_graded_qa()`, `model_graded_fact()`) and answerless scorers (Kaggle boolean runs, custom rubrics whose `Score.answer` is `None`), as well as clean untruncated numeric runs. |
| **2. Choice-slot / OOV bias & dead-class collapse** | `choice_slot_bias`, `dead_class_collapse`, `constant_prediction` | Aggregates multi-epoch rows per item (and scopes per `task_family` when present); tests paired class over-prediction (`fp` vs `fn`, `p < 0.05` with family Bonferroni and `>= 10` pp floor so unbiased weak models and multi-subject sets stay clean), catches out-of-vocabulary and constant predictions, and flags `0%`-recall classes with `>= 5` support. Skipped small families are reported in `unchecked`. |
| **3. Cross-model suspect targets** | `suspect_gold_labels` | Across `>= 2` logs (`>= 3` on binary families), ranks items where `>= 80%` of non-truncated models agree tightly (exact categorical match or tight numeric cluster far from ground truth) against ground truth, printed beside each item's input (`--set` enriches missing inputs). Ignores hard items where models disagree and suppresses collapsed-class votes (`>= 70%` biased slot). |
| **4. Silent model substitution** | `model_mismatch` | Flags requested-vs-responding model slug divergence (`eval.model` vs `output.model`, or Kaggle `modelVersion.slug` vs assistant `senderName`), Inspect `model_fallbacks`, or mixed responding models within a single run. Strips provider prefixes and dated snapshot suffixes (`-2024-08-06`, `-preview-...`, `default_model`) so normal API snapshots never false-positive. |
| **5. Reasoning token-cap choke** | `token_cap_risk` | Flags runs where `p95` `output_tokens` hits `>= 85%` of `max_tokens`/`max_output_tokens`/`max_completion_tokens`, or where a reasoning/CoT run (`reasoning_tokens`, `<think>`, Anthropic `thinking` blocks, length truncations, or unlogged-token long prose) is capped at `max_tokens < 4096`. Spares short direct-answer classifiers with tight caps and clean high-cap reasoning runs. |
| **6. Lossy multimodal recompression** | `lossy_image_input` | Flags `data:image/jpeg` payloads (including Inspect `attachment://`, Kaggle `inlineData.mimeType`, OpenAI `image_url`/`input_image`, Anthropic `source.media_type`, and `image_encoding`/`jpeg_quality` metadata) sent for lossless source images (`.png`, `.tif`, `.bmp` in sample metadata/files or `--set`). Spares native `.jpg` datasets, lossless PNG payloads, mixed `.jpg+.png` items, and text-only prose. |
| **7. Wasted spend telemetry** | `wasted_spend` | Reports total run spend from USD cost or `nanodollars` fields (`inputTokensCostNanodollars` / `outputTokensCostNanodollars` / `total_cost`) — or falls back to `output_tokens` when dollar cost is absent — and flags when `>= 20%` of spend/tokens across `>= 2` items burned on truncated, errored, empty, cap-hit, or unparsed outputs (requiring `>= 90%` telemetry coverage; otherwise `wasted_share: null` and `unchecked`). Completed wrong answers are never treated as wasted spend. |

With `--compare`, `modellab forensics` adds four cross-model differential analyses:

- **Pairwise exact McNemar / sign test:** discordant-pair counts (`a_only`/`b_only`) and exact log-space two-sided binomial p-values on shared item IDs (labeled `mcnemar` on binary `{0, 1}` scores and `sign_test` on continuous/epoch-mean scores, surfacing dropped error pairs and differing targets in `unchecked`).
- **Universal-failure GT audit queue:** ranks every item missed by `0/K` evaluated models into `likely_gt_bug` (tight cross-model consensus against ground truth) before `universal_hard` (divergent model answers).
- **Paired counterfactual / convention-flip analyzer (`counterfactual_regression`):** auto-detects paired items (`paired_source_id`, `pair_id`, `source_item_id`, `base_id`) — including 1-core-to-multi-flip groups — to report core-to-flip regression, exact McNemar p-value, shifted-target unshifted carry-over rate (scalar and numeric JSON), and invariant-target retention — failing closed on severe regression (`n >= 6, delta <= -0.15, p < 0.05`) or carry-over (`n >= 5, >= 50%`).
- **Format-penalty vs reasoning-failure detector (`format_penalty`):** separates completed replies that produced valid target-schema JSON or boxed/final scalar answers dropped by a strict prefix parser from genuine reasoning and truncation failures, quantifying recoverable score loss over scored items.

With `--html report.html`, `modellab forensics` writes a self-contained, zero-CDN interactive forensic workbench (executive signal strip, clickable McNemar head-to-head matrix filtering exact discordant pairs, and side-by-side suspect-gold / universal-failure inspector with embedded multimodal thumbnails and expandable `<think>` / reply excerpts) that opens offline in desktop and mobile browsers.

## Known to work

- 2026-10-01: a photo archive (40 allowed frames, 20 black and white), qwen3-vl-8b
  through `modellab serve` on an M4 Max. "Will this become black and white?" scored 0.475
  (it answered "no" 39 times); a judge asked which of two pictures is the finished edit
  scored 0.500 after a corrected scorer (it answered "B" 35 times). Both were marked no
  better than trivial; the first report also showed the misreading scorer.
