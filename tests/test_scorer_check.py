"""Scorer check: human-vs-scorer agreement, fail-closed verdicts, and disagreements sheets."""

import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image
import pytest

from conftest import CLI
from modellab import gold, scorer_check

EVAL_ENV = os.environ.get("MODELLAB_TEST_EVAL_ENV")


def _link_python_env(lab, name="mlx"):
    envs = lab.root / "envs"
    envs.mkdir(parents=True, exist_ok=True)
    env_dir = envs / name
    if env_dir.exists() or env_dir.is_symlink():
        return
    venv_root = Path(sys.executable).parent.parent
    if (venv_root / "pyvenv.cfg").exists() and (venv_root / "bin" / "python").exists():
        env_dir.symlink_to(venv_root)
    else:
        (env_dir / "bin").mkdir(parents=True)
        (env_dir / "bin" / "python").symlink_to(Path(sys.executable))


def _matched(pairs, reasons=None):
    reasons = reasons or [None] * len(pairs)
    return [{"id": f"i{n}", "human": h, "scorer": s, "reason": r}
            for n, ((h, s), r) in enumerate(zip(pairs, reasons))]


def _make_image_set(folder, count, labels_by_id=None, *, question_kind="choice", extra_items=None):
    folder = Path(folder)
    (folder / "media").mkdir(parents=True, exist_ok=True)
    if question_kind == "choice":
        q_toml = '[[question]]\nid = "verdict"\nkind = "choice"\nprompt = "Pass or fail?"\noptions = ["pass", "fail"]\n'
    else:
        q_toml = '[[question]]\nid = "quality"\nkind = "scale"\nprompt = "Rate quality"\nrange = [1, 5]\n'
    (folder / "task.toml").write_text(
        'title = "Visual check"\n'
        '[[pane]]\nfield = "image"\nshow = "image"\nlabel = "Image"\n'
        '[[pane]]\nfield = "note"\nshow = "text"\nlabel = "Note"\n'
        + q_toml
    )
    colours = [(220, 60, 60), (60, 160, 80), (60, 100, 210), (220, 170, 40)]
    item_lines = []
    for i in range(count):
        img_name = f"img-{i:02d}.png"
        Image.new("RGB", (240, 240), colours[i % len(colours)]).save(folder / "media" / img_name)
        row = {"id": f"item-{i:02d}", "image": {"file": f"media/{img_name}"}, "note": f"sample item {i}"}
        if extra_items and row["id"] in extra_items:
            row.update(extra_items[row["id"]])
        item_lines.append(json.dumps(row) + "\n")
    (folder / "items.jsonl").write_text("".join(item_lines))
    if labels_by_id is not None:
        qid = "verdict" if question_kind == "choice" else "quality"
        records = []
        for item_id, val in labels_by_id.items():
            records.append(json.dumps({
                "item": item_id, "labeller": "alice", "revision": 1,
                "at": "2026-10-01T00:00:00Z", "skip": False, "answers": {qid: val},
            }) + "\n")
        (folder / "labels.jsonl").write_text("".join(records))
    return folder


# --- Categorical evaluation ---

def test_categorical_good_binary_scorer_passes_and_is_repeatable():
    pairs = [("yes", "yes")] * 18 + [("yes", "no")] * 2 + [("no", "no")] * 18 + [("no", "yes")] * 2
    items, summary = scorer_check.evaluate(_matched(pairs), seed=7)
    assert summary["kind"] == "categorical"
    assert summary["passed"] is True and summary["better_than_trivial"] is True
    assert summary["n"] == 40 and summary["disagreements"] == 4
    metrics = summary["metrics"]
    assert metrics["agreement"] == pytest.approx(0.9)
    assert metrics["balanced_accuracy"] == pytest.approx(0.9)
    assert metrics["cohen_kappa"] == pytest.approx(0.8)
    assert metrics["cohen_kappa_interval"][0] > 0
    assert metrics["difference_vs_trivial"][0] > 0
    assert sum(item["disagreement"] == 1.0 for item in items) == 4
    assert scorer_check.evaluate(_matched(pairs), seed=7)[1] == summary


def test_categorical_constant_judge_on_imbalanced_data_fails_closed():
    pairs = [("pass", "pass")] * 36 + [("fail", "pass")] * 4
    _, summary = scorer_check.evaluate(_matched(pairs), seed=1)
    assert summary["passed"] is False and summary["better_than_trivial"] is False
    assert summary["metrics"]["agreement"] == pytest.approx(0.9)
    assert summary["metrics"]["balanced_accuracy"] == pytest.approx(0.5)
    assert summary["metrics"]["cohen_kappa"] == pytest.approx(0.0)
    assert summary["metrics"]["difference_vs_trivial"][0] <= 0.0


def test_categorical_inverted_and_single_class_fail_closed():
    inverted = [("yes", "no")] * 15 + [("no", "yes")] * 15
    _, inv = scorer_check.evaluate(_matched(inverted), seed=1)
    assert inv["passed"] is False and inv["metrics"]["cohen_kappa"] < 0

    single = [("yes", "yes")] * 20
    _, one = scorer_check.evaluate(_matched(single), seed=1)
    assert one["passed"] is False and "only one class" in one["reason"]


def test_categorical_multiclass_confusion_and_constant_failure():
    good = (
        [("a", "a")] * 11 + [("a", "b")]
        + [("b", "b")] * 10 + [("b", "c")] * 2
        + [("c", "c")] * 11 + [("c", "a")]
    )
    items, summary = scorer_check.evaluate(_matched(good), seed=3)
    assert summary["passed"] is True
    assert summary["disagreements"] == 4
    assert summary["confusion"]["a"] == {"a": 11, "b": 1}
    assert summary["confusion"]["b"] == {"b": 10, "c": 2}
    assert summary["confusion"]["c"] == {"c": 11, "a": 1}
    assert len([it for it in items if it["disagreement"] > 0]) == 4

    const = [("a", "a")] * 12 + [("b", "a")] * 12 + [("c", "a")] * 12
    _, bad = scorer_check.evaluate(_matched(const), seed=3)
    assert bad["passed"] is False and bad["metrics"]["cohen_kappa"] == pytest.approx(0.0)


def test_categorical_normalizes_int_float_string_and_punctuation():
    pairs = [(1, 1.0)] * 12 + [(0, "0.")] * 12
    _, summary = scorer_check.evaluate(_matched(pairs), kind="categorical", seed=1)
    assert summary["passed"] is True and summary["disagreements"] == 0
    assert summary["human_counts"] == {"1": 12, "0": 12}


# --- Ordinal / graded evaluation ---

def test_ordinal_good_same_scale_and_cross_scale_scorers_pass():
    same = [(1, 1), (1, 2), (2, 2), (2, 2), (3, 3), (3, 3), (4, 4), (4, 5), (5, 4), (5, 5)] * 2
    items, summary = scorer_check.evaluate(_matched(same), seed=1)
    assert summary["kind"] == "ordinal" and summary["passed"] is True
    assert summary["metrics"]["spearman"] > 0.85
    assert summary["metrics"]["spearman_interval"][0] > 0
    assert summary["metrics"]["kendall_tau_b"] > 0.7
    assert summary["metrics"]["mae"] < summary["metrics"]["median_baseline_mae"]
    assert all(0.0 <= it["disagreement"] <= 1.0 for it in items)

    # Cross-scale reward model logits against 1..5 human grades, with one severe inversion.
    cross = [(1, -2.0), (1, -1.5), (2, -0.8), (2, -0.5), (3, 0.0), (3, 0.2),
             (4, 0.9), (4, 1.2), (5, 1.8), (5, 2.0), (1, 2.5), (5, -2.5)]
    cross_items, cross_sum = scorer_check.evaluate(_matched(cross), kind="ordinal", seed=2)
    worst = sorted(cross_items, key=lambda x: x["disagreement"], reverse=True)
    assert {worst[0]["id"], worst[1]["id"]} == {"i10", "i11"}
    assert worst[0]["disagreement"] > 0.7


def test_ordinal_constant_inverted_and_tiny_fail_closed():
    const_scorer = [(1, 3.0), (2, 3.0), (3, 3.0), (4, 3.0), (5, 3.0)] * 4
    _, cs = scorer_check.evaluate(_matched(const_scorer), seed=1)
    assert cs["passed"] is False and cs["metrics"]["spearman"] == 0.0 and "constant" in cs["reason"]

    const_human = [(3, 1.0), (3, 2.0), (3, 3.0), (3, 4.0), (3, 5.0)] * 4
    _, ch = scorer_check.evaluate(_matched(const_human), seed=1)
    assert ch["passed"] is False and "human labels are constant" in ch["reason"]

    inverted = [(1, 5), (2, 4), (3, 3), (4, 2), (5, 1)] * 3
    _, inv = scorer_check.evaluate(_matched(inverted), seed=1)
    assert inv["passed"] is False and inv["metrics"]["spearman"] < 0

    tiny = [(1, 1), (2, 2), (3, 3), (4, 4)]
    _, small = scorer_check.evaluate(_matched(tiny), kind="ordinal", seed=1)
    assert small["passed"] is False and "fewer than 6" in small["reason"]

    tiny_cat = [("yes", "yes")] * 4 + [("no", "no")] * 3
    _, small_c = scorer_check.evaluate(_matched(tiny_cat), kind="categorical", seed=1)
    assert small_c["passed"] is False and "fewer than 8" in small_c["reason"]


def test_infer_kind_distinguishes_binary_discrete_vs_continuous_scores():
    assert scorer_check.infer_kind([(0, 0), (1, 1), (0, 1)]) == "categorical"
    assert scorer_check.infer_kind([(0, 0), (1, 1), (0, 2)]) == "categorical"
    assert scorer_check.infer_kind([(0, 0.1), (1, 0.9), (0, 0.2)]) == "ordinal"
    assert scorer_check.infer_kind([(1, 1), (2, 2), (3, 3)]) == "ordinal"
    assert scorer_check.infer_kind([(True, True), (False, False)]) == "categorical"


def test_normalization_preserves_punctuation_and_guards_non_finite():
    assert scorer_check._normal_category("?") == "?" and scorer_check._normal_category("") == ""
    with pytest.raises(SystemExit, match="scalar"):
        scorer_check._normal_category({"nested": 1})
    with pytest.raises(SystemExit, match="overflow"):
        scorer_check.evaluate(_matched([(-1e308, 1e308)] * 6), kind="ordinal")


def test_ordinal_rejects_non_numeric_values():
    with pytest.raises(SystemExit, match="not a finite number"):
        scorer_check.evaluate(_matched([("high", 1.0), ("low", 0.0)]), kind="ordinal")
    with pytest.raises(SystemExit, match="not a finite number"):
        scorer_check.evaluate(_matched([(1.0, "high"), (2.0, "low")]), kind="ordinal")


# --- Human label extraction ---

def test_load_human_labels_multi_labeller_ties_revisions_skips_and_panes(tmp_path):
    folder = tmp_path / "set"
    folder.mkdir()
    (folder / "task.toml").write_text(
        '[[pane]]\nfield = "left"\nshow = "text"\n'
        '[[pane]]\nfield = "right"\nshow = "text"\n'
        '[[question]]\nid = "cls"\nkind = "choice"\nprompt = "Class"\noptions = ["good", "bad"]\n'
        '[[question]]\nid = "score"\nkind = "scale"\nprompt = "Score"\nrange = [1, 5]\n'
        '[[question]]\nid = "pane_q"\nkind = "choice"\nprompt = "Pane"\npanes = ["left", "right"]\noptions = ["y", "n"]\n'
        '[[question]]\nid = "notes"\nkind = "text"\nprompt = "Notes"\n'
    )
    items = [{"id": f"i{n}", "left": f"L{n}", "right": f"R{n}", "cls": "item_cls"} for n in range(4)]
    (folder / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    records = [
        # i0: alice rev1 bad -> rev2 good; bob good -> consensus good
        {"item": "i0", "labeller": "alice", "revision": 1, "at": "t", "skip": False,
         "answers": {"cls": "bad", "score": 2, "pane_q": {"left": "y", "right": "n"}}},
        {"item": "i0", "labeller": "alice", "revision": 2, "at": "t", "skip": False,
         "answers": {"cls": "good", "score": 4, "pane_q": {"left": "y", "right": "n"}}},
        {"item": "i0", "labeller": "bob", "revision": 1, "at": "t", "skip": False,
         "answers": {"cls": "good", "score": 2, "pane_q": {"left": "y", "right": "n"}}},
        # i1: alice good, bob bad -> categorical tie (skipped fail-closed), ordinal mean 3.0
        {"item": "i1", "labeller": "alice", "revision": 1, "at": "t", "skip": False,
         "answers": {"cls": "good", "score": 5}},
        {"item": "i1", "labeller": "bob", "revision": 1, "at": "t", "skip": False,
         "answers": {"cls": "bad", "score": 1}},
        # i2: skipped by alice -> missing_human
        {"item": "i2", "labeller": "alice", "revision": 1, "at": "t", "skip": True, "answers": {}},
    ]
    (folder / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    task = gold.load_task(folder)

    # Ambiguous name ("cls" exists in both task.toml and items.jsonl) requires prefix
    with pytest.raises(SystemExit, match="labels:cls.*item:cls"):
        scorer_check.load_human_labels(folder, task, items, "cls")

    # Explicit labels:cls -> majority consensus, tie skipped fail-closed
    found, src, hint, events = scorer_check.load_human_labels(folder, task, items, "labels:cls")
    assert src == "labels:cls" and hint == "categorical"
    assert found == {"i0": "good"}
    assert {(e["id"], e["status"]) for e in events} == {
        ("i1", "human_tie"), ("i2", "missing_human"), ("i3", "missing_human"),
    }

    # Single labeller resolves the tie
    found_alice, src_a, _, _ = scorer_check.load_human_labels(folder, task, items, "labels:cls", labeller="alice")
    assert found_alice == {"i0": "good", "i1": "good"} and "(alice)" in src_a

    # Ordinal scale averages across labellers
    found_ord, _, hint_ord, _ = scorer_check.load_human_labels(folder, task, items, "score")
    assert hint_ord == "ordinal" and found_ord == {"i0": 3.0, "i1": 3.0}

    # Explicit item:cls reads items.jsonl and rejects --labeller
    found_item, src_item, hint_item, _ = scorer_check.load_human_labels(folder, task, items, "item:cls")
    assert src_item == "item:cls" and hint_item is None and len(found_item) == 4
    with pytest.raises(SystemExit, match="--labeller"):
        scorer_check.load_human_labels(folder, task, items, "item:cls", labeller="alice")

    # Per-pane question requires :pane when multiple panes exist
    with pytest.raises(SystemExit, match="per pane"):
        scorer_check.load_human_labels(folder, task, items, "pane_q")
    found_pane, src_pane, _, _ = scorer_check.load_human_labels(folder, task, items, "pane_q:left")
    assert src_pane == "labels:pane_q:left" and found_pane == {"i0": "y"}

    # Unsupported kind rejected
    with pytest.raises(SystemExit, match="supports"):
        scorer_check.load_human_labels(folder, task, items, "notes")

    # 50% plurality (2 a, 1 b, 1 c) is not a strict majority -> fails closed as human_tie
    plurality = tmp_path / "plurality"
    plurality.mkdir()
    (plurality / "task.toml").write_text(
        '[[pane]]\nfield = "x"\nshow = "text"\n'
        '[[question]]\nid = "q"\nkind = "choice"\nprompt = "Q"\noptions = ["a", "b", "c"]\n'
    )
    p_items = [{"id": "i0", "x": "hello", "num": float("nan")}]
    (plurality / "labels.jsonl").write_text("".join(json.dumps({
        "item": "i0", "labeller": who, "revision": 1, "at": "t", "skip": False, "answers": {"q": ans},
    }) + "\n" for who, ans in [("u1", "a"), ("u2", "a"), ("u3", "b"), ("u4", "c")]))
    p_found, _, _, p_events = scorer_check.load_human_labels(plurality, gold.load_task(plurality), p_items, "q")
    assert p_found == {} and p_events[0]["status"] == "human_tie"

    # item: NaN skipped cleanly as invalid_human
    nan_found, _, _, nan_events = scorer_check.load_human_labels(plurality, gold.load_task(plurality), p_items, "item:num")
    assert nan_found == {} and nan_events == [{"id": "i0", "status": "invalid_human"}]

    # Malformed labels.jsonl raises SystemExit, not TypeError/KeyError
    (plurality / "labels.jsonl").write_text('{"item": "i0", "labeller": "u1", "revision": 1, "answers": null}\n')
    with pytest.raises(SystemExit, match="malformed label record"):
        scorer_check.load_human_labels(plurality, gold.load_task(plurality), p_items, "q")


# --- Scorer loading ---

def test_load_jsonl_scores_edge_cases(tmp_path):
    good = tmp_path / "scores.jsonl"
    good.write_text(
        '{"id": "a", "grade": 4, "explanation": "clear"}\n'
        '{"id": "b", "grade": null}\n'
        '{"id": "c", "grade": NaN}\n'
    )
    found, src, events = scorer_check.load_jsonl_scores(good)
    assert src == "scores.jsonl:grade"
    assert found == {"a": (4, "clear")}
    assert events == [{"id": "b", "status": "missing_scorer"}, {"id": "c", "status": "unscored"}]

    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"id": "a", "score": null}\n{"id": "a", "score": 1}\n')
    with pytest.raises(SystemExit, match="duplicate item id"):
        scorer_check.load_jsonl_scores(dup)

    inf = tmp_path / "inf.jsonl"
    inf.write_text('{"id": "a", "score": Infinity}\n')
    with pytest.raises(SystemExit, match="infinite"):
        scorer_check.load_jsonl_scores(inf)

    ambig = tmp_path / "ambig.jsonl"
    ambig.write_text('{"id": "a", "x": 1, "y": 2}\n')
    with pytest.raises(SystemExit, match="--field"):
        scorer_check.load_jsonl_scores(ambig)
    with pytest.raises(SystemExit, match="cannot be 'id'"):
        scorer_check.load_jsonl_scores(ambig, field="id")
    with pytest.raises(SystemExit, match="no row has field"):
        scorer_check.load_jsonl_scores(ambig, field="missing_col")
    with pytest.raises(SystemExit, match="no row has reason field"):
        scorer_check.load_jsonl_scores(ambig, field="x", reason_field="missing_reason")
    found_x, src_x, _ = scorer_check.load_jsonl_scores(ambig, field="x")
    assert src_x == "ambig.jsonl:x" and found_x == {"a": (1, None)}

    binary = tmp_path / "bin.jsonl"
    binary.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(SystemExit, match="UTF-8"):
        scorer_check.load_jsonl_scores(binary)


def test_load_eval_scores_auto_score_answer_explanation_ties_and_zeroed():
    log = {
        "path": "judge.eval",
        "scorers": ["judge"],
        "rows": [
            {"id": "i0", "epoch": 1, "targets": ["pass"], "target": "pass", "reply": "model reply",
             "error": None, "scores": {"judge": {"value": 1.0, "values": None, "raw": "C", "answer": "pass",
                                                 "explanation": "grader saw clean edges", "reason": None}}},
            {"id": "i1", "epoch": 1, "targets": ["fail"], "target": "fail", "reply": "blurry",
             "error": None, "scores": {"judge": {"value": None, "values": None, "raw": "fail", "answer": None,
                                                 "explanation": None, "reason": None}}},
            # Multi-epoch tie -> fail-closed scorer_tie
            {"id": "i2", "epoch": 1, "targets": ["pass"], "target": "pass", "reply": "",
             "error": None, "scores": {"judge": {"value": 1.0, "values": None, "raw": "C", "answer": "pass",
                                                 "explanation": None, "reason": None}}},
            {"id": "i2", "epoch": 2, "targets": ["pass"], "target": "pass", "reply": "",
             "error": None, "scores": {"judge": {"value": 0.0, "values": None, "raw": "I", "answer": "fail",
                                                 "explanation": None, "reason": None}}},
            # Zeroed epoch -> excluded fail-closed
            {"id": "i3", "epoch": 1, "targets": ["fail"], "target": "fail", "reply": "",
             "error": "timeout", "scores": {"judge": {"value": 0.0, "values": None, "raw": 0.0, "answer": None,
                                                      "explanation": None, "reason": "zeroed"}}},
        ],
    }
    cat, src, events = scorer_check.load_eval_scores(log, hinted_kind="categorical")
    assert src == "judge.eval:judge"
    assert cat == {"i0": ("pass", "grader saw clean edges"), "i1": ("fail", "blurry")}
    assert {(e["id"], e["status"]) for e in events} == {("i2", "scorer_tie"), ("i3", "zeroed")}

    ord_log = {
        "path": "grade.eval",
        "scorers": ["grade"],
        "rows": [
            {"id": "i0", "epoch": 1, "targets": ["5"], "target": "5", "reply": "",
             "error": None, "scores": {"grade": {"value": 4.0, "values": None, "raw": 4.0, "answer": "4",
                                                 "explanation": "good", "reason": None}}},
            {"id": "i0", "epoch": 2, "targets": ["5"], "target": "5", "reply": "",
             "error": None, "scores": {"grade": {"value": 5.0, "values": None, "raw": 5.0, "answer": "5",
                                                 "explanation": "great", "reason": None}}},
        ],
    }
    ord_scores, _, _ = scorer_check.load_eval_scores(ord_log, hinted_kind="ordinal")
    assert ord_scores == {"i0": (4.5, "good")}
    explicit, _, _ = scorer_check.load_eval_scores(ord_log, use="score", hinted_kind="categorical")
    assert explicit == {"i0": (4.5, "good")}


# --- End-to-end CLI with real Pillow PNG sheets ---

def test_cli_categorical_pass_and_fail_render_disagreements_png_sheets(lab, tmp_path):
    _link_python_env(lab, "mlx")
    n = 24
    labels = {f"item-{i:02d}": ("pass" if i < 12 else "fail") for i in range(n)}
    set_dir = _make_image_set(tmp_path / "gold", n, labels_by_id=labels, question_kind="choice")

    # 1. Passing scorer with 2 disagreements
    good_scores = tmp_path / "good.jsonl"
    rows = []
    for i in range(n):
        item_id = f"item-{i:02d}"
        pred = labels[item_id]
        if i in (0, 12):
            pred = "fail" if pred == "pass" else "pass"
        rows.append(json.dumps({"id": item_id, "answer": pred, "reason": f"judge note {i}"}) + "\n")
    good_scores.write_text("".join(rows))

    out_pass = tmp_path / "check-pass"
    res = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(good_scores), "--set", str(set_dir),
         "--human", "verdict", "--sample", "4", "--seed", "1", "--to", str(out_pass)],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "PASS" in res.stdout
    verdict = json.loads((out_pass / "verdict.json").read_text())
    assert verdict["passed"] is True and verdict["disagreements"] == 2 and verdict["n"] == n
    assert set(verdict["sheets"]) == {"disagreements", "sample"}
    report_md = (out_pass / "report.md").read_text()
    assert report_md.index("## Look first") < report_md.index("## Numbers")
    assert "PASS — better than trivial" in report_md

    # Verify real Pillow PNG sheets exist and are valid images
    dis_png = out_pass / "disagreements" / "sheet-01.png"
    sample_png = out_pass / "sample" / "sheet-01.png"
    assert dis_png.is_file() and dis_png.stat().st_size > 1000
    assert sample_png.is_file() and sample_png.stat().st_size > 1000
    with Image.open(dis_png) as img:
        assert img.size == (1600, 1600)
    dis_md = (out_pass / "disagreements" / "sheets.md").read_text()
    assert "item-00" in dis_md and "item-12" in dis_md and "item-01" not in dis_md
    assert "human_label" in dis_md and "scorer_value" in dis_md and "judge note 0" in dis_md
    assert str(out_pass / "outputs.jsonl") in dis_md
    assert not list(tmp_path.glob(".check-pass*"))

    # 2. Adversarial constant judge fails closed (exit 1, passed: false, disagreements/ still rendered)
    const_scores = tmp_path / "const.jsonl"
    const_scores.write_text("".join(json.dumps({"id": f"item-{i:02d}", "answer": "pass", "reason": "always pass"}) + "\n"
                                    for i in range(n)))
    out_fail = tmp_path / "check-fail"
    res_fail = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(const_scores), "--set", str(set_dir),
         "--human", "verdict", "--sample", "4", "--seed", "1", "--json", "--to", str(out_fail)],
        capture_output=True, text=True,
    )
    assert res_fail.returncode == 1
    payload = json.loads(res_fail.stdout)
    assert payload["passed"] is False and payload["better_than_trivial"] is False
    assert payload["disagreements"] == 12
    assert (out_fail / "disagreements" / "sheet-01.png").is_file()
    assert "SCORER FAILED — no better than trivial" in (out_fail / "report.md").read_text()

    # 3. Perfect scorer (0 disagreements) omits disagreements/ cleanly
    perfect_scores = tmp_path / "perfect.jsonl"
    perfect_scores.write_text("".join(json.dumps({"id": f"item-{i:02d}", "answer": labels[f"item-{i:02d}"]}) + "\n"
                                      for i in range(n)))
    out_perf = tmp_path / "check-perf"
    res_perf = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(perfect_scores), "--set", str(set_dir),
         "--human", "verdict", "--sample", "4", "--seed", "1", "--to", str(out_perf)],
        capture_output=True, text=True,
    )
    assert res_perf.returncode == 0
    assert not (out_perf / "disagreements").exists() and (out_perf / "sample" / "sheet-01.png").is_file()
    assert "No disagreements found" in (out_perf / "report.md").read_text()


def test_cli_ordinal_frozen_set_and_refusals(lab, tmp_path):
    _link_python_env(lab, "mlx")
    n = 15
    grades = {f"item-{i:02d}": (i % 5) + 1 for i in range(n)}
    set_dir = _make_image_set(tmp_path / "ord-set", n, labels_by_id=grades, question_kind="scale")
    version = gold.freeze(set_dir)

    # Cross-scale scorer with one severe inversion on item-00 and one null score on item-14
    scores_path = tmp_path / "ord.jsonl"
    rows = []
    for i in range(n):
        item_id = f"item-{i:02d}"
        if i == n - 1:
            rows.append(json.dumps({"id": item_id, "score": None}) + "\n")
            continue
        val = 10.0 if i == 0 else float(grades[item_id]) * 0.5
        rows.append(json.dumps({"id": item_id, "score": val, "reason": f"r{i}"}) + "\n")
    scores_path.write_text("".join(rows))

    out_ord = tmp_path / "check-ord"
    res = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(scores_path), "--set", f"{set_dir}@{version}",
         "--human", "quality", "--sample", "4", "--seed", "1", "--json", "--to", str(out_ord)],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    verdict = json.loads(res.stdout)
    assert verdict["kind"] == "ordinal" and verdict["passed"] is True and verdict["n"] == n - 1
    # Null score emitted exactly once (not duplicated by match loop)
    assert verdict["events"] == [{"id": f"item-{n - 1:02d}", "status": "missing_scorer"}]
    dis_md = (out_ord / "disagreements" / "sheets.md").read_text()
    # item-00 has the worst rank inversion and appears first in disagreements/sheets.md
    first_heading = next(line for line in dis_md.splitlines() if line.startswith("## "))
    assert first_heading == "## item-00"

    # Unknown item id refused cleanly (even when its score is null!) without creating output dir
    unknown_scores = tmp_path / "unknown.jsonl"
    unknown_scores.write_text('{"id": "item-00", "score": 3}\n{"id": "not-in-set", "score": null}\n')
    bad_out = tmp_path / "bad-out"
    refused = subprocess.run(
        [sys.executable, CLI, "scorer", "check", str(unknown_scores), "--set", str(set_dir),
         "--human", "quality", "--to", str(bad_out)],
        capture_output=True, text=True,
    )
    assert refused.returncode != 0 and "not in" in refused.stderr and not bad_out.exists()

    # Missing .eval file fails cleanly without traceback
    missing_eval = subprocess.run(
        [sys.executable, CLI, "scorer", "check", str(tmp_path / "missing.eval"), "--set", str(set_dir),
         "--human", "quality", "--to", str(tmp_path / "miss-out")],
        capture_output=True, text=True,
    )
    assert missing_eval.returncode != 0 and "not found" in missing_eval.stderr and "Traceback" not in missing_eval.stderr

    # Field clash refused cleanly
    clash_dir = tmp_path / "clash"
    clash_dir.mkdir()
    (clash_dir / "task.toml").write_text('[[pane]]\nfield = "human_label"\nshow = "text"\n')
    (clash_dir / "items.jsonl").write_text('{"id": "a", "human_label": "yes"}\n')
    clash_scores = tmp_path / "clash.jsonl"
    clash_scores.write_text('{"id": "a", "score": "yes"}\n')
    refused_clash = subprocess.run(
        [sys.executable, CLI, "scorer", "check", str(clash_scores), "--set", str(clash_dir),
         "--human", "human_label", "--to", str(tmp_path / "clash-out")],
        capture_output=True, text=True,
    )
    assert refused_clash.returncode != 0 and "would replace" in refused_clash.stderr


@pytest.mark.skipif(not EVAL_ENV, reason="set MODELLAB_TEST_EVAL_ENV")
def test_cli_eval_log_scorer_check_fails_closed_on_mockllm(lab, tmp_path):
    _link_python_env(lab, "mlx")
    (lab.root / "envs" / "eval").symlink_to(Path(EVAL_ENV))
    n = 12
    folder = tmp_path / "eval-set"
    folder.mkdir()
    (folder / "task.toml").write_text('[[pane]]\nfield = "question"\nshow = "text"\n')
    (folder / "items.jsonl").write_text("".join(
        json.dumps({"id": f"q{i}", "question": f"Is {i} even?", "gold": "yes" if i % 2 == 0 else "no"}) + "\n"
        for i in range(n)
    ))
    task = tmp_path / "judge_task.py"
    task.write_text(
        "from inspect_ai import Task, task\n"
        "from inspect_ai.dataset import Sample\n"
        "from inspect_ai.scorer import match\n"
        "from inspect_ai.solver import generate\n"
        "@task\n"
        "def judge_task():\n"
        "    return Task(dataset=[Sample(id=f'q{i}', input=f'Is {i} even?', target='yes' if i % 2 == 0 else 'no')\n"
        "                         for i in range(12)], solver=generate(), scorer=match())\n"
    )
    made = subprocess.run(
        [str(Path(EVAL_ENV) / "bin" / "inspect"), "eval", f"{task}@judge_task",
         "--model", "mockllm/model", "--log-dir", str(tmp_path / "logs"), "--display", "none"],
        capture_output=True, text=True,
    )
    assert made.returncode == 0, made.stdout + made.stderr
    [log] = (tmp_path / "logs").glob("*.eval")
    out = tmp_path / "eval-check"
    res = subprocess.run(
        [sys.executable, CLI, "scorer", "check", str(log), "--set", str(folder),
         "--human", "gold", "--seed", "1", "--json", "--to", str(out)],
        capture_output=True, text=True,
    )
    assert res.returncode == 1
    verdict = json.loads(res.stdout)
    assert verdict["passed"] is False and verdict["n"] == n and verdict["disagreements"] == n
    assert (out / "disagreements" / "sheets.md").is_file()
