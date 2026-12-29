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
    assert src == "judge.eval:judge (answer+score)"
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
    explicit, _, _ = scorer_check.load_eval_scores(ord_log, use="score")
    assert explicit == {"i0": (4.5, "good")}
    explicit_tie, _, explicit_ev = scorer_check.load_eval_scores(ord_log, use="score", hinted_kind="categorical")
    assert explicit_tie == {} and any(e["status"] == "scorer_tie" for e in explicit_ev)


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


# --- Hardened statistical metrics & real-world trap fixtures ---

def test_exact_krippendorff_alpha_weighted_kappa_and_calibration_math():
    # Exact quadratic weighted kappa: h=[1,1,2,3], s=[1,2,2,3] -> O=0.25, E=1.25 -> 0.80
    assert scorer_check.weighted_kappa([1, 1, 2, 3], [1, 2, 2, 3]) == pytest.approx(0.8)
    assert scorer_check.weighted_kappa([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert scorer_check.weighted_kappa([2, 2, 2], [2, 2, 2]) == pytest.approx(0.0)

    # Exact nominal Krippendorff's alpha:
    # 4 pairs: (a,a), (a,b), (b,b), (b,b) -> D_o=0.25, pooled={a:3, b:5}, M=8 -> D_e=1-(6+20)/56=30/56=15/28 -> alpha=1-7/15=8/15
    assert scorer_check.krippendorff_alpha_nominal(["a", "a", "b", "b"], ["a", "b", "b", "b"]) == pytest.approx(8 / 15)
    assert scorer_check.krippendorff_alpha_nominal(["a", "b"] * 5, ["a", "b"] * 5) == pytest.approx(1.0)
    assert scorer_check.krippendorff_alpha_nominal(["a"] * 5, ["a"] * 5) == pytest.approx(0.0)

    # Exact interval & ordinal Krippendorff's alpha:
    # h=[1, 5], s=[1, 5] -> D_o=0 -> 1.0
    assert scorer_check.krippendorff_alpha_interval([1.0, 5.0], [1.0, 5.0]) == pytest.approx(1.0)
    assert scorer_check.krippendorff_alpha_ordinal([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)
    # h=[1, 1, 5, 5], s=[1, 5, 5, 5] -> D_o=16/4=4, pooled=[1,1,1,5,5,5,5,5], mean=3.5, sum_sq=3*6.25+5*2.25=30, D_e=60/7 -> alpha=1-28/60=8/15
    assert scorer_check.krippendorff_alpha_interval([1.0, 1.0, 5.0, 5.0], [1.0, 5.0, 5.0, 5.0]) == pytest.approx(8 / 15)

    # Scale-invariant huge/tiny float safety (no OverflowError on squared differences)
    assert scorer_check.weighted_kappa([1e200, 1e200, 2e200, 3e200], [1e200, 2e200, 2e200, 3e200]) == pytest.approx(0.8)
    assert scorer_check.krippendorff_alpha_interval([1e200, 1e200, 5e200, 5e200], [1e200, 5e200, 5e200, 5e200]) == pytest.approx(8 / 15)

    # Exact ECE & Brier: constant p=0.9 on 50/50 binary targets -> Brier=0.5*(0.01+0.81)=0.41, base=0.25, BSS=-0.64, ECE=0.40
    cal = scorer_check.calibration_metrics([1.0] * 10 + [0.0] * 10, [0.9] * 20)
    assert cal["brier"] == pytest.approx(0.41)
    assert cal["baseline_brier"] == pytest.approx(0.25)
    assert cal["brier_skill"] == pytest.approx(-0.64)
    assert cal["ece"] == pytest.approx(0.40)
    assert cal["overconfidence"] == pytest.approx(0.40)


def test_trap_rare_class_blind_judge_fails_closed_despite_high_aggregate_kappa():
    # 3-class gold set: 30 'a', 30 'b', 8 'c' (rare class).
    # Judge gets 29/30 on 'a', 29/30 on 'b', and 0/8 on 'c' (predicts 'a' for every 'c').
    pairs = [("a", "a")] * 29 + [("a", "b")] + [("b", "b")] * 29 + [("b", "a")] + [("c", "a")] * 8
    _, summary = scorer_check.evaluate(_matched(pairs), seed=1)
    # Aggregate bootstrap & kappa pass easily, YET recall collapse fails closed!
    assert summary["better_than_trivial"] is True
    assert summary["metrics"]["cohen_kappa"] > 0.7
    assert summary["metrics"]["krippendorff_alpha"] > 0.7
    assert summary["passed"] is False
    assert summary["collapsed_classes"] == ["c"]
    assert summary["per_class"]["c"]["recall"] == pytest.approx(0.0)
    assert "recall collapse" in summary["reason"]

    # With 2/8 (0.25) recall on 'c', default passes, --min-class-recall 0.5 fails closed
    partial_pairs = [("a", "a")] * 29 + [("a", "b")] + [("b", "b")] * 29 + [("b", "a")] + [("c", "c")] * 2 + [("c", "a")] * 6
    _, default_ok = scorer_check.evaluate(_matched(partial_pairs), seed=1)
    assert default_ok["passed"] is True
    _, strict_fail = scorer_check.evaluate(_matched(partial_pairs), seed=1, min_class_recall=0.5)
    assert strict_fail["passed"] is False and strict_fail["collapsed_classes"] == ["c"]


def test_trap_subgroup_slice_collapse_fails_closed_while_aggregate_passes(lab, tmp_path):
    _link_python_env(lab, "mlx")
    # 40 common items (judge 95% accurate) + 12 edge items (judge predicts constant 'pass' -> collapses!).
    n = 52
    labels, extra, rows = {}, {}, []
    for i in range(n):
        item_id = f"item-{i:02d}"
        if i < 40:
            cohort = "common"
            truth = "pass" if i < 20 else "fail"
            pred = truth if i not in (0, 20) else ("fail" if truth == "pass" else "pass")
        else:
            cohort = "edge"
            truth = "pass" if i < 46 else "fail"
            pred = "pass"  # constant collapse on minority cohort!
        labels[item_id] = truth
        extra[item_id] = {"cohort": cohort}
        rows.append(json.dumps({"id": item_id, "answer": pred, "confidence": 0.9 if pred == truth else 0.85}) + "\n")

    set_dir = _make_image_set(tmp_path / "slice-set", n, labels_by_id=labels, extra_items=extra)
    scores = tmp_path / "slice-scores.jsonl"
    scores.write_text("".join(rows))

    # Without --slice-by, aggregate check passes
    out_agg = tmp_path / "agg"
    res_agg = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(scores), "--set", str(set_dir),
         "--human", "verdict", "--sample", "4", "--seed", "1", "--json", "--to", str(out_agg)],
        capture_output=True, text=True,
    )
    assert res_agg.returncode == 0
    assert json.loads(res_agg.stdout)["passed"] is True

    # With --slice-by cohort, minority cohort collapse fails closed (exit 1)!
    out_slice = tmp_path / "sliced"
    res_slice = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(scores), "--set", str(set_dir),
         "--human", "verdict", "--slice-by", "cohort", "--prob-field", "confidence",
         "--sample", "4", "--seed", "1", "--json", "--to", str(out_slice)],
        capture_output=True, text=True,
    )
    assert res_slice.returncode == 1
    verdict = json.loads(res_slice.stdout)
    assert verdict["better_than_trivial"] is True and verdict["passed"] is False
    assert verdict["slices"]["cohort"]["common"]["status"] == "pass"
    assert verdict["slices"]["cohort"]["edge"]["status"] == "fail"
    assert "calibration" in verdict["metrics"]
    report_md = (out_slice / "report.md").read_text()
    assert "### Subgroup slices" in report_md and "### Per-class recall and confusion" in report_md
    assert "### Calibration" in report_md


def test_trap_position_biased_and_order_flipping_pairwise_judge(lab, tmp_path):
    _link_python_env(lab, "mlx")
    # 24 pairwise items: 14 'a', 10 'b'.
    n = 24
    set_dir = tmp_path / "ab-set"
    (set_dir / "media").mkdir(parents=True)
    (set_dir / "task.toml").write_text(
        'title = "Pairwise A/B"\n'
        '[[pane]]\nfield = "image"\nshow = "image"\n'
        '[[question]]\nid = "winner"\nkind = "choice"\noptions = ["a", "b"]\n'
    )
    items, labels = [], []
    truths = {}
    for i in range(n):
        item_id = f"item-{i:02d}"
        Image.new("RGB", (200, 200), (180, 90, 90) if i % 2 else (80, 140, 200)).save(set_dir / "media" / f"{item_id}.png")
        items.append({"id": item_id, "image": {"file": f"media/{item_id}.png"}})
        truth = "a" if i < 14 else "b"
        truths[item_id] = truth
        labels.append({
            "item": item_id, "labeller": "alice", "revision": 1,
            "at": "2026-10-01T00:00:00Z", "skip": False, "answers": {"winner": truth},
        })
    (set_dir / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    (set_dir / "labels.jsonl").write_text("".join(json.dumps(x) + "\n" for x in labels))

    # 1. Position-biased judge: on forward order gets 22/24 right (looks great!),
    #    but on swapped order ALWAYS picks slot A on half the items (10 flips toward slot A).
    fwd_biased = tmp_path / "fwd_biased.jsonl"
    swp_biased = tmp_path / "swp_biased.jsonl"
    fwd_rows, swp_rows = [], []
    for i in range(n):
        item_id = f"item-{i:02d}"
        truth = truths[item_id]
        fwd_ans = truth if i not in (13, 23) else ("b" if truth == "a" else "a")
        # In swapped order, a consistent judge answers the opposite letter.
        # This biased judge answers "a" (first slot!) on items 0..9 even though truth was "a" (now in slot B)!
        if i < 10:
            swp_ans = "a"  # position-A bias -> flips preference!
        else:
            swp_ans = "b" if fwd_ans == "a" else "a"
        fwd_rows.append(json.dumps({"id": item_id, "answer": fwd_ans}) + "\n")
        swp_rows.append(json.dumps({"id": item_id, "answer": swp_ans}) + "\n")
    fwd_biased.write_text("".join(fwd_rows))
    swp_biased.write_text("".join(swp_rows))

    out_biased = tmp_path / "swap-biased"
    res_biased = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(fwd_biased), "--swap", str(swp_biased),
         "--set", str(set_dir), "--human", "winner", "--sample", "4", "--seed", "1", "--json", "--to", str(out_biased)],
        capture_output=True, text=True,
    )
    assert res_biased.returncode == 1
    vb = json.loads(res_biased.stdout)
    assert vb["better_than_trivial"] is True and vb["passed"] is False
    assert vb["swap"]["passed"] is False
    assert vb["swap"]["mode"] == "position" and vb["swap"]["position_pair"] == ["a", "b"]
    assert vb["swap"]["flips"] == 10 and vb["swap"]["flip_rate"] == pytest.approx(10 / 24)
    assert vb["swap"]["position_bias"] > 0.3 and vb["swap"]["position_bias_interval"][0] > 0
    assert (out_biased / "disagreements" / "sheet-01.png").is_file()
    # Flipped items appear in disagreements/sheets.md even when forward matched human!
    dis_md = (out_biased / "disagreements" / "sheets.md").read_text()
    assert "item-00" in dis_md and "order_flip" in dis_md
    assert "### Order-swap and position bias" in (out_biased / "report.md").read_text()

    # 2. Symmetric high-flip-rate judge (5 A-flips + 5 B-flips -> bias ~0, but 41.7% flip rate > 20%)
    swp_noisy = tmp_path / "swp_noisy.jsonl"
    noisy_rows = []
    for i in range(n):
        item_id = f"item-{i:02d}"
        truth = truths[item_id]
        fwd_ans = truth
        consistent_swp = "b" if fwd_ans == "a" else "a"
        # Flip 5 'a' items to 'a' and 5 'b' items to 'b' -> net position bias = 0, flip rate = 10/24!
        swp_ans = fwd_ans if (i < 5 or 14 <= i < 19) else consistent_swp
        noisy_rows.append(json.dumps({"id": item_id, "answer": swp_ans}) + "\n")
    swp_noisy.write_text("".join(noisy_rows))
    fwd_perfect = tmp_path / "fwd_perfect.jsonl"
    fwd_perfect.write_text("".join(json.dumps({"id": f"item-{i:02d}", "answer": truths[f"item-{i:02d}"]}) + "\n" for i in range(n)))
    _, sum_noisy = scorer_check.evaluate(
        [{"id": f"item-{i:02d}", "human": truths[f"item-{i:02d}"], "scorer": truths[f"item-{i:02d}"], "reason": None} for i in range(n)],
        swap_scores=scorer_check.load_jsonl_scores(swp_noisy)[0],
        seed=1,
    )
    assert sum_noisy["passed"] is False
    assert sum_noisy["swap"]["position_bias"] == pytest.approx(0.0)
    assert sum_noisy["swap"]["flip_rate"] == pytest.approx(10 / 24)
    assert "flip rate" in sum_noisy["reason"]

    # 3. Clean order-consistent judge (only 1 flip out of 24 = 4.2%, bias CI spans 0) -> PASSES!
    swp_clean = tmp_path / "swp_clean.jsonl"
    clean_rows = []
    for i in range(n):
        item_id = f"item-{i:02d}"
        truth = truths[item_id]
        consistent_swp = "b" if truth == "a" else "a"
        swp_ans = truth if i == 0 else consistent_swp  # 1 flip
        clean_rows.append(json.dumps({"id": item_id, "answer": swp_ans}) + "\n")
    swp_clean.write_text("".join(clean_rows))
    out_clean = tmp_path / "swap-clean"
    res_clean = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(fwd_perfect), "--swap", str(swp_clean),
         "--set", str(set_dir), "--human", "winner", "--sample", "4", "--seed", "1", "--json", "--to", str(out_clean)],
        capture_output=True, text=True,
    )
    assert res_clean.returncode == 0, res_clean.stdout + res_clean.stderr
    vc = json.loads(res_clean.stdout)
    assert vc["passed"] is True and vc["swap"]["passed"] is True and vc["swap"]["flips"] == 1


def test_trap_miscalibrated_probabilistic_judge_fails_max_ece():
    # Binary human labels {0, 1}, judge ranks perfectly (0.95 for 1s, 0.85 for 0s)
    # -> Spearman > 0.85, YET ECE = 0.45 and Brier Skill Score < 0!
    pairs = [(1, 0.95)] * 10 + [(0, 0.85)] * 10
    _, unconstrained = scorer_check.evaluate(_matched(pairs), seed=1)
    assert unconstrained["kind"] == "ordinal" and unconstrained["passed"] is True
    cal = unconstrained["metrics"]["calibration"]
    assert cal["ece"] == pytest.approx(0.45)
    assert cal["brier_skill"] < 0
    assert unconstrained["metrics"]["weighted_kappa"] < 0.2

    _, gated = scorer_check.evaluate(_matched(pairs), seed=1, max_ece=0.10)
    assert gated["passed"] is False and "ECE" in gated["reason"]


def test_review_regressions_swap_sign_test_vocab_coverage_slices_and_eval_graded():
    # 1. 99.6% consistent judge (n=200, 4 A-flips vs 0 B-flips, exact sign-test p=0.125) must NOT false-fail!
    n = 200
    matched = [{"id": f"i{k}", "human": "a" if k < 100 else "b", "scorer": "a" if k < 100 else "b", "reason": None}
               for k in range(n)]
    swp = {}
    for k in range(n):
        fwd = matched[k]["scorer"]
        consistent = "b" if fwd == "a" else "a"
        swp[f"i{k}"] = ("a" if k < 4 else consistent, None)
    _, ok_swap = scorer_check.evaluate(matched, swap_scores=swp, seed=1)
    assert ok_swap["passed"] is True and ok_swap["swap"]["passed"] is True
    assert ok_swap["swap"]["position_bias_p"] == pytest.approx(0.125)

    # 2. Out-of-vocab token in --swap must fail closed (NOT silently downgrade to canonical mode!)
    small = [{"id": f"i{k}", "human": "a" if k < 10 else "b", "scorer": "a" if k < 10 else "b", "reason": None}
             for k in range(20)]
    bad_vocab_swp = {f"i{k}": ("unknown" if k == 0 else ("b" if k < 10 else "a"), None) for k in range(20)}
    _, oov = scorer_check.evaluate(small, swap_scores=bad_vocab_swp, seed=1)
    assert oov["passed"] is False and oov["swap"]["mode"] == "position"
    assert "unexpected non-position" in oov["reason"]

    # 3. Missing swapped items fail closed
    partial_swp = {f"i{k}": ("b" if k < 10 else "a", None) for k in range(12)}
    _, miss = scorer_check.evaluate(small, swap_scores=partial_swp, seed=1)
    assert miss["passed"] is False and miss["swap"]["missing_swap"] == 8
    assert "coverage incomplete" in miss["reason"]

    # 4. Single-class slice respects --min-class-recall and --max-ece; zero testable slices fail closed
    sc_matched = [{"id": f"i{k}", "human": "a" if k < 10 else "b",
                   "scorer": "a" if (k < 6 or 10 <= k < 11) else "b", "reason": None, "prob": 0.95}
                  for k in range(20)]
    items_by_id = {f"i{k}": {"grp": "only_a" if k < 10 else "only_b", "uniq": f"u{k}"} for k in range(20)}
    _, strict_sc = scorer_check.evaluate(sc_matched, slices_spec=["grp"], items_by_id=items_by_id,
                                         min_class_recall=0.8, seed=1)
    assert strict_sc["passed"] is False and strict_sc["slices"]["grp"]["only_a"]["status"] == "fail"
    _, no_testable = scorer_check.evaluate(small, slices_spec=["uniq"], items_by_id=items_by_id, seed=1)
    assert no_testable["passed"] is False and "no slice has at least" in no_testable["reason"]

    # 5. Partial --prob-field coverage fails --max-ece; --prob-field rejected in ordinal mode
    part_prob = [{**m, **({"prob": 1.0} if idx == 0 else {})} for idx, m in enumerate(small)]
    _, prob_fail = scorer_check.evaluate(part_prob, max_ece=0.1, seed=1)
    assert prob_fail["passed"] is False and "probabilities on at least 90%" in prob_fail["reason"]
    ord_prob = [{"id": f"i{k}", "human": (k % 5) + 1, "scorer": (k % 5) + 1, "reason": None, "prob": 0.9} for k in range(10)]
    with pytest.raises(SystemExit, match="--prob-field applies to categorical"):
        scorer_check.evaluate(ord_prob, kind="ordinal", seed=1)

    # 6. load_eval_scores decides log-wide graded mode consistently on partial-credit {0.0, 0.5, 1.0} logs
    partial_log = {
        "path": "partial.eval",
        "scorers": ["rubric"],
        "rows": [
            {"id": "i0", "epoch": 1, "targets": ["1"], "target": "1", "reply": "", "error": None,
             "scores": {"rubric": {"value": 0.0, "values": None, "raw": 0.0, "answer": "bad", "explanation": None, "reason": None}}},
            {"id": "i1", "epoch": 1, "targets": ["1"], "target": "1", "reply": "", "error": None,
             "scores": {"rubric": {"value": 0.5, "values": None, "raw": 0.5, "answer": "ok", "explanation": None, "reason": None}}},
            {"id": "i2", "epoch": 1, "targets": ["1"], "target": "1", "reply": "", "error": None,
             "scores": {"rubric": {"value": 1.0, "values": None, "raw": 1.0, "answer": "good", "explanation": None, "reason": None}}},
        ],
    }
    loaded, _, _ = scorer_check.load_eval_scores(partial_log)
    assert loaded == {"i0": (0.0, None), "i1": (0.5, None), "i2": (1.0, None)}


def test_false_positive_audit_realistic_messy_good_judges_pass():
    # 1. Rare class with 1..4 items missed by an otherwise strong judge must NOT falsely fail
    rare_small = [("a", "a")] * 25 + [("b", "b")] * 25 + [("rare", "a")] * 3
    _, rare_ok = scorer_check.evaluate(_matched(rare_small), seed=1)
    assert rare_ok["passed"] is True and rare_ok["collapsed_classes"] == []

    # 2. Valid high-agreement judge on skewed 90/10 classes (n=200: 180 good, 20 bad; judge 178/180 + 16/20)
    skewed = [("good", "good")] * 178 + [("good", "bad")] * 2 + [("bad", "bad")] * 16 + [("bad", "good")] * 4
    _, skew_ok = scorer_check.evaluate(_matched(skewed), seed=1)
    assert skew_ok["passed"] is True and skew_ok["metrics"]["cohen_kappa"] > 0.75

    # 3. Legitimate ties on swapped A/B pairs (both human ties AND forced-choice human + judge ties)
    ab_ties = (
        [("a", "a")] * 10 + [("b", "b")] * 10 + [("tie", "tie")] * 10
        + [("a", "b")] + [("b", "a")]
    )
    matched_ties = _matched(ab_ties)
    swp_ties = {
        m["id"]: ("b" if m["scorer"] == "a" else ("a" if m["scorer"] == "b" else "tie"), None)
        for m in matched_ties
    }
    _, ties_ok = scorer_check.evaluate(matched_ties, swap_scores=swp_ties, seed=1)
    assert ties_ok["passed"] is True and ties_ok["swap"]["flip_rate"] == pytest.approx(0.0)
    assert ties_ok["swap"]["position_bias"] == pytest.approx(0.0)

    # 4. Realistic messy swap run: 199/200 coverage (1 timeout) + 1/200 OOV parse glitch -> still passes!
    n = 200
    big = [{"id": f"i{k}", "human": "a" if k < 100 else "b", "scorer": "a" if k < 100 else "b", "reason": None}
           for k in range(n)]
    messy_swp = {}
    for k in range(n - 1):  # 199/200 = 99.5% coverage
        consistent = "b" if k < 100 else "a"
        messy_swp[f"i{k}"] = ("parse_err" if k == 0 else consistent, None)  # 1/199 = 0.5% OOV
    _, messy_ok = scorer_check.evaluate(big, swap_scores=messy_swp, seed=1)
    assert messy_ok["passed"] is True and messy_ok["swap"]["coverage"] == pytest.approx(199 / 200)
    assert messy_ok["swap"]["unexpected_items"] == 1

    # 5. Skewed subgroup slice (9 pass + 1 fail): 100% perfect judge MUST NOT be falsely killed by bootstrap!
    items_by_id = {}
    slice_matched = []
    for k in range(40):
        iid = f"s{k}"
        if k < 30:
            items_by_id[iid] = {"difficulty": "normal"}
            truth = "pass" if k < 15 else "fail"
        else:
            items_by_id[iid] = {"difficulty": "easy"}
            truth = "pass" if k < 39 else "fail"  # 9 pass, 1 fail!
        slice_matched.append({"id": iid, "human": truth, "scorer": truth, "reason": None, "prob": 0.95})
    _, perf_slice = scorer_check.evaluate(slice_matched, slices_spec=["difficulty"], items_by_id=items_by_id,
                                          max_ece=0.10, seed=1)
    assert perf_slice["passed"] is True
    assert perf_slice["slices"]["difficulty"]["normal"]["status"] == "pass"
    assert perf_slice["slices"]["difficulty"]["easy"]["status"] == "underpowered"

    # Yet a collapsed judge (gets only 2/10 on that skewed slice) STILL fails closed!
    bad_slice = [
        {**m, "scorer": ("fail" if idx >= 32 else m["scorer"])}
        for idx, m in enumerate(slice_matched)
    ]
    _, collapsed_slice = scorer_check.evaluate(bad_slice, slices_spec=["difficulty"], items_by_id=items_by_id, seed=1)
    assert collapsed_slice["passed"] is False and collapsed_slice["slices"]["difficulty"]["easy"]["status"] == "fail"

    # 6. Realistic --prob-field with 19/20 (95%) coverage + --max-ece passes (1 null doesn't false-kill)
    almost_full_prob = [
        {**m, **({"prob": 0.95} if idx < 39 else {})}
        for idx, m in enumerate(slice_matched)
    ]
    _, prob_ok = scorer_check.evaluate(almost_full_prob, max_ece=0.10, seed=1)
    assert prob_ok["passed"] is True

    # 7. High-recall safety/defect judge on 90/10 skewed data (160/180 ok, 19/20 defect -> 91.9% bal_acc, k=0.59)
    #    passes despite raw accuracy 89.5% < 90% majority share!
    safety = [("ok", "ok")] * 160 + [("ok", "defect")] * 20 + [("defect", "defect")] * 19 + [("defect", "ok")]
    _, safety_ok = scorer_check.evaluate(_matched(safety), seed=1)
    assert safety_ok["passed"] is True and safety_ok["better_than_trivial"] is True
    assert safety_ok["metrics"]["balanced_accuracy"] > 0.90 and safety_ok["metrics"]["cohen_kappa"] > 0.55

    # 8. Prefixed position labels ("Model A"/"Model B") detected in --swap-mode auto (catches 100% biased judge, passes consistent!)
    ma_matched = [{"id": f"m{k}", "human": "Model A" if k < 10 else "Model B",
                   "scorer": "Model A" if k < 10 else "Model B", "reason": None} for k in range(20)]
    ma_biased_swp = {f"m{k}": ("Model A" if k < 10 else "Model B", None) for k in range(20)}  # 100% flipped!
    _, ma_fail = scorer_check.evaluate(ma_matched, swap_scores=ma_biased_swp, seed=1)
    assert ma_fail["passed"] is False and ma_fail["swap"]["mode"] == "position"
    assert ma_fail["swap"]["position_pair"] == ["model a", "model b"] and ma_fail["swap"]["flip_rate"] == pytest.approx(1.0)
    ma_clean_swp = {f"m{k}": ("Model B" if k < 10 else "Model A", None) for k in range(20)}  # 100% consistent!
    _, ma_ok = scorer_check.evaluate(ma_matched, swap_scores=ma_clean_swp, seed=1)
    assert ma_ok["passed"] is True and ma_ok["swap"]["flip_rate"] == pytest.approx(0.0)

    # 9. Practical position-bias floor (0.05): 99.4% consistent judge (n=1000, 6 A-flips vs 0 B-flips, bias=+0.006) passes!
    big_n = 1000
    big_m = [{"id": f"b{k}", "human": "a" if k < 500 else "b", "scorer": "a" if k < 500 else "b", "reason": None}
             for k in range(big_n)]
    big_swp = {f"b{k}": ("a" if k < 6 else ("b" if k < 500 else "a"), None) for k in range(big_n)}
    _, big_ok = scorer_check.evaluate(big_m, swap_scores=big_swp, seed=1)
    assert big_ok["passed"] is True and big_ok["swap"]["passed"] is True

    # 10. Primary scorer coverage gate catches 90% abstaining/crashing judge while sparing pilot subsets
    _, cov_fail = scorer_check.evaluate(ma_matched[:10], seed=1, attempted_count=100)
    assert cov_fail["passed"] is False and "primary scorer coverage incomplete" in cov_fail["reason"]

    # 11. Skewed slice with 11 pass / 4 fail and 1 miss (93.3% acc, k=0.815) -> underpowered, NOT falsely killed!
    #     And explicit --min-class-recall 0.3 is respected on single-class slices (40% passes 0.3!)
    s15 = [{"id": f"x{k}", "human": "pass" if k < 11 else "fail",
            "scorer": "pass" if k < 12 else "fail", "reason": None} for k in range(15)]
    s_rest = [{"id": f"y{k}", "human": "pass" if k < 10 else "fail",
               "scorer": "pass" if k < 10 else "fail", "reason": None} for k in range(20)]
    s_meta = {**{f"x{k}": {"g": "skewed"} for k in range(15)}, **{f"y{k}": {"g": "bal"} for k in range(20)}}
    _, s15_ok = scorer_check.evaluate(s15 + s_rest, slices_spec=["g"], items_by_id=s_meta, seed=1)
    assert s15_ok["passed"] is True and s15_ok["slices"]["g"]["skewed"]["status"] == "underpowered"

    # 12. load_eval_scores --scorer name:key ignores top-level answer & multi-epoch tolerates 1 empty epoch
    dict_log = {
        "path": "dict.eval", "scorers": ["judge"],
        "rows": [
            {"id": "i0", "epoch": 1, "targets": ["1"], "target": "1", "reply": "", "error": None,
             "scores": {"judge": {"value": None, "values": {"safety": 1.0, "style": 0.0}, "raw": None,
                                  "answer": "FULL COMPLETION", "explanation": None, "reason": None}}},
            {"id": "i1", "epoch": 1, "targets": ["a"], "target": "a", "reply": "", "error": None,
             "scores": {"judge": {"value": None, "values": {"safety": 1.0}, "raw": None,
                                  "answer": "FULL COMPLETION", "explanation": None, "reason": None}}},
        ],
    }
    dict_scores, _, _ = scorer_check.load_eval_scores(dict_log, scorer="judge:safety", hinted_kind="categorical")
    assert dict_scores["i0"][0] == 1.0
    ep3_log = {
        "path": "ep3.eval", "scorers": ["judge"],
        "rows": [
            {"id": "i0", "epoch": 1, "targets": ["a"], "target": "a", "reply": "", "error": None,
             "scores": {"judge": {"value": None, "values": None, "raw": None, "answer": "a", "explanation": None, "reason": None}}},
            {"id": "i0", "epoch": 2, "targets": ["a"], "target": "a", "reply": "", "error": None,
             "scores": {"judge": {"value": None, "values": None, "raw": None, "answer": "a", "explanation": None, "reason": None}}},
            {"id": "i0", "epoch": 3, "targets": ["a"], "target": "a", "reply": "", "error": None,
             "scores": {"judge": {"value": None, "values": None, "raw": None, "answer": None, "explanation": None, "reason": None}}},
        ],
    }
    ep3_scores, _, ep3_events = scorer_check.load_eval_scores(ep3_log, hinted_kind="categorical")
    assert ep3_scores["i0"][0] == "a" and len(ep3_events) == 1


def test_adversarial_scorer_check_traps_coverage_metrics_slices_swap_and_calibration(lab, tmp_path):
    _link_python_env(lab, "mlx")
    # 1. Omitted rows fail closed by default; --allow-subset opts in and records unchecked warning
    n = 30
    labels = {f"item-{i:02d}": ("pass" if i < 15 else "fail") for i in range(n)}
    set_dir = _make_image_set(tmp_path / "cov-set", n, labels_by_id=labels, question_kind="choice")
    subset_scores = tmp_path / "subset.jsonl"
    # Keep only 12/30 (40%) items -> default must FAIL CLOSED; --allow-subset passes with unchecked note!
    subset_scores.write_text("".join(
        json.dumps({"id": f"item-{i:02d}", "answer": labels[f"item-{i:02d}"]}) + "\n"
        for i in list(range(6)) + list(range(15, 21))
    ))
    out_def = tmp_path / "cov-default"
    r_def = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(subset_scores), "--set", str(set_dir),
         "--human", "verdict", "--sample", "2", "--seed", "1", "--json", "--to", str(out_def)],
        capture_output=True, text=True,
    )
    assert r_def.returncode == 1
    v_def = json.loads(r_def.stdout)
    assert v_def["passed"] is False and v_def["attempted"] == n and v_def["coverage"] == pytest.approx(12 / 30)
    assert "primary scorer coverage incomplete" in v_def["reason"]

    out_sub = tmp_path / "cov-subset"
    r_sub = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(subset_scores), "--set", str(set_dir),
         "--human", "verdict", "--allow-subset", "--sample", "2", "--seed", "1", "--json", "--to", str(out_sub)],
        capture_output=True, text=True,
    )
    assert r_sub.returncode == 0, r_sub.stdout + r_sub.stderr
    v_sub = json.loads(r_sub.stdout)
    assert v_sub["passed"] is True and v_sub["subset_mode"] is True
    assert any("subset mode" in u for u in v_sub["unchecked"])

    # 2. Same-file --swap rejected cleanly by CLI
    full_scores = tmp_path / "full.jsonl"
    full_scores.write_text("".join(json.dumps({"id": f"item-{i:02d}", "answer": labels[f"item-{i:02d}"]}) + "\n" for i in range(n)))
    r_same = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(full_scores), "--swap", str(full_scores),
         "--set", str(set_dir), "--human", "verdict", "--to", str(tmp_path / "same-swap")],
        capture_output=True, text=True,
    )
    assert r_same.returncode != 0 and "different scorer file" in r_same.stderr

    # 3. --min-class-recall refused in ordinal mode (never silently ignored)
    ord_pairs = _matched([(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (1, 2), (2, 3), (3, 4)])
    with pytest.raises(SystemExit, match="--min-class-recall applies to categorical"):
        scorer_check.evaluate(ord_pairs, kind="ordinal", min_class_recall=0.5, seed=1)

    # 4. Epoch survival gate fails closed when 9/10 epochs crash
    good_cat = _matched([("a", "a")] * 10 + [("b", "b")] * 10)
    _, ep_fail = scorer_check.evaluate(good_cat, seed=1, epoch_coverage=(20, 200))
    assert ep_fail["passed"] is False and "epoch coverage incomplete" in ep_fail["reason"]

    # 5. --prob-field NaN emits invalid_prob event and enforces coverage even without --max-ece;
    #    ECE boundary tolerance avoids 0.30000000000000004 > 0.3 false failures
    prob_path = tmp_path / "nan_prob.jsonl"
    prob_path.write_text(
        '{"id": "i0", "answer": "a", "p": 0.9}\n'
        '{"id": "i1", "answer": "b", "p": NaN}\n'
        '{"id": "i2", "answer": "a"}\n'
    )
    _, probs, _, pevents = scorer_check.load_jsonl_scores(prob_path, field="answer", prob_field="p")
    assert probs == {"i0": 0.9}
    assert {(e["id"], e["status"]) for e in pevents} == {("i1", "invalid_prob"), ("i2", "missing_prob")}
    part_prob = [{**m, **({"prob": 0.9} if idx < 5 else {})} for idx, m in enumerate(good_cat)]
    _, prob_cov_fail = scorer_check.evaluate(part_prob, prob_requested=True, seed=1)
    assert prob_cov_fail["passed"] is False and "valid probabilities on at least 90%" in prob_cov_fail["reason"]
    edge_ece = _matched([(1, 0.7)] * 10 + [(0, 0.3)] * 10)
    _, ece_ok = scorer_check.evaluate(edge_ece, kind="ordinal", max_ece=0.3, seed=1)
    assert ece_ok["passed"] is True

    # 6. Metric numerical & statistical traps: 1e15 offset stability, constant calibration target,
    #    fixed-class balanced accuracy, OOV hallucinated classes penalize macro_f1, and 0/1 not matched to 1/2
    base = 1e15
    assert scorer_check.weighted_kappa([base + 1, base + 1, base + 2, base + 3],
                                       [base + 1, base + 2, base + 2, base + 3]) == pytest.approx(0.8, abs=1e-6)
    assert scorer_check.krippendorff_alpha_interval([base + 1, base + 1, base + 5, base + 5],
                                                    [base + 1, base + 5, base + 5, base + 5]) == pytest.approx(8 / 15, abs=1e-6)
    cal_const = scorer_check.calibration_metrics([0.1] * 10, [0.5] * 10)
    assert cal_const["baseline_brier"] == 0.0 and cal_const["brier_skill"] is None
    with pytest.raises(ValueError):
        scorer_check.calibration_metrics([0.0, 1.0], [0.5])
    per_cls, mf1 = scorer_check.per_class_metrics(["a", "b"], ["a", "junk"])
    assert "junk" in per_cls and mf1 < 0.5
    assert scorer_check.scorer_metrics.overlapping_position_pair(["0", "1"]) is None

    # 7. Subgroup slice traps: passed=None on untested, all-single-class fails closed,
    #    constant judge on underpowered slice fails closed, None vs "<missing>" kept distinct
    all_sc_items = [{"id": f"k{i}", "human": "a" if i < 10 else "b", "scorer": "a" if i < 10 else "b", "reason": None}
                    for i in range(20)]
    all_sc_meta = {f"k{i}": {"lbl": "a" if i < 10 else "b"} for i in range(20)}
    _, r_all_sc = scorer_check.evaluate(all_sc_items, slices_spec=["lbl"], items_by_id=all_sc_meta, seed=1)
    assert r_all_sc["passed"] is False and r_all_sc["slices"]["lbl"]["a"]["passed"] is None
    assert "class diversity" in r_all_sc["reason"]

    under_const = (
        [{"id": f"b{i}", "human": "pass" if i < 10 else "fail", "scorer": "pass" if i < 10 else "fail", "reason": None} for i in range(20)]
        + [{"id": f"u{i}", "human": "pass" if i < 11 else "fail", "scorer": "pass", "reason": None} for i in range(15)]
    )
    under_meta = {**{f"b{i}": {"g": "bal"} for i in range(20)}, **{f"u{i}": {"g": None if i < 14 else "<missing>"} for i in range(15)}}
    _, r_uconst = scorer_check.evaluate(under_const, slices_spec=["g"], items_by_id=under_meta, seed=1)
    assert r_uconst["passed"] is False and r_uconst["slices"]["g"]["<missing>"]["status"] == "fail"
    assert "str:<missing>" in r_uconst["slices"]["g"]

    # 8. Invalid human labels in labels.jsonl excluded as invalid_human; load_eval_scores --use answer strictness;
    #    skewed PASS reason stays accurate; canonical swap records unchecked & preserves human disagreements count
    bad_lbl_set = tmp_path / "bad-lbl"
    bad_lbl_set.mkdir()
    (bad_lbl_set / "task.toml").write_text(
        '[[pane]]\nfield = "x"\nshow = "text"\n'
        '[[question]]\nid = "q"\nkind = "choice"\noptions = ["yes", "no"]\n'
    )
    bl_items = [{"id": "i0", "x": "a"}, {"id": "i1", "x": "b"}]
    (bad_lbl_set / "labels.jsonl").write_text(
        '{"item": "i0", "labeller": "u", "revision": 1, "at": "t", "skip": false, "answers": {"q": "yes"}}\n'
        '{"item": "i1", "labeller": "u", "revision": 1, "at": "t", "skip": false, "answers": {"q": "BOGUS"}}\n'
    )
    hl, _, _, hev = scorer_check.load_human_labels(bad_lbl_set, gold.load_task(bad_lbl_set), bl_items, "q")
    assert hl == {"i0": "yes"} and any(e["id"] == "i1" and e["status"] == "invalid_human" for e in hev)

    strict_log = {
        "path": "s.eval", "scorers": ["judge"],
        "rows": [{"id": "i0", "epoch": 1, "targets": ["a"], "target": "a", "reply": "", "error": None,
                  "scores": {"judge": {"value": 1.0, "values": None, "raw": "C", "answer": None, "explanation": None, "reason": None}}}],
    }
    st_scores, _, st_events = scorer_check.load_eval_scores(strict_log, use="answer")
    assert st_scores == {} and st_events[0]["status"] == "missing_scorer"
    with pytest.raises(SystemExit, match="sub-metric key"):
        scorer_check.load_eval_scores(strict_log, scorer="judge:sub", use="answer")

    # Skewed dataset PASS reason must NOT claim difference_vs_trivial > 0 when interval includes <= 0
    safety = [("ok", "ok")] * 160 + [("ok", "defect")] * 20 + [("defect", "defect")] * 19 + [("defect", "ok")]
    _, safety_ok = scorer_check.evaluate(_matched(safety), seed=1)
    assert safety_ok["passed"] is True and safety_ok["metrics"]["difference_vs_trivial"][0] <= 0
    assert "raw agreement interval vs constant includes <= 0" in safety_ok["reason"]

    # Canonical swap emits position_bias unchecked and keeps summary["disagreements"] strictly human-vs-scorer
    canon_m = [{"id": f"c{i}", "human": "yes" if i < 10 else "no", "scorer": "yes" if i < 10 else "no", "reason": None}
               for i in range(20)]
    canon_swp = {f"c{i}": ("no" if i == 0 else ("yes" if i < 10 else "no"), None) for i in range(20)}
    _, canon_sum = scorer_check.evaluate(canon_m, swap_scores=canon_swp, seed=1)
    assert canon_sum["passed"] is True and canon_sum["disagreements"] == 0 and canon_sum["swap"]["flips"] == 1
    assert any("position_bias: unchecked" in u for u in canon_sum["unchecked"])


def test_planted_defect_mutation_battery_scorer_check_and_metrics(lab, tmp_path):
    _link_python_env(lab, "mlx")
    sm = scorer_check.scorer_metrics

    # 1. Unequal lengths raise ValueError across every metric API
    for fn in (sm.spearman, sm.kendall_tau_b, sm.cohen_kappa, sm.weighted_kappa,
               sm.krippendorff_alpha_nominal, sm.krippendorff_alpha_interval,
               sm.krippendorff_alpha_ordinal, sm.balanced_accuracy, sm.per_class_metrics,
               sm.calibration_metrics):
        with pytest.raises(ValueError, match="equal lengths"):
            fn([0, 1], [0, 1, 2])

    # 2. Large 1e307 scale stability, 2**53 exact int preservation, small nonconstant calibration baseline, NaN rejection
    big = [1e307, 2e307] * 10
    assert sm.weighted_kappa(big, big) == pytest.approx(1.0)
    assert sm.krippendorff_alpha_interval(big, big) == pytest.approx(1.0)
    b = 2**53
    hi_h = [b, b + 1, b + 4, b + 8] * 10
    hi_s = [b + 1, b, b + 4, b + 8] * 10
    _, hi_sum = scorer_check.evaluate(
        [{"id": f"i{k}", "human": h, "scorer": s, "reason": None} for k, (h, s) in enumerate(zip(hi_h, hi_s))],
        kind="ordinal", seed=1,
    )
    assert hi_sum["disagreements"] == 20 and hi_sum["metrics"]["mae"] == pytest.approx(0.5)
    small_cal = sm.calibration_metrics([0.0, 1e-8], [0.0, 1e-8])
    assert small_cal["baseline_brier"] > 0 and small_cal["brier_skill"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        sm.calibration_metrics([1.0], [float("nan")])

    # 3. Duplicated (id, epoch) and empty values table fail cleanly in load_eval_scores
    dup_ep_log = {
        "path": "dup.eval", "scorers": ["s"],
        "rows": [
            {"id": "0", "epoch": 1, "error": None, "scores": {"s": {"value": 1.0, "values": None, "answer": "a"}}},
            {"id": "0", "epoch": 1, "error": None, "scores": {"s": {"value": 1.0, "values": None, "answer": "a"}}},
        ],
    }
    with pytest.raises(SystemExit, match="duplicate"):
        scorer_check.load_eval_scores(dup_ep_log, use="answer")
    empty_vals_log = {
        "path": "ev.eval", "scorers": ["s"],
        "rows": [{"id": "0", "epoch": 1, "error": None, "scores": {"s": {"value": None, "values": {}}}}],
    }
    with pytest.raises(SystemExit, match="empty values"):
        scorer_check.load_eval_scores(empty_vals_log)

    # 4. --prob-field score without --field does NOT evaluate confidence as the prediction; huge int prob rejected; duplicate JSON keys rejected
    pf_path = tmp_path / "pf.jsonl"
    pf_path.write_text("".join(json.dumps({"id": f"i{k}", "score": k % 2, "answer": 1 - (k % 2)}) + "\n" for k in range(20)))
    sc_pf, pr_pf, src_pf, _ = scorer_check.load_jsonl_scores(pf_path, prob_field="score")
    assert src_pf.endswith(":answer") and sc_pf["i0"][0] == 1 and pr_pf["i0"] == 0.0
    huge_p = tmp_path / "huge_p.jsonl"
    huge_p.write_text('{"id": "i0", "answer": "a", "p": ' + ("9" * 310) + "}\n")
    with pytest.raises(SystemExit, match="invalid probability"):
        scorer_check.load_jsonl_scores(huge_p, field="answer", prob_field="p")
    dup_k = tmp_path / "dupk.jsonl"
    dup_k.write_text('{"id": "i0", "answer": "a", "answer": "b"}\n')
    with pytest.raises(SystemExit, match="duplicate JSON key"):
        scorer_check.load_jsonl_scores(dup_k)

    # 5. Blank categorical labels fail closed; selectively missing probs emit unchecked; ECE precision never prints 0.000 > 0.000
    blank_m = _matched([("a", "a")] * 10 + [("b", "b")] * 10 + [("", "")] * 10)
    _, blank_sum = scorer_check.evaluate(blank_m, seed=1)
    assert blank_sum["passed"] is False and "blank/empty" in blank_sum["reason"]

    sel_prob = [{"id": f"p{k}", "human": "a" if k % 2 == 0 else "b",
                 "scorer": ("a" if k % 2 == 0 else "b") if k < 90 else "x",
                 "reason": None, **({"prob": 1.0} if k < 90 else {})} for k in range(100)]
    _, sel_sum = scorer_check.evaluate(sel_prob, prob_requested=True, max_ece=0.0, seed=1)
    assert any("10/100 matched item(s) lacked valid probabilities" in u and "10 disagreement" in u for u in sel_sum["unchecked"])

    tiny_ece = [{"id": f"e{k}", "human": "a" if k % 2 == 0 else "b",
                 "scorer": "a" if k % 2 == 0 else "b", "reason": None, "prob": 0.9999} for k in range(20)]
    _, tiny_sum = scorer_check.evaluate(tiny_ece, prob_requested=True, max_ece=0.0, seed=1)
    assert tiny_sum["passed"] is False and "0.000100 exceeds --max-ece 0.000000" in tiny_sum["reason"]

    # 6. Disappearing subgroup (0/10 scored on g=True) fails closed; inner slice & swap unchecked notes propagate;
    #    _slice_key_map separates [1, "1", "int:1"] with 0 collisions; integer auto-ordinal emits unchecked note
    all_100 = [f"i{k}" for k in range(100)]
    m90 = [{"id": f"i{k}", "human": "a" if k % 2 == 0 else "b", "scorer": "a" if k % 2 == 0 else "b", "reason": None} for k in range(90)]
    meta100 = {f"i{k}": {"g": k >= 90} for k in range(100)}
    _, van_sum = scorer_check.evaluate(m90, slices_spec=["g"], items_by_id=meta100, all_human_ids=all_100, attempted_count=100, seed=1)
    assert van_sum["passed"] is False and "True" in van_sum["slices"]["g"] and van_sum["slices"]["g"]["True"]["status"] == "fail"

    km = scorer_check._slice_key_map(["0", "1", "2"], {"0": {"v": 1}, "1": {"v": "1"}, "2": {"v": "int:1"}}, "v")
    assert len(set(km.values())) == 3

    # 4 'tie' items (< MIN_CLASS_SUPPORT) propagate unchecked; 5 'tie' items with any omitted fail closed!
    sw_m4 = _matched([("a", "a")] * 30 + [("b", "b")] * 30 + [("tie", "tie")] * 4)
    sw_all4 = {f"i{k}": ("b" if k < 30 else ("a" if k < 60 else "tie"), None) for k in range(64)}
    _, sw_u = scorer_check.evaluate(sw_m4, swap_scores=sw_all4, min_class_recall=1.0, seed=1)
    assert any("swap: per-class recall for 'tie': unchecked" in u for u in sw_u["unchecked"])

    sw_m5 = _matched([("a", "a")] * 30 + [("b", "b")] * 30 + [("tie", "tie")] * 5)
    sw_omit_all5 = {f"i{k}": ("b" if k < 30 else "a", None) for k in range(60)}
    _, sw_fail = scorer_check.evaluate(sw_m5, swap_scores=sw_omit_all5, min_class_recall=1.0, seed=1)
    assert sw_fail["passed"] is False and "0/5" in sw_fail["reason"]

    int_cls = _matched([(k % 3, 2 if (k % 3) == 1 else (k % 3)) for k in range(60)])
    _, int_auto = scorer_check.evaluate(int_cls, seed=1)
    assert any("auto-inferred as ordinal" in u for u in int_auto["unchecked"])

    # 7. CLI: invalid human labels fail closed; tampered frozen gold set refused by scorer check!
    n = 20
    labels = {f"item-{i:02d}": ("pass" if i < 10 else "fail") for i in range(n)}
    fdir = _make_image_set(tmp_path / "frozen-check", n, labels_by_id=labels, question_kind="choice")
    ver = gold.freeze(fdir)
    # Tamper frozen labels.jsonl
    (fdir / "versions" / ver / "labels.jsonl").write_text((fdir / "versions" / ver / "labels.jsonl").read_text().replace('"pass"', '"fail"'))
    sc_path = tmp_path / "fscores.jsonl"
    sc_path.write_text("".join(json.dumps({"id": f"item-{i:02d}", "answer": labels[f"item-{i:02d}"]}) + "\n" for i in range(n)))
    tampered_cli = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(sc_path), "--set", f"{fdir}@{ver}",
         "--human", "verdict", "--to", str(tmp_path / "t-out")],
        capture_output=True, text=True,
    )
    assert tampered_cli.returncode != 0 and "integrity verification" in tampered_cli.stderr

    # Invalid human labels on 10/20 items -> CLI fails closed (does NOT claim 100% coverage PASS!)
    bad_h = _make_image_set(tmp_path / "bad-h", n, labels_by_id={f"item-{i:02d}": ("pass" if i < 5 else ("fail" if i < 10 else "BOGUS")) for i in range(n)})
    sc_10 = tmp_path / "sc10.jsonl"
    sc_10.write_text("".join(json.dumps({"id": f"item-{i:02d}", "answer": "pass" if i < 5 else "fail"}) + "\n" for i in range(10)))
    r_bad_h = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(sc_10), "--set", str(bad_h),
         "--human", "verdict", "--sample", "2", "--seed", "1", "--json", "--to", str(tmp_path / "bh-out")],
        capture_output=True, text=True,
    )
    assert r_bad_h.returncode == 1
    v_bh = json.loads(r_bad_h.stdout)
    assert v_bh["passed"] is False and "failed task schema validation" in v_bh["reason"]


def test_scorer_check_pass3_convergence_regressions(lab, tmp_path):
    _link_python_env(lab, "mlx")
    sm = scorer_check.scorer_metrics

    # 1. Precision at 2**60 (exact int centering, exact median_baseline_mae) and mixed float/int Kendall tau-b
    base60 = 2**60
    h60 = [base60 + i for i in range(6)]
    s60 = [base60 + i for i in range(6)]
    assert sm.weighted_kappa(h60, s60) == pytest.approx(1.0)
    assert sm.krippendorff_alpha_interval(h60, s60) == pytest.approx(1.0)
    _, sum60 = scorer_check.evaluate(
        [{"id": f"i{k}", "human": h, "scorer": s, "reason": None} for k, (h, s) in enumerate(zip(h60, s60))],
        kind="ordinal", seed=1,
    )
    assert sum60["metrics"]["median_baseline_mae"] == pytest.approx(1.5)
    assert sm.kendall_tau_b([float(2**53), 2**53 + 1], [0, 1]) == pytest.approx(1.0)

    # 2. calibration_metrics domain validation (y in [0,1]), tiny-variance shifted Brier skill, finite skill, ECE precision
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        sm.calibration_metrics([-0.1, 0.5], [0.5, 0.5])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        sm.calibration_metrics([0.5, 1.5], [0.5, 0.5])
    cal_shift = sm.calibration_metrics([1.0 - 1e-8, 1.0], [1.0 - 1e-8, 1.0])
    assert cal_shift["baseline_brier"] > 0 and cal_shift["brier_skill"] == pytest.approx(1.0)
    a_s, b_s = scorer_check._fmt_ece_pair(0.1 + 1e-11, 0.1)
    assert a_s != b_s

    # 3. Entirely omitted human class (5/55 omitted => 90.9% overall coverage) MUST fail closed!
    all_humans = {f"i{k}": ("a" if k < 25 else ("b" if k < 50 else "c")) for k in range(55)}
    m50 = [{"id": f"i{k}", "human": all_humans[f"i{k}"], "scorer": all_humans[f"i{k}"], "reason": None} for k in range(50)]
    _, om_sum = scorer_check.evaluate(m50, min_class_recall=1.0, attempted_count=55, all_human_labels=all_humans, seed=1)
    assert om_sum["passed"] is False and "0/5" in om_sum["reason"]

    # 4. Colliding choice options ("A" vs "a") rejected cleanly; unknown item & null required answer caught even with valid co-labeller
    col_set = tmp_path / "collide-opts"
    col_set.mkdir()
    (col_set / "task.toml").write_text(
        '[[pane]]\nfield = "x"\nshow = "text"\n'
        '[[question]]\nid = "q"\nkind = "choice"\noptions = ["A", "a", "B"]\n'
    )
    (col_set / "items.jsonl").write_text('{"id": "i0", "x": "hi"}\n')
    with pytest.raises(SystemExit, match="collide"):
        scorer_check.load_human_labels(col_set, gold.load_task(col_set), [{"id": "i0", "x": "hi"}], "q")

    req_set = tmp_path / "req-null"
    req_set.mkdir()
    (req_set / "task.toml").write_text(
        '[[pane]]\nfield = "x"\nshow = "text"\n'
        '[[question]]\nid = "q"\nkind = "choice"\noptions = ["a", "b"]\n'
    )
    (req_set / "items.jsonl").write_text('{"id": "i0", "x": "hi"}\n')
    (req_set / "labels.jsonl").write_text(
        '{"item": "i0", "labeller": "u1", "revision": 1, "skip": false, "answers": {"q": "a"}}\n'
        '{"item": "i0", "labeller": "u2", "revision": 1, "skip": false, "answers": {"q": null}}\n'
        '{"item": "ghost", "labeller": "u1", "revision": 1, "skip": false, "answers": {"q": "a"}}\n'
    )
    _, _, _, req_ev = scorer_check.load_human_labels(req_set, gold.load_task(req_set), [{"id": "i0", "x": "hi"}], "q")
    assert sum(e["status"] == "invalid_human" for e in req_ev) == 2

    # 5. Swap auto-selection ignores --prob-field (ignore_fields applied before score/answer default)
    sp = tmp_path / "swap-prob.jsonl"
    sp.write_text('{"id": "i0", "score": 0.9, "pred": "b"}\n')
    sw_scores, sw_src, _ = scorer_check.load_jsonl_scores(sp, ignore_fields=("score",))
    assert sw_src.endswith(":pred") and sw_scores["i0"][0] == "b"

    # 6. Unparseable .eval score string ("N/A" -> Inspect value_to_float 0.0) emits unscored, and overflow-safe epoch mean
    ev_log = {
        "path": "bad_str.eval", "scorers": ["judge"],
        "rows": [
            {"id": "i0", "epoch": 1, "error": None, "scores": {"judge": {"value": 0.0, "values": None, "raw": "N/A", "answer": None}}},
            {"id": "i1", "epoch": 1, "error": None, "scores": {"judge": {"value": 1e308, "values": None, "raw": 1e308, "answer": None}}},
            {"id": "i1", "epoch": 2, "error": None, "scores": {"judge": {"value": 1e308, "values": None, "raw": 1e308, "answer": None}}},
        ],
    }
    ev_sc, _, ev_events = scorer_check.load_eval_scores(ev_log, use="score")
    assert "i0" not in ev_sc and any(e["id"] == "i0" and e["status"] == "unscored" for e in ev_events)
    assert ev_sc["i1"][0] == pytest.approx(1e308)

    # 7. Human ties fail with honest human-consensus message (not "primary scorer coverage incomplete")
    m_tie = _matched([("a", "a")] * 10 + [("b", "b")] * 10)
    _, tie_sum = scorer_check.evaluate(m_tie, attempted_count=20, total_human_count=20, human_tie_count=10, seed=1)
    assert tie_sum["passed"] is False and "human label consensus incomplete" in tie_sum["reason"]
    assert "primary scorer coverage" not in tie_sum["reason"]

    # 8. CLI: --swap="" rejected, duplicate JSON key in items.jsonl rejected, frozen set with omitted manifest media refused, deep JSON no crash
    dup_set = tmp_path / "dup-items"
    dup_set.mkdir()
    (dup_set / "task.toml").write_text('[[pane]]\nfield = "x"\nshow = "text"\n')
    (dup_set / "items.jsonl").write_text('{"id": "i0", "x": "a", "y": "a", "y": "b"}\n')
    sc_dup = tmp_path / "sc_dup.jsonl"
    sc_dup.write_text('{"id": "i0", "answer": "a"}\n')
    r_dup = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(sc_dup), "--set", str(dup_set),
         "--human", "item:y", "--to", str(tmp_path / "dup-out")],
        capture_output=True, text=True,
    )
    assert r_dup.returncode != 0 and "duplicate JSON key" in r_dup.stderr

    r_empty_swap = subprocess.run(
        [sys.executable, "-S", CLI, "scorer", "check", str(sc_dup), "--set", str(dup_set),
         "--human", "item:y", "--swap", "", "--to", str(tmp_path / "sw-empty-out")],
        capture_output=True, text=True,
    )
    assert r_empty_swap.returncode != 0 and "--swap path cannot be empty" in r_empty_swap.stderr

    # Surrogate-safe _derived_seed and deep nesting in load_jsonl_scores
    assert isinstance(scorer_check._derived_seed(1, "\ud800"), int)
    deep_sc = tmp_path / "deep.jsonl"
    deep_sc.write_text('{"id": "i0", "answer": "a", "x": ' + ("[" * 1200) + "1" + ("]" * 1200) + "}\n")
    with pytest.raises(SystemExit, match="invalid JSON"):
        scorer_check.load_jsonl_scores(deep_sc, field="answer")


def test_scorer_check_pass4_convergence_regressions(tmp_path):
    sm = scorer_check.scorer_metrics

    # 1. Distinct symbols ("!=" vs "=", ".5" vs "5") never collide; NFC Unicode and float/string 1.0 == "1.0" match
    op_m = _matched([("!=", "="), ("=", "!="), ("x", "x")] * 10)
    _, op_sum = scorer_check.evaluate(op_m, seed=1)
    assert op_sum["passed"] is False and op_sum["metrics"]["agreement"] == pytest.approx(1 / 3)
    dot_m = _matched([(".5", "5"), ("5", ".5"), ("x", "x")] * 10)
    _, dot_sum = scorer_check.evaluate(dot_m, seed=1)
    assert dot_sum["passed"] is False and dot_sum["metrics"]["agreement"] == pytest.approx(1 / 3)
    # Colliding punctuation-stripped human labels in item: mode rejected cleanly
    with pytest.raises(SystemExit, match="collide"):
        scorer_check.evaluate(_matched([("yes.", "yes"), ("yes", "yes")] * 6), seed=1)

    nfc_m = _matched([("caf\u00e9", "cafe\u0301"), ("tea", "tea")] * 10)
    _, nfc_sum = scorer_check.evaluate(nfc_m, seed=1)
    assert nfc_sum["passed"] is True and nfc_sum["metrics"]["agreement"] == pytest.approx(1.0)
    flt_str = _matched([(1.0, "1.0"), (2.0, "2.0"), (3.0, "3.0")] * 6)
    _, flt_sum = scorer_check.evaluate(flt_str, kind="categorical", seed=1)
    assert flt_sum["passed"] is True and flt_sum["metrics"]["agreement"] == pytest.approx(1.0)

    # 2. Exact rational mean prevents (1,1,5) vs (1,2,4) float drift -> constant human labels fail, perfect scorer gets 1.0,
    #    identical 2**53+1 epochs stay exact, and 3x 1.797e308 stays finite!
    eq_set = tmp_path / "eq-means"
    eq_set.mkdir()
    (eq_set / "task.toml").write_text('[[pane]]\nfield = "x"\nshow = "text"\n[[question]]\nid = "q"\nkind = "scale"\nrange = [1, 5]\n')
    items12 = [{"id": f"i{k}", "x": "t"} for k in range(12)]
    (eq_set / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items12))
    recs = []
    for k in range(12):
        trip = (1, 1, 5) if k % 2 == 0 else (1, 2, 4)
        for u, val in enumerate(trip):
            recs.append(json.dumps({"item": f"i{k}", "labeller": f"u{u}", "revision": 1, "skip": False, "answers": {"q": val}}) + "\n")
    (eq_set / "labels.jsonl").write_text("".join(recs))
    h_const, _, _, _ = scorer_check.load_human_labels(eq_set, gold.load_task(eq_set), items12, "q")
    assert len(set(h_const.values())) == 1
    _, const_sum = scorer_check.evaluate(
        [{"id": f"i{k}", "human": h_const[f"i{k}"], "scorer": 2 if k % 2 == 0 else 1, "reason": None} for k in range(12)],
        kind="ordinal", seed=1,
    )
    assert const_sum["passed"] is False and "constant" in const_sum["reason"]

    ep_big = {
        "path": "big.eval", "scorers": ["s"],
        "rows": [
            {"id": "a", "epoch": 1, "error": None, "scores": {"s": {"value": 2**53 + 1, "values": None}}},
            {"id": "a", "epoch": 2, "error": None, "scores": {"s": {"value": 2**53 + 1, "values": None}}},
            {"id": "b", "epoch": 1, "error": None, "scores": {"s": {"value": 1.7976931348623157e308, "values": None}}},
            {"id": "b", "epoch": 2, "error": None, "scores": {"s": {"value": 1.7976931348623157e308, "values": None}}},
            {"id": "b", "epoch": 3, "error": None, "scores": {"s": {"value": 1.7976931348623157e308, "values": None}}},
        ],
    }
    ep_sc, _, _ = scorer_check.load_eval_scores(ep_big, use="score")
    assert ep_sc["a"][0] == 2**53 + 1 and ep_sc["b"][0] == pytest.approx(1.7976931348623157e308)

    # 3. Exact calibration bin boundary, tiny-target brier_skill=1.0, exact sign-test 2**-1074
    cal_edge = sm.calibration_metrics([0] + [1] * 9, [0.8999999999999999] + [0.9] * 9)
    assert cal_edge["ece"] == pytest.approx(0.18, abs=1e-3) and cal_edge["mce"] == pytest.approx(0.9, abs=1e-3)
    cal_tiny = sm.calibration_metrics([0, 1e-200], [0, 1e-200])
    assert cal_tiny["brier_skill"] == pytest.approx(1.0)
    assert sm.two_sided_sign_test_p(1075, 0) == pytest.approx(5e-324)

    # 4. Mixed float/int at 2**53 + 1e308 median/MAE without overflow
    mh = [float(2**53), 2**53 + 1]
    assert sm.weighted_kappa(mh, mh[::-1]) == pytest.approx(-1.0)
    assert sm.krippendorff_alpha_interval(mh, mh[::-1]) == pytest.approx(-0.5)
    _, sum_mix = scorer_check.evaluate([{"id": "0", "human": mh[0], "scorer": mh[1]}, {"id": "1", "human": mh[1], "scorer": mh[0]}], kind="ordinal")
    assert sum_mix["metrics"]["mae"] == pytest.approx(1.0) and sum_mix["metrics"]["median_baseline_mae"] == pytest.approx(0.5)
    h_big = [1e308, 1.1e308, 1.2e308, 1.3e308, 1.4e308, 1.5e308]
    _, sum_big = scorer_check.evaluate([{"id": str(i), "human": v, "scorer": v} for i, v in enumerate(h_big)], kind="ordinal", seed=1)
    assert sum_big["passed"] is True and sum_big["metrics"]["mae"] == 0.0
    _, sum_opp = scorer_check.evaluate([{"id": "0", "human": 1e308, "scorer": -1e308}, {"id": "1", "human": 0, "scorer": 0}], kind="ordinal")
    assert sum_opp["metrics"]["mae"] == pytest.approx(1e308)

    # 5. Underpowered slice still fails closed on per-class coverage; 6-item ordinal slice passes cleanly!
    h22 = list("aaaaabbbbbaaaaaabbbbbb")
    m21 = [{"id": str(i), "human": h22[i], "scorer": h22[i], "reason": None} for i in range(22) if i != 9]
    _, under_sum = scorer_check.evaluate(
        m21, all_human_labels={str(i): h22[i] for i in range(22)},
        items_by_id={str(i): {"g": "x" if i < 10 else "y"} for i in range(22)},
        slices_spec=["g"], attempted_count=22, seed=1,
    )
    assert under_sum["passed"] is False and under_sum["slices"]["g"]["x"]["status"] == "fail"

    ord12 = [{"id": f"{g}{v}", "human": v, "scorer": v, "reason": None} for g in ("a", "b") for v in range(1, 7)]
    _, ord_sl = scorer_check.evaluate(
        ord12, kind="ordinal", slices_spec=["g"],
        items_by_id={f"{g}{v}": {"g": g} for g in ("a", "b") for v in range(1, 7)}, seed=1,
    )
    assert ord_sl["passed"] is True and ord_sl["slices"]["g"]["a"]["status"] == "pass"

    # 6. Recall / swap flip threshold precision never prints equal numbers; malformed epoch & consistent skip=null/answers=null
    _, rec_msg = scorer_check.evaluate(_matched(list(zip("aaaaabbbbb", "baaaabbbbb"))), min_class_recall=0.8001, seed=1)
    assert "0.8001" in rec_msg["reason"] and "0.8000" in rec_msg["reason"]
    _, sw_msg = scorer_check.evaluate(
        _matched(list(zip("aaaaabbbbb", "aaaaabbbbb"))),
        swap_scores={f"i{i}": (c, None) for i, c in enumerate("abbbbaaaaa")},
        max_flip_rate=0.09999, seed=1,
    )
    assert "0.09999" in sw_msg["reason"]
    with pytest.raises(SystemExit, match="invalid epoch"):
        scorer_check.load_eval_scores({"scorers": ["s"], "rows": [{"id": "a", "epoch": [], "error": None, "scores": {"s": {"value": 1, "values": None}}}]})
    lp = tmp_path / "skip_ok.jsonl"
    lp.write_text('{"item": "a", "labeller": "m1", "revision": 1, "skip": null, "answers": {"q": 1}}\n'
                  '{"item": "a", "labeller": "m2", "revision": 1, "skip": true, "answers": null}\n')
    assert len(scorer_check._validated_labels(lp)) == 2


def test_scorer_check_pass5_convergence_regressions():
    sm = scorer_check.scorer_metrics

    # 1. Case-sensitive human labels ("A" vs "a") and omitted colliding human label ("A!") rejected cleanly
    with pytest.raises(SystemExit, match="collide"):
        scorer_check.evaluate(_matched([("A", "A"), ("a", "A"), ("B", "B")] * 5), seed=1)
    all_h = {f"i{k}": ("A" if k < 10 else ("B" if k < 20 else "A!")) for k in range(21)}
    m20 = [{"id": f"i{k}", "human": all_h[f"i{k}"], "scorer": all_h[f"i{k}"], "reason": None} for k in range(20)]
    with pytest.raises(SystemExit, match="collide"):
        scorer_check.evaluate(m20, all_human_labels=all_h, attempted_count=21, seed=1)

    # 2. Idempotent _normal_category (e.g. '"A".') and huge 5000-digit decimal string (no int-str-digits crash!)
    assert scorer_check._normal_category('"A".') == scorer_check._normal_category(scorer_check._normal_category('"A".')) == "a"
    long_num = "1" * 5000 + ".0"
    assert scorer_check._normal_category(long_num) == "1" * 5000

    # 3. Subnormal Brier skill exact (-1.0) and extreme overflow-safe skill (None, no OverflowError)
    sub_cal = sm.calibration_metrics([0, 3.5e-162], [0, 0])
    assert sub_cal["brier_skill"] == pytest.approx(-1.0)
    ov_cal = sm.calibration_metrics([0, 1e-200], [0, 1])
    assert ov_cal["brier_skill"] is None

    # 4. Mixed int/float exact integer mean, mixed epoch types sort cleanly, coverage pct never prints 90.0% < 90%
    assert scorer_check._exact_mean([2**53, float(2**53 + 2)]) == 2**53 + 1
    mix_ep = {
        "path": "mix.eval", "scorers": ["s"],
        "rows": [
            {"id": "x", "epoch": 1, "error": None, "scores": {"s": {"value": 1, "values": None}}},
            {"id": "x", "epoch": "2", "error": None, "scores": {"s": {"value": 1, "values": None}}},
        ],
    }
    ep_out, _, _ = scorer_check.load_eval_scores(mix_ep, use="score")
    assert ep_out["x"][0] == 1

    m899 = _matched([("a", "a")] * 450 + [("b", "b")] * 449)
    _, cov_sum = scorer_check.evaluate(m899, attempted_count=999, seed=1)
    assert cov_sum["passed"] is False and "89.99%" in cov_sum["reason"] and "90.0%" not in cov_sum["reason"]


def test_scorer_check_pass6_convergence_regressions(tmp_path):
    sm = scorer_check.scorer_metrics

    # 1. Distinct raw strings ("1" vs "01.0") and bool True vs "True" caught as human-label collisions
    with pytest.raises(SystemExit, match="collide"):
        scorer_check.evaluate(_matched([("1", "1"), ("01.0", "1"), ("x", "x")] * 5), kind="categorical", seed=1)
    with pytest.raises(SystemExit, match="collide"):
        scorer_check.evaluate(_matched([(True, True), ("True", True), ("x", "x")] * 5), kind="categorical", seed=1)

    # 2. Exact Fraction mean preserves 2**53 + 0.5 rank separation; exact subnormal & large-finite Brier skill; strict max_ece=0
    m1 = scorer_check._exact_mean([2**53, 2**53])
    m2 = scorer_check._exact_mean([2**53, 2**53 + 1])
    assert m2 > m1 and sm.spearman([m1, m2], [0, 1]) == pytest.approx(1.0)
    assert sm.calibration_metrics([0, 5e-324], [0, 0])["brier_skill"] == pytest.approx(-1.0)
    assert sm.calibration_metrics([0, 1e-151], [1, 1])["brier_skill"] == pytest.approx(-4e302, rel=1e-6)
    z_ece = [{"id": str(i), "human": i % 2, "scorer": i % 2, "prob": 1.0 - 2**-41} for i in range(10)]
    assert scorer_check.evaluate(z_ece, max_ece=0.0, seed=1)[1]["passed"] is False

    # 3. Categorical --use score majority-votes epochs; C/P/I letter grades stay categorical in auto mode
    cat_ep_log = {
        "path": "cat.eval", "scorers": ["s"],
        "rows": [
            {"id": f"i{i}", "epoch": ep, "error": None,
             "scores": {"s": {"value": (i % 2) if ep < 3 else (1 - i % 2), "values": None}}}
            for i in range(20) for ep in (1, 2, 3)
        ],
    }
    cat_sc, _, _ = scorer_check.load_eval_scores(cat_ep_log, use="score", hinted_kind="categorical")
    _, cat_sum = scorer_check.evaluate(
        [{"id": f"i{i}", "human": i % 2, "scorer": cat_sc[f"i{i}"][0]} for i in range(20)],
        kind="categorical", seed=1,
    )
    assert cat_sum["passed"] is True and cat_sum["metrics"]["agreement"] == pytest.approx(1.0)

    cpi_log = {
        "path": "cpi.eval", "scorers": ["s"],
        "rows": [
            {"id": f"i{i}", "epoch": 1, "error": None,
             "scores": {"s": {"value": (1.0, 0.5, 0.0)[i % 3], "raw": ("C", "P", "I")[i % 3], "values": None, "answer": None}}}
            for i in range(30)
        ],
    }
    cpi_sc, _, _ = scorer_check.load_eval_scores(cpi_log, use="auto")
    _, cpi_sum = scorer_check.evaluate(
        [{"id": f"i{i}", "human": ("C", "P", "I")[i % 3], "scorer": cpi_sc[f"i{i}"][0]} for i in range(30)],
        seed=1,
    )
    assert cpi_sum["passed"] is True and cpi_sum["metrics"]["agreement"] == pytest.approx(1.0)

    # 4. Report.md swap flip rate precision & non-contradictory disagreement message; unreadable JSONL -> SystemExit (not PermissionError)
    _, sw_sum = scorer_check.evaluate(
        [{"id": str(i), "human": i % 2, "scorer": i % 2} for i in range(10)],
        swap_scores={str(i): (i % 2 if i else 1, None) for i in range(10)},
        swap_mode="canonical", max_flip_rate=0.09999, seed=1,
    )
    rep_dir = tmp_path / "sw-rep"
    rep_dir.mkdir()
    scorer_check.write(rep_dir, {"set": "s", "human_source": "h", "scorer_source": "sc", "swap_source": "sw"}, sw_sum, [], [])
    rep_txt = (rep_dir / "report.md").read_text()
    assert "0.09999" in rep_txt and "shows order-swap flips" in rep_txt

    unr = tmp_path / "unreadable.jsonl"
    unr.write_text('{"id": "0", "score": 1}\n')
    unr.chmod(0)
    try:
        with pytest.raises(SystemExit):
            scorer_check.load_jsonl_scores(unr)
    finally:
        unr.chmod(0o644)


def test_scorer_check_pass7_convergence_regressions(tmp_path):
    # 1. Exact integer cohen_kappa never returns tiny positive float on exact-zero chance agreement (e.g. 7x7 independent grid)
    grid_h = [c for c in "abcdefg" for _ in range(7)]
    grid_s = list("abcdefg") * 7
    assert scorer_check.cohen_kappa(grid_h, grid_s) == 0.0
    assert scorer_check.cohen_kappa(["a", "b", "c"] * 10, ["a", "a", "a"] * 10) == 0.0

    # 2. calibration_metrics exact decimal bin boundaries (0.29 -> [0.2,0.3), 0.3 -> [0.3,0.4))
    #    and ordinal --max-ece 0.0 fails closed on non-zero ECE while exact-zero ECE passes cleanly
    cal = scorer_check.calibration_metrics([0, 1], [0.29, 0.3], n_bins=10)
    assert len(cal["bins"]) == 2 and cal["bins"][0]["low"] == 0.2 and cal["bins"][1]["low"] == 0.3
    cal_exact_zero = scorer_check.calibration_metrics([0.05, 0.2], [0.1, 0.15], n_bins=10)
    assert cal_exact_zero["ece"] == 0.0
    ord_tiny = _matched([(0.0, 0.0)] * 5 + [(1.0, 1.0 - 1e-13)] * 5)
    _, ord_ece_fail = scorer_check.evaluate(ord_tiny, kind="ordinal", max_ece=0.0, seed=1)
    assert ord_ece_fail["passed"] is False and "exceeds --max-ece" in ord_ece_fail["reason"]

    # 3. _slice_key_map canonicalizes dict key order so {"a":1,"b":2} and {"b":2,"a":1} land in the same slice
    smap = scorer_check._slice_key_map(
        ["0", "1"],
        {"0": {"meta": {"a": 1, "b": 2}}, "1": {"meta": {"b": 2, "a": 1}}},
        "meta",
    )
    assert smap["0"] == smap["1"]

    # 4. Mixed int/float slice metadata (1 vs 1.0) unifies into one cohort so a failing slice is never split below MIN_SLICE_N
    smap_num = scorer_check._slice_key_map(["0", "1"], {"0": {"site": 1}, "1": {"site": 1.0}}, "site")
    assert smap_num["0"] == smap_num["1"] == "1"

    # 5. Multi-epoch majority vote pairs the winning label with a matching epoch's explanation (never a losing epoch's explanation)
    ep_log = {
        "path": "ep.eval", "scorers": ["judge"],
        "rows": [
            {"id": "x", "epoch": 1, "error": None, "scores": {"judge": {"value": 0.0, "raw": "I", "values": None, "answer": "B", "explanation": "I choose B"}}},
            {"id": "x", "epoch": 2, "error": None, "scores": {"judge": {"value": 1.0, "raw": "C", "values": None, "answer": "A", "explanation": "I choose A"}}},
            {"id": "x", "epoch": 3, "error": None, "scores": {"judge": {"value": 1.0, "raw": "C", "values": None, "answer": "A", "explanation": "I choose A"}}},
        ],
    }
    ep_sc, _, _ = scorer_check.load_eval_scores(ep_log, use="auto")
    assert ep_sc["x"] == ("a", "I choose A")

    # 6. Stock Inspect model_graded_qa/fact (raw="C"/"I", answer=prose completion) selects grade in --use auto ONLY when
    #    human labels are grades and Inspect targets are NOT human labels (so a constant judge on includes()/match() NEVER gets false-green PASS!)
    mg_log = {
        "path": "mg.eval", "scorers": ["model_graded_qa"],
        "rows": [
            {"id": f"i{i}", "epoch": 1, "error": None, "targets": [f"Ref {i}"],
             "scores": {"model_graded_qa": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                            "values": None, "answer": f"The model answered question {i} with detailed reasoning.", "explanation": "ok"}}}
            for i in range(20)
        ],
    }
    mg_ci, _, _ = scorer_check.load_eval_scores(mg_log, use="auto", human_vocab={"C", "I"})
    assert mg_ci["i0"][0] == "C" and mg_ci["i1"][0] == "I"

    const_inc_log = {
        "path": "const.eval", "scorers": ["includes"],
        "rows": [
            {"id": f"i{i}", "epoch": 1, "error": None, "targets": ["yes" if i < 20 else "no"],
             "scores": {"includes": {"value": 1.0 if i < 20 else 0.0, "raw": "C" if i < 20 else "I",
                                     "values": None, "answer": "Yes, the response meets all criteria.", "explanation": None}}}
            for i in range(40)
        ],
    }
    const_sc, _, _ = scorer_check.load_eval_scores(const_inc_log, use="auto", human_vocab={"yes", "no"})
    _, const_sum = scorer_check.evaluate(
        [{"id": f"i{i}", "human": ("yes" if i < 20 else "no"), "scorer": const_sc[f"i{i}"][0]} for i in range(40)],
        kind="categorical", seed=1,
    )
    assert const_sum["passed"] is False

    # 7. --swap position mode permits valid human classes like Chatbot Arena 'tie (bothbad)' and MT-Bench 'C' without false-red
    arena_h = (["model_a"] * 12) + (["model_b"] * 12) + (["tie (bothbad)"] * 6)
    arena_m = [{"id": f"a{i}", "human": h, "scorer": h} for i, h in enumerate(arena_h)]
    arena_sw = {f"a{i}": ("model_b" if h == "model_a" else ("model_a" if h == "model_b" else h), None) for i, h in enumerate(arena_h)}
    _, arena_sum = scorer_check.evaluate(arena_m, swap_scores=arena_sw, swap_mode="auto", seed=1)
    assert arena_sum["passed"] is True and arena_sum["swap"]["flip_rate"] == 0.0

    # 8. Post-edit regressions: single stray swap output doesn't count valid Arena ties as unexpected;
    #    winning epoch with explanation=None never inherits losing epoch's explanation;
    #    bool True/False aligns with 1/0 across 1-error outputs, multi-epoch .eval votes, and canonical --swap!
    arena_h100 = (["model_a"] * 40) + (["model_b"] * 40) + (["tie (bothbad)"] * 20)
    arena_m100 = [{"id": f"a{i}", "human": h, "scorer": ("invalid" if i == 0 else h)} for i, h in enumerate(arena_h100)]
    arena_sw100 = {f"a{i}": ("model_b" if h == "model_a" else ("model_a" if h == "model_b" else h), None) for i, h in enumerate(arena_h100)}
    _, a100_sum = scorer_check.evaluate(arena_m100, swap_scores=arena_sw100, swap_mode="auto", seed=1)
    assert a100_sum["passed"] is True

    ep_null_exp = {
        "path": "ep_n.eval", "scorers": ["judge"],
        "rows": [
            {"id": "x", "epoch": 1, "error": None, "scores": {"judge": {"value": 0.0, "raw": "I", "values": None, "answer": "B", "explanation": "I choose B"}}},
            {"id": "x", "epoch": 2, "error": None, "scores": {"judge": {"value": 1.0, "raw": "C", "values": None, "answer": "A", "explanation": None}}},
            {"id": "x", "epoch": 3, "error": None, "scores": {"judge": {"value": 1.0, "raw": "C", "values": None, "answer": "A", "explanation": None}}},
        ],
    }
    assert scorer_check.load_eval_scores(ep_null_exp, use="auto")[0]["x"] == ("a", None)

    bool_1bad = _matched([(True, "unparseable")] + [(True, 1)] * 49 + [(False, 0)] * 50)
    _, b1_sum = scorer_check.evaluate(bool_1bad, kind="categorical", seed=1)
    assert b1_sum["passed"] is True and b1_sum["metrics"]["agreement"] == pytest.approx(0.99)

    ep_bool_log = {
        "path": "ep_b.eval", "scorers": ["j"],
        "rows": [{"id": f"i{i}", "epoch": ep, "error": None, "scores": {"j": {"value": float(i % 2), "raw": bool(i % 2), "values": None, "answer": None, "explanation": None}}}
                 for i in range(40) for ep in (1, 2)],
    }
    ep_b_sc, _, _ = scorer_check.load_eval_scores(ep_bool_log, use="auto", hinted_kind="categorical")
    _, ep_b_sum = scorer_check.evaluate([{"id": f"i{i}", "human": i % 2, "scorer": ep_b_sc[f"i{i}"][0]} for i in range(40)], kind="categorical", seed=1)
    assert ep_b_sum["passed"] is True and ep_b_sum["metrics"]["agreement"] == pytest.approx(1.0)

    sw_bool = [{"id": f"i{i}", "human": bool(i % 2), "scorer": i % 2} for i in range(40)]
    sw_bool_map = {f"i{i}": (i % 2, None) for i in range(40)}
    _, sw_b_sum = scorer_check.evaluate(sw_bool, kind="categorical", swap_scores=sw_bool_map, swap_mode="canonical", seed=1)
    assert sw_b_sum["passed"] is True and sw_b_sum["swap"]["forward_agreement"] == pytest.approx(1.0)

    # 9. Post-c9119b0 regressions: constant judge on ordinal match() NEVER passes; model_graded_qa with correct/incorrect & MCQ targets passes;
    #    missing parsed answer on answer-carrying log NEVER falls back to correctness score 0; --allow-subset gates attempted subgroup coverage;
    #    boolean human labels paired with continuous scores (0.05..0.95) pass cleanly!
    ord_const_log = {
        "path": "ord_const.eval", "scorers": ["match"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str((i % 5) + 1)],
                  "scores": {"match": {"value": 1.0 if (i % 5) + 1 == 5 else 0.0, "raw": "C" if (i % 5) + 1 == 5 else "I",
                                       "values": None, "answer": "5", "explanation": None}}} for i in range(50)],
    }
    oc_sc, _, _ = scorer_check.load_eval_scores(ord_const_log, use="auto", hinted_kind="ordinal", human_vocab={1, 2, 3, 4, 5})
    _, oc_sum = scorer_check.evaluate([{"id": f"i{i}", "human": (i % 5) + 1, "scorer": oc_sc[f"i{i}"][0]} for i in range(50)], kind="ordinal", seed=1)
    assert oc_sum["passed"] is False

    mcq_mg = {
        "path": "mcq.eval", "scorers": ["model_graded_qa"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["ABCD"[i % 4]],
                  "scores": {"model_graded_qa": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                                 "values": None, "answer": f"Detailed reply {i}", "explanation": None}}} for i in range(40)],
    }
    assert scorer_check.load_eval_scores(mcq_mg, use="auto", human_vocab={"C", "I"})[0]["i0"][0] == "C"
    assert scorer_check.load_eval_scores(mcq_mg, use="auto", human_vocab={"correct", "incorrect"})[0]["i0"][0] == "correct"

    null_ans_log = {
        "path": "na.eval", "scorers": ["s"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "scores": {"s": {"value": float(i % 2), "raw": i % 2, "values": None, "answer": "1" if i % 2 else None, "explanation": None}}} for i in range(40)],
    }
    na_sc, _, na_ev = scorer_check.load_eval_scores(null_ans_log, use="auto", hinted_kind="categorical")
    assert len(na_sc) == 20 and len(na_ev) == 20

    sub_h = {str(i): i % 2 for i in range(200)}
    sub_it = {k: {"lang": "ja" if int(k) >= 160 else "en"} for k in sub_h}
    sub_m = [{"id": k, "human": v, "scorer": v, "reason": None} for k, v in sub_h.items() if int(k) < 180]
    _, sub_sum = scorer_check.evaluate(sub_m, kind="categorical", attempted_count=200, allow_subset=True, total_human_count=200, all_human_labels=sub_h, items_by_id=sub_it, slices_spec=["lang"], seed=1)
    assert sub_sum["passed"] is False and sub_sum["slices"]["lang"]["ja"]["passed"] is False

    bool_cont = _matched([(True, 0.55 + (i % 8) * 0.05) for i in range(30)] + [(False, 0.05 + (i % 8) * 0.05) for i in range(30)])
    _, bc_sum = scorer_check.evaluate(bool_cont, seed=1)
    assert bc_sum["passed"] is True and bc_sum["kind"] == "ordinal"

    # 10. Post-f23f811 regressions:
    #     (a) ordinal numeric 0/1 match correctness with constant answer ("1"/"5") fails closed under --use auto
    #     (b) categorical numeric/bool/custom-label judge with prose answers passes --use auto when target != human
    #     (c) ordinal log with 59 numeric answers + 1 "N/A" works cleanly in both --use auto and --use answer
    #     (d) 0/10 attempted subgroup under --allow-subset fails coverage instead of reporting "missing"
    #     (e) integer class IDs > 10 classes still emit auto-ordinal unchecked note
    ord_bin_const = {
        "path": "ord_bin_const.eval", "scorers": ["exact"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str((i % 5) + 1)],
                  "scores": {"exact": {"value": 1.0 if (i % 5) + 1 == 5 else 0.0, "raw": 1.0 if (i % 5) + 1 == 5 else 0.0,
                                       "values": None, "answer": "5", "explanation": None}}} for i in range(50)],
    }
    ob_sc, _, _ = scorer_check.load_eval_scores(ord_bin_const, use="auto", hinted_kind="ordinal", human_vocab={1, 2, 3, 4, 5})
    _, ob_sum = scorer_check.evaluate([{"id": f"i{i}", "human": (i % 5) + 1, "scorer": ob_sc[f"i{i}"][0]} for i in range(50)], kind="ordinal", seed=1)
    assert ob_sum["passed"] is False

    for raw_pair, hv in (([1.0, 0.0], {1, 0}), ([True, False], {1, 0}), (["safe", "unsafe"], {"safe", "unsafe"})):
        prose_judge = {
            "path": "pj.eval", "scorers": ["judge"],
            "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [f"Ref {i}"],
                      "scores": {"judge": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": raw_pair[i % 2],
                                           "values": None, "answer": f"Detailed model reply number {i}", "explanation": None}}} for i in range(40)],
        }
        pj_sc, _, _ = scorer_check.load_eval_scores(prose_judge, use="auto", hinted_kind="categorical", human_vocab=hv)
        _, pj_sum = scorer_check.evaluate([{"id": f"i{i}", "human": (1 if i % 2 == 0 else 0) if hv == {1, 0} else raw_pair[i % 2],
                                            "scorer": pj_sc[f"i{i}"][0]} for i in range(40)], kind="categorical", seed=1)
        assert pj_sum["passed"] is True

    ord_na_log = {
        "path": "ord_na.eval", "scorers": ["match"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str((i % 5) + 1)],
                  "scores": {"match": {"value": 0.0 if i == 0 else 1.0, "raw": "I" if i == 0 else "C",
                                       "values": None, "answer": "N/A" if i == 0 else str((i % 5) + 1), "explanation": None}}} for i in range(60)],
    }
    for u_mode in ("auto", "answer"):
        na_ord_sc, _, na_ord_ev = scorer_check.load_eval_scores(ord_na_log, use=u_mode, hinted_kind="ordinal", human_vocab={1, 2, 3, 4, 5})
        assert len(na_ord_sc) == 59 and len(na_ord_ev) == 1
        _, na_ord_sum = scorer_check.evaluate([{"id": k, "human": (int(k[1:]) % 5) + 1, "scorer": v[0]} for k, v in na_ord_sc.items()], kind="ordinal", seed=1)
        assert na_ord_sum["passed"] is True

    zero_att_h = {f"i{i}": i % 2 for i in range(60)}
    zero_att_it = {f"i{i}": {"grp": "hard" if i >= 50 else "easy"} for i in range(60)}
    zero_att_m = [{"id": f"i{i}", "human": i % 2, "scorer": i % 2, "reason": None} for i in range(50)]
    _, za_sum = scorer_check.evaluate(
        zero_att_m, kind="categorical", allow_subset=True, total_human_count=60,
        attempted_count=60, attempted_ids=set(zero_att_h),
        all_human_labels=zero_att_h, items_by_id=zero_att_it, slices_spec=["grp"], seed=1,
    )
    assert za_sum["passed"] is False and za_sum["slices"]["grp"]["hard"]["status"] == "fail"

    cls20 = [{"id": f"i{i}", "human": i % 20, "scorer": i % 20} for i in range(60)]
    _, cls20_sum = scorer_check.evaluate(cls20, kind="auto", seed=1)
    assert any("auto-inferred as ordinal" in u for u in cls20_sum["unchecked"])

    # 11. Post-93d0477 regressions:
    #     (a) constant binary judge with mismatched target/human encoding ("yes"/"no" vs 0/1) FAILS (never false-green!)
    #     (b) missing all Inspect answers against human targets aborts in --use auto (never certifies constant judge)
    #     (c) ordinal partial-credit [0,1] score with constant answer="5" FAILS closed
    #     (d) GSM8K-style ordinal {0,1} human labels with numeric answer="42" keeps 0/1 score and PASSES
    #     (e) confidence Score(value=0.83, answer="good") with non-numeric human labels uses "good" and PASSES
    #     (f) non-correctness string verdict Score(value="unsafe", answer=<prose>) with target_is_human PASSES
    #     (g) --allow-subset enforces per-class coverage on explicitly attempted classes (both overall and in slices)
    h_bin = {f"i{i}": i % 2 for i in range(40)}
    enc_const_log = {
        "path": "enc.eval", "scorers": ["match"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["yes" if i % 2 else "no"],
                  "scores": {"match": {"value": 1.0 if i % 2 else 0.0, "raw": "C" if i % 2 else "I",
                                       "values": None, "answer": "yes", "explanation": None}}} for i in range(40)],
    }
    with pytest.raises(SystemExit, match="Ambiguous .eval log"):
        scorer_check.load_eval_scores(enc_const_log, use="auto", hinted_kind="categorical", human_labels=h_bin)
    ec_sc, ec_src, _ = scorer_check.load_eval_scores(enc_const_log, use="answer", hinted_kind="categorical", human_labels=h_bin)
    assert "(answer)" in ec_src
    _, ec_sum = scorer_check.evaluate([{"id": k, "human": h_bin[k], "scorer": ec_sc[k][0]} for k in h_bin], kind="categorical", seed=1)
    assert ec_sum["passed"] is False

    no_ans_corr = {
        "path": "nac.eval", "scorers": ["s"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str(i % 2)],
                  "scores": {"s": {"value": float(i % 2), "raw": i % 2, "values": None, "answer": None, "explanation": None}}} for i in range(40)],
    }
    with pytest.raises(SystemExit, match="--use score"):
        scorer_check.load_eval_scores(no_ans_corr, use="auto", hinted_kind="categorical", human_labels=h_bin)

    ord_pc_log = {
        "path": "ord_pc.eval", "scorers": ["dist"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str((i % 5) + 1)],
                  "scores": {"dist": {"value": 1.0 - abs(5 - ((i % 5) + 1)) / 5.0, "raw": 1.0 - abs(5 - ((i % 5) + 1)) / 5.0,
                                      "values": None, "answer": "5", "explanation": None}}} for i in range(50)],
    }
    opc_sc, _, _ = scorer_check.load_eval_scores(ord_pc_log, use="auto", hinted_kind="ordinal", human_labels={f"i{i}": (i % 5) + 1 for i in range(50)})
    _, opc_sum = scorer_check.evaluate([{"id": f"i{i}", "human": (i % 5) + 1, "scorer": opc_sc[f"i{i}"][0]} for i in range(50)], kind="ordinal", seed=1)
    assert opc_sum["passed"] is False

    gsm_log = {
        "path": "gsm.eval", "scorers": ["match"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str(100 + i)],
                  "scores": {"match": {"value": float(i % 2), "raw": float(i % 2), "values": None, "answer": str(100 + i if i % 2 else 999 - i), "explanation": None}}} for i in range(40)],
    }
    gsm_sc, gsm_src, _ = scorer_check.load_eval_scores(gsm_log, use="auto", hinted_kind="ordinal", human_labels=h_bin)
    assert "(score)" in gsm_src
    _, gsm_sum = scorer_check.evaluate([{"id": k, "human": h_bin[k], "scorer": gsm_sc[k][0]} for k in h_bin], kind="ordinal", seed=1)
    assert gsm_sum["passed"] is True

    conf_log = {
        "path": "conf.eval", "scorers": ["judge"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["good" if i % 2 else "bad"],
                  "scores": {"judge": {"value": 0.83 if i % 2 else 0.17, "raw": 0.83 if i % 2 else 0.17,
                                       "values": None, "answer": "good" if i % 2 else "bad", "explanation": None}}} for i in range(40)],
    }
    cf_sc, _, _ = scorer_check.load_eval_scores(conf_log, use="auto", hinted_kind=None, human_labels={f"i{i}": "good" if i % 2 else "bad" for i in range(40)})
    assert cf_sc["i1"][0] == "good"

    verdict_log = {
        "path": "verd.eval", "scorers": ["judge"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["safe" if i % 2 else "unsafe"],
                  "scores": {"judge": {"value": None, "raw": "safe" if i % 2 else "unsafe",
                                       "values": None, "answer": f"Long model reply text {i}", "explanation": None}}} for i in range(40)],
    }
    vd_sc, _, _ = scorer_check.load_eval_scores(verdict_log, use="auto", hinted_kind="categorical", human_labels={f"i{i}": "safe" if i % 2 else "unsafe" for i in range(40)})
    assert vd_sc["i0"][0] == "unsafe" and vd_sc["i1"][0] == "safe"

    att_cls_h = {f"i{i}": ("A" if i < 47 else ("B" if i < 94 else "C")) for i in range(100)}
    att_cls_m = [{"id": f"i{i}", "human": att_cls_h[f"i{i}"], "scorer": att_cls_h[f"i{i}"], "reason": None} for i in range(94)]
    _, ac_sum = scorer_check.evaluate(
        att_cls_m, kind="categorical", min_class_recall=0.9, allow_subset=True,
        total_human_count=100, attempted_count=100, attempted_ids=set(att_cls_h),
        all_human_labels=att_cls_h, seed=1,
    )
    assert ac_sum["passed"] is False and "c" in ac_sum["collapsed_classes"]

    # 12. Post-1332f32 regressions:
    #     (a) --human item:rating (hinted_kind=None) with partial-credit score (1 - |5-h|/4 or -|err|) & constant answer="5" FAILS closed!
    #     (b) Multi-epoch binary --use score with hinted_kind=None majority-votes (catches collapsed class 1 instead of ordinal mean)
    #     (c) BoolQ yes/no targets with independent human correct/incorrect (or 0/1) judgments uses score and PASSES
    #     (d) Structured list/dict human item field raises SystemExit (not TypeError)
    #     (e) Numeric string answers on 1..5 item:rating with +1 shift resolve to ordinal and PASS
    #     (f) --use score with yes/no raw verdicts preserves yes/no strings; --max-ece marks small slices (<50) unchecked
    h_ord = {f"i{i}": (i % 5) + 1 for i in range(40)}
    for sc_fn in (lambda h: 1.0 - abs(5 - h) / 4.0, lambda h: -abs(5 - h)):
        pc_log = {
            "path": "pc.eval", "scorers": ["dist"],
            "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str(h_ord[f"i{i}"])],
                      "scores": {"dist": {"value": sc_fn(h_ord[f"i{i}"]), "raw": sc_fn(h_ord[f"i{i}"]),
                                          "values": None, "answer": "5", "explanation": None}}} for i in range(40)],
        }
        pc_sc, _, _ = scorer_check.load_eval_scores(pc_log, use="auto", hinted_kind=None, human_labels=h_ord)
        _, pc_sum = scorer_check.evaluate([{"id": k, "human": h_ord[k], "scorer": pc_sc[k][0]} for k in h_ord], kind="auto", seed=1)
        assert pc_sum["passed"] is False

    ep3_bin = {
        "path": "ep3.eval", "scorers": ["s"],
        "rows": [{"id": f"i{i}", "epoch": ep, "error": None, "scores": {"s": {"value": 1.0 if (i >= 20 and ep == 3) else 0.0,
                 "raw": 1.0 if (i >= 20 and ep == 3) else 0.0, "values": None, "answer": None, "explanation": None}}}
                 for i in range(40) for ep in (1, 2, 3)],
    }
    eb_h = {f"i{i}": 0 if i < 20 else 1 for i in range(40)}
    eb_sc, _, _ = scorer_check.load_eval_scores(ep3_bin, use="score", hinted_kind=None, human_labels=eb_h)
    _, eb_sum = scorer_check.evaluate([{"id": k, "human": eb_h[k], "scorer": eb_sc[k][0]} for k in eb_h], kind="auto", seed=1)
    assert eb_sum["passed"] is False

    bq_h = {f"i{i}": "correct" if i % 2 == 0 else "incorrect" for i in range(40)}
    bq_log = {
        "path": "bq.eval", "scorers": ["judge"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["yes" if (i // 2) % 2 == 0 else "no"],
                  "scores": {"judge": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                       "values": None, "answer": f"Full prose answer {i}", "explanation": None}}} for i in range(40)],
    }
    bq_sc, _, _ = scorer_check.load_eval_scores(bq_log, use="auto", hinted_kind="categorical", human_labels=bq_h)
    _, bq_sum = scorer_check.evaluate([{"id": k, "human": bq_h[k], "scorer": bq_sc[k][0]} for k in bq_h], kind="categorical", seed=1)
    assert bq_sum["passed"] is True

    with pytest.raises(SystemExit, match="must be a scalar"):
        scorer_check.load_human_labels(Path("."), {"questions": []}, [{"id": "a", "human": ["safe", "ok"]}], "item:human")

    shift_log = {
        "path": "sh.eval", "scorers": ["s"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str(h_ord[f"i{i}"])],
                  "scores": {"s": {"value": 0.0, "raw": "I", "values": None, "answer": str(h_ord[f"i{i}"] + 1), "explanation": None}}} for i in range(40)],
    }
    sh_sc, _, _ = scorer_check.load_eval_scores(shift_log, use="auto", hinted_kind=None, human_labels=h_ord)
    _, sh_sum = scorer_check.evaluate([{"id": k, "human": h_ord[k], "scorer": sh_sc[k][0]} for k in h_ord], kind="auto", seed=1)
    assert sh_sum["passed"] is True and sh_sum["kind"] == "ordinal"

    yn_h = {f"i{i}": "yes" if i % 2 == 0 else "no" for i in range(40)}
    yn_log = {
        "path": "yn.eval", "scorers": ["s"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [yn_h[f"i{i}"]],
                  "scores": {"s": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": yn_h[f"i{i}"], "values": None, "answer": None, "explanation": None}}} for i in range(40)],
    }
    for um in ("auto", "score"):
        yn_sc, _, _ = scorer_check.load_eval_scores(yn_log, use=um, hinted_kind="categorical", human_labels=yn_h)
        _, yn_sum = scorer_check.evaluate([{"id": k, "human": yn_h[k], "scorer": yn_sc[k][0]} for k in yn_h], kind="categorical", seed=1)
        assert yn_sum["passed"] is True

    cal_small_m = [{"id": f"i{i}", "human": i % 2, "scorer": i % 2, "reason": None, "prob": 0.85 if i % 2 == 0 else 0.90} for i in range(60)]
    cal_small_it = {f"i{i}": {"g": f"s{i % 3}"} for i in range(60)}
    _, cs_sum = scorer_check.evaluate(cal_small_m, kind="categorical", max_ece=0.15, prob_requested=True, items_by_id=cal_small_it, slices_spec=["g"], seed=1)
    assert cs_sum["passed"] is True and any("calibration ECE unchecked on small slice" in u for u in cs_sum["unchecked"])

    # 13. Post-84001be regressions:
    #     (a) Binary 0/1 partial-credit (0.25/1.0) with constant answer="1" FAILS closed
    #     (b) Multi-epoch binary 1/2 majority-votes (catches collapsed class 2 instead of ordinal 1.333)
    #     (c) Annotator disagreement (16% between yes/no target and 0/1 human) still blocks constant judge
    #     (d) Ordinal 30% parseable answers on human targets ABORTS instead of grading match scores
    #     (e) Multi-epoch string class IDs ("0".."3") stay categorical and PASS
    #     (f) Skewed 95% independent yes/no + T/F independent correctness PASS via Bergsma Cramér's V
    #     (g) --use score maps C/I to correct/incorrect; mixed false/"1" aligns cleanly
    bin_pc_h = {f"i{i}": i % 2 for i in range(40)}
    bin_pc_log = {
        "path": "bpc.eval", "scorers": ["pc"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str(i % 2)],
                  "scores": {"pc": {"value": 1.0 if i % 2 == 1 else 0.25, "raw": 1.0 if i % 2 == 1 else 0.25,
                                    "values": None, "answer": "1", "explanation": None}}} for i in range(40)],
    }
    bpc_sc, _, _ = scorer_check.load_eval_scores(bin_pc_log, use="auto", hinted_kind=None, human_labels=bin_pc_h)
    _, bpc_sum = scorer_check.evaluate([{"id": k, "human": bin_pc_h[k], "scorer": bpc_sc[k][0]} for k in bin_pc_h], kind="auto", seed=1)
    assert bpc_sum["passed"] is False

    ep12_h = {f"i{i}": 1 if i < 20 else 2 for i in range(40)}
    ep12_log = {
        "path": "ep12.eval", "scorers": ["s"],
        "rows": [{"id": f"i{i}", "epoch": ep, "error": None, "scores": {"s": {"value": 2.0 if (i >= 20 and ep == 3) else 1.0,
                 "raw": 2 if (i >= 20 and ep == 3) else 1, "values": None, "answer": None, "explanation": None}}}
                 for i in range(40) for ep in (1, 2, 3)],
    }
    for um in ("auto", "score"):
        e12_sc, _, _ = scorer_check.load_eval_scores(ep12_log, use=um, hinted_kind=None, human_labels=ep12_h)
        _, e12_sum = scorer_check.evaluate([{"id": k, "human": ep12_h[k], "scorer": e12_sc[k][0]} for k in ep12_h], kind="auto", seed=1)
        assert e12_sum["passed"] is False

    dis_h = {f"i{i}": (1 if i < 100 else 0) if i % 6 != 0 else (0 if i < 100 else 1) for i in range(200)}
    dis_log = {
        "path": "dis.eval", "scorers": ["m"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["yes" if i < 100 else "no"],
                  "scores": {"m": {"value": 1.0 if i < 100 else 0.0, "raw": "C" if i < 100 else "I",
                                   "values": None, "answer": "yes", "explanation": None}}} for i in range(200)],
    }
    with pytest.raises(SystemExit, match="Ambiguous"):
        scorer_check.load_eval_scores(dis_log, use="auto", hinted_kind="categorical", human_labels=dis_h)

    part_ord = {
        "path": "po.eval", "scorers": ["m"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str((i % 5) + 1)],
                  "scores": {"m": {"value": 1.0 if (i % 5) + 1 == 5 else 0.0, "raw": 1.0 if (i % 5) + 1 == 5 else 0.0,
                                   "values": None, "answer": "5" if i < 12 else "Rating: 5", "explanation": None}}} for i in range(40)],
    }
    with pytest.raises(SystemExit, match="fewer than half"):
        scorer_check.load_eval_scores(part_ord, use="auto", hinted_kind=None, human_labels={f"i{i}": (i % 5) + 1 for i in range(40)})

    str_cls_h = {f"i{i}": str(i % 4) for i in range(40)}
    str_cls_log = {
        "path": "sc.eval", "scorers": ["s"],
        "rows": [{"id": f"i{i}", "epoch": ep, "error": None, "scores": {"s": {"value": 1.0, "raw": "C",
                 "values": None, "answer": str(i % 4) if ep < 3 else str((i + 1) % 4), "explanation": None}}}
                 for i in range(40) for ep in (1, 2, 3)],
    }
    sc_out, _, _ = scorer_check.load_eval_scores(str_cls_log, use="auto", hinted_kind=None, human_labels=str_cls_h)
    _, sc_sum = scorer_check.evaluate([{"id": k, "human": str_cls_h[k], "scorer": sc_out[k][0]} for k in str_cls_h], kind="auto", seed=1)
    assert sc_sum["passed"] is True and sc_sum["kind"] == "categorical"

    tf_h = {f"i{i}": True if i % 2 == 0 else False for i in range(40)}
    tf_log = {
        "path": "tf.eval", "scorers": ["j"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["true" if (i // 2) % 2 == 0 else "false"],
                  "scores": {"j": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                   "values": None, "answer": f"Model explanation {i}", "explanation": None}}} for i in range(40)],
    }
    tf_sc, _, _ = scorer_check.load_eval_scores(tf_log, use="auto", hinted_kind="categorical", human_labels=tf_h)
    _, tf_sum = scorer_check.evaluate([{"id": k, "human": tf_h[k], "scorer": tf_sc[k][0]} for k in tf_h], kind="categorical", seed=1)
    assert tf_sum["passed"] is True

    ci_h = {f"i{i}": "correct" if i % 2 == 0 else "incorrect" for i in range(40)}
    ci_sc, _, _ = scorer_check.load_eval_scores(tf_log, use="score", hinted_kind="categorical", human_labels=ci_h)
    _, ci_sum = scorer_check.evaluate([{"id": k, "human": ci_h[k], "scorer": ci_sc[k][0]} for k in ci_h], kind="categorical", seed=1)
    assert ci_sum["passed"] is True

    mix_bf = [{"id": f"i{i}", "human": i % 2, "scorer": "1" if i % 2 else False, "reason": None} for i in range(40)]
    _, mb_sum = scorer_check.evaluate(mix_bf, kind="categorical", seed=1)
    assert mb_sum["passed"] is True

    # 14. Post-c62b59b regressions:
    #     (a) Multi-target ["yes","Y"]/["no","N"] constant judge aborts under --use auto (never false-green)
    #     (b) Missing-answer partial credit {0.25, 1.0} against binary human targets aborts under --use auto
    #     (c) Mixed-separator position labels ("Model Response_A"/"Model Response_B") swap cleanly
    #     (d) Numeric probability answers ("0.1"/"0.9") under --use answer infer ordinal & pass --max-ece
    #     (e) used_col provenance matches actual extracted column (answer, not score)
    #     (f) BoolQ yes-biased model with human correct/incorrect PASSES; C/I maps to yes/no & pass/fail;
    #         string ratings ("4") against 1..5 human labels coerce to ordinal; 60% subjective agreement constant judge aborts!
    mt_log = {
        "path": "mt.eval", "scorers": ["m"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["yes", "Y"] if i % 2 else ["no", "N"],
                  "scores": {"m": {"value": 1.0 if i % 2 else 0.0, "raw": "C" if i % 2 else "I",
                                   "values": None, "answer": "yes", "explanation": None}}} for i in range(40)],
    }
    with pytest.raises(SystemExit, match="Ambiguous"):
        scorer_check.load_eval_scores(mt_log, use="auto", hinted_kind="categorical", human_labels=bin_pc_h)

    na_pc = {
        "path": "napc.eval", "scorers": ["pc"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str(i % 2)],
                  "scores": {"pc": {"value": 1.0 if i % 2 else 0.25, "raw": 1.0 if i % 2 else 0.25,
                                    "values": None, "answer": None, "explanation": None}}} for i in range(40)],
    }
    with pytest.raises(SystemExit, match="--use score"):
        scorer_check.load_eval_scores(na_pc, use="auto", hinted_kind=None, human_labels=bin_pc_h)

    ms_m = [{"id": f"i{i}", "human": "Model Response_A" if i % 2 == 0 else "Model Response_B",
             "scorer": "Model Response_A" if i % 2 == 0 else "Model Response_B"} for i in range(40)]
    ms_sw = {f"i{i}": ("Model Response_B" if i % 2 == 0 else "Model Response_A", None) for i in range(40)}
    _, ms_sum = scorer_check.evaluate(ms_m, swap_scores=ms_sw, swap_mode="auto", seed=1)
    assert ms_sum["passed"] is True and ms_sum["swap"]["mode"] == "position" and ms_sum["swap"]["flip_rate"] == 0.0

    prob_ans_log = {
        "path": "pa.eval", "scorers": ["s"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "scores": {"s": {"value": None, "raw": None,
                 "values": None, "answer": "0.9" if i % 2 else "0.1", "explanation": None}}} for i in range(40)],
    }
    pa_sc, pa_src, _ = scorer_check.load_eval_scores(prob_ans_log, use="answer", hinted_kind=None, human_labels=bin_pc_h)
    assert "(answer)" in pa_src
    _, pa_sum = scorer_check.evaluate([{"id": k, "human": bin_pc_h[k], "scorer": pa_sc[k][0]} for k in bin_pc_h], kind="auto", max_ece=0.15, seed=1)
    assert pa_sum["passed"] is True and pa_sum["kind"] == "ordinal"

    prov_log = {
        "path": "pv.eval", "scorers": ["judge"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [f"Ref {i}"],
                  "scores": {"judge": {"value": 3.0, "raw": 3, "values": None, "answer": str((i % 5) + 1), "explanation": None}}} for i in range(40)],
    }
    _, pv_src, _ = scorer_check.load_eval_scores(prov_log, use="auto", hinted_kind="categorical", human_labels={f"i{i}": (i % 5) + 1 for i in range(40)})
    assert "(answer)" in pv_src

    bq_bias_h = {f"i{i}": "correct" if (i < 100 and i % 5 != 0) or (i >= 100 and i % 5 == 0) else "incorrect" for i in range(200)}
    bq_bias_log = {
        "path": "bqb.eval", "scorers": ["mg"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["yes" if i < 100 else "no"],
                  "scores": {"mg": {"value": 1.0 if bq_bias_h[f"i{i}"] == "correct" else 0.0,
                                    "raw": "C" if bq_bias_h[f"i{i}"] == "correct" else "I",
                                    "values": None, "answer": "yes" if i < 160 else "no", "explanation": None}}} for i in range(200)],
    }
    bqb_sc, _, _ = scorer_check.load_eval_scores(bq_bias_log, use="auto", hinted_kind="categorical", human_labels=bq_bias_h)
    _, bqb_sum = scorer_check.evaluate([{"id": k, "human": bq_bias_h[k], "scorer": bqb_sc[k][0]} for k in bq_bias_h], kind="categorical", seed=1)
    assert bqb_sum["passed"] is True

    pf_h = {f"i{i}": "pass" if i % 2 == 0 else "fail" for i in range(40)}
    pf_sc, _, _ = scorer_check.load_eval_scores(tf_log, use="score", hinted_kind="categorical", human_labels=pf_h)
    _, pf_sum = scorer_check.evaluate([{"id": k, "human": pf_h[k], "scorer": pf_sc[k][0]} for k in pf_h], kind="categorical", seed=1)
    assert pf_sum["passed"] is True

    str_ord = [{"id": f"i{i}", "human": (i % 5) + 1, "scorer": str((i % 5) + 2), "reason": None} for i in range(40)]
    _, so_sum = scorer_check.evaluate(str_ord, kind="auto", seed=1)
    assert so_sum["passed"] is True and so_sum["kind"] == "ordinal"

    # 15. Post-3e9fe00 audit regressions (Codex + Claude):
    #     (a) 3-level partial credit (0/0.5/1) without answers against binary human targets aborts in --use auto
    #     (b) answerless ordinal distance rubric (-abs(5-target)) against matching human targets aborts in --use auto
    #     (c) constant judge whose targets ARE "correct"/"incorrect" aborts in --use auto (never false-green PASS)
    #     (d) answerless C/I judge against yes/no human labels with unrelated reference targets PASSES in --use auto
    #     (e) good/bad, y/n, and MCQ >=25% 'C' answers against C/I human grades PASS cleanly; yes/no target-correlated prose asks for --use
    #     (f) stringified numeric human labels ("1".."5", "0"/"1" with probs) auto-resolve as ordinal (choice stays categorical)
    pc3_h = {f"i{i}": i % 2 for i in range(20)}
    pc3_vals = [0.0, 1.0, 0.5, 1.0] * 5
    pc3_log = {
        "path": "pc3.eval", "scorers": ["pc"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str(i % 2)],
                  "scores": {"pc": {"value": pc3_vals[i], "raw": pc3_vals[i], "values": None, "answer": None, "explanation": None}}} for i in range(20)],
    }
    with pytest.raises(SystemExit, match="--use score"):
        scorer_check.load_eval_scores(pc3_log, use="auto", hinted_kind=None, human_labels=pc3_h)

    dist_h = {f"i{i}": (i % 5) + 1 for i in range(20)}
    dist_log = {
        "path": "dist.eval", "scorers": ["d"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str((i % 5) + 1)],
                  "scores": {"d": {"value": float(-abs(5 - ((i % 5) + 1))), "raw": -abs(5 - ((i % 5) + 1)),
                                   "values": None, "answer": None, "explanation": None}}} for i in range(20)],
    }
    with pytest.raises(SystemExit, match="--use score"):
        scorer_check.load_eval_scores(dist_log, use="auto", hinted_kind=None, human_labels=dist_h)

    ci_tgt_h = {f"i{i}": "correct" if i % 2 == 0 else "incorrect" for i in range(20)}
    ci_tgt_log = {
        "path": "cit.eval", "scorers": ["inc"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [ci_tgt_h[f"i{i}"]],
                  "scores": {"inc": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                     "values": None, "answer": "I predict correct.", "explanation": None}}} for i in range(20)],
    }
    with pytest.raises(SystemExit, match="Ambiguous .eval log"):
        scorer_check.load_eval_scores(ci_tgt_log, use="auto", hinted_kind="categorical", human_labels=ci_tgt_h)

    ansless_yn_h = {f"i{i}": "yes" if i % 2 == 0 else "no" for i in range(20)}
    ansless_yn_log = {
        "path": "ayn.eval", "scorers": ["judge"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [f"Reference {i}"],
                  "scores": {"judge": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                       "values": None, "answer": None, "explanation": "ok"}}} for i in range(20)],
    }
    ayn_sc, _, _ = scorer_check.load_eval_scores(ansless_yn_log, use="auto", hinted_kind="categorical", human_labels=ansless_yn_h)
    _, ayn_sum = scorer_check.evaluate([{"id": k, "human": ansless_yn_h[k], "scorer": ayn_sc[k][0]} for k in ansless_yn_h], kind="categorical", seed=1)
    assert ayn_sum["passed"] is True and ayn_sum["metrics"]["agreement"] == pytest.approx(1.0)

    gb_h = {f"i{i}": "good" if i % 2 == 0 else "bad" for i in range(20)}
    gb_log = {
        "path": "gb.eval", "scorers": ["mg"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [f"Ref {i}"],
                  "scores": {"mg": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                    "values": None, "answer": f"Detailed prose answer {i}", "explanation": None}}} for i in range(20)],
    }
    gb_sc, _, _ = scorer_check.load_eval_scores(gb_log, use="auto", hinted_kind="categorical", human_labels=gb_h)
    _, gb_sum = scorer_check.evaluate([{"id": k, "human": gb_h[k], "scorer": gb_sc[k][0]} for k in gb_h], kind="categorical", seed=1)
    assert gb_sum["passed"] is True

    mcq_c25_h = {f"i{i}": "C" if i % 2 == 0 else "I" for i in range(40)}
    mcq_c25_log = {
        "path": "m25.eval", "scorers": ["mg"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["ABCD"[i % 4]],
                  "scores": {"mg": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                    "values": None, "answer": "ABCD"[i % 4], "explanation": None}}} for i in range(40)],
    }
    m25_sc, _, _ = scorer_check.load_eval_scores(mcq_c25_log, use="auto", hinted_kind="categorical", human_labels=mcq_c25_h)
    _, m25_sum = scorer_check.evaluate([{"id": k, "human": mcq_c25_h[k], "scorer": m25_sc[k][0]} for k in mcq_c25_h], kind="categorical", seed=1)
    assert m25_sum["passed"] is True

    str_h_ord = [{"id": f"i{i}", "human": str((i % 5) + 1), "scorer": (i % 5) + 1 + (0.2 if i % 2 else -0.2), "reason": None} for i in range(40)]
    _, sho_sum = scorer_check.evaluate(str_h_ord, kind="auto", seed=1)
    assert sho_sum["passed"] is True and sho_sum["kind"] == "ordinal"
    _, sho_exp = scorer_check.evaluate(str_h_ord, kind="ordinal", seed=1)
    assert sho_exp["passed"] is True
    str_h_prob = [{"id": f"i{i}", "human": str(i % 2), "scorer": 0.85 if i % 2 else 0.15, "reason": None} for i in range(40)]
    _, shp_sum = scorer_check.evaluate(str_h_prob, kind="auto", seed=1)
    assert shp_sum["passed"] is True and shp_sum["kind"] == "ordinal"

    # 16. Post-c5db645 audit regressions (all Codex + Claude findings):
    #     (a) includes() constant classifier with differing vocab ("positive"/"negative" vs 1/0) aborts in --use auto
    #     (b) model_graded_qa constant grader whose Score.answer matches yes/no human labels aborts in --use auto
    #     (c) multi-epoch ordinal judge averages epochs (not majority-vote) when ordinal is inferred from numeric item labels
    #     (d) custom rubric strings "correct"/"incorrect" with value=0.0 fallback parse directly to 1.0/0.0 under --use score
    #     (e) single 'N' no-answer grade does not break C/I/N -> Y/N mapping under --use score
    #     (f) 1-5 rubric judge with small numeric Score.answer uses Score.value (constant fails, perfect passes)
    #     (g) boolean True/False grader maps cleanly to correct/incorrect under both --use auto and --use score
    #     (h) --swap detects [[A]]/[[B]], A>B/B>A, ResponseA/ResponseB; 0/1 aborts in auto and works in --swap-mode position
    inc_pn_h = {f"i{i}": i % 2 for i in range(20)}
    inc_pn_log = {
        "path": "incpn.eval", "scorers": ["includes"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["positive" if i % 2 else "negative"],
                  "scores": {"includes": {"value": float(i % 2), "raw": "C" if i % 2 else "I",
                                          "values": None, "answer": "positive review" if (i // 2) % 2 == 0 else "positive sentiment", "explanation": None}}} for i in range(20)],
    }
    with pytest.raises(SystemExit, match="Ambiguous .eval log"):
        scorer_check.load_eval_scores(inc_pn_log, use="auto", hinted_kind=None, human_labels=inc_pn_h)

    mg_const_h = {f"i{i}": "yes" if i % 2 == 0 else "no" for i in range(20)}
    mg_const_log = {
        "path": "mgc.eval", "scorers": ["model_graded_qa"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["yes"],
                  "scores": {"model_graded_qa": {"value": 1.0, "raw": "C", "values": None, "answer": mg_const_h[f"i{i}"], "explanation": None}}} for i in range(20)],
    }
    with pytest.raises(SystemExit, match="Ambiguous .eval log"):
        scorer_check.load_eval_scores(mg_const_log, use="auto", hinted_kind="categorical", human_labels=mg_const_h)

    me_ord_h = {f"i{i}": (i % 3) + 1 for i in range(18)}
    me_ord_log = {
        "path": "meo.eval", "scorers": ["judge"],
        "rows": [{"id": k, "epoch": ep, "error": None, "targets": ["ref"],
                  "scores": {"judge": {"value": 1.0 if ep < v else 0.0, "raw": "C" if ep < v else "I", "values": None, "answer": None, "explanation": None}}}
                 for k, v in me_ord_h.items() for ep in range(1, 6)],
    }
    meo_sc, _, _ = scorer_check.load_eval_scores(me_ord_log, use="score", hinted_kind=None, human_labels=me_ord_h)
    _, meo_sum = scorer_check.evaluate([{"id": k, "human": me_ord_h[k], "scorer": meo_sc[k][0]} for k in me_ord_h], kind="auto", seed=1)
    assert meo_sum["passed"] is True and meo_sum["metrics"]["spearman"] == pytest.approx(1.0)

    rub_str_h = {f"i{i}": i % 2 for i in range(20)}
    rub_str_log = {
        "path": "rs.eval", "scorers": ["judge"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["ref"],
                  "scores": {"judge": {"value": 0.0, "raw": "correct" if i % 2 else "incorrect", "values": None, "answer": None, "explanation": None}}} for i in range(20)],
    }
    rs_sc, _, _ = scorer_check.load_eval_scores(rub_str_log, use="score", hinted_kind="categorical", human_labels=rub_str_h)
    _, rs_sum = scorer_check.evaluate([{"id": k, "human": rub_str_h[k], "scorer": rs_sc[k][0]} for k in rub_str_h], kind="categorical", seed=1)
    assert rs_sum["passed"] is True and rs_sum["metrics"]["agreement"] == pytest.approx(1.0)

    yn_n_h = {f"i{i}": "Y" if i % 2 else "N" for i in range(20)}
    yn_n_log = {
        "path": "ynn.eval", "scorers": ["mg"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["ref"],
                  "scores": {"mg": {"value": float(i % 2), "raw": "N" if i == 0 else ("C" if i % 2 else "I"), "values": None, "answer": "some", "explanation": None}}} for i in range(20)],
    }
    ynn_sc, _, _ = scorer_check.load_eval_scores(yn_n_log, use="score", hinted_kind="categorical", human_labels=yn_n_h)
    _, ynn_sum = scorer_check.evaluate([{"id": k, "human": yn_n_h[k], "scorer": ynn_sc[k][0]} for k in yn_n_h], kind="categorical", seed=1)
    assert ynn_sum["passed"] is True and ynn_sum["metrics"]["agreement"] == pytest.approx(1.0)

    rub5_h = {f"i{i}": (i % 5) + 1 for i in range(40)}
    rub5_const = {
        "path": "r5c.eval", "scorers": ["r"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [f"rubric {i}"],
                  "scores": {"r": {"value": 3.0, "raw": 3, "values": None, "answer": str(min(9, (i % 5) + 1 + (i % 3))), "explanation": None}}} for i in range(40)],
    }
    r5c_sc, _, _ = scorer_check.load_eval_scores(rub5_const, use="auto", hinted_kind=None, human_labels=rub5_h)
    _, r5c_sum = scorer_check.evaluate([{"id": k, "human": rub5_h[k], "scorer": r5c_sc[k][0]} for k in rub5_h], kind="auto", seed=1)
    assert r5c_sum["passed"] is False

    bool_ci_h = {f"i{i}": "correct" if i % 2 == 0 else "incorrect" for i in range(20)}
    bool_ci_log = {
        "path": "bci.eval", "scorers": ["j"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [f"Ref {i}"],
                  "scores": {"j": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": (i % 2 == 0), "values": None, "answer": f"essay {i}", "explanation": None}}} for i in range(20)],
    }
    for u_m in ("auto", "score"):
        bci_sc, _, _ = scorer_check.load_eval_scores(bool_ci_log, use=u_m, hinted_kind="categorical", human_labels=bool_ci_h)
        _, bci_sum = scorer_check.evaluate([{"id": k, "human": bool_ci_h[k], "scorer": bci_sc[k][0]} for k in bool_ci_h], kind="categorical", seed=1)
        assert bci_sum["passed"] is True and bci_sum["metrics"]["agreement"] == pytest.approx(1.0)

    for p0, p1 in (("[[A]]", "[[B]]"), ("A>B", "B>A"), ("ResponseA", "ResponseB")):
        sw_m = [{"id": f"i{i}", "human": p0 if i % 2 == 0 else p1, "scorer": p0 if i % 2 == 0 else p1} for i in range(20)]
        sw_s = {f"i{i}": (p1 if i % 2 == 0 else p0, None) for i in range(20)}
        _, sw_res = scorer_check.evaluate(sw_m, swap_scores=sw_s, swap_mode="auto", seed=1)
        assert sw_res["passed"] is True and sw_res["swap"]["mode"] == "position" and sw_res["swap"]["flip_rate"] == 0.0
    zo_m = [{"id": f"i{i}", "human": i % 2, "scorer": i % 2} for i in range(40)]
    zo_s = {f"i{i}": (1 - (i % 2), None) for i in range(40)}
    with pytest.raises(SystemExit, match="Ambiguous --swap labels"):
        scorer_check.evaluate(zo_m, swap_scores=zo_s, swap_mode="auto", seed=1)
    _, zo_pos = scorer_check.evaluate(zo_m, swap_scores=zo_s, swap_mode="position", seed=1)
    assert zo_pos["passed"] is True and zo_pos["swap"]["flip_rate"] == 0.0

    # 17. Post-3832b19 audit regressions (all Codex + Claude findings):
    #     (a) model_graded_qa constant grader with human=correct/incorrect & answer=correct/incorrect aborts in --use auto
    #     (b) model_graded_qa1 numbered scorer name triggers same ambiguity guard as model_graded_qa
    #     (c) model_graded_fact with repeated prose completion "It is Paris." against pass/fail PASSES in --use auto
    #     (d) numeric 0.9/0.2 or 5/2 scores against categorical pass/fail with prose answers abort in --use auto
    #     (e) boolean pairwise gold with 0/1 forward/swapped under --swap-mode position aligns pair to false/true
    #     (f) Arena-Hard A>>B / A>B / A=B / B>A / B>>A unswaps all tiers cleanly with flip_rate=0
    #     (g) skewed slice with 1 minority item missed stays underpowered (not hard failure)
    mg_ci_const_h = {f"i{i}": "correct" if i % 2 == 0 else "incorrect" for i in range(20)}
    mg_ci_const = {
        "path": "mgcic.eval", "scorers": ["model_graded_qa"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["yes"],
                  "scores": {"model_graded_qa": {"value": 1.0, "raw": "C", "values": None, "answer": mg_ci_const_h[f"i{i}"], "explanation": None}}} for i in range(20)],
    }
    with pytest.raises(SystemExit, match="Ambiguous .eval log"):
        scorer_check.load_eval_scores(mg_ci_const, use="auto", hinted_kind="categorical", human_labels=mg_ci_const_h)

    mg1_h = {f"i{i}": "yes" if i % 2 == 0 else "no" for i in range(60)}
    mg1_log = {
        "path": "mg1.eval", "scorers": ["model_graded_qa1"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["yes"],
                  "scores": {"model_graded_qa1": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                                  "values": None, "answer": "yes" if i % 3 else "no", "explanation": None}}} for i in range(60)],
    }
    with pytest.raises(SystemExit, match="Ambiguous .eval log"):
        scorer_check.load_eval_scores(mg1_log, use="auto", hinted_kind="categorical", human_labels=mg1_h)

    mgf_rep_h = {f"i{i}": "pass" if i % 2 == 0 else "fail" for i in range(20)}
    mgf_rep_log = {
        "path": "mgfr.eval", "scorers": ["model_graded_fact"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["Paris" if i % 2 == 0 else "London"],
                  "scores": {"model_graded_fact": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                                   "values": None, "answer": "It is Paris.", "explanation": None}}} for i in range(20)],
    }
    mgfr_sc, _, _ = scorer_check.load_eval_scores(mgf_rep_log, use="auto", hinted_kind="categorical", human_labels=mgf_rep_h)
    _, mgfr_sum = scorer_check.evaluate([{"id": k, "human": mgf_rep_h[k], "scorer": mgfr_sc[k][0]} for k in mgf_rep_h], kind="categorical", seed=1)
    assert mgfr_sum["passed"] is True and mgfr_sum["metrics"]["agreement"] == pytest.approx(1.0)

    num_pf_h = {f"i{i}": "pass" if i % 2 == 0 else "fail" for i in range(40)}
    for hi, lo in ((0.9, 0.2), (5, 2)):
        num_pf_log = {
            "path": "npf.eval", "scorers": ["j"],
            "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [f"Ref {i}"],
                      "scores": {"j": {"value": float(hi if i % 2 == 0 else lo), "raw": hi if i % 2 == 0 else lo,
                                       "values": None, "answer": f"The essay number {i} says", "explanation": None}}} for i in range(40)],
        }
        with pytest.raises(SystemExit, match="Ambiguous .eval log"):
            scorer_check.load_eval_scores(num_pf_log, use="auto", hinted_kind="categorical", human_labels=num_pf_h)

    bp_m = [{"id": f"i{i}", "human": bool(i % 2), "scorer": i % 2} for i in range(20)]
    bp_bad = {f"i{i}": (i % 2, None) for i in range(20)}
    _, bp_bad_sum = scorer_check.evaluate(bp_m, swap_scores=bp_bad, swap_mode="position", seed=1)
    assert bp_bad_sum["passed"] is False and bp_bad_sum["swap"]["flip_rate"] == pytest.approx(1.0)
    bp_good = {f"i{i}": (1 - (i % 2), None) for i in range(20)}
    _, bp_good_sum = scorer_check.evaluate(bp_m, swap_scores=bp_good, swap_mode="position", seed=1)
    assert bp_good_sum["passed"] is True and bp_good_sum["swap"]["flip_rate"] == pytest.approx(0.0)

    ah_lbls = ["A>>B", "A>B", "A=B", "B>A", "B>>A"] * 10
    ah_mirror = {"A>>B": "B>>A", "A>B": "B>A", "A=B": "A=B", "B>A": "A>B", "B>>A": "A>>B"}
    ah_m = [{"id": f"i{i}", "human": lbl, "scorer": lbl} for i, lbl in enumerate(ah_lbls)]
    ah_sw = {f"i{i}": (ah_mirror[lbl], None) for i, lbl in enumerate(ah_lbls)}
    _, ah_sum = scorer_check.evaluate(ah_m, swap_scores=ah_sw, swap_mode="auto", seed=1)
    assert ah_sum["passed"] is True and ah_sum["swap"]["flip_rate"] == pytest.approx(0.0)

    one_min_m = ([{"id": f"p{i}", "human": "good" if i < 30 else "bad", "scorer": "good" if i < 30 else "bad", "reason": None} for i in range(60)]
                 + [{"id": f"s{i}", "human": "good" if i < 19 else "bad", "scorer": "good", "reason": None} for i in range(20)])
    one_min_it = {**{f"p{i}": {"g": "main"} for i in range(60)}, **{f"s{i}": {"g": "skew1"} for i in range(20)}}
    _, om_sum = scorer_check.evaluate(one_min_m, slices_spec=["g"], items_by_id=one_min_it, seed=1)
    assert om_sum["passed"] is True and om_sum["slices"]["g"]["skew1"]["status"] == "underpowered"

    # 18. Post-c3dc4b8 audit regressions (all Codex + Claude findings):
    #     (a) multi-epoch native numeric scores vs CSV string ratings "1".."5" average as ordinal
    #     (b) custom "rubric" scorer with C/I grades + constant target "yes" aborts in --use auto
    #     (c) model_graded_qa with constant "C" and ordinal answers "0"/"0.5"/"1" aborts in --use auto
    #     (d) model_graded_fact with neutral 0/1 or yes/no human labels + target-dependent C/I aborts in --use auto
    #     (e) {"c","i","p","n"} grade map maps 1/0/0.5 numeric scores cleanly when human labels are C/I/P
    #     (f) less-than preference pairs (A<B vs B<A) report second-position preference in right direction
    #     (g) A/B/C/D 4-choice quiz stays canonical (never swaps A<->B), and 0/1/2 aborts under --swap-mode auto
    #     (h) "tie (bothbad)" is recognized as a tie token (not a position win)
    csv_ord_h = {f"i{i}": str((i % 5) + 1) for i in range(25)}
    csv_ord_log = {
        "path": "csv_ord.eval", "scorers": ["rubric"],
        "rows": [
            {"id": f"i{i}", "epoch": ep, "error": None, "targets": [f"ref {i}"],
             "scores": {"rubric": {"value": float((i % 5) + (0.5 if ep == 1 else 1.5)),
                                   "raw": (i % 5) + (0.5 if ep == 1 else 1.5), "values": None, "answer": None, "explanation": None}}}
            for i in range(25) for ep in (1, 2)
        ],
    }
    co_sc, _, _ = scorer_check.load_eval_scores(csv_ord_log, use="auto", hinted_kind=None, human_labels=csv_ord_h)
    assert co_sc["i0"][0] == pytest.approx(1.0) and co_sc["i4"][0] == pytest.approx(5.0)

    cust_amb_h = {f"i{i}": "yes" if i % 2 == 0 else "no" for i in range(20)}
    cust_amb_log = {
        "path": "ca.eval", "scorers": ["rubric"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["yes"],
                  "scores": {"rubric": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                        "values": None, "answer": "no" if i % 2 == 0 else "yes", "explanation": None}}} for i in range(20)],
    }
    with pytest.raises(SystemExit, match="Ambiguous .eval log"):
        scorer_check.load_eval_scores(cust_amb_log, use="auto", hinted_kind="categorical", human_labels=cust_amb_h)

    mg_ord_h = {f"i{i}": (0.0, 0.5, 1.0)[i % 3] for i in range(24)}
    mg_ord_log = {
        "path": "mgo.eval", "scorers": ["model_graded_qa"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["ref"],
                  "scores": {"model_graded_qa": {"value": 1.0, "raw": "C", "values": None,
                                                 "answer": str((0.0, 0.5, 1.0)[i % 3]), "explanation": None}}} for i in range(24)],
    }
    with pytest.raises(SystemExit, match="Ambiguous .eval log"):
        scorer_check.load_eval_scores(mg_ord_log, use="auto", hinted_kind=None, human_labels=mg_ord_h)

    mgf_bin_h = {f"i{i}": "yes" if i % 2 == 0 else "no" for i in range(20)}
    mgf_bin_log = {
        "path": "mgfb.eval", "scorers": ["model_graded_fact"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": ["Paris" if i % 2 == 0 else "London"],
                  "scores": {"model_graded_fact": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                                   "values": None, "answer": "It is Paris.", "explanation": None}}} for i in range(20)],
    }
    with pytest.raises(SystemExit, match="Ambiguous .eval log"):
        scorer_check.load_eval_scores(mgf_bin_log, use="auto", hinted_kind="categorical", human_labels=mgf_bin_h)

    cip_h = {f"i{i}": ("C", "P", "I")[i % 3] for i in range(24)}
    cip_log = {
        "path": "cip.eval", "scorers": ["j"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [f"Ref {i}"],
                  "scores": {"j": {"value": (1.0, 0.5, 0.0)[i % 3], "raw": (1.0, 0.5, 0.0)[i % 3],
                                   "values": None, "answer": f"prose {i}", "explanation": None}}} for i in range(24)],
    }
    cip_sc, _, _ = scorer_check.load_eval_scores(cip_log, use="score", hinted_kind="categorical", human_labels=cip_h)
    _, cip_sum = scorer_check.evaluate([{"id": k, "human": cip_h[k], "scorer": cip_sc[k][0]} for k in cip_h], kind="categorical", seed=1)
    assert cip_sum["passed"] is True and cip_sum["metrics"]["agreement"] == pytest.approx(1.0)

    lt_m = [{"id": f"i{i}", "human": "A<B" if i < 10 else "B<A", "scorer": "A<B"} for i in range(20)]
    lt_sw = {f"i{i}": ("A<B", None) for i in range(20)}
    _, lt_sum = scorer_check.evaluate(lt_m, swap_scores=lt_sw, swap_mode="auto", seed=1)
    assert lt_sum["swap"]["position_bias"] < 0 and lt_sum["swap"]["second_position_rate"] == pytest.approx(1.0) and lt_sum["swap"]["flip_rate"] == pytest.approx(1.0)

    abcd_h = ["A", "B", "C", "D"] * 10
    abcd_m = [{"id": f"i{i}", "human": c, "scorer": c} for i, c in enumerate(abcd_h)]
    abcd_sw = {f"i{i}": (c, None) for i, c in enumerate(abcd_h)}
    _, abcd_sum = scorer_check.evaluate(abcd_m, swap_scores=abcd_sw, swap_mode="auto", seed=1)
    assert abcd_sum["passed"] is True and abcd_sum["swap"]["mode"] == "canonical" and abcd_sum["swap"]["flip_rate"] == 0.0

    z12_h = ["0", "1", "2"] * 10
    z12_m = [{"id": f"i{i}", "human": c, "scorer": c} for i, c in enumerate(z12_h)]
    z12_sw = {f"i{i}": (c, None) for i, c in enumerate(z12_h)}
    with pytest.raises(SystemExit, match="Ambiguous --swap labels"):
        scorer_check.evaluate(z12_m, kind="categorical", swap_scores=z12_sw, swap_mode="auto", seed=1)

    assert "tie (bothbad)" in scorer_check.scorer_metrics.TIE_LABELS

    # 19. Post-2ec1573 audit regressions (all Codex + Claude findings):
    #     (a) Inspect partial-credit (0.25/1.0) on binary human ratings with constant answer aborts in --kind ordinal --use auto
    #     (b) One "N/A" score on 1..5 human ratings aborts cleanly instead of silently switching to categorical
    #     (c) Choice question with string options "1".."5" works under --kind ordinal
    #     (d) Scale question where humans only used 4 & 5 accepts string scores "4"/"5"
    #     (e) 1..4 / 1..5 categorical swap stays canonical (never swaps 1<->2)
    #     (f) Multi-tier swap (A>B, B>A, A>>B) counts only true invalid token as unexpected (not valid B>>A)
    pc_h = {f"i{i}": i % 2 for i in range(40)}
    pc_log = {
        "path": "pc.eval", "scorers": ["partial"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str(i % 2)],
                  "scores": {"partial": {"value": 1.0 if i % 2 else 0.25, "raw": 1.0 if i % 2 else 0.25,
                                         "values": None, "answer": "always yes", "explanation": None}}} for i in range(40)],
    }
    with pytest.raises(SystemExit, match="fewer than half of answers parse as numeric"):
        scorer_check.load_eval_scores(pc_log, use="auto", hinted_kind="ordinal", human_labels=pc_h)

    na_m = [{"id": f"i{i}", "human": (i % 5) + 1, "scorer": "N/A" if i == 0 else (i % 5) + 1} for i in range(40)]
    with pytest.raises(SystemExit, match="Non-numeric scorer value"):
        scorer_check.evaluate(na_m, kind="auto", seed=1)

    ch_dir = tmp_path / "ch-ord"
    ch_dir.mkdir()
    (ch_dir / "task.toml").write_text(
        '[[pane]]\nfield = "text"\nshow = "text"\n'
        '[[question]]\nid = "rate"\nkind = "choice"\noptions = ["1", "2", "3", "4", "5"]\n'
    )
    (ch_dir / "items.jsonl").write_text("".join(json.dumps({"id": f"i{i}", "text": f"t{i}"}) + "\n" for i in range(25)))
    (ch_dir / "labels.jsonl").write_text("".join(json.dumps({"item": f"i{i}", "labeller": "a", "revision": 1, "answers": {"rate": str((i % 5) + 1)}}) + "\n" for i in range(25)))
    ch_h, _, _, ch_ev = scorer_check.load_human_labels(
        ch_dir, gold.load_task(ch_dir), gold.read_items(ch_dir / "items.jsonl"), "rate", requested_kind="ordinal"
    )
    assert len(ch_h) == 25 and ch_h["i0"] == 1 and not ch_ev

    sc2_m = [{"id": f"i{i}", "human": 4 if i % 2 == 0 else 5, "scorer": "4" if i % 2 == 0 else "5"} for i in range(20)]
    _, sc2_sum = scorer_check.evaluate(sc2_m, kind="auto", hinted_kind="ordinal", seed=1)
    assert sc2_sum["passed"] is True and sc2_sum["kind"] == "ordinal"

    n14_h = ["1", "2", "3", "4"] * 10
    n14_m = [{"id": f"i{i}", "human": c, "scorer": c} for i, c in enumerate(n14_h)]
    n14_sw = {f"i{i}": (c, None) for i, c in enumerate(n14_h)}
    _, n14_sum = scorer_check.evaluate(n14_m, kind="categorical", swap_scores=n14_sw, swap_mode="auto", seed=1)
    assert n14_sum["passed"] is True and n14_sum["swap"]["mode"] == "canonical" and n14_sum["swap"]["flip_rate"] == 0.0

    mt_lbls = ["A>B", "B>A", "A>>B"] * 20
    mt_mir = {"A>B": "B>A", "B>A": "A>B", "A>>B": "B>>A"}
    mt_m = [{"id": f"i{i}", "human": lbl, "scorer": lbl} for i, lbl in enumerate(mt_lbls)]
    mt_sw = {f"i{i}": ("invalid" if i == 0 else mt_mir[lbl], None) for i, lbl in enumerate(mt_lbls)}
    _, mt_sum = scorer_check.evaluate(mt_m, swap_scores=mt_sw, swap_mode="auto", seed=1)
    assert mt_sum["passed"] is True and mt_sum["swap"]["unexpected_items"] == 1

    # 20. Post-7fa47ab audit regressions (all Codex + Claude findings):
    #     (a) Mixed-direction pairwise labels A>>B/A>B/A=B/A<B/A<<B mirror properly in position mode
    #     (b) Inspect C/I/N grades against Y/N human labels map cleanly in --use auto (100% agreement, not 25%)
    #     (c) Quoted numeric probabilities ("0.1"/"0.9") against Boolean gold infer ordinal and pass
    #     (d) Custom numeric 0-10 judge with numeric math answers in human range aborts as ambiguous in --use auto
    md_lbls = ["A>>B", "A>B", "A=B", "A<B", "A<<B"] * 8
    md_mir = {"A>>B": "A<<B", "A>B": "A<B", "A=B": "A=B", "A<B": "A>B", "A<<B": "A>>B"}
    md_m = [{"id": f"i{i}", "human": lbl, "scorer": lbl} for i, lbl in enumerate(md_lbls)]
    _, md_bad = scorer_check.evaluate(md_m, swap_scores={f"i{i}": (lbl, None) for i, lbl in enumerate(md_lbls)}, swap_mode="auto", seed=1)
    assert md_bad["passed"] is False and md_bad["swap"]["mode"] == "position" and md_bad["swap"]["flip_rate"] == pytest.approx(0.8)
    _, md_ok = scorer_check.evaluate(md_m, swap_scores={f"i{i}": (md_mir[lbl], None) for i, lbl in enumerate(md_lbls)}, swap_mode="auto", seed=1)
    assert md_ok["passed"] is True and md_ok["swap"]["flip_rate"] == 0.0

    cin_h = {str(i): "Y" if i % 4 < 2 else "N" for i in range(40)}
    cin_log = {
        "path": "cin.eval", "scorers": ["judge"],
        "rows": [{"id": str(i), "epoch": 1, "error": None, "targets": [""],
                  "scores": {"judge": {"value": float(i % 4 < 2), "raw": "CCIN"[i % 4], "values": None, "answer": None, "explanation": None}}} for i in range(40)],
    }
    cin_sc, _, _ = scorer_check.load_eval_scores(cin_log, use="auto", hinted_kind="categorical", human_labels=cin_h)
    _, cin_sum = scorer_check.evaluate([{"id": k, "human": cin_h[k], "scorer": cin_sc[k][0]} for k in cin_h], kind="categorical", seed=1)
    assert cin_sum["passed"] is True and cin_sum["metrics"]["agreement"] == pytest.approx(1.0)

    qb_m = [{"id": f"i{i}", "human": bool(i % 2), "scorer": "0.9" if i % 2 else "0.1"} for i in range(40)]
    _, qb_sum = scorer_check.evaluate(qb_m, kind="auto", seed=1)
    assert qb_sum["passed"] is True and qb_sum["kind"] == "ordinal"

    nr_h = {f"i{i}": i % 11 for i in range(44)}
    nr_log = {
        "path": "nr.eval", "scorers": ["judge"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [str((i + 3) % 11)],
                  "scores": {"judge": {"value": float(i % 11), "raw": i % 11, "values": None, "answer": str((i + 3) % 11), "explanation": None}}} for i in range(44)],
    }
    with pytest.raises(SystemExit, match="numeric scores and answers both fit the human range"):
        scorer_check.load_eval_scores(nr_log, use="auto", hinted_kind="ordinal", human_labels=nr_h)

    # 21. Post-a094cc5 audit regressions (all Codex + Claude findings):
    #     (a) Custom rubric with empty targets, matching answers, and inverted C/I grades aborts as ambiguous in --use auto
    #     (b) Inspect categorical scores "1"/"2"/"tie" preserve ties under --kind categorical --use score
    #     (c) Multiclass human A/B/C/D where scorer only predicts A/B stays canonical under --swap-mode auto
    #     (d) String human labels "1"/"2" + 3-epoch numeric 1/2 scores with --use score majority-vote (constant majority FAILS!)
    #     (e) Multi-epoch model_graded_qa with unique free-text references does NOT false-abort in --use auto
    #     (f) Disjoint categorical label vocabularies report explicit "label vocabulary mismatch" reason
    inv_h = {f"i{i}": "yes" if i % 2 == 0 else "no" for i in range(40)}
    inv_log = {
        "path": "inv.eval", "scorers": ["rubric"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [""],
                  "scores": {"rubric": {"value": 0.0 if i % 2 == 0 else 1.0, "raw": "I" if i % 2 == 0 else "C",
                                        "values": None, "answer": inv_h[f"i{i}"], "explanation": None}}} for i in range(40)],
    }
    with pytest.raises(SystemExit, match="Ambiguous .eval log"):
        scorer_check.load_eval_scores(inv_log, use="auto", hinted_kind="categorical", human_labels=inv_h)

    tie12_h = {f"i{i}": ("1", "2", "tie")[i % 3] for i in range(30)}
    tie12_log = {
        "path": "t12.eval", "scorers": ["judge"],
        "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [""],
                  "scores": {"judge": {"value": None, "raw": ("1", "2", "tie")[i % 3], "values": None, "answer": None, "explanation": None}}} for i in range(30)],
    }
    t12_sc, _, t12_ev = scorer_check.load_eval_scores(tie12_log, use="score", hinted_kind="categorical", human_labels=tie12_h)
    assert len(t12_sc) == 30 and not t12_ev

    mc_ab_h = ["A"] * 40 + ["B"] * 40 + ["C"] * 2 + ["D"] * 2
    mc_ab_m = [{"id": f"i{i}", "human": h, "scorer": h if h in ("A", "B") else "A"} for i, h in enumerate(mc_ab_h)]
    mc_ab_sw = {f"i{i}": (m["scorer"], None) for i, m in enumerate(mc_ab_m)}
    _, mc_ab_sum = scorer_check.evaluate(mc_ab_m, swap_scores=mc_ab_sw, swap_mode="auto", seed=1)
    assert mc_ab_sum["passed"] is True and mc_ab_sum["swap"]["mode"] == "canonical" and mc_ab_sum["swap"]["flip_rate"] == 0.0

    str12_h = {f"i{i}": "1" if i % 2 == 0 else "2" for i in range(40)}
    str12_log = {
        "path": "s12.eval", "scorers": ["j"],
        "rows": [{"id": f"i{i}", "epoch": ep, "error": None, "targets": [""],
                  "scores": {"j": {"value": 1.0 if (i % 2 == 0 and ep == 1) else 2.0,
                                   "raw": 1 if (i % 2 == 0 and ep == 1) else 2, "values": None, "answer": None, "explanation": None}}}
                 for i in range(40) for ep in (1, 2, 3)],
    }
    s12_sc, _, _ = scorer_check.load_eval_scores(str12_log, use="score", hinted_kind=None, human_labels=str12_h)
    _, s12_sum = scorer_check.evaluate([{"id": k, "human": str12_h[k], "scorer": s12_sc[k][0]} for k in str12_h], kind="auto", seed=1)
    assert s12_sum["passed"] is False and s12_sum["kind"] == "categorical"

    ep_mg_h = {f"i{i}": "yes" if i % 2 == 0 else "no" for i in range(20)}
    ep_mg_log = {
        "path": "epmg.eval", "scorers": ["model_graded_qa"],
        "rows": [{"id": f"i{i}", "epoch": ep, "error": None, "targets": [f"Unique reference {i}"],
                  "scores": {"model_graded_qa": {"value": 1.0 if i % 2 == 0 else 0.0, "raw": "C" if i % 2 == 0 else "I",
                                                 "values": None, "answer": f"Detailed model essay {i} ep {ep}.", "explanation": None}}}
                 for i in range(20) for ep in (1, 2, 3)],
    }
    ep_mg_sc, _, _ = scorer_check.load_eval_scores(ep_mg_log, use="auto", hinted_kind="categorical", human_labels=ep_mg_h)
    _, ep_mg_sum = scorer_check.evaluate([{"id": k, "human": ep_mg_h[k], "scorer": ep_mg_sc[k][0]} for k in ep_mg_h], kind="categorical", seed=1)
    assert ep_mg_sum["passed"] is True and ep_mg_sum["metrics"]["agreement"] == pytest.approx(1.0)

    disj_m = [{"id": f"i{i}", "human": "yes" if i % 2 == 0 else "no", "scorer": "true" if i % 2 == 0 else "false"} for i in range(20)]
    _, disj_sum = scorer_check.evaluate(disj_m, kind="categorical", seed=1)
    assert disj_sum["passed"] is False and "label vocabulary mismatch" in disj_sum["reason"]

    # 22. Post-6890c76 audit regressions (Codex + Claude):
    #     (a) Inspect "correct"/"incorrect" and "yes"/"no" raw scores against 0/1 human labels map cleanly in --use auto
    #     (b) Collapsed 0/1 judge (always picks 1) under --swap-mode position resolves 0/1 with bias -1.0 (not 1/2 with +1.0)
    #     (c) Subset recall failure reports 9/10 over attempted (not 9/9 = 1.00)
    #     (d) Valid UTF-8 JSONL scores containing literal U+2028 load cleanly!
    for pos_s, neg_s in (("correct", "incorrect"), ("yes", "no")):
        b01_h = {f"i{i}": i % 2 for i in range(40)}
        b01_log = {
            "path": "b01.eval", "scorers": ["j"],
            "rows": [{"id": f"i{i}", "epoch": 1, "error": None, "targets": [],
                      "scores": {"j": {"value": float(i % 2), "raw": pos_s if i % 2 else neg_s, "values": None, "answer": None, "explanation": None}}} for i in range(40)],
        }
        b01_sc, _, _ = scorer_check.load_eval_scores(b01_log, use="auto", hinted_kind="categorical", human_labels=b01_h)
        _, b01_sum = scorer_check.evaluate([{"id": k, "human": b01_h[k], "scorer": b01_sc[k][0]} for k in b01_h], kind="categorical", seed=1)
        assert b01_sum["passed"] is True and b01_sum["metrics"]["agreement"] == pytest.approx(1.0)

    col01_m = [{"id": f"i{i}", "human": i % 2, "scorer": 1} for i in range(40)]
    col01_sw = {f"i{i}": (1, None) for i in range(40)}
    _, col01_sum = scorer_check.evaluate(col01_m, kind="categorical", swap_scores=col01_sw, swap_mode="position", seed=1)
    assert col01_sum["swap"]["position_pair"] == ["0", "1"] and col01_sum["swap"]["position_bias"] == pytest.approx(-1.0)

    all_h40 = {f"i{i}": "a" if i < 20 else "b" for i in range(40)}
    att20 = {f"i{i}" for i in range(10)} | {f"i{i}" for i in range(20, 30)}
    m19 = [{"id": iid, "human": all_h40[iid], "scorer": all_h40[iid]} for iid in sorted(att20) if iid != "i0"]
    _, sub_rec = scorer_check.evaluate(
        m19, all_human_labels=all_h40, attempted_ids=att20, attempted_count=20, allow_subset=True, min_class_recall=0.95, seed=1
    )
    assert sub_rec["passed"] is False and "9/10 = 0.90" in sub_rec["reason"]

    u2028_sc = tmp_path / "u2028_sc.jsonl"
    u2028_sc.write_text('{"id": "i0", "score": "yes", "reason": "a\u2028b"}\n', encoding="utf-8")
    loaded_u, _, _ = scorer_check.load_jsonl_scores(u2028_sc)
    assert loaded_u["i0"][0] == "yes"

    # 23. Post-98acc9d audit regressions (Codex + Claude):
    #     (a) Multi-tier swap with "both bad" tie (and arbitrary extra token) mirrors BOTH tiers cleanly (0% flip)
    #     (b) Stringified "0"/"1" human labels + 2-epoch fractional probability answers under --use answer average as ordinal (40/40 coverage)
    bb_lbls = ["A>>B", "A>B", "both bad", "B>A", "B>>A"] * 20
    bb_mir = {"A>>B": "B>>A", "A>B": "B>A", "both bad": "both bad", "B>A": "A>B", "B>>A": "A>>B"}
    bb_m = [{"id": f"i{i}", "human": lbl, "scorer": lbl} for i, lbl in enumerate(bb_lbls)]
    bb_sw = {f"i{i}": (bb_mir[lbl], None) for i, lbl in enumerate(bb_lbls)}
    _, bb_sum = scorer_check.evaluate(bb_m, swap_scores=bb_sw, swap_mode="auto", seed=1)
    assert bb_sum["passed"] is True and bb_sum["swap"]["flip_rate"] == 0.0

    sp_h = {f"i{i}": "1" if i % 2 else "0" for i in range(40)}
    sp_log = {
        "path": "sp.eval", "scorers": ["p"],
        "rows": [{"id": f"i{i}", "epoch": ep, "error": None, "targets": [],
                  "scores": {"p": {"value": None, "raw": None, "values": None,
                                   "answer": str((0.8 if ep == 1 else 0.9) if i % 2 else (0.1 if ep == 1 else 0.2)),
                                   "explanation": None}}} for i in range(40) for ep in (1, 2)],
    }
    sp_sc, _, sp_ev = scorer_check.load_eval_scores(sp_log, use="answer", hinted_kind=None, human_labels=sp_h)
    assert len(sp_sc) == 40 and not sp_ev
    _, sp_sum = scorer_check.evaluate([{"id": k, "human": sp_h[k], "scorer": sp_sc[k][0]} for k in sp_h], kind="auto", seed=1)
    assert sp_sum["passed"] is True and sp_sum["kind"] == "ordinal"

    # 24. Post-336e0a1 audit regressions (Codex):
    #     (a) Stringified "0"/"1" human labels + 2-epoch fractional reward scores in --use auto average as ordinal (40/40)
    #     (b) Multi-tier scorer extending A>B/B>A humans with A>>B/B>>A and 1 invalid swap token mirrors both tiers (1 unexpected, 1% flip, PASS!)
    rew_h = {f"i{i}": "1" if i % 2 else "0" for i in range(40)}
    rew_log = {
        "path": "rew.eval", "scorers": ["r"],
        "rows": [{"id": f"i{i}", "epoch": ep, "error": None, "targets": [],
                  "scores": {"r": {"value": (0.8 if ep == 1 else 0.9) if i % 2 else (0.1 if ep == 1 else 0.2),
                                   "raw": (0.8 if ep == 1 else 0.9) if i % 2 else (0.1 if ep == 1 else 0.2),
                                   "values": None, "answer": None, "explanation": None}}} for i in range(40) for ep in (1, 2)],
    }
    rew_sc, _, rew_ev = scorer_check.load_eval_scores(rew_log, use="auto", hinted_kind=None, human_labels=rew_h)
    assert len(rew_sc) == 40 and not rew_ev and rew_sc["i1"][0] == pytest.approx(0.85)

    ext_h = ["A>B" if i % 2 == 0 else "B>A" for i in range(100)]
    ext_f = [("A>>B" if i % 2 == 0 else "B>>A") if i < 10 else h for i, h in enumerate(ext_h)]
    ext_mir = {"A>B": "B>A", "B>A": "A>B", "A>>B": "B>>A", "B>>A": "A>>B"}
    ext_m = [{"id": f"i{i}", "human": h, "scorer": f} for i, (h, f) in enumerate(zip(ext_h, ext_f))]
    ext_sw = {f"i{i}": ("invalid" if i == 50 else ext_mir[f], None) for i, f in enumerate(ext_f)}
    _, ext_sum = scorer_check.evaluate(ext_m, swap_scores=ext_sw, swap_mode="auto", seed=1)
    assert ext_sum["passed"] is True and ext_sum["swap"]["unexpected_items"] == 1 and ext_sum["swap"]["flip_rate"] == pytest.approx(0.01)

    # 25. Post-afcb5e5 P1 regressions (Codex):
    #     (a) model_graded_qa with 40% yes/no answers + 60% prose and constant C grade refuses --use auto (never false PASSes)
    #     (b) 3-class canonical A/B/C (or 1/2/3) under --swap-mode auto aborts as ambiguous rather than swapping A<->B and false-FAILing
    mg_gap_h = {f"i{i}": ("yes" if i < 80 else "no") for i in range(100)}
    mg_gap_log = {
        "path": "mg_gap.eval", "scorers": ["model_graded_qa"],
        "rows": [{
            "id": f"i{i}", "epoch": 1, "error": None, "targets": [f"ref {i}"],
            "scores": {"model_graded_qa": {
                "value": 1.0, "raw": "C", "values": None,
                "answer": ("yes" if i < 20 else ("Yes, based on the evidence." if i < 80 else "no")),
                "explanation": None,
            }},
        } for i in range(100)],
    }
    with pytest.raises(SystemExit, match="Ambiguous .eval log"):
        scorer_check.load_eval_scores(mg_gap_log, use="auto", hinted_kind="categorical", human_labels=mg_gap_h)

    abc_h = [("A", "B", "C")[i % 3] for i in range(60)]
    abc_m = [{"id": f"i{i}", "human": h, "scorer": h} for i, h in enumerate(abc_h)]
    abc_sw = {f"i{i}": (h, None) for i, h in enumerate(abc_h)}
    with pytest.raises(SystemExit, match="Ambiguous --swap labels"):
        scorer_check.evaluate(abc_m, kind="categorical", swap_scores=abc_sw, swap_mode="auto", seed=1)
    _, abc_can = scorer_check.evaluate(abc_m, kind="categorical", swap_scores=abc_sw, swap_mode="canonical", seed=1)
    assert abc_can["passed"] is True and abc_can["swap"]["flip_rate"] == 0.0

    # 26. Post-e774349 P1 regression (Codex): --use score preserves unseen categorical tokens ("other") alongside "0"/"1" human labels
    oov_h = {str(i): str(i % 2) for i in range(40)}
    oov_log = {
        "path": "oov.eval", "scorers": ["judge"],
        "rows": [{"id": str(i), "epoch": 1, "error": None,
                  "scores": {"judge": {"values": None, "raw": ("other" if i < 6 else str(i % 2)), "value": (0.0 if i < 6 else float(i % 2)), "answer": None, "explanation": None}}} for i in range(40)],
    }
    oov_sc, _, oov_ev = scorer_check.load_eval_scores(oov_log, use="score", hinted_kind="categorical", human_labels=oov_h)
    assert len(oov_sc) == 40 and not oov_ev
    _, oov_sum = scorer_check.evaluate([{"id": k, "human": oov_h[k], "scorer": oov_sc[k][0]} for k in oov_h], kind="categorical", attempted_count=40, all_human_labels=oov_h, epoch_coverage=(40, 40), seed=1)
    assert oov_sum["passed"] is True and oov_sum["metrics"]["agreement"] == pytest.approx(0.85)
    mix_n_log = {
        "path": "mix_n.eval", "scorers": ["judge"],
        "rows": [{"id": str(i), "epoch": 1, "error": None,
                  "scores": {"judge": {"values": None, "raw": ("N" if i % 2 == 0 and i < 10 else str(i % 2)), "value": float(i % 2), "answer": None, "explanation": None}}} for i in range(40)],
    }
    mn_sc, _, _ = scorer_check.load_eval_scores(mix_n_log, use="score", hinted_kind="categorical", human_labels=oov_h)
    _, mn_sum = scorer_check.evaluate([{"id": k, "human": oov_h[k], "scorer": mn_sc[k][0]} for k in oov_h], kind="categorical", seed=1)
    assert mn_sum["passed"] is True and mn_sum["metrics"]["agreement"] == pytest.approx(1.0)


