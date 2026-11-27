import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import CLI

EVAL_ENV = os.environ.get("MODELLAB_TEST_EVAL_ENV")
MLX_ENV = os.environ.get("MODELLAB_TEST_MLX_ENV")
pytestmark = pytest.mark.skipif(not (EVAL_ENV and MLX_ENV),
                                reason="set MODELLAB_TEST_EVAL_ENV and MODELLAB_TEST_MLX_ENV")

MAKE_LOGS = '''
import sys
from pathlib import Path
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalError, ProvenanceData, exclude_samples, zero_samples, write_eval_log
from inspect_ai.scorer import Score, match
from inspect_ai.solver import empty_attempt, generate

folder = Path(sys.argv[1])
ids = ["kept", "partial", "unscored", "excluded", "zeroed", "failed"]
dataset = [Sample(id=name, input=name, target="Default output from mockllm/model") for name in ids]
options = dict(model="mockllm/model", epochs=2, display="none", log_dir=str(folder / "raw"))
task = Task(name="dispositions", dataset=dataset, solver=generate(), scorer=match())
[original] = eval(task, **options)
[empty] = eval(task, solver=empty_attempt(), **options)
assert original.status == empty.status == "success"
assert all(s.scores["match"].value == "C" for s in original.samples)
assert all(s.scores["match"].value == "I" for s in empty.samples)
provenance = ProvenanceData(author="test", reason="reviewed attempt")
mixed = original.model_copy(deep=True)
for sample in mixed.samples:
    if sample.id == "unscored":
        sample.scores["match"] = Score(value=float("nan"), reason="grader_failed")
    elif sample.id in ("zeroed", "failed"):
        sample.error = EvalError(message="original timeout", traceback="", traceback_ansi="")
        sample.scores = {}
    elif sample.id == "kept" and sample.epoch == 2:
        sample.scores["match"] = Score(value="I", answer="wrong")
exclude_samples(mixed, ["excluded", ("partial", 1)], provenance)
zero_samples(mixed, empty, ["zeroed"], provenance)
write_eval_log(mixed, folder / "mixed.eval")
excluded = original.model_copy(deep=True)
exclude_samples(excluded, ids, provenance)
write_eval_log(excluded, folder / "excluded.eval")
unscored = original.model_copy(deep=True)
for sample in unscored.samples:
    sample.scores["match"] = Score(value=float("nan"), reason="scoring_failed")
write_eval_log(unscored, folder / "unscored.eval")
'''


@pytest.fixture(scope="module")
def disposition_logs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("report-dispositions")
    made = subprocess.run([str(Path(EVAL_ENV) / "bin" / "python"), "-", str(folder)],
                          input=MAKE_LOGS, capture_output=True, text=True, timeout=120)
    assert made.returncode == 0, made.stdout + made.stderr
    return folder


@pytest.fixture
def report_command(lab, tmp_path, disposition_logs):
    (lab.root / "envs").mkdir(parents=True)
    for name, environment in (("eval", EVAL_ENV), ("mlx", MLX_ENV)):
        (lab.root / "envs" / name).symlink_to(Path(environment))
    gold = tmp_path / "gold"
    gold.mkdir()
    (gold / "task.toml").write_text('[[pane]]\nfield = "question"\nshow = "text"\n')
    ids = ["kept", "partial", "unscored", "excluded", "zeroed", "failed"]
    (gold / "items.jsonl").write_text("".join(
        json.dumps({"id": name, "question": f"Attempt {name}"}) + "\n" for name in ids))

    def run(name):
        output = tmp_path / f"report-{name}"
        done = subprocess.run([sys.executable, CLI, "report", str(disposition_logs / f"{name}.eval"),
                               "--set", str(gold), "--to", str(output), "--seed", "1"],
                              capture_output=True, text=True, timeout=120)
        return done, output

    return run


def test_real_log_dispositions_keep_finite_epochs_and_report_omissions(report_command):
    done, output = report_command("mixed")
    assert done.returncode == 0, done.stdout + done.stderr
    rows = [json.loads(line) for line in (output / "outputs.jsonl").read_text().splitlines()]
    assert {row["id"]: row["eval_score"] for row in rows} == {"kept": 0.5, "partial": 1.0, "zeroed": 0.0}
    assert all(math.isfinite(row["eval_score"]) for row in rows)
    text = (output / "report.md").read_text()
    assert "Result: 0.500" in text and "Items scored: 3" in text
    assert "some scores were zeroed after evaluation" in text
    for label, count, item, reason in (
        ("Excluded epochs, not counted", 3, "partial", "excluded"),
        ("Unscored epochs, not counted", 2, "unscored", "grader_failed"),
        ("Zeroed epochs, counted", 2, "zeroed", "zeroed"),
        ("Failed epochs, not counted", 2, "failed", "original timeout"),
    ):
        [line] = [line for line in text.splitlines() if label in line]
        assert f"({count})" in line and f"{item} (epoch 1; {reason})" in line
    assert "0.500 over 3 items" in done.stdout
    for count, status in ((3, "excluded"), (2, "unscored"), (2, "zeroed"), (2, "failed")):
        assert f"{count} {status} epochs" in done.stdout
    for name in ("sample", "lowest"):
        sheets = (output / name / "sheets.md").read_text()
        assert "Default output from mockllm" in sheets
        assert "Attempt excluded" not in sheets and "Attempt unscored" not in sheets
        assert "Attempt failed" not in sheets
    assert not list(output.parent.glob(f".{output.name}*"))


@pytest.mark.parametrize("name", ["unscored", "excluded"])
def test_no_finite_epochs_refuses_without_publishing_partial_report(report_command, name):
    done, output = report_command(name)
    assert done.returncode != 0
    assert "has a finite score" in done.stderr and f"12 {name} epochs" in done.stderr
    assert not output.exists() and not list(output.parent.glob(f".{output.name}*"))
