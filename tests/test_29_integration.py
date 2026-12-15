"""Tests for Task 29: run_all.sh, seeds.sh, .gitignore and the combined ablation config."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
RUN_ALL = ROOT / "scripts" / "run_all.sh"
SEEDS = ROOT / "slurm" / "seeds.sh"

needs_bash = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None,
    reason="Slurm helper scripts run on the Linux server",
)


def _commands(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip().startswith(("python", "bash"))]


def test_run_all_runs_data_steps_in_order():
    commands = _commands(RUN_ALL)
    steps = []
    for command in commands:
        match = re.search(r"scripts/(\d\d)_\w+\.py", command)
        if match:
            steps.append(int(match.group(1)))
        elif command.startswith("bash slurm/landmarks.sh"):
            steps.append(7)

    assert steps == [1, 2, 3, 4, 5, 6, 7, 8]
    assert commands[-1] == "python -m pytest -m data -q"


def test_run_all_only_calls_existing_scripts():
    text = RUN_ALL.read_text(encoding="utf-8")
    referenced = set(re.findall(r"(scripts/\w+\.py|slurm/\w+\.sh)", text))

    assert referenced
    for path in referenced:
        assert (ROOT / path).is_file(), path


def test_run_all_keeps_committed_splits():
    text = RUN_ALL.read_text(encoding="utf-8")

    assert "data/splits/kaggle.csv" in text
    assert "data/splits/azslfs.csv" in text


def test_shell_scripts_use_strict_mode_and_lf():
    names = ("seeds.sh", "final_runs.sh", "analysis.sh", "test_once.sh", "test_job.sh")
    for path in (RUN_ALL, *(ROOT / "slurm" / name for name in names)):
        raw = path.read_bytes()
        assert b"\r\n" not in raw
        assert "set -euo pipefail" in raw.decode("utf-8")


def _fake_repo(tmp_path):
    (tmp_path / "slurm").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "runs").mkdir()
    shutil.copy(SEEDS, tmp_path / "slurm" / "seeds.sh")
    (tmp_path / "configs" / "demo.yaml").write_text("seed: 0\n", encoding="utf-8")
    return tmp_path


def _run_seeds(repo, *args):
    log = repo / "sbatch.log"
    environment = os.environ.copy()
    environment["SBATCH_LOG"] = str(log)
    environment["BASH_FUNC_sbatch%%"] = '() { echo "$*" >> "$SBATCH_LOG"; echo 42; }'
    result = subprocess.run(
        ["bash", "slurm/seeds.sh", *args],
        cwd=repo,
        env=environment,
        capture_output=True,
        text=True,
    )
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return result, calls


@needs_bash
def test_seeds_submits_three_seeds_and_skips_existing_runs(tmp_path):
    repo = _fake_repo(tmp_path)
    (repo / "runs" / "demo_s1").mkdir()

    result, calls = _run_seeds(repo, "configs/demo.yaml")

    assert result.returncode == 0, result.stderr
    assert len(calls) == 2
    assert "--seed 0 --run-name demo_s0" in calls[0]
    assert "--seed 2 --run-name demo_s2" in calls[1]
    assert all("slurm/run.sh -m avaaz.train --config configs/demo.yaml" in call for call in calls)
    assert "runs/demo_s1 already exists" in result.stdout


@needs_bash
def test_seeds_accepts_a_custom_seed_list(tmp_path):
    repo = _fake_repo(tmp_path)

    result, calls = _run_seeds(repo, "configs/demo.yaml", "7")

    assert result.returncode == 0, result.stderr
    assert len(calls) == 1
    assert "--seed 7 --run-name demo_s7" in calls[0]


@needs_bash
def test_seeds_rejects_a_missing_config(tmp_path):
    repo = _fake_repo(tmp_path)

    result, calls = _run_seeds(repo, "configs/missing.yaml")

    assert result.returncode == 2
    assert calls == []


def test_gitignore_keeps_landmarks_and_predictions_out():
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert "data/landmarks/" in lines
    assert "runs/*/preds.csv" in lines


def test_big_no_ls_config_only_drops_label_smoothing():
    base = yaml.safe_load((ROOT / "configs/landmark_gru_big.yaml").read_text(encoding="utf-8"))
    config = yaml.safe_load((ROOT / "configs/landmark_gru_big_no_ls.yaml").read_text(encoding="utf-8"))

    assert config["train"]["label_smoothing"] == 0
    config["train"]["label_smoothing"] = base["train"]["label_smoothing"]
    assert config == base


def _slurm_repo(tmp_path):
    for folder in ("slurm", "configs", "runs"):
        (tmp_path / folder).mkdir()
    for script in ("final_runs.sh", "test_once.sh"):
        shutil.copy(ROOT / "slurm" / script, tmp_path / "slurm" / script)
    (tmp_path / "configs" / "landmark_gru.yaml").write_text("seed: 0\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "init"],
        cwd=tmp_path,
        check=True,
    )
    return tmp_path


def _finished_run(repo, name, *, test_rows=False):
    run = repo / "runs" / name
    run.mkdir()
    rows = "sample_id,split,label,pred\nk-1,val,0,0\n" + ("k-2,test,0,0\n" if test_rows else "")
    (run / "preds.csv").write_text(rows, encoding="utf-8")
    (run / "metrics.json").write_text("{}", encoding="utf-8")
    return run


def _run_slurm(repo, script, *, queue=""):
    log = repo / "sbatch.log"
    environment = os.environ.copy()
    environment["SBATCH_LOG"] = str(log)
    environment["FAKE_QUEUE"] = queue
    environment["BASH_FUNC_sbatch%%"] = '() { echo "$*" >> "$SBATCH_LOG"; echo 77; }'
    environment["BASH_FUNC_squeue%%"] = '() { printf "%s" "$FAKE_QUEUE"; }'
    result = subprocess.run(["bash", f"slurm/{script}"], cwd=repo, env=environment, capture_output=True, text=True)
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return result, calls


@needs_bash
def test_final_runs_lists_only_seed_runs_with_a_config(tmp_path):
    repo = _slurm_repo(tmp_path)
    for name in ("landmark_gru_s0", "landmark_gru_s1", "landmark_gru_s0_on_azsld", "t16_landmark_gru_s0", "landmark_gru"):
        (repo / "runs" / name).mkdir()

    result, _ = _run_slurm(repo, "final_runs.sh")

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["runs/landmark_gru_s0", "runs/landmark_gru_s1"]


@needs_bash
def test_test_once_submits_once_and_records_the_runs(tmp_path):
    repo = _slurm_repo(tmp_path)
    _finished_run(repo, "landmark_gru_s0")
    _finished_run(repo, "landmark_gru_s1")

    result, calls = _run_slurm(repo, "test_once.sh")

    assert result.returncode == 0, result.stderr
    assert calls == ["--parsable slurm/test_job.sh"]
    record = (repo / "runs" / "TEST_RUN.txt").read_text(encoding="utf-8")
    assert "job: 77" in record
    assert "runs/landmark_gru_s0" in record and "runs/landmark_gru_s1" in record
    assert list((repo / "logs").glob("val_backup_*.tar.gz"))

    second, calls = _run_slurm(repo, "test_once.sh")

    assert second.returncode == 1
    assert "already evaluated" in second.stderr
    assert calls == ["--parsable slurm/test_job.sh"]


@needs_bash
@pytest.mark.parametrize(
    ("setup", "queue", "message"),
    [
        ("queued", "123 landmark_gru_s2 R", "still in the queue"),
        ("unfinished", "", "has not finished training"),
        ("tested", "", "already has test predictions"),
    ],
)
def test_test_once_refuses_unsafe_states(tmp_path, setup, queue, message):
    repo = _slurm_repo(tmp_path)
    _finished_run(repo, "landmark_gru_s0", test_rows=setup == "tested")
    if setup == "unfinished":
        (repo / "runs" / "landmark_gru_s1").mkdir()

    result, calls = _run_slurm(repo, "test_once.sh", queue=queue)

    assert result.returncode == 1
    assert message in result.stderr
    assert calls == []
    assert not (repo / "runs" / "TEST_RUN.txt").exists()
