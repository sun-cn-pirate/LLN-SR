from argparse import Namespace
import json
from pathlib import Path
import subprocess

import pytest

import run_baselines
import run_udsr_worker
from llmsr.baseline_eval import atomic_json


def args(tmp_path):
    return Namespace(
        pysr_python=Path("/env/pysr/python"),
        udsr_python=Path("/env/udsr/python"),
        data_root=tmp_path / "data",
        seed=1,
        timeout_seconds=60,
        cpus_per_task=3,
        pysr_evals=1024,
        udsr_samples=1024,
        resume=True,
        julia_executable=Path("/cache/julia"),
        juliapkg_project=Path("/cache/project"),
        julia_depot=Path("/cache/depot"),
        udsr_source=tmp_path / "dso",
        results_root=tmp_path / "results",
    )


def test_command_has_recovery_and_method_specific_budget(tmp_path):
    options = args(tmp_path)
    pysr = run_baselines.worker_command("pysr", "oscillator1", tmp_path / "out", options)
    udsr = run_baselines.worker_command("udsr", "oscillator1", tmp_path / "out", options)
    assert "--resume" in pysr and "--max-evals" in pysr
    assert "--resume" in udsr and "--samples" in udsr
    assert pysr[pysr.index("--cpus") + 1] == "3"


def test_parse_four_parallel_problem_names():
    parsed = run_baselines.parse_csv(
        "oscillator1,oscillator2,bactgrow,stressstrain",
        run_baselines.PROBLEMS,
    )
    assert len(parsed) == 4
    with pytest.raises(ValueError):
        run_baselines.parse_csv("unknown", run_baselines.PROBLEMS)


def test_resume_recognizes_only_atomic_completed_summary(tmp_path):
    result = tmp_path / "task"
    result.mkdir()
    assert not run_baselines.completed(result)
    atomic_json(result / "summary.json", {"status": "failed"})
    assert not run_baselines.completed(result)
    atomic_json(result / "summary.json", {"status": "completed"})
    assert run_baselines.completed(result)
    assert not list(result.glob("*.tmp"))


def test_single_failure_record_does_not_overwrite_completed(tmp_path):
    result = tmp_path / "task"
    result.mkdir()
    task = run_baselines.RunningTask(
        method="pysr",
        problem="oscillator1",
        process=None,
        log_handle=None,
        result_dir=result,
        started=0.0,
    )
    run_baselines.record_orchestration_failure(task, "failed", 7)
    payload = json.loads((result / "summary.json").read_text())
    assert payload["status"] == "failed"
    assert payload["exit_code"] == 7
    atomic_json(result / "summary.json", {"status": "completed", "value": 1})
    run_baselines.record_orchestration_failure(task, "timeout", -2)
    assert json.loads((result / "summary.json").read_text())["status"] == "completed"


def test_watchdog_source_contains_graceful_then_forceful_signals():
    source = Path(run_baselines.__file__).read_text(encoding="utf-8")
    assert "signal.SIGINT" in source
    assert "signal.SIGTERM" in source
    assert "signal.SIGKILL" in source


def test_udsr_config_uses_requested_dataset_budget_and_gp(tmp_path):
    options = Namespace(
        seed=1,
        problem="bactgrow",
        samples=1024,
        cpus=3,
        resume=False,
        timeout_seconds=60,
    )
    train_path = tmp_path / "train_headerless.csv"
    config = run_udsr_worker.dso_config(options, train_path, tmp_path)
    assert config["task"]["dataset"] == str(train_path)
    assert config["training"]["n_samples"] == 1024
    assert config["training"]["batch_size"] == 512
    assert config["gp_meld"]["run_gp_meld"] is True
    assert "poly" in config["task"]["function_set"]
