"""Orchestrate isolated PySR/uDSR baselines with per-task watchdogs."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from llmsr.baseline_eval import PROBLEMS, atomic_json


METHODS = ("pysr", "udsr")
REPOSITORY = Path(__file__).resolve().parent
DEFAULT_PYTHONS = {
    "pysr": Path("/usr/local/miniconda3/envs/llmsr-pysr/bin/python"),
    "udsr": Path("/usr/local/miniconda3/envs/llmsr-udsr/bin/python"),
}


@dataclass
class RunningTask:
    method: str
    problem: str
    process: subprocess.Popen
    log_handle: object
    result_dir: Path
    started: float
    interrupt_sent: float | None = None


def parse_csv(value: str, allowed: tuple[str, ...]) -> list[str]:
    values = [part.strip() for part in value.split(",") if part.strip()]
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown values {unknown}; expected a subset of {allowed}")
    return list(dict.fromkeys(values))


def worker_command(
    method: str,
    problem: str,
    result_dir: Path,
    args,
) -> list[str]:
    executable = Path(args.pysr_python if method == "pysr" else args.udsr_python)
    script = "run_pysr_worker.py" if method == "pysr" else "run_udsr_worker.py"
    command = [
        str(executable),
        script,
        "--problem", problem,
        "--data-root", str(args.data_root.resolve()),
        "--output-dir", str(result_dir.resolve()),
        "--seed", str(args.seed),
        # Leave PySR a short serialization window before the hard watchdog.
        "--timeout-seconds", str(max(1, args.timeout_seconds - 15) if method == "pysr" else args.timeout_seconds),
        "--cpus", str(args.cpus_per_task),
    ]
    if method == "pysr":
        command.extend(["--max-evals", str(args.pysr_evals)])
    else:
        command.extend(["--samples", str(args.udsr_samples)])
    if args.resume:
        command.append("--resume")
    return command


def worker_environment(method: str, args) -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["OMP_NUM_THREADS"] = str(args.cpus_per_task)
    environment["OPENBLAS_NUM_THREADS"] = str(args.cpus_per_task)
    environment["MKL_NUM_THREADS"] = str(args.cpus_per_task)
    if method == "pysr":
        environment["CONDA_PREFIX"] = str(Path(args.pysr_python).parent.parent)
        environment["PYTHON_JULIAPKG_EXE"] = str(args.julia_executable)
        environment["PYTHON_JULIAPKG_PROJECT"] = str(args.juliapkg_project)
        environment["JULIA_DEPOT_PATH"] = str(args.julia_depot)
        environment["JULIA_NUM_THREADS"] = str(args.cpus_per_task)
    else:
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment["TF_CPP_MIN_LOG_LEVEL"] = "2"
        source = Path(args.udsr_source).resolve() / "dso"
        prior = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = str(source) + (os.pathsep + prior if prior else "")
    return environment


def completed(result_dir: Path) -> bool:
    path = result_dir / "summary.json"
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("status") == "completed"
    except (OSError, ValueError):
        return False


def record_orchestration_failure(task: RunningTask, status: str, code: int | None) -> None:
    summary = task.result_dir / "summary.json"
    existing = {}
    if summary.exists():
        try:
            existing = json.loads(summary.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    if existing.get("status") == "completed":
        return
    existing.update({
        "status": status,
        "method": task.method,
        "problem": task.problem,
        "exit_code": code,
        "orchestrator_elapsed_seconds": time.monotonic() - task.started,
        "error": existing.get("error") or "Worker stopped by orchestration watchdog",
    })
    atomic_json(summary, existing)


def run_method(method: str, problems: list[str], args) -> dict[str, int | None]:
    running: dict[str, RunningTask] = {}
    exit_codes: dict[str, int | None] = {}
    environment = worker_environment(method, args)
    try:
        for problem in problems:
            result_dir = args.results_root / method / problem / f"seed_{args.seed}"
            result_dir.mkdir(parents=True, exist_ok=True)
            if args.resume and completed(result_dir):
                exit_codes[problem] = 0
                continue
            log_handle = (result_dir / "process.log").open("a", encoding="utf-8")
            command = worker_command(method, problem, result_dir, args)
            log_handle.write("\n=== launch %s ===\n%s\n" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), " ".join(command)))
            log_handle.flush()
            process = subprocess.Popen(
                command,
                cwd=str(REPOSITORY),
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            running[problem] = RunningTask(
                method=method,
                problem=problem,
                process=process,
                log_handle=log_handle,
                result_dir=result_dir,
                started=time.monotonic(),
            )

        while running:
            now = time.monotonic()
            for problem, task in list(running.items()):
                code = task.process.poll()
                elapsed = now - task.started
                if code is None and elapsed >= args.timeout_seconds and task.interrupt_sent is None:
                    # Interrupt the controller only so it can checkpoint while its
                    # worker pool remains alive; TERM/KILL below still target the group.
                    task.process.send_signal(signal.SIGINT)
                    task.interrupt_sent = now
                elif code is None and task.interrupt_sent is not None and now - task.interrupt_sent >= 30:
                    os.killpg(task.process.pid, signal.SIGTERM)
                    task.interrupt_sent = now + 10_000  # Send TERM once; KILL handled below.
                elif code is None and task.interrupt_sent is not None and task.interrupt_sent > now + 1000 and elapsed >= args.timeout_seconds + 45:
                    os.killpg(task.process.pid, signal.SIGKILL)
                if code is not None:
                    exit_codes[problem] = code
                    if task.interrupt_sent is not None:
                        record_orchestration_failure(task, "timeout", code)
                    elif code != 0:
                        record_orchestration_failure(task, "failed", code)
                    task.log_handle.close()
                    del running[problem]
            if running:
                time.sleep(1)
    finally:
        for task in running.values():
            if task.process.poll() is None:
                os.killpg(task.process.pid, signal.SIGTERM)
            task.log_handle.close()
    return exit_codes


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--methods", default="pysr,udsr")
    parser.add_argument("--problems", default=",".join(PROBLEMS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=6000)
    parser.add_argument("--udsr-samples", type=int, default=800000)
    parser.add_argument("--pysr-evals", type=int, default=800000)
    parser.add_argument("--cpus-per-task", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Override budgets to 60 seconds/1024 samples")
    parser.add_argument("--results-root", type=Path, default=Path("results/baselines"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--pysr-python", type=Path, default=DEFAULT_PYTHONS["pysr"])
    parser.add_argument("--udsr-python", type=Path, default=DEFAULT_PYTHONS["udsr"])
    parser.add_argument("--udsr-source", type=Path, default=Path("external/deep-symbolic-optimization"))
    parser.add_argument("--julia-executable", type=Path, default=Path("/root/.cache/llmsr-baselines/julia-runtime-1.12.6/bin/julia"))
    parser.add_argument("--juliapkg-project", type=Path, default=Path("/root/.cache/llmsr-baselines/pyjuliapkg"))
    parser.add_argument("--julia-depot", type=Path, default=Path("/root/.cache/llmsr-baselines/julia-depot"))
    args = parser.parse_args()
    methods = parse_csv(args.methods, METHODS)
    problems = parse_csv(args.problems, PROBLEMS)
    if args.smoke:
        args.timeout_seconds = min(args.timeout_seconds, 60)
        args.udsr_samples = min(args.udsr_samples, 1024)
        args.pysr_evals = min(args.pysr_evals, 1024)
        args.results_root = args.results_root / "smoke"
    args.results_root.mkdir(parents=True, exist_ok=True)

    manifest_path = args.results_root / "run_manifest.json"
    previous = {}
    if args.resume and manifest_path.exists():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
    manifest = {
        "methods": list(dict.fromkeys((previous.get("methods") or []) + methods)),
        "problems": list(dict.fromkeys((previous.get("problems") or []) + problems)),
        "seed": args.seed,
        "timeout_seconds": args.timeout_seconds,
        "udsr_samples": args.udsr_samples,
        "pysr_evals": args.pysr_evals,
        "cpus_per_task": args.cpus_per_task,
        "smoke": args.smoke,
        "started_at_epoch": previous.get("started_at_epoch", time.time()),
        "remote_push_performed": False,
        "exit_codes": previous.get("exit_codes") or {},
        "invocations": (previous.get("invocations") or []) + [{
            "methods": methods,
            "problems": problems,
            "started_at_epoch": time.time(),
        }],
    }
    atomic_json(manifest_path, manifest)
    for method in methods:  # Methods sequential; four problems parallel within each.
        executable = Path(args.pysr_python if method == "pysr" else args.udsr_python)
        if not executable.is_file():
            manifest["exit_codes"][method] = {problem: None for problem in problems}
            manifest.setdefault("environment_errors", {})[method] = f"Missing interpreter: {executable}"
            atomic_json(manifest_path, manifest)
            continue
        codes = run_method(method, problems, args)
        manifest["exit_codes"][method] = codes
        atomic_json(manifest_path, manifest)
    manifest["finished_at_epoch"] = time.time()
    atomic_json(manifest_path, manifest)

    failed = {
        method: values for method, values in manifest["exit_codes"].items()
        if any(code != 0 for code in values.values())
    }
    if failed:
        raise SystemExit(f"Baseline tasks failed or were unavailable: {failed}")
    if not args.smoke:
        subprocess.run(
            [sys.executable, "summarize_baselines.py", "--results-root", str(args.results_root)],
            cwd=str(REPOSITORY),
            check=True,
        )


if __name__ == "__main__":
    main()
