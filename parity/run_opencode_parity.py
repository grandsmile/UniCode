#!/usr/bin/env python3
"""Run the exact Harbor-selected UniCode tasks with the OpenCode CLI agent."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

DEFAULT_IMAGE = "unicode-opencode-parity:1.18.3"
DEFAULT_MODEL = "openai/gpt-4.1-mini"
HARBOR_VERIFIER = "standalone-byte-identical-harbor-verifier-v1"
_write_lock = threading.Lock()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=Path("parity/harbor_unicode_399.json")
    )
    parser.add_argument(
        "--harbor-dataset",
        type=Path,
        default=Path("../harbor/datasets/unicode"),
        help="Deprecated compatibility option; not used during scoring.",
    )
    parser.add_argument(
        "--problems-dir",
        type=Path,
        default=Path("parity_data/problems"),
        help="Selected problems extracted directly from the UniCode HF dataset.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument(
        "--rerun-errors",
        action="store_true",
        help="Rerun error entries; completed reward-zero tasks remain cached.",
    )
    return parser.parse_args()


def clamp_timeout(value: Any, default: int = 10) -> int:
    try:
        timeout = int(value)
    except Exception:
        timeout = default
    if timeout <= 0:
        timeout = default
    return min(max(timeout, 2), 30)


def load_problem(problems_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    path = problems_dir / f"{row['task_id']}.json"
    problem = json.loads(path.read_text(encoding="utf-8"))
    actual = (
        problem.get("_source_file"),
        int(problem.get("_line_no", 0)),
        str(problem.get("problem_id", "")),
    )
    expected = (
        row["source_file"],
        int(row["line_no"]),
        str(row["original_problem_id"]),
    )
    if actual != expected:
        raise RuntimeError(f"Source identity mismatch: expected={expected}, actual={actual}")
    return problem


def prepare_test_cases(
    problem: dict[str, Any],
) -> tuple[list[dict[str, str]], list[str]]:
    cases: list[dict[str, str]] = []
    categories: list[str] = []
    seen: set[tuple[str, str]] = set()
    for field, category in (
        ("adv_test_cases", "adv"),
        ("rand_test_cases", "rand"),
        ("corner_test_cases", "corner"),
    ):
        raw_cases = problem.get(field)
        if not isinstance(raw_cases, list):
            continue
        for raw_case in raw_cases:
            if not isinstance(raw_case, dict):
                continue
            item = {
                "input": str(raw_case.get("input", "")),
                "output": str(raw_case.get("output", "")),
            }
            key = (item["input"], item["output"])
            if key in seen:
                continue
            seen.add(key)
            cases.append(item)
            categories.append(category)
    return cases, categories


def run_harbor_verifier(
    row: dict[str, Any], args: argparse.Namespace, task_dir: Path, workspace: Path
) -> dict[str, Any]:
    problem = load_problem(args.problems_dir, row)
    test_cases, categories = prepare_test_cases(problem)
    if not test_cases:
        raise RuntimeError("No usable test cases in selected UniCode source row")
    timeout_sec = clamp_timeout(problem.get("time_limits", 10))
    verifier_script = Path(__file__).with_name("harbor_equivalent_verifier.py").resolve()
    verifier_dir = task_dir / "verifier"
    if verifier_dir.exists():
        shutil.rmtree(verifier_dir)
    verifier_dir.mkdir()

    container_name = f"unicode-verifier-{row['task_id'][:46]}-{uuid.uuid4().hex[:6]}"
    with tempfile.TemporaryDirectory(prefix="unicode_parity_tests_") as temporary:
        temporary_tests_dir = Path(temporary)
        test_cases_path = temporary_tests_dir / "test_cases.json"
        test_cases_path.write_text(
            json.dumps(test_cases, ensure_ascii=False), encoding="utf-8"
        )
        shutil.copy2(verifier_script, temporary_tests_dir / "test_runner.py")
        command = [
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            "--cpus",
            "1",
            "--memory",
            "2048m",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--env",
            f"TIMEOUT_SEC={timeout_sec}",
            "--env",
            "REWARD_MODE=all_or_nothing",
            "--env",
            "COMPARE_MODE=smart",
            "--env",
            "ABS_TOL=1e-06",
            "--env",
            "REL_TOL=1e-06",
            "--volume",
            f"{workspace.resolve()}:/workspace",
            "--volume",
            f"{temporary_tests_dir.resolve()}:/tests:ro",
            "--volume",
            f"{verifier_dir.resolve()}:/logs/verifier",
            "python:3.10-slim",
            "python3",
            "/tests/test_runner.py",
        ]
        try:
            completed = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=600,
                check=False,
            )
        except subprocess.TimeoutExpired:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            raise RuntimeError("Standalone Harbor-equivalent verifier timed out")

    (verifier_dir / "container-output.txt").write_text(
        completed.stdout, encoding="utf-8"
    )
    summary_path = verifier_dir / "summary.json"
    if completed.returncode != 0:
        raise RuntimeError(
            f"Harbor verifier exited with status {completed.returncode}: "
            f"{completed.stdout[-1000:]}"
        )
    if not summary_path.is_file():
        raise RuntimeError("Harbor verifier did not write summary.json")

    harbor_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    passed = int(harbor_summary.get("passed", 0))
    total = int(harbor_summary.get("total", 0))
    reward = float(harbor_summary.get("reward", 0.0))
    if total != len(test_cases):
        raise RuntimeError(f"Verifier total mismatch: {total} != {len(test_cases)}")
    failed_log = (verifier_dir / "test-stdout.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    failed_indexes = {
        int(match) for match in re.findall(r"\[case (\d+)\]", failed_log)
    }
    groups: dict[str, dict[str, int]] = {}
    for index, category in enumerate(categories):
        group = groups.setdefault(category, {"passed": 0, "total": 0})
        group["total"] += 1
        if index not in failed_indexes:
            group["passed"] += 1
    return {
        "valid": reward == 1.0,
        "passed_total": passed,
        "total_total": total,
        "failed_types": [],
        "groups": groups,
        "timeout_sec": timeout_sec,
        "source": "grandsmile/Generative_Coding_Dataset",
        "harbor_summary": harbor_summary,
    }


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def read_agent_errors(log_path: Path) -> list[str]:
    errors: list[str] = []
    if not log_path.is_file():
        return errors
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") != "error":
            continue
        error = event.get("error")
        if isinstance(error, dict):
            data = error.get("data")
            message = data.get("message") if isinstance(data, dict) else None
            errors.append(str(message or error.get("name") or error))
        else:
            errors.append(str(error))
    return errors


FATAL_API_ERROR_MARKERS = (
    "insufficient_quota",
    "insufficient quota",
    "insufficient credit",
    "insufficient balance",
    "credit balance",
    "balance is insufficient",
    "out of credits",
    "exceeded your current quota",
    "billing hard limit",
    "billing details",
    "payment required",
    "status 402",
    "status code: 402",
    '"status":402',
    "error 402",
    "invalid api key",
    "incorrect api key",
    "authentication failed",
    "unauthorized",
    "status 401",
    "status code: 401",
    '"status":401',
    "error 401",
    "余额不足",
    "额度不足",
    "欠费",
)


def fatal_api_error(result: dict[str, Any]) -> str | None:
    if result.get("status") != "error":
        return None
    parts = [str(result.get("error", "")), str(result.get("agent_log_tail", ""))]
    parts.extend(str(message) for message in result.get("agent_errors", []))
    message = "\n".join(parts).lower()
    for marker in FATAL_API_ERROR_MARKERS:
        if marker in message:
            return f"Detected fatal API error marker {marker!r}: {message[-1000:]}"
    return None


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [result for result in results if result.get("status") == "completed"]
    passed_tasks = sum(result.get("reward") == 1.0 for result in completed)
    test_cases_passed = sum(
        int(result.get("validation", {}).get("passed_total", 0))
        for result in completed
    )
    test_cases_total = sum(
        int(result.get("validation", {}).get("total_total", 0))
        for result in completed
    )
    return {
        "completed": len(completed),
        "errors": len(results) - len(completed),
        "passed_tasks": passed_tasks,
        "task_pass_rate": passed_tasks / len(completed) if completed else None,
        "test_cases_passed": test_cases_passed,
        "test_cases_total": test_cases_total,
        "test_case_pass_rate": (
            test_cases_passed / test_cases_total if test_cases_total else None
        ),
    }


def format_progress(result: dict[str, Any], results: list[dict[str, Any]]) -> str:
    if result.get("status") == "error":
        outcome = "ERROR"
        case_text = "tests=-"
    else:
        outcome = "PASS" if result.get("reward") == 1.0 else "FAIL"
        validation = result.get("validation", {})
        case_text = (
            f"tests={validation.get('passed_total', 0)}/"
            f"{validation.get('total_total', 0)}"
        )
    aggregate = aggregate_results(results)
    task_rate = aggregate["task_pass_rate"]
    case_rate = aggregate["test_case_pass_rate"]
    task_rate_text = f"{task_rate:.2%}" if task_rate is not None else "-"
    case_rate_text = f"{case_rate:.2%}" if case_rate is not None else "-"
    return (
        f"{outcome} {result['task_id']} {case_text} "
        f"task_pass={aggregate['passed_tasks']}/{aggregate['completed']} "
        f"({task_rate_text}) case_pass={aggregate['test_cases_passed']}/"
        f"{aggregate['test_cases_total']} ({case_rate_text}) "
        f"errors={aggregate['errors']}"
    )


def run_task(
    row: dict[str, Any], args: argparse.Namespace, api_key: str, base_url: str
) -> dict[str, Any]:
    task_dir = args.output_dir / "tasks" / row["task_id"]
    workspace = task_dir / "workspace"
    result_path = task_dir / "result.json"
    task_dir.mkdir(parents=True, exist_ok=True)

    if result_path.is_file():
        previous = json.loads(result_path.read_text(encoding="utf-8"))
        if (
            previous.get("status") == "completed"
            and previous.get("verifier") == HARBOR_VERIFIER
        ):
            return previous
        if previous.get("status") == "error" and not args.rerun_errors:
            return previous
        if (
            previous.get("status") == "completed"
            and (workspace / "solution.py").is_file()
        ):
            validation = run_harbor_verifier(row, args, task_dir, workspace)
            previous.update(
                verifier=HARBOR_VERIFIER,
                reward=1.0 if validation["valid"] else 0.0,
                validation=validation,
                revalidated_at=time.time(),
            )
            write_json(result_path, previous)
            with _write_lock:
                with (args.output_dir / "results.jsonl").open(
                    "a", encoding="utf-8"
                ) as out:
                    out.write(json.dumps(previous, ensure_ascii=False) + "\n")
            return previous

    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir()
    home_dir = task_dir / "opencode-home"
    config_dir = home_dir / ".config" / "opencode"
    config_dir.mkdir(parents=True, exist_ok=True)
    provider, model_id = args.model.split("/", 1)
    config = {
        "provider": {
            provider: {
                "models": {model_id: {}},
                "options": {"baseURL": base_url},
            }
        }
    }
    write_json(config_dir / "opencode.json", config)

    prompt = row["prompt"]
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    if prompt_hash != row["prompt_sha256"]:
        raise RuntimeError(f"Prompt checksum mismatch for {row['task_id']}")

    container_name = (
        f"unicode-parity-{row['task_id'][:48]}-{uuid.uuid4().hex[:6]}"
    )
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--cpus",
        "1",
        "--memory",
        "2048m",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--env",
        "OPENAI_API_KEY",
        "--env",
        "OPENAI_BASE_URL",
        "--env",
        "OPENCODE_FAKE_VCS=git",
        "--env",
        "HOME=/home/agent",
        "--volume",
        f"{workspace.resolve()}:/workspace",
        "--volume",
        f"{home_dir.resolve()}:/home/agent",
        args.image,
        "opencode",
        f"--model={args.model}",
        "run",
        "--format=json",
        "--thinking",
        "--dangerously-skip-permissions",
        "--",
        prompt,
    ]
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = api_key
    env["OPENAI_BASE_URL"] = base_url
    started = time.time()

    log_path = task_dir / "opencode.jsonl"
    with _write_lock:
        print(
            f"START {row['task_id']} container={container_name} log={log_path}",
            flush=True,
        )
    with log_path.open("w", encoding="utf-8") as agent_log:
        try:
            completed = subprocess.run(
                command,
                stdout=agent_log,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                timeout=args.timeout,
                check=False,
            )
            return_code = completed.returncode
        except subprocess.TimeoutExpired:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return_code = 124

    agent_errors = read_agent_errors(log_path)
    agent_log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    solution_path = workspace / "solution.py"
    result: dict[str, Any] = {
        "task_id": row["task_id"],
        "source_file": row["source_file"],
        "line_no": row["line_no"],
        "original_problem_id": row["original_problem_id"],
        "model": args.model,
        "image": args.image,
        "prompt_sha256": prompt_hash,
        "agent_return_code": return_code,
        "agent_errors": agent_errors,
        "verifier": HARBOR_VERIFIER,
        "elapsed_seconds": round(time.time() - started, 3),
        "timestamp": time.time(),
    }

    if return_code != 0 or agent_errors or not solution_path.is_file():
        result.update(
            status="error",
            reward=None,
            agent_log_tail=agent_log_tail,
            error=(
                f"OpenCode exited with status {return_code}"
                if return_code != 0
                else (
                    "OpenCode emitted error event(s): " + "; ".join(agent_errors[:3])
                    if agent_errors
                    else "OpenCode did not create /workspace/solution.py"
                )
            ),
        )
    else:
        validation = run_harbor_verifier(row, args, task_dir, workspace)
        result.update(
            status="completed",
            reward=1.0 if validation["valid"] else 0.0,
            validation=validation,
        )

    write_json(result_path, result)
    with _write_lock:
        with (args.output_dir / "results.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
    return result


def main() -> int:
    args = parse_args()
    if "/" not in args.model:
        raise SystemExit("--model must have provider/model form")
    api_key = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL")
    if not api_key or not base_url:
        raise SystemExit("Export OPENAI_API_KEY and OPENAI_BASE_URL before running")
    if shutil.which("docker") is None:
        raise SystemExit("docker is required")

    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    rows = manifest["tasks"]
    if args.task_id:
        wanted = set(args.task_id)
        rows = [row for row in rows if row["task_id"] in wanted]
        missing = wanted - {row["task_id"] for row in rows}
        if missing:
            raise SystemExit(f"Unknown --task-id values: {sorted(missing)}")
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("No tasks selected")

    missing_problems = sorted(
        row["task_id"]
        for row in rows
        if not (args.problems_dir / f"{row['task_id']}.json").is_file()
    )
    if missing_problems:
        raise SystemExit(
            f"Missing {len(missing_problems)} selected UniCode source rows under "
            f"{args.problems_dir}. Run parity/download_selected_data.py."
        )
    verifier_script = Path(__file__).with_name("harbor_equivalent_verifier.py")
    if not verifier_script.is_file():
        raise SystemExit(f"Missing standalone verifier: {verifier_script}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "manifest_task_count": manifest["task_count"],
        "selected_task_count": len(rows),
        "model": args.model,
        "image": args.image,
        "verifier": HARBOR_VERIFIER,
        "verifier_sha256": hashlib.sha256(verifier_script.read_bytes()).hexdigest(),
        "problems_dir": str(args.problems_dir.resolve()),
        "base_url": base_url,
        "max_workers": args.max_workers,
    }
    config_path = args.output_dir / "run_config.json"
    if config_path.is_file():
        previous_config = json.loads(config_path.read_text(encoding="utf-8"))
        incompatible = {
            key: (previous_config.get(key), value)
            for key, value in metadata.items()
            if key not in ("max_workers", "verifier")
            and previous_config.get(key, value) != value
        }
        if incompatible:
            raise SystemExit(
                "Refusing to mix different settings in one output directory: "
                + json.dumps(incompatible, ensure_ascii=False)
            )
    write_json(config_path, metadata)

    results: list[dict[str, Any]] = []
    stop_reason: str | None = None
    next_row_index = 0

    def submit_available(
        pool: concurrent.futures.ThreadPoolExecutor,
        futures: dict[concurrent.futures.Future, dict[str, Any]],
    ) -> None:
        nonlocal next_row_index
        while len(futures) < args.max_workers and next_row_index < len(rows):
            row = rows[next_row_index]
            next_row_index += 1
            future = pool.submit(run_task, row, args, api_key, base_url)
            futures[future] = row

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures: dict[concurrent.futures.Future, dict[str, Any]] = {}
        submit_available(pool, futures)
        while futures:
            done, _ = concurrent.futures.wait(
                futures, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for future in done:
                row = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    result = {
                        "task_id": row["task_id"],
                        "source_file": row["source_file"],
                        "line_no": row["line_no"],
                        "original_problem_id": row["original_problem_id"],
                        "model": args.model,
                        "image": args.image,
                        "verifier": HARBOR_VERIFIER,
                        "status": "error",
                        "reward": None,
                        "error": f"{type(exc).__name__}: {exc}",
                        "timestamp": time.time(),
                    }
                    task_dir = args.output_dir / "tasks" / row["task_id"]
                    task_dir.mkdir(parents=True, exist_ok=True)
                    write_json(task_dir / "result.json", result)
                    with _write_lock:
                        with (args.output_dir / "results.jsonl").open(
                            "a", encoding="utf-8"
                        ) as out:
                            out.write(json.dumps(result, ensure_ascii=False) + "\n")
                results.append(result)
                print(
                    f"[{len(results)}/{len(rows)}] "
                    f"{format_progress(result, results)}",
                    flush=True,
                )
                detected = fatal_api_error(result)
                if detected and stop_reason is None:
                    stop_reason = detected
                    print(
                        "\nFATAL API ERROR: stopping submission of new tasks. "
                        "Only tasks already running will be allowed to finish.\n"
                        f"{detected}\n",
                        file=sys.stderr,
                        flush=True,
                    )
            if stop_reason is None:
                submit_available(pool, futures)

    canonical_results = []
    for row in rows:
        result_path = args.output_dir / "tasks" / row["task_id"] / "result.json"
        if result_path.is_file():
            canonical_results.append(json.loads(result_path.read_text(encoding="utf-8")))

    aggregate = aggregate_results(canonical_results)
    summary = {
        **metadata,
        **aggregate,
        "finished": len(canonical_results),
        "remaining": len(rows) - len(canonical_results),
        "stopped_early": stop_reason is not None,
        "stop_reason": stop_reason,
        "passed": aggregate["passed_tasks"],
        "mean": aggregate["task_pass_rate"],
    }
    write_json(
        args.output_dir / "results.json",
        sorted(canonical_results, key=lambda result: result["task_id"]),
    )
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    if stop_reason is not None:
        return 3
    return 0 if summary["errors"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
