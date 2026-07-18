#!/usr/bin/env python3
"""Show partial or completed statistics for an OpenCode parity run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from parity.run_opencode_parity import aggregate_results  # noqa: E402


def percentage(value: float | None) -> str:
    return f"{value:.2%}" if value is not None else "-"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    config_path = args.output_dir / "run_config.json"
    if not config_path.is_file():
        raise SystemExit(f"Missing {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    result_paths = sorted((args.output_dir / "tasks").glob("*/result.json"))
    results = [json.loads(path.read_text(encoding="utf-8")) for path in result_paths]
    aggregate = aggregate_results(results)
    finished = len(results)
    planned = int(config["selected_task_count"])

    print(
        f"finished={finished}/{planned} running_or_pending={planned - finished} "
        f"completed={aggregate['completed']} errors={aggregate['errors']}"
    )
    print(
        f"tasks={aggregate['passed_tasks']}/{aggregate['completed']} "
        f"({percentage(aggregate['task_pass_rate'])})"
    )
    print(
        f"testcases={aggregate['test_cases_passed']}/"
        f"{aggregate['test_cases_total']} "
        f"({percentage(aggregate['test_case_pass_rate'])})"
    )
if __name__ == "__main__":
    main()
