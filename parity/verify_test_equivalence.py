#!/usr/bin/env python3
"""Audit source-derived test data and standalone verifier against Harbor tasks."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from parity.run_opencode_parity import (  # noqa: E402
    clamp_timeout,
    load_problem,
    prepare_test_cases,
)


TIMEOUT_PATTERN = re.compile(
    r'TIMEOUT_SEC = int\(os\.environ\.get\("TIMEOUT_SEC", "(\d+)"\)\)'
)


def normalized_verifier(text: str) -> str:
    return TIMEOUT_PATTERN.sub(
        'TIMEOUT_SEC = int(os.environ.get("TIMEOUT_SEC", "__TIMEOUT__"))', text
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=Path("parity/harbor_unicode_399.json")
    )
    parser.add_argument(
        "--problems-dir", type=Path, default=Path("parity_data/problems")
    )
    parser.add_argument(
        "--harbor-dataset", type=Path, default=Path("../harbor/datasets/unicode")
    )
    args = parser.parse_args()

    rows = json.loads(args.manifest.read_text(encoding="utf-8"))["tasks"]
    standalone = normalized_verifier(
        Path("parity/harbor_equivalent_verifier.py").read_text(encoding="utf-8")
    )
    total_cases = 0
    for index, row in enumerate(rows, start=1):
        problem = load_problem(args.problems_dir, row)
        source_cases, _ = prepare_test_cases(problem)
        tests_dir = args.harbor_dataset / row["task_id"] / "tests"
        harbor_cases = json.loads(
            (tests_dir / "test_cases.json").read_text(encoding="utf-8")
        )
        if source_cases != harbor_cases:
            raise RuntimeError(f"Testcase mismatch for {row['task_id']}")

        harbor_verifier_text = (tests_dir / "test_runner.py").read_text(
            encoding="utf-8"
        )
        match = TIMEOUT_PATTERN.search(harbor_verifier_text)
        if not match:
            raise RuntimeError(f"Cannot read timeout for {row['task_id']}")
        source_timeout = clamp_timeout(problem.get("time_limits", 10))
        if source_timeout != int(match.group(1)):
            raise RuntimeError(
                f"Timeout mismatch for {row['task_id']}: "
                f"source={source_timeout}, Harbor={match.group(1)}"
            )
        if normalized_verifier(harbor_verifier_text) != standalone:
            raise RuntimeError(f"Verifier implementation mismatch for {row['task_id']}")

        total_cases += len(source_cases)
        if index % 25 == 0 or index == len(rows):
            print(f"verified={index}/{len(rows)} testcases={total_cases}", flush=True)

    print(
        f"PASS: all {len(rows)} source rows, testcases, timeouts, and verifier "
        "implementations match Harbor"
    )


if __name__ == "__main__":
    main()
