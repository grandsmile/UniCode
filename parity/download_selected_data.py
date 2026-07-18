#!/usr/bin/env python3
"""Download source JSONLs and extract only the Harbor-selected problems."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=Path("parity/harbor_unicode_399.json")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("parity_data/problems")
    )
    parser.add_argument(
        "--repo-id", default="grandsmile/Generative_Coding_Dataset"
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    tasks = manifest["tasks"]
    filenames = sorted({row["source_file"] for row in tasks})
    snapshot = Path(
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            allow_patterns=filenames,
        )
    )

    selected_by_file: dict[str, dict[int, dict]] = {}
    for row in tasks:
        selected_by_file.setdefault(row["source_file"], {})[int(row["line_no"])] = row

    args.output_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    for filename in filenames:
        source = snapshot / filename
        if not source.is_file():
            raise FileNotFoundError(f"Dataset snapshot is missing {filename}")
        wanted = selected_by_file[filename]
        with source.open("r", encoding="utf-8", errors="strict") as handle:
            for line_no, text in enumerate(handle, start=1):
                row = wanted.get(line_no)
                if row is None:
                    continue
                problem = json.loads(text)
                actual_id = str(problem.get("problem_id", ""))
                expected_id = str(row["original_problem_id"])
                if actual_id != expected_id:
                    raise RuntimeError(
                        f"Identity mismatch at {filename}:{line_no}: "
                        f"manifest={expected_id!r}, dataset={actual_id!r}"
                    )
                prompt_question = row["prompt"].split("\n\nQUESTION:\n", 1)[1].split(
                    "\n\nEnclose your code within delimiters as follows:\n", 1
                )[0]
                if prompt_question != str(problem.get("question", "")).strip():
                    raise RuntimeError(
                        f"Prompt question mismatch at {filename}:{line_no}"
                    )
                selected_problem = {
                    "_source_file": filename,
                    "_line_no": line_no,
                    "problem_id": actual_id,
                    "question": problem.get("question", ""),
                    "time_limits": problem.get("time_limits", 10),
                    "adv_test_cases": problem.get("adv_test_cases")
                    or [],
                    "rand_test_cases": problem.get("rand_test_cases") or [],
                    "corner_test_cases": problem.get("corner_test_cases") or [],
                }
                destination = args.output_dir / f"{row['task_id']}.json"
                destination.write_text(
                    json.dumps(selected_problem, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                extracted += 1

    if extracted != len(tasks):
        raise RuntimeError(f"Extracted {extracted} tasks, expected {len(tasks)}")
    print(
        f"Extracted {extracted} selected problems from {len(filenames)} files "
        f"into {args.output_dir}"
    )


if __name__ == "__main__":
    main()
