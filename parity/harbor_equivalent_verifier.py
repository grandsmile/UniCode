import ast
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

TEST_CASES_PATH = Path(os.environ.get("TEST_CASES_PATH", "/tests/test_cases.json"))
SOLUTION_PATH = Path(os.environ.get("SOLUTION_PATH", "/workspace/solution.py"))

REWARD_DIR = Path(os.environ.get("REWARD_DIR", "/logs/verifier"))
REWARD_TXT_PATH = REWARD_DIR / "reward.txt"
REWARD_JSON_PATH = REWARD_DIR / "reward.json"
SUMMARY_PATH = REWARD_DIR / "summary.json"
STDOUT_LOG_PATH = REWARD_DIR / "test-stdout.txt"
STDERR_LOG_PATH = REWARD_DIR / "test-stderr.txt"

TIMEOUT_SEC = int(os.environ.get("TIMEOUT_SEC", "5"))
REWARD_MODE = os.environ.get("REWARD_MODE", "all_or_nothing").strip().lower()
COMPARE_MODE = os.environ.get("COMPARE_MODE", "smart").strip().lower()
ABS_TOL = float(os.environ.get("ABS_TOL", "1e-06"))
REL_TOL = float(os.environ.get("REL_TOL", "1e-06"))

ALLOW_YESNO_CASE = os.environ.get("ALLOW_YESNO_CASE", "1").lower() not in ("0", "false", "no")
ALLOW_LITERAL_STRUCTURES = os.environ.get("ALLOW_LITERAL_STRUCTURES", "1").lower() not in ("0", "false", "no")

_NUMERIC_TOKEN_RE = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
)


def normalize_newlines(s: Any) -> str:
    return str(s).replace("\r\n", "\n").replace("\r", "\n")


def strip_trailing_spaces_per_line(s: Any) -> str:
    s = normalize_newlines(s)
    return "\n".join(line.rstrip() for line in s.split("\n")).strip()


def tokenize(s: Any) -> list[str]:
    return strip_trailing_spaces_per_line(s).split()


def try_float_token(x: Any) -> float | None:
    text = str(x).strip()
    if text == "":
        return None
    if not _NUMERIC_TOKEN_RE.fullmatch(text):
        return None
    try:
        val = float(text)
    except Exception:
        return None
    if math.isnan(val):
        return None
    return val


def scalar_match(a: Any, b: Any) -> bool:
    a_text = str(a).strip()
    b_text = str(b).strip()

    if a_text == b_text:
        return True

    if ALLOW_YESNO_CASE:
        if a_text.lower() in ("yes", "no") and b_text.lower() in ("yes", "no"):
            return a_text.lower() == b_text.lower()

    a_num = try_float_token(a_text)
    b_num = try_float_token(b_text)
    if a_num is not None and b_num is not None:
        return math.isclose(a_num, b_num, rel_tol=REL_TOL, abs_tol=ABS_TOL)

    return False


def tokens_match(actual_tokens: list[str], expected_tokens: list[str]) -> bool:
    if len(actual_tokens) != len(expected_tokens):
        return False

    for actual, expected in zip(actual_tokens, expected_tokens):
        if actual == expected:
            continue

        if ALLOW_YESNO_CASE:
            if actual.lower() in ("yes", "no") and expected.lower() in ("yes", "no"):
                if actual.lower() == expected.lower():
                    continue
                return False

        actual_num = try_float_token(actual)
        expected_num = try_float_token(expected)
        if actual_num is not None and expected_num is not None:
            if math.isclose(actual_num, expected_num, rel_tol=REL_TOL, abs_tol=ABS_TOL):
                continue

        return False

    return True


def parse_literal(s: str) -> tuple[bool, Any]:
    text = strip_trailing_spaces_per_line(s)
    if text == "":
        return False, None

    try:
        return True, json.loads(text)
    except Exception:
        pass

    try:
        return True, ast.literal_eval(text)
    except Exception:
        return False, None


def structure_match(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) and math.isnan(a):
            return False
        if isinstance(b, float) and math.isnan(b):
            return False
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        try:
            return math.isclose(float(a), float(b), rel_tol=REL_TOL, abs_tol=ABS_TOL)
        except OverflowError:
            return False

    if isinstance(a, str) and isinstance(b, str):
        return scalar_match(a, b)

    if isinstance(a, (int, float, str)) and isinstance(b, (int, float, str)):
        return scalar_match(a, b)

    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(structure_match(x, y) for x, y in zip(a, b))

    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(structure_match(a[k], b[k]) for k in a.keys())

    if isinstance(a, set) and isinstance(b, set):
        if len(a) != len(b):
            return False
        unmatched = list(b)
        for x in a:
            found = False
            for idx, y in enumerate(unmatched):
                if structure_match(x, y):
                    unmatched.pop(idx)
                    found = True
                    break
            if not found:
                return False
        return True

    return str(a).strip() == str(b).strip()


def literal_structure_match(actual: str, expected: str) -> bool:
    ok_a, parsed_a = parse_literal(actual)
    ok_b, parsed_b = parse_literal(expected)
    if not (ok_a and ok_b):
        return False
    return structure_match(parsed_a, parsed_b)


def outputs_match(actual: str, expected: str) -> bool:
    actual_norm = strip_trailing_spaces_per_line(actual)
    expected_norm = strip_trailing_spaces_per_line(expected)

    if actual_norm == expected_norm:
        return True

    if COMPARE_MODE == "strict":
        return False

    actual_tokens = tokenize(actual_norm)
    expected_tokens = tokenize(expected_norm)

    if COMPARE_MODE in ("smart", "tokens", "tokens_or_numeric"):
        if actual_tokens == expected_tokens:
            return True

    if COMPARE_MODE in ("smart", "numeric", "tokens_or_numeric"):
        if tokens_match(actual_tokens, expected_tokens):
            return True

    if COMPARE_MODE == "smart" and ALLOW_LITERAL_STRUCTURES:
        if literal_structure_match(actual_norm, expected_norm):
            return True

    return False


def write_reward(score: float, passed: int = 0, total: int = 0, error: str | None = None) -> None:
    REWARD_DIR.mkdir(parents=True, exist_ok=True)

    score = float(score)
    REWARD_TXT_PATH.write_text(f"{score}\n", encoding="utf-8")
    REWARD_JSON_PATH.write_text(
        json.dumps({"reward": score}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "reward": score,
        "passed": int(passed),
        "total": int(total),
        "reward_mode": REWARD_MODE,
        "compare_mode": COMPARE_MODE,
        "abs_tol": ABS_TOL,
        "rel_tol": REL_TOL,
        "allow_yesno_case": ALLOW_YESNO_CASE,
        "allow_literal_structures": ALLOW_LITERAL_STRUCTURES,
    }

    if error:
        summary["error"] = error

    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def run_tests() -> None:
    if not SOLUTION_PATH.exists():
        write_reward(0.0, error=f"Missing solution file: {SOLUTION_PATH}")
        return

    try:
        test_cases = json.loads(TEST_CASES_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        write_reward(0.0, error=f"Failed to read test cases: {e}")
        return

    if not isinstance(test_cases, list) or len(test_cases) == 0:
        write_reward(0.0, error="No test cases")
        return

    passed_count = 0
    total_count = len(test_cases)

    stdout_logs = []
    stderr_logs = []

    for idx, tc in enumerate(test_cases):
        stdin_data = str(tc.get("input", ""))
        expected_stdout = str(tc.get("output", ""))

        try:
            res = subprocess.run(
                [sys.executable, str(SOLUTION_PATH)],
                input=stdin_data,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=TIMEOUT_SEC,
                cwd="/workspace",
            )
        except subprocess.TimeoutExpired:
            stdout_logs.append(f"[case {idx}] TIMEOUT after {TIMEOUT_SEC} sec")
            continue
        except Exception as e:
            stdout_logs.append(f"[case {idx}] EXCEPTION: {e}")
            continue

        actual_stdout = res.stdout

        if res.returncode == 0 and outputs_match(actual_stdout, expected_stdout):
            passed_count += 1
        else:
            stdout_logs.append(
                f"[case {idx}] FAIL\n"
                f"returncode={res.returncode}\n"
                f"stdin={stdin_data[:1000]!r}\n"
                f"expected={strip_trailing_spaces_per_line(expected_stdout)[:1000]!r}\n"
                f"actual={strip_trailing_spaces_per_line(actual_stdout)[:1000]!r}\n"
            )

            if res.stderr:
                stderr_logs.append(f"[case {idx}] STDERR\n{res.stderr[:2000]}\n")

    STDOUT_LOG_PATH.write_text("\n".join(stdout_logs), encoding="utf-8")
    STDERR_LOG_PATH.write_text("\n".join(stderr_logs), encoding="utf-8")

    if REWARD_MODE in ("proportional", "partial", "case_ratio"):
        final_reward = float(passed_count) / float(total_count)
    else:
        final_reward = 1.0 if passed_count == total_count else 0.0

    write_reward(final_reward, passed=passed_count, total=total_count)


if __name__ == "__main__":
    run_tests()
