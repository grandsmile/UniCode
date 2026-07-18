# OpenCode parity harness

This harness runs the exact 399-task Harbor selection against the original
UniCode JSONL data. It uses the prompt stored in each Harbor `instruction.md`
and OpenCode `1.18.3` with the same CLI flags used by Harbor.

## One-time setup

From this repository:

```bash
python -m pip install -r parity/requirements.txt

python parity/export_harbor_manifest.py \
  --harbor-dataset ../harbor/datasets/unicode \
  --output parity/harbor_unicode_399.json

python parity/download_selected_data.py

# One-time cross-repository audit; not used during scoring
python parity/verify_test_equivalence.py

docker build \
  -f parity/Dockerfile.opencode \
  --build-arg OPENCODE_VERSION=1.18.3 \
  -t unicode-opencode-parity:1.18.3 .
```

The manifest matches rows by the exact tuple
`(source_file, line_no, original_problem_id)`. `line_no` is one-based;
the original runner's `question_index` is `line_no - 1`. The download step
streams the 20 referenced Hugging Face JSONL files once and extracts only the
399 selected problems into the gitignored `parity_data/problems/` directory.
At scoring time the original runner reads only these source-derived problem
files. It performs the same adv → rand → corner merge, first-seen global
deduplication, timeout clamp, smart output comparison, and all-or-nothing
reward as Harbor. `harbor_equivalent_verifier.py` is a byte-identical frozen
copy of Harbor's generated verifier; it runs independently in this repository.
The audit command verifies all 399 source-derived testcase lists, timeouts, and
normalized verifier implementations against Harbor, then exits.

## Smoke test

Never put API credentials in this repository. Export them in the shell:

```bash
export OPENAI_API_KEY='...'
export OPENAI_BASE_URL='https://litellm.mybigai.ac.cn/v1'

python parity/run_opencode_parity.py \
  --output-dir parity_outputs/smoke \
  --limit 1 \
  --max-workers 1
```

Check that the smoke run has `completed=1` and `errors=0` before starting the
full evaluation.

Every completed task prints one line immediately. For example:

```text
[12/399] FAIL unicode-... tests=8/10 task_pass=3/12 (25.00%) case_pass=91/120 (75.83%) errors=0
```

It also prints a `START` line containing the task id, Docker container name,
and live agent-log path whenever a model task begins.

While a run is active, inspect the OpenCode containers with:

```bash
watch -n 1 "docker ps --filter name=unicode-parity --format 'table {{.Names}}\t{{.Status}}'"
```

Show partial scoring statistics without waiting for the run to finish:

```bash
watch -n 2 python parity/show_status.py parity_outputs/run-1
```

Agent output is written live, so it can also be followed while a task runs:

```bash
tail -f parity_outputs/run-1/tasks/<task-id>/opencode.jsonl
```

## Three independent runs

```bash
python parity/run_opencode_parity.py \
  --output-dir parity_outputs/run-1 --max-workers 4

python parity/run_opencode_parity.py \
  --output-dir parity_outputs/run-2 --max-workers 4

python parity/run_opencode_parity.py \
  --output-dir parity_outputs/run-3 --max-workers 4
```

Each run writes per-task artifacts, `results.jsonl`, `run_config.json`, and
`summary.json`. It refuses to mix a different manifest, model, image, base URL,
or task selection into an existing output directory. Repeating a command with
the same settings resumes that run and skips tasks that already have a result.
Add `--rerun-errors` to retry only infrastructure or agent errors; reward-zero
completed tasks are not retried.

The scheduler keeps at most `--max-workers` tasks in flight instead of queuing
all 399 at once. If an API response contains a fatal balance, quota, billing,
payment, or authentication error, it immediately stops submitting new tasks,
lets only the already-running tasks finish, writes a partial summary with
`stopped_early: true`, and exits with status 3. After replenishing credit or
setting a valid key, repeat the same command with `--rerun-errors`; completed
PASS/FAIL tasks remain cached.

`summary.json` includes both the official all-tests-per-task score
(`task_pass_rate`, also duplicated as `mean`) and the diagnostic testcase-level
score (`test_case_pass_rate`). A task receives reward 1 only when every testcase
for that task passes. The runner retains the first-seen adv/rand/corner category
for diagnostics after applying Harbor's global testcase deduplication.

The model-created program for each task is stored at:

```text
parity_outputs/<run>/tasks/<task-id>/workspace/solution.py
```

The old original-repository functions in root `utils.py` are not used for
parity scoring. Their Harbor-equivalent replacement is the standalone
`parity/harbor_equivalent_verifier.py`. The runner constructs its testcase list
directly from the selected UniCode source row and launches the frozen verifier
in a `python:3.10-slim` container, with the same `/workspace`, `/tests`, and
`/logs/verifier` paths used by Harbor. It does not read Harbor task tests during
scoring.

The complete prompt is deliberately copied from Harbor rather than rebuilt
from the question. Its opening paragraph is:

> You are an expert Python programmer. You will be given a question (problem
> specification) and will generate a correct Python program that matches the
> specification and passes all tests.

The rest of the prompt, including the `/workspace/solution.py` requirement,
must remain present for strict parity with the Harbor runs.
