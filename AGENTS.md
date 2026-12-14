# AGENTS.md

Guidance for agents working in this repo. The science lives in `PINO-Class-Project v2.md` and `PINO-Research-Extension.md`. This file only records how to work in the code.

## Project

`uq-pino` tests whether physics-informed training suppresses predictive uncertainty on a periodic Poisson problem with hidden forcing (Setting 2). The installable package is `src/uq_pino` (import `uq_pino`). Python `>=3.11`. Dependencies and pytest config are in `pyproject.toml`. The lockfile is `uv.lock`.

| Path | Role |
| --- | --- |
| `src/uq_pino/` | Library: Poisson setting, Fourier helpers, losses, models, training, gates, pilot |
| `scripts/check_math.py` | Section 5.1 mathematical checks |
| `scripts/train_baselines.py` | Section 5.2 baselines, recovery gates, and the shared physics weight |
| `scripts/train_recovery.py` | Fixed versus refreshed training labels at the frozen weight. Seed 0 (default) is development. `--seed N --all-arms` runs a replication seed under the frozen protocol |
| `scripts/colab_train.sh` | Run baselines or `--recovery` on Colab and pull `runs/` and `data/` back |
| `scripts/agent_log.py` | Append and read the sequential agent event log |
| `tests/` | Pytest. Math checks and a short training path |
| `data/` | Generated splits (`*.pt`). Rebuild; do not hand-edit |
| `runs/` | Checkpoints and JSON logs. Local artifacts |
| `agent/events.jsonl` | Append-only handoff log. Local. One JSON object per line |

## Commands

From the repo root, with the uv environment:

```bash
uv run pytest
uv run python scripts/check_math.py
uv run python scripts/train_baselines.py --smoke
uv run python scripts/train_recovery.py --smoke
uv run python scripts/train_recovery.py --seed 1 --all-arms
uv run python scripts/agent_log.py show
uv run python scripts/agent_log.py append
```

`append` reads one handoff object from stdin and writes one line to `agent/events.jsonl`.

`--smoke` is a pipeline check, not a scientific run. Full training defaults are in `scripts/train_baselines.py` (`--n-train 1000`, linear 80 epochs, FNO 40 epochs). A failed FNO recovery gate does not choose lambda. One latent-RMS or epoch-budget change is a rerun (`--latent-rms`, `--fno-epochs`), not an automatic search.

## Working rules

- The test split is written, then left untouched. Gates and the physics-weight pilot use validation only.
- Recovery defaults to paired data-only fits. Use `--all-arms` for exploratory physics comparisons. The fresh branch changes training labels after the shared first epoch and stays separate from the fixed-pair project protocol.
- Do not rescale lambda by the number of physics draws `M`.
- Seed 0 is development only. The replication protocol is frozen in `PINO-Class-Project v2.md` (Frozen protocol for replication): FNO lr 2e-4, validation every 25 steps in the first FNO epoch, and FNO checkpoints at steps 250 and 375 plus selected and final. `scripts/train_recovery.py` has these defaults (`--fno-save-steps`). Run replication seeds with `train_recovery.py --seed N --all-arms`, not `train_baselines.py`, which reruns the lambda pilot and defaults to attempt_004's FNO lr of 1e-3. Replication carries `lambda_orig` from attempt_004 and sets `lambda_scaled = lambda_orig * sigma_u` per split. Do not tune before replication.
- Keep Fourier conventions in code: `rfft2` conjugate symmetry on `k_y = 0`, Hermitian weights (interior columns 2, DC and Nyquist 1), and `H+` of 336 hidden representatives. `tests/test_math_checks.py` and `scripts/check_math.py` are the check for these.
- Both models (linear Fourier operator, then latent FNO) and the six physics arms stay matched on the combined energy score. Do not drop an arm or model to make a run pass.
- Training writes a new `runs/.../attempt_NNN/` directory. Do not overwrite an existing attempt.
- Prefer a focused change in the module that already owns the behavior. `train.py` owns the fit; `gates.py` owns recovery gates; `pilot.py` owns the shared lambda; `poisson.py` owns Setting 2.

## Handoff schema

When one agent hands work to another, the handoff is one JSON object and nothing else the receiver must parse. Prose around it is optional for a human. Required facts live only in the object. Schema id is `uq-pino.agent-task/v1`. A receiver rejects any other `schema` value.

Every payload includes every key below. Use `""`, `{}`, or `[]` when a value is empty. Do not omit a key, and do not add a key at the top level. `inputs` and `outputs` may contain whatever keys the task needs. Strings are UTF-8. Numbers are JSON numbers (`null` for a missing or non-finite number, never `NaN`). Paths in `artifacts` are repo-relative and must exist at send time.

| Key | Type | Rule |
| --- | --- | --- |
| `schema` | string | Always `"uq-pino.agent-task/v1"` |
| `task_id` | string | Stable id, `[a-z0-9]+([._-][a-z0-9]+)*`. Reuse it for every message about that task. A subtask uses a new id and lists the parent in `depends_on` |
| `status` | string | One of `pending`, `in_progress`, `blocked`, `done`, `failed` |
| `inputs` | object | Facts the worker needs. Include paths, commands, seeds, and acceptance checks |
| `outputs` | object | Results. Required to be non-empty when `status` is `done`. `{}` otherwise unless partial results exist |
| `rationale` | string | Why the status and outputs are what they are. One string, not a nested object |
| `artifacts` | string array | Files or directories produced or relied on |
| `blockers` | string array | Non-empty when `status` is `blocked`. `[]` otherwise |
| `depends_on` | string array | `task_id`s that must be `done` first. `[]` if none |

`pending` means not started. `in_progress` means started. `blocked` means a named blocker stops the work. `done` means `outputs` satisfies `inputs`. `failed` means the attempt finished without those outputs.

```json
{
  "schema": "uq-pino.agent-task/v1",
  "task_id": "math-checks",
  "status": "done",
  "inputs": {
    "command": "uv run python scripts/check_math.py",
    "accept": "exit code 0"
  },
  "outputs": {
    "exit_code": 0
  },
  "rationale": "Section 5.1 checks passed on the current tree.",
  "artifacts": [],
  "blockers": [],
  "depends_on": []
}
```

## Event log

Agents share state through `agent/events.jsonl`, not by running at the same time. Read it with `show` before doing anything. The latest line for a `task_id` is that task's state. One task may be open (`pending`, `in_progress`, or `blocked`). Finish it, or continue the same `task_id`, before opening another.

Write a line only through `scripts/agent_log.py append`. Do not edit or delete earlier lines. Append when work starts (`in_progress`) and again on each status change. Put the action in `inputs` and `outputs`. Do not log every tool call.

Allowed moves:

| From | To |
| --- | --- |
| new task | `pending`, `in_progress` |
| `pending` | `in_progress`, `blocked`, `failed` |
| `in_progress` | `in_progress`, `blocked`, `done`, `failed` |
| `blocked` | `in_progress`, `blocked`, `failed` |
| `done`, `failed` | no further line for that `task_id` |

Each line is one `uq-pino.agent-task/v1` object from the handoff schema. `depends_on` entries must already be `done`. The script rejects a second open task, a bad schema, a missing artifact, and an illegal move.

## Update rules

Update this file in the same change when any of these become true:

1. A command above no longer runs the tests, math checks, or training.
2. A new script, package module, or top-level directory is the supported way to do something this file already describes.
3. A generated path (`data/`, `runs/`, caches) should newly be committed or ignored. Change `.gitignore` in that same change.
4. You learned a constraint that a later agent would otherwise violate (split usage, lambda, Fourier layout, attempt directories).
5. The handoff schema gains, drops, or retypes a field. Bump the `schema` version in that same edit (`v1` to `v2`) and keep one version current. Do not send two versions.

Leave this file unchanged when:

- You only change numerical results, seeds, or logs under `runs/`.
- The research question, propositions, or experiment design change. Edit `PINO-Class-Project v2.md` or `PINO-Research-Extension.md` instead, and point here only if the code workflow changes.
- The note is a one-off task, a preference, or something already enforced by a test.

When you do edit this file: keep it short, name the path or command, and check the claim against the code before writing it. Delete a rule that the code no longer follows.
