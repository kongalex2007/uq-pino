# AGENTS.md

Guidance for agents working in this repo. The science lives in `PINO-Class-Project v3.md` and `PINO-Research-Extension v3.md`. Current status and seed-0 development evidence live in `PROJECT-STATUS.md`. Archived historical markdown files live in `oldmd/`. This file only records how to work in the code.

## Project

`uq-pino` tests whether physics-informed training suppresses predictive uncertainty on a periodic Poisson problem with hidden forcing (Setting 2). The installable package is `src/uq_pino` (import `uq_pino`). Python `>=3.11`. Dependencies and pytest config are in `pyproject.toml`. The lockfile is `uv.lock`.

| Path | Role |
| --- | --- |
| `src/uq_pino/` | Library: Part I (Poisson Setting 2, Fourier helpers, losses, models, training, gates, pilot, exact linear population solver) and Part II (dynamic-grid `Part2FNO`/`DeepEnsembleFNO`, Darcy solver, Setting 1 data, Sobolev/Energy Score losses, LLLA, conformal transfer, band metrics, Part II training & figures) |
| `scripts/check_math.py` | Section 5.1 mathematical checks |
| `scripts/train_baselines.py` | Section 5.2 baselines, recovery gates, and the shared physics weight |
| `scripts/train_recovery.py` | Fixed versus refreshed training labels at the frozen weight. Seed 0 (default) is development. `--seed N --all-arms` runs a replication seed under the frozen protocol |
| `scripts/evaluate_recovery.py` | Re-score a complete run on validation (default) or held-out test (`--split test`, frozen replication only), bootstrap paired arms and plot results in `runs/evaluation/` or `runs/test_evaluation/` |
| `scripts/population_optimum.py` | Solve the exact linear population optimum $J_c(b)$ and compare against cached seeds 1–2 held-out test reports under `runs/exploratory/population_optimum/` |
| `scripts/exploratory_lambda_sweep.py` | Exploratory validation-only $\lambda$ sweep for `linear/fixed` on seed 0 (`data/setting2_seed0.pt`, test split untouched) under `runs/exploratory/lambda_sweep/` |
| `scripts/check_part2_math.py` | Part II Stage 0 mathematical, dynamic-grid, LLLA Loewner, Darcy PCG (`256^2` vs `512^2`), and band-measurability verification (`--fast` for quick CI check) |
| `scripts/pilot_part2.py` | Part II Stage 1 timed pilot (spread survival, `unbiased_mean` stability, timed `128^2` Regime B Darcy step, and Stage 2 GPU-hour budget projection) |
| `scripts/train_part2.py` | Part II Stage 2 training CLI (`--experiment`, PNO / `--model-family deep_ensemble`, scale-matched $\tilde\lambda$ sweeps, `--multi-seed-from`) writing to `runs/part2/` |
| `scripts/evaluate_part2.py` | Part II cross-resolution evaluation (`--run`, `--split val\|test`, LLLA, Millard & Stent–Boullé conformal, figures), `--plot-only`, and `--compare` across seeds |
| `scripts/colab_train.sh` | Run Part I (`--recovery`, `--evaluate`) or Part II (`--part2-check`, `--part2-pilot`, `--part2-train`, `--part2-evaluate`) jobs on Colab and pull `runs/` and `data/` back |
| `scripts/vast-train.sh` | Run Part I or Part II jobs (same flags as `colab_train.sh`) on Vast.ai via rsync/SSH and pull new files back without overwriting |
| `scripts/agent_log.py` | Append and read the sequential agent event log |
| `tests/` | Pytest. Part I math/training/recovery/evaluation/population tests and Part II unit & end-to-end smoke pipeline tests |
| `data/` | Generated splits (`*.pt`). Rebuild; do not hand-edit |
| `runs/` | Checkpoints and JSON logs. Local artifacts |
| `agent/` | Agent communication. Primary notes are `agent/<task_id>.md`. `events.jsonl` is the append-only status log. Both are local |
| `oldmd/` | Archived prior plan versions and Phase-1 audit snapshots |

## Commands

From the repo root, with the uv environment:

```bash
uv run pytest
uv run python scripts/check_math.py
uv run python scripts/train_baselines.py --smoke
uv run python scripts/train_recovery.py --smoke
uv run python scripts/check_part2_math.py
uv run python scripts/pilot_part2.py --smoke
uv run python scripts/train_part2.py --experiment poisson_mismatch --smoke
uv run python scripts/agent_log.py show
uv run python scripts/agent_log.py append
```

`append` reads one handoff object from stdin and writes one line to `agent/events.jsonl`.

`--smoke` is a pipeline check, not a scientific run. Full training defaults are in `scripts/train_baselines.py` (`--n-train 1000`, linear 80 epochs, FNO 40 epochs). A failed FNO recovery gate does not choose lambda. One latent-RMS or epoch-budget change is a rerun (`--latent-rms`, `--fno-epochs`), not an automatic search.

## Compute

Run pytest, `scripts/check_math.py`, `scripts/check_part2_math.py`, and `--smoke` on the local machine. Run full training, Part II timed GPU pilots, and full checkpoint scoring on a Colab or Vast.ai GPU.

`scripts/colab_train.sh` and `scripts/vast-train.sh` share the same mode flags. Arguments pass through to `scripts/train_baselines.py`; `--recovery` switches to `scripts/train_recovery.py`, `--evaluate` switches to `scripts/evaluate_recovery.py`, and the Part II flags `--part2-check`, `--part2-pilot`, `--part2-train`, and `--part2-evaluate` dispatch to `scripts/check_part2_math.py`, `scripts/pilot_part2.py`, `scripts/train_part2.py`, and `scripts/evaluate_part2.py`. Both launchers stage target run inputs for evaluation and pull new files under `runs/` and `data/` back without overwriting local files. `COLAB_GPU` defaults to `T4` (`L4`, `G4`, `A100`, `H100`, or `cpu`). `COLAB_KEEP=1` leaves the Colab session up; otherwise the script stops it.

```bash
scripts/colab_train.sh --recovery --seed 1 --all-arms
scripts/colab_train.sh --evaluate --run runs/section_5_2/seed1/attempt_001
COLAB_GPU=A100 scripts/colab_train.sh --recovery --all-arms
scripts/vast-train.sh --part2-pilot
scripts/vast-train.sh --part2-train --experiment poisson_mismatch --seed 0
scripts/vast-train.sh --part2-evaluate --run runs/part2/poisson/poisson_mismatch/seed0/attempt_001
```

Full scoring with `scripts/evaluate_recovery.py` (`--run`, and `--resume` while checkpoints remain) or `scripts/evaluate_part2.py` (`--run`) is a GPU job (`--evaluate` or `--part2-evaluate`, where `--device` defaults to `cuda` on GPU). `--fields`, `--plot-only`, and `--compare` read cached results and may run locally.

## Working rules

- The test split is written, then left untouched. Gates and the physics-weight pilot use validation only.
- Recovery defaults to paired data-only fits. On seed 0 (default), `--all-arms` runs exploratory physics comparisons; on a replication seed (`--seed N`, $N\neq 0$), `--all-arms` with default flags runs the frozen replication protocol. The fresh branch changes training labels after the shared first epoch and stays separate from the fixed-pair primary protocol.
- Refresh draws use `refresh_seed(seed, epoch)` in `scripts/train_recovery.py`. Pair models and arms within an epoch and keep replication streams separate. The historical seed-0 sequence is unchanged.
- `scripts/evaluate_recovery.py` defaults to validation (`--split val`, writing to `runs/evaluation/`) and supports an explicit `--split test` for the single held-out test pass on frozen replication seeds (`seed != 0`, writing to `runs/test_evaluation/`). For cached fields and between-seed reporting see `PROJECT-STATUS.md`. Keep input families paired, never mix validation and test reports in `--compare`, and exclude development runs from replication summaries.
- Do not rescale lambda by the number of physics draws `M`.
- Seed 0 is development only. The replication protocol is frozen in `PINO-Class-Project v3.md` (Frozen protocol for replication): FNO lr 2e-4, validation every 25 steps in the first FNO epoch, and FNO checkpoints at steps 250 and 375 plus selected and final. `scripts/train_recovery.py` has these defaults (`--fno-save-steps`) and saves per-checkpoint `{checkpoint}_eval_fields.pt` alongside `xi_ref` and `lambda_tilde`. Run replication seeds on Colab with `scripts/colab_train.sh --recovery --seed N --all-arms`. `train_baselines.py` reruns the lambda pilot and defaults to attempt_004's FNO lr of 1e-3. Replication carries `lambda_orig` from attempt_004 and sets `lambda_scaled = lambda_orig * sigma_u` per split. Do not tune before or during replication.
- Keep Fourier conventions in code: `rfft2` conjugate symmetry on `k_y = 0`, Hermitian weights (interior columns 2, DC and Nyquist 1), and `H+` of 336 hidden representatives. `tests/test_math_checks.py` and `scripts/check_math.py` are the check for these.
- Both models (linear Fourier operator, then latent FNO) and the six physics arms stay matched on the combined energy score. Do not drop an arm or model to make a run pass.
- Training writes a new `runs/.../attempt_NNN/` directory. Do not overwrite an existing attempt.
- Part II protocol & invariants: seed 0 is development only (1-seed $\tilde\lambda$ sweep on validation, test split untouched); replicate frozen $\tilde\lambda^*$ on seeds 1–3 via `--multi-seed-from` and run `--split test` once on replication seeds. On Darcy, keep the full PDE forcing `forcing` ($f_{31}$, used in solves, residuals, and LLLA) separate from the grid-invariant conditioning channel `cond_forcing` ($f_{15}$, used in network inputs across $32^2\text{–}256^2$). PNO validation selection (`evaluate_pno_validation`) uses MC-debiased relative $L^2$ mean error with default `n_val_draws=64`.
- Prefer a focused change in the module that already owns the behavior. `train.py` owns the fit; `gates.py` owns recovery gates; `pilot.py` owns the shared lambda; `poisson.py` owns Setting 2.

## Handoff schema

When one agent hands work to another, the status the receiver parses is one JSON object in `agent/events.jsonl`. The primary writeup is `agent/<task_id>.md`. Required machine facts live only in the object. Schema id is `uq-pino.agent-task/v1`. A receiver rejects any other `schema` value.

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

## Agent folder

Agents communicate through `agent/`, and they do not run at the same time. Before doing anything, read the `agent/*.md` notes and `uv run python scripts/agent_log.py show`.

Primary communication is `agent/<task_id>.md`. Write that file when the task starts and update it on each status change. Record what you are doing, what you found, and what the next agent should do. Keep it short and point at repo paths. That file is the note the next agent reads.

`agent/events.jsonl` is the status log. The latest line for a `task_id` is that task's state. One task may be open (`pending`, `in_progress`, or `blocked`). Finish it, or continue the same `task_id`, before opening another.

Write the markdown before the event that lists it, and include `agent/<task_id>.md` in `artifacts`. Write a line only through `scripts/agent_log.py append`. Do not edit or delete earlier lines. Append when work starts (`in_progress`) and again on each status change. Put the action in `inputs` and `outputs`. Do not log every tool call. Leave required schema fields in the JSON object. Notes and the event log are local.

Allowed moves:

| From | To |
| --- | --- |
| new task | `pending`, `in_progress` |
| `pending` | `in_progress`, `blocked`, `failed` |
| `in_progress` | `in_progress`, `blocked`, `done`, `failed` |
| `blocked` | `in_progress`, `blocked`, `failed` |
| `done`, `failed` | no further line for that `task_id` |

Each line is one `uq-pino.agent-task/v1` object from the handoff schema. `depends_on` entries must already be `done`. The script rejects a second open task, a bad schema, a missing artifact, and an illegal move.

## Main documentation

The current documents are the markdown files at the repo root. `oldmd/` is the archive. `agent/*.md` notes are local agent communication, not the project record.

| File | Owns |
| --- | --- |
| `PINO-Class-Project v3.md` | Part I question, theory, experiment design, and the frozen replication protocol |
| `PINO-Research-Extension v3.md` | Part II plan |
| `PART-I-FINDINGS.md` | Narrative summary and assessment of completed Part I results. `PROJECT-STATUS.md` remains the record; update both when a Part I number changes |
| `PROJECT-STATUS.md` | Progress, seed-0 evidence, remaining tasks, and any command that file already states. Its document map lists these roles |
| `AGENTS.md` | How to work in the code |

Keep one current file per role. When a fact already appears in more than one current file, edit every copy in the same change. Check the sentence against the code or the cited artifact before writing it, and delete a sentence that no longer matches.

- A new result, a finished run, or a change in what is done versus pending goes in `PROJECT-STATUS.md`. Leave that number out of the plans and out of this file.
- A change to the research question, propositions, or experiment design goes in the plan that owns it. If that change also changes a command, split rule, lambda, Fourier layout, or attempt directory, update this file in the same change.
- A command, path, or procedure that `PROJECT-STATUS.md` already states is updated there whenever it is updated here.
- To supersede a plan, move the old file into `oldmd/` and update the document map in `PROJECT-STATUS.md` plus the pointers in this file and the other plan. Leave one current version.
- Record new work in the current files. Leave `oldmd/` as the archive.

### This file

Update this file in the same change when any of these become true:

1. A command above no longer runs the tests, math checks, or training.
2. A new script, package module, or top-level directory is the supported way to do something this file already describes.
3. A generated path (`data/`, `runs/`, caches) should newly be committed or ignored. Change `.gitignore` in that same change.
4. You learned a constraint that a later agent would otherwise violate (split usage, lambda, Fourier layout, attempt directories).
5. The handoff schema gains, drops, or retypes a field. Bump the `schema` version in that same edit (`v1` to `v2`) and keep one version current. Do not send two versions.

Leave this file unchanged when:

- You only change numerical results, seeds, or logs under `runs/`.
- The research question, propositions, or experiment design change. Edit `PINO-Class-Project v3.md` or `PINO-Research-Extension v3.md` instead, and point here only if the code workflow changes.
- The note is a one-off task, a preference, or something already enforced by a test.

When you do edit this file: keep it short, name the path or command, and check the claim against the code before writing it. Delete a rule that the code no longer follows.
