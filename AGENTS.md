# AGENTS.md

Guidance for agents working in this repo. The science lives in `PINO-Class-Project v2.md` and `PINO-Research-Extension.md`. This file only records how to work in the code.

## Project

`uq-pino` tests whether physics-informed training suppresses predictive uncertainty on a periodic Poisson problem with hidden forcing (Setting 2). The installable package is `src/uq_pino` (import `uq_pino`). Python `>=3.11`. Dependencies and pytest config are in `pyproject.toml`. The lockfile is `uv.lock`.

| Path | Role |
| --- | --- |
| `src/uq_pino/` | Library: Poisson setting, Fourier helpers, losses, models, training, gates, pilot |
| `scripts/check_math.py` | Section 5.1 mathematical checks |
| `scripts/train_baselines.py` | Section 5.2 baselines, recovery gates, and the shared physics weight |
| `scripts/colab_train.sh` | Run `train_baselines.py` on a Colab GPU and pull `runs/` and `data/` back |
| `tests/` | Pytest. Math checks and a short training path |
| `data/` | Generated splits (`*.pt`). Rebuild; do not hand-edit |
| `runs/` | Checkpoints and JSON logs. Local artifacts |

## Commands

From the repo root, with the uv environment:

```bash
uv run pytest
uv run python scripts/check_math.py
uv run python scripts/train_baselines.py --smoke
```

`--smoke` is a pipeline check, not a scientific run. Full training defaults are in `scripts/train_baselines.py` (`--n-train 1000`, linear 80 epochs, FNO 40 epochs). A failed FNO recovery gate does not choose lambda. One latent-RMS or epoch-budget change is a rerun (`--latent-rms`, `--fno-epochs`), not an automatic search.

## Working rules

- The test split is written, then left untouched. Gates and the physics-weight pilot use validation only.
- Do not rescale lambda by the number of physics draws `M`.
- Keep Fourier conventions in code: `rfft2` conjugate symmetry on `k_y = 0`, Hermitian weights (interior columns 2, DC and Nyquist 1), and `H+` of 336 hidden representatives. `tests/test_math_checks.py` and `scripts/check_math.py` are the check for these.
- Both models (linear Fourier operator, then latent FNO) and the six physics arms stay matched on the combined energy score. Do not drop an arm or model to make a run pass.
- Training writes a new `runs/.../attempt_NNN/` directory. Do not overwrite an existing attempt.
- Prefer a focused change in the module that already owns the behavior. `train.py` owns the fit; `gates.py` owns recovery gates; `pilot.py` owns the shared lambda; `poisson.py` owns Setting 2.

## Update rules

Update this file in the same change when any of these become true:

1. A command above no longer runs the tests, math checks, or training.
2. A new script, package module, or top-level directory is the supported way to do something this file already describes.
3. A generated path (`data/`, `runs/`, caches) should newly be committed or ignored. Change `.gitignore` in that same change.
4. You learned a constraint that a later agent would otherwise violate (split usage, lambda, Fourier layout, attempt directories).

Leave this file unchanged when:

- You only change numerical results, seeds, or logs under `runs/`.
- The research question, propositions, or experiment design change. Edit `PINO-Class-Project v2.md` or `PINO-Research-Extension.md` instead, and point here only if the code workflow changes.
- The note is a one-off task, a preference, or something already enforced by a test.

When you do edit this file: keep it short, name the path or command, and check the claim against the code before writing it. Delete a rule that the code no longer follows.
