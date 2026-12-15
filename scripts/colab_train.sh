#!/usr/bin/env bash
# Run baseline/recovery training or evaluation on a Colab GPU VM, then pull the results back.
#
#   scripts/colab_train.sh [train_baselines args...]
#   scripts/colab_train.sh --smoke
#   scripts/colab_train.sh --recovery [--smoke | --all-arms]
#   scripts/colab_train.sh --evaluate [--run runs/section_5_2/seed0/attempt_006 ...]
#   COLAB_GPU=A100 scripts/colab_train.sh --recovery --seed 1 --all-arms
#
# Env knobs:
#   COLAB_GPU      T4 (default) | L4 | G4 | A100 | H100 | cpu
#   COLAB_SESSION  session name (default: uq-pino)
#   COLAB_KEEP=1   leave the VM running afterwards (remember `colab stop -s $COLAB_SESSION`)
#
# What it does:
#   1. Bundles src/, scripts/, pyproject.toml and data/ (so the VM trains on the exact local splits),
#      plus empty placeholders for existing runs/**/attempt_* dirs so attempt numbering continues.
#   2. `colab new` -> upload -> run under `colab exec` with output streamed live (also tee'd to
#      /content/uq-pino/train.log on the VM).
#   3. Tars every file the run created under runs/ and data/, downloads it, and unpacks it into
#      this repo. It refuses to overwrite existing local files. Results come back even if training fails.
#   4. Stops the VM (unless COLAB_KEEP=1), even on error or Ctrl-C.
#
# Colab already ships torch/numpy/scipy/matplotlib, so nothing is pip-installed; src/ goes on PYTHONPATH.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${COLAB_SESSION:-uq-pino}"
GPU="${COLAB_GPU:-T4}"
KEEP="${COLAB_KEEP:-0}"
REMOTE=/content/uq-pino
TRAIN_SCRIPT=train_baselines.py
if [[ "${1:-}" == --recovery ]]; then
  TRAIN_SCRIPT=train_recovery.py
  shift
elif [[ "${1:-}" == --evaluate ]]; then
  TRAIN_SCRIPT=evaluate_recovery.py
  shift
fi

WORK="$(mktemp -d)"
cleanup() {
  local status=$?
  if [[ "$KEEP" != 1 && -n "${CREATED:-}" ]]; then
    echo "[colab_train] stopping session $SESSION" >&2
    colab stop -s "$SESSION" >&2 || true
  elif [[ -n "${CREATED:-}" ]]; then
    echo "[colab_train] session $SESSION left running; stop it with: colab stop -s $SESSION" >&2
  fi
  rm -rf "$WORK"
  exit "$status"
}
trap cleanup EXIT

# ---- 1. bundle ---------------------------------------------------------------------------
cd "$ROOT"
mkdir -p "$WORK/stage"
tar -cf - --exclude='__pycache__' --exclude='*.pyc' pyproject.toml src scripts $( [[ -d data ]] && echo data ) \
  | tar -xf - -C "$WORK/stage"
if [[ -d runs ]]; then
  # Empty attempt_* dirs so reserve_attempt() on the VM picks the next free number.
  find runs -type d -name 'attempt_*' -print0 | (cd "$WORK/stage" && xargs -0 -r mkdir -p)
  if [[ "$TRAIN_SCRIPT" == train_recovery.py ]]; then
    # Recovery reads the pilot metadata, never its checkpoints.
    find runs -name frozen_lambda.json -type f -print0 | while IFS= read -r -d '' pilot; do
      cp "$pilot" "$(dirname "$pilot")/arguments.json" "$WORK/stage/$(dirname "$pilot")/"
    done
  elif [[ "$TRAIN_SCRIPT" == evaluate_recovery.py ]]; then
    # Stage the target run (and any --fields/--resume/--compare dirs) needed for evaluation.
    python3 - "$WORK/stage" "$@" <<'PY'
import argparse, json, pathlib, shutil, sys

stage = pathlib.Path(sys.argv[1])
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--run", type=pathlib.Path)
parser.add_argument("--fields", type=pathlib.Path)
parser.add_argument("--resume", type=pathlib.Path)
parser.add_argument("--compare", type=pathlib.Path, nargs="+")
ns, _ = parser.parse_known_args(sys.argv[2:])

paths = []
if ns.compare:
    paths.extend(ns.compare)
elif ns.resume:
    paths.append(ns.resume)
elif ns.fields:
    paths.append(ns.fields)
else:
    paths.append(ns.run or pathlib.Path("runs/section_5_2/seed0/attempt_006"))

# --fields and --resume also read gate JSONs / checkpoints from the source run in manifest.json.
for p in list(paths):
    manifest = p / "manifest.json"
    if manifest.is_file():
        run_path = pathlib.Path(json.loads(manifest.read_text())["run"])
        if run_path not in paths:
            paths.append(run_path)

for p in paths:
    if not p.exists():
        sys.exit(f"[colab_train] evaluation input not found: {p}")
    dest = stage / p
    shutil.copytree(p, dest, dirs_exist_ok=True)
PY
  fi
fi
tar -czf "$WORK/bundle.tgz" -C "$WORK/stage" .
echo "[colab_train] bundle $(du -h "$WORK/bundle.tgz" | cut -f1)" >&2

# Training args travel as JSON in an env var, so no shell or IPython quoting is involved.
TRAIN_ARGS="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@")"

# ---- 2. provision + run ------------------------------------------------------------------
if [[ "$GPU" == cpu ]]; then
  colab new -s "$SESSION"
else
  colab new -s "$SESSION" --gpu "$GPU"
fi
CREATED=1

colab upload -s "$SESSION" "$WORK/bundle.tgz" /content/bundle.tgz

set +e
colab exec -s "$SESSION" --timeout 0 --env "TRAIN_ARGS=$TRAIN_ARGS" --env "TRAIN_SCRIPT=$TRAIN_SCRIPT" --env "REMOTE=$REMOTE" <<'PY'
import json, os, subprocess, sys, tarfile, pathlib
remote = pathlib.Path(os.environ["REMOTE"])
remote.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/bundle.tgz") as tf:
    tf.extractall(remote, filter="data")
marker = remote / ".run_started"
marker.touch()

env = dict(os.environ, PYTHONPATH=str(remote / "src"), PYTHONUNBUFFERED="1")
cmd = [sys.executable, "scripts/" + os.environ["TRAIN_SCRIPT"], *json.loads(os.environ["TRAIN_ARGS"])]
print("[remote]", " ".join(cmd), flush=True)
# Stream line by line: the kernel does not forward a child's raw stdout on its own.
with open(remote / "train.log", "w") as log:
    proc = subprocess.Popen(cmd, cwd=remote, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
    rc = proc.wait()

# Pack everything the run wrote (new attempt dir, regenerated splits).
new = subprocess.run(
    ["find", "runs", "data", "-type", "f", "-newer", str(marker)],
    cwd=remote, capture_output=True, text=True,
).stdout.split()
with tarfile.open("/content/results.tgz", "w:gz") as tf:
    for rel in new:
        tf.add(remote / rel, arcname=rel)
print(f"[remote] packed {len(new)} files; training exit code {rc}", flush=True)
sys.exit(rc)
PY
RC=$?
set -e

# ---- 3. fetch results --------------------------------------------------------------------
if colab download -s "$SESSION" /content/results.tgz "$WORK/results.tgz"; then
  tar -xzvf "$WORK/results.tgz" -C "$ROOT" --keep-old-files
  echo "[colab_train] results unpacked into $ROOT" >&2
else
  echo "[colab_train] could not download results (training exit code $RC)" >&2
fi

exit "$RC"
