#!/usr/bin/env bash
# Run baseline/recovery training or evaluation on a Vast.ai GPU instance, then pull results back.
#
#   scripts/vast-train.sh [train_baselines args...]
#   scripts/vast-train.sh --smoke
#   scripts/vast-train.sh --recovery [--smoke | --all-arms]
#   scripts/vast-train.sh --evaluate [--run runs/section_5_2/seed0/attempt_006 ...]
#   scripts/vast-train.sh --part2-check [check_part2_math args...]
#   scripts/vast-train.sh --part2-pilot [pilot_part2 args...]
#   scripts/vast-train.sh --part2-train [train_part2 args...]
#   scripts/vast-train.sh --part2-evaluate --run runs/part2/... [...]
#   VAST_GPU=A100_SXM4 VAST_MAX_DPH=1.50 scripts/vast-train.sh --recovery --seed 1 --all-arms
#
# Env knobs:
#   VAST_GPU           Specific GPU model (default: RTX 4090 or more powerful)
#   VAST_MIN_CPUS      Minimum effective CPU cores (default: 48)
#   VAST_MAX_DPH       Max $/hr cap when searching offers (default: 0.75)
#   VAST_DISK          Disk size in GB (default: 40)
#   VAST_IMAGE         Docker image (default: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime)
#   VAST_QUERY         Override the full `vastai search offers` query
#   VAST_INSTANCE      Reuse an existing running instance ID (never auto-destroyed)
#   VAST_KEEP=1        Leave a newly created instance running afterwards
#   VAST_SSH_KEY       Path to SSH private key (default: ssh default / ssh-agent)
#   VAST_BOOT_TIMEOUT  Seconds to wait for instance + SSH readiness (default: 600)
#
# Safety:
#   - Uses rsync over SSH directly (no Colab upload/download size limits).
#   - Local files are NEVER overwritten: only files created after `.run_started` are pulled,
#     every relative path is checked against the local repo before transfer, colliding paths
#     are refused and reported, and rsync runs with `--ignore-existing` (no `--delete`).
#   - Any instance created by this script is destroyed on exit/error/Ctrl-C unless VAST_KEEP=1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_GPUS="[RTX_4090,RTX_5090,RTX_PRO_6000_S,RTX_6000Ada,L40S,A100_SXM4,H100_SXM,H100_PCIE,H200,B200]"
if [[ -n "${VAST_GPU:-}" ]]; then
  GPU_FILTER="gpu_name=${VAST_GPU// /_}"
else
  GPU_FILTER="gpu_name in $DEFAULT_GPUS"
fi
MIN_CPUS="${VAST_MIN_CPUS:-48}"
MAX_DPH="${VAST_MAX_DPH:-0.75}"
DISK="${VAST_DISK:-40}"
IMAGE="${VAST_IMAGE:-pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime}"
KEEP="${VAST_KEEP:-0}"
INSTANCE_ID="${VAST_INSTANCE:-}"
BOOT_TIMEOUT="${VAST_BOOT_TIMEOUT:-600}"
REMOTE=/workspace/uq-pino

TRAIN_SCRIPT=train_baselines.py
if [[ "${1:-}" == --recovery ]]; then
  TRAIN_SCRIPT=train_recovery.py
  shift
elif [[ "${1:-}" == --evaluate ]]; then
  TRAIN_SCRIPT=evaluate_recovery.py
  shift
elif [[ "${1:-}" == --part2-check ]]; then
  TRAIN_SCRIPT=check_part2_math.py
  shift
elif [[ "${1:-}" == --part2-pilot ]]; then
  TRAIN_SCRIPT=pilot_part2.py
  shift
elif [[ "${1:-}" == --part2-train ]]; then
  TRAIN_SCRIPT=train_part2.py
  shift
elif [[ "${1:-}" == --part2-evaluate ]]; then
  TRAIN_SCRIPT=evaluate_part2.py
  shift
fi

for bin in vastai ssh rsync python3; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "[vast-train] missing required command: $bin" >&2
    exit 1
  fi
done

WORK="$(mktemp -d)"
CREATED=""
cleanup() {
  local status=$?
  if [[ -n "$CREATED" && "$KEEP" != 1 ]]; then
    echo "[vast-train] destroying instance $INSTANCE_ID" >&2
    vastai destroy instance "$INSTANCE_ID" -y >&2 || true
  elif [[ -n "$CREATED" ]]; then
    echo "[vast-train] instance $INSTANCE_ID left running; destroy it with: vastai destroy instance $INSTANCE_ID -y" >&2
  fi
  rm -rf "$WORK"
  exit "$status"
}
trap cleanup EXIT

# ---- 1. provision (or attach to VAST_INSTANCE) -------------------------------------------
if [[ -z "$INSTANCE_ID" ]]; then
  QUERY="${VAST_QUERY:-num_gpus=1 $GPU_FILTER cpu_cores_effective>=$MIN_CPUS reliability>0.98 disk_space>=$DISK inet_up>100 inet_down>100 dph_total<=$MAX_DPH rentable=true verified=true cuda_vers>=12.0}"
  echo "[vast-train] searching offers: $QUERY" >&2
  vastai search offers --raw --order 'dph_total' --storage "$DISK" "$QUERY" > "$WORK/offers.json"

  mapfile -t OFFER_LINES < <(python3 - "$WORK/offers.json" <<'PY'
import json, sys
offers = json.load(open(sys.argv[1]))
if not offers:
    sys.exit(0)
for o in offers[:3]:
    oid = o["id"]
    gpu = o.get("gpu_name", "?")
    dph = o.get("dph_total", 0.0)
    vcpus = o.get("cpu_cores_effective", 0.0)
    rel = o.get("reliability", 0.0)
    up = o.get("inet_up", 0.0)
    dn = o.get("inet_down", 0.0)
    print(f"{oid}\t{gpu}\t${dph:.3f}/hr\tvcpus={vcpus:.0f}\trel={rel:.3f}\tnet={dn:.0f}/{up:.0f}Mbps")
PY
  )

  if [[ "${#OFFER_LINES[@]}" -eq 0 ]]; then
    echo "[vast-train] no matching offers found. Try raising VAST_MAX_DPH or changing VAST_GPU / VAST_QUERY." >&2
    exit 1
  fi

  for line in "${OFFER_LINES[@]}"; do
    OFFER_ID="${line%%$'\t'*}"
    echo "[vast-train] renting offer $line" >&2
    if vastai create instance "$OFFER_ID" \
      --image "$IMAGE" \
      --disk "$DISK" \
      --ssh --direct \
      --cancel-unavail \
      --label "uq-pino" \
      --raw > "$WORK/create.json" 2>"$WORK/create.err"; then
      INSTANCE_ID="$(python3 - "$WORK/create.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
if data.get("success") and data.get("new_contract"):
    print(data["new_contract"])
PY
      )"
      if [[ -n "$INSTANCE_ID" ]]; then
        CREATED=1
        echo "[vast-train] created instance $INSTANCE_ID" >&2
        break
      fi
    fi
    echo "[vast-train] offer $OFFER_ID unavailable ($(tr '\n' ' ' < "$WORK/create.err")), trying next..." >&2
  done

  if [[ -z "$INSTANCE_ID" ]]; then
    echo "[vast-train] failed to create an instance from top offers." >&2
    exit 1
  fi
else
  echo "[vast-train] reusing existing instance $INSTANCE_ID (will not be destroyed)" >&2
fi

# ---- 2. wait for running + SSH ready -----------------------------------------------------
DEADLINE=$((SECONDS + BOOT_TIMEOUT))
LAST_STATUS=""
while true; do
  if (( SECONDS >= DEADLINE )); then
    echo "[vast-train] timed out waiting for instance $INSTANCE_ID to boot (last status: ${LAST_STATUS:-unknown})" >&2
    exit 1
  fi
  vastai show instance "$INSTANCE_ID" --raw > "$WORK/instance.json" 2>/dev/null || true
  STATUS="$(python3 - "$WORK/instance.json" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    print("")
    sys.exit(0)
if isinstance(d, list):
    d = d[0] if d else {}
print(d.get("actual_status") or d.get("cur_state") or "")
PY
  )"
  if [[ "$STATUS" != "$LAST_STATUS" ]]; then
    echo "[vast-train] instance $INSTANCE_ID status: ${STATUS:-pending}" >&2
    LAST_STATUS="$STATUS"
  fi
  if [[ "$STATUS" == "running" ]]; then
    break
  elif [[ "$STATUS" == "exited" || "$STATUS" == "offline" || "$STATUS" == "error" ]]; then
    echo "[vast-train] instance $INSTANCE_ID entered terminal state: $STATUS" >&2
    exit 1
  fi
  sleep 5
done

SSH_URL=""
while [[ -z "$SSH_URL" ]]; do
  if (( SECONDS >= DEADLINE )); then
    echo "[vast-train] timed out waiting for SSH URL on instance $INSTANCE_ID" >&2
    exit 1
  fi
  SSH_URL="$(vastai ssh-url "$INSTANCE_ID" 2>/dev/null | tr -d '\r\n' || true)"
  [[ -n "$SSH_URL" ]] || sleep 3
done

read -r SSH_USER SSH_HOST SSH_PORT < <(python3 - "$SSH_URL" <<'PY'
import sys, urllib.parse
u = urllib.parse.urlparse(sys.argv[1])
if not u.hostname or not u.port:
    sys.exit(f"[vast-train] unexpected ssh-url: {sys.argv[1]}")
print(u.username or "root", u.hostname, u.port)
PY
)

SSH_OPTS=(
  -p "$SSH_PORT"
  -o StrictHostKeyChecking=accept-new
  -o UserKnownHostsFile="$WORK/known_hosts"
  -o BatchMode=yes
  -o ConnectTimeout=10
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=6
)
if [[ -n "${VAST_SSH_KEY:-}" ]]; then
  SSH_OPTS+=(-i "$VAST_SSH_KEY")
fi
SSH_TARGET="${SSH_USER}@${SSH_HOST}"
RSYNC_RSH="ssh $(printf '%q ' "${SSH_OPTS[@]}")"

echo "[vast-train] waiting for SSH at $SSH_TARGET:$SSH_PORT" >&2
until ssh "${SSH_OPTS[@]}" "$SSH_TARGET" true 2>/dev/null; do
  if (( SECONDS >= DEADLINE )); then
    echo "[vast-train] timed out waiting for SSH connection to $SSH_TARGET:$SSH_PORT" >&2
    exit 1
  fi
  sleep 4
done

# Ensure rsync and Python dependencies exist on the container.
echo "[vast-train] preparing remote environment" >&2
ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "mkdir -p '$REMOTE' && \
  (command -v rsync >/dev/null 2>&1 || (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync >/dev/null)) && \
  (python3 -c 'import torch, numpy, scipy, matplotlib' 2>/dev/null || pip install -q scipy matplotlib)"

# ---- 3. sync code, data, and minimal run metadata ----------------------------------------
cd "$ROOT"
echo "[vast-train] syncing code to $SSH_TARGET:$REMOTE" >&2
rsync -az --exclude='__pycache__' --exclude='*.pyc' -e "$RSYNC_RSH" \
  pyproject.toml src scripts "$SSH_TARGET:$REMOTE/"

if [[ -d data ]]; then
  echo "[vast-train] syncing data/" >&2
  rsync -az --info=progress2 -e "$RSYNC_RSH" data/ "$SSH_TARGET:$REMOTE/data/"
fi

if [[ -d runs ]]; then
  # Empty attempt_* dirs so reserve_attempt() on the VM picks the next free number.
  find runs -type d -name 'attempt_*' -print0 \
    | ssh "${SSH_OPTS[@]}" "$SSH_TARGET" "cd '$REMOTE' && xargs -0 -r mkdir -p"

  if [[ "$TRAIN_SCRIPT" == train_recovery.py ]]; then
    # Recovery reads the pilot metadata, never its checkpoints.
    find runs -name frozen_lambda.json -type f | while IFS= read -r pilot; do
      dir="$(dirname "$pilot")"
      printf '%s\n' "$pilot"
      [[ -f "$dir/arguments.json" ]] && printf '%s\n' "$dir/arguments.json"
    done > "$WORK/recovery_meta.txt"
    if [[ -s "$WORK/recovery_meta.txt" ]]; then
      rsync -az --relative --files-from="$WORK/recovery_meta.txt" -e "$RSYNC_RSH" \
        . "$SSH_TARGET:$REMOTE/"
    fi
  elif [[ "$TRAIN_SCRIPT" == evaluate_recovery.py ]]; then
    # Sync only the target run (and any --fields/--resume/--compare dirs) needed for evaluation.
    python3 - "$@" > "$WORK/eval_paths.txt" <<'PY'
import argparse, json, pathlib, sys

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--run", type=pathlib.Path)
parser.add_argument("--fields", type=pathlib.Path)
parser.add_argument("--resume", type=pathlib.Path)
parser.add_argument("--compare", type=pathlib.Path, nargs="+")
ns, _ = parser.parse_known_args(sys.argv[1:])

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
        sys.exit(f"[vast-train] evaluation input not found: {p}")
    print(p.as_posix())
PY
    echo "[vast-train] syncing evaluation inputs" >&2
    rsync -azr --info=progress2 --relative --files-from="$WORK/eval_paths.txt" -e "$RSYNC_RSH" \
      . "$SSH_TARGET:$REMOTE/"
  fi
fi

if [[ "$TRAIN_SCRIPT" == evaluate_part2.py ]]; then
  # Sync target Part II run/eval dirs and any referenced repo-relative dataset or CSV files.
  python3 - "$ROOT" "$@" > "$WORK/part2_eval_paths.txt" <<'PY'
import argparse, json, pathlib, sys

root = pathlib.Path(sys.argv[1]).resolve()
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--run", type=pathlib.Path)
parser.add_argument("--plot-only", type=pathlib.Path)
parser.add_argument("--compare", type=pathlib.Path, nargs="+")
parser.add_argument("--data-path", type=pathlib.Path)
parser.add_argument("--part1-csv", type=pathlib.Path)
ns, _ = parser.parse_known_args(sys.argv[2:])

paths = []
if ns.compare:
    paths.extend(ns.compare)
elif ns.plot_only:
    paths.append(ns.plot_only)
elif ns.run:
    paths.append(ns.run)
if ns.data_path:
    paths.append(ns.data_path)
if ns.part1_csv:
    paths.append(ns.part1_csv)

for p in list(paths):
    if p.is_dir():
        args_file = p / "arguments.json"
        if args_file.is_file():
            ds = json.loads(args_file.read_text()).get("dataset_path")
            if ds:
                ds_p = pathlib.Path(ds)
                if ds_p not in paths:
                    paths.append(ds_p)

seen = set()
for p in paths:
    if not p.exists():
        sys.exit(f"[vast-train] Part II evaluation input not found: {p}")
    resolved = p.resolve()
    try:
        rel = resolved.relative_to(root)
    except ValueError:
        continue
    if rel.parts and rel.parts[0] == "data":
        continue
    s = rel.as_posix()
    if s not in seen:
        seen.add(s)
        print(s)
PY
  if [[ -s "$WORK/part2_eval_paths.txt" ]]; then
    echo "[vast-train] syncing Part II evaluation inputs" >&2
    rsync -azr --info=progress2 --relative --files-from="$WORK/part2_eval_paths.txt" -e "$RSYNC_RSH" \
      . "$SSH_TARGET:$REMOTE/"
  fi
fi

# ---- 4. run training/evaluation remotely -------------------------------------------------
TRAIN_ARGS="$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@")"
TRAIN_ARGS_B64="$(printf '%s' "$TRAIN_ARGS" | base64 -w0)"

set +e
ssh "${SSH_OPTS[@]}" "$SSH_TARGET" \
  "REMOTE='$REMOTE' TRAIN_SCRIPT='$TRAIN_SCRIPT' TRAIN_ARGS_B64='$TRAIN_ARGS_B64' python3 -" <<'PY'
import base64, json, os, pathlib, subprocess, sys, time

remote = pathlib.Path(os.environ["REMOTE"])
marker = remote / ".run_started"
marker.touch()
time.sleep(1.0)

args = json.loads(base64.b64decode(os.environ["TRAIN_ARGS_B64"]).decode("utf-8"))
env = dict(os.environ, PYTHONPATH=str(remote / "src"), PYTHONUNBUFFERED="1")
cmd = [sys.executable, "scripts/" + os.environ["TRAIN_SCRIPT"], *args]
print("[remote]", " ".join(cmd), flush=True)

with open(remote / "train.log", "w") as log:
    proc = subprocess.Popen(
        cmd, cwd=remote, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
    rc = proc.wait()

search_roots = [d for d in ("runs", "data") if (remote / d).is_dir()]
new_files = []
if search_roots:
    res = subprocess.run(
        ["find", *search_roots, "-type", "f", "-newer", str(marker)],
        cwd=remote, capture_output=True, text=True,
    )
    new_files = sorted(f for f in res.stdout.splitlines() if f)

(remote / ".new_files.txt").write_text("\n".join(new_files) + ("\n" if new_files else ""))
print(f"[remote] recorded {len(new_files)} new files; exit code {rc}", flush=True)
sys.exit(rc)
PY
RC=$?
set -e

# ---- 5. fetch results (strict no-overwrite) ----------------------------------------------
echo "[vast-train] fetching list of newly created files" >&2
if rsync -az -e "$RSYNC_RSH" "$SSH_TARGET:$REMOTE/.new_files.txt" "$WORK/new_files.txt"; then
  python3 - "$ROOT" "$WORK/new_files.txt" "$WORK/safe_files.txt" "$WORK/collisions.txt" <<'PY'
import pathlib, sys

root = pathlib.Path(sys.argv[1]).resolve()
raw_list = pathlib.Path(sys.argv[2]).read_text().splitlines()
safe, collisions = [], []

for rel in raw_list:
    rel = rel.strip()
    if not rel:
        continue
    p = pathlib.PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts:
        sys.exit(f"[vast-train] refusing unsafe remote path: {rel}")
    dest = (root / rel).resolve()
    if not str(dest).startswith(str(root) + "/"):
        sys.exit(f"[vast-train] refusing path outside repo root: {rel}")
    if dest.exists() or dest.is_symlink():
        collisions.append(rel)
    else:
        safe.append(rel)

pathlib.Path(sys.argv[3]).write_text("\n".join(safe) + ("\n" if safe else ""))
pathlib.Path(sys.argv[4]).write_text("\n".join(collisions) + ("\n" if collisions else ""))
PY

  if [[ -s "$WORK/collisions.txt" ]]; then
    echo "[vast-train] WARNING: refused to overwrite existing local files:" >&2
    sed 's/^/  - /' "$WORK/collisions.txt" >&2
  fi

  if [[ -s "$WORK/safe_files.txt" ]]; then
    FILE_COUNT="$(wc -l < "$WORK/safe_files.txt" | tr -d ' ')"
    echo "[vast-train] downloading $FILE_COUNT new files into $ROOT (no-overwrite mode)" >&2
    rsync -avz --info=progress2 --ignore-existing \
      --files-from="$WORK/safe_files.txt" \
      -e "$RSYNC_RSH" \
      "$SSH_TARGET:$REMOTE/" "$ROOT/"
    echo "[vast-train] results synced into $ROOT" >&2
  else
    echo "[vast-train] no new non-colliding files to download (training exit code $RC)" >&2
  fi
else
  echo "[vast-train] could not fetch remote file list (training exit code $RC)" >&2
fi

exit "$RC"
