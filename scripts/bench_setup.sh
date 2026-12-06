#!/usr/bin/env bash
# bench_setup.sh: prepare a GPU machine (cloud bench, devpod, desktop) to run this repo. Safe to re-run.
#
# Usage:
#   scripts/bench_setup.sh REPO_DIR [MODEL ...] [--models "a,b"] [--models-file FILE] [--no-models]
#                          [--hf-home DIR] [--python 3.12]
#   Detached:  setsid nohup scripts/bench_setup.sh "$PWD" > setup.log 2>&1 < /dev/null &
#
# Steps (each one is skipped when already done):
#   1. venv: REPO_DIR/.venv via uv if available, else python3 -m venv (if that fails, uv is installed into
#      ~/.local/bin with its official installer and used instead). An existing working venv is reused.
#   2. deps: requirements.txt. When the NVIDIA driver supports only CUDA 11/12, torch comes from the matching PyTorch
#      index (the default PyPI build needs a CUDA 13 driver); TORCH_INDEX_URL=... overrides. Skipped while
#      requirements.txt and the index are unchanged.
#   3. Hugging Face cache on the persistent disk: HF_HOME = --hf-home, else $HF_HOME, else
#      <parent of REPO_DIR>/hf_cache.
#   4. env file REPO_DIR/.venv/bench_env.sh (venv on PATH, HF_HOME, HF_HUB_DISABLE_IMPLICIT_TOKEN=1, ...). Source it
#      before running jobs; scripts/run_queue.sh does so automatically.
#   5. GPU / torch report, including a matmul on every visible GPU (fails if a GPU exists but torch can't use it).
#   6. models: pre-downloads MODEL args / --models / --models-file (one repo per line), else the defaults in
#      src/config.py ModelCfg (about 45 GB). No token is sent unless HF_TOKEN is set: a stale stored login makes even
#      public downloads fail with 401, and benches may have no login at all.
# The last line is SETUP_DONE, or SETUP_FAILED (exit code) on error.
set -Eeuo pipefail

usage() { sed -n '2,/^set -E/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
trap 'rc=$?; [ "$rc" -eq 0 ] || echo "SETUP_FAILED (exit $rc)"' EXIT
trap 'echo "error at line $LINENO: $BASH_COMMAND" >&2' ERR

REPO_DIR="" MODELS_CSV="" MODELS_FILE="" NO_MODELS=0 HF_HOME_ARG="" PY_VERSION="${PYTHON_VERSION:-3.12}"
POS_MODELS=()
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --models) MODELS_CSV="${2:?--models needs a value}"; shift 2 ;;
    --models=*) MODELS_CSV="${1#*=}"; shift ;;
    --models-file) MODELS_FILE="${2:?--models-file needs a value}"; shift 2 ;;
    --no-models) NO_MODELS=1; shift ;;
    --hf-home) HF_HOME_ARG="${2:?--hf-home needs a value}"; shift 2 ;;
    --python) PY_VERSION="${2:?--python needs a value}"; shift 2 ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) if [ -z "$REPO_DIR" ]; then REPO_DIR="$1"; else POS_MODELS+=("$1"); fi; shift ;;
  esac
done
[ -n "$REPO_DIR" ] || { usage; exit 2; }
REPO_DIR="$(cd "$REPO_DIR" && pwd)"
[ -f "$REPO_DIR/requirements.txt" ] && [ -f "$REPO_DIR/src/config.py" ] || die "$REPO_DIR is not this repo"

# Non-interactive defaults; uv / pip may live in ~/.local/bin, which detached or non-login shells don't have on PATH.
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PIP_NO_INPUT=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
log "bench setup of $REPO_DIR on $(hostname)"

# NVIDIA driver. Containers (e.g. Kubernetes devpods) mount the real driver under /usr/local/nvidia and set
# LD_LIBRARY_PATH only in the container's own environment, which ssh sessions do not inherit. The loader then finds
# a stub libcuda.so.1 and torch silently runs on CPU ("CUDA driver is a stub library"). Put the driver first.
NV_LIB="" NV_BIN=""
for d in ${NVIDIA_LIB_DIRS:-/usr/local/nvidia/lib64 /usr/local/nvidia/lib}; do
  if [ -e "$d/libcuda.so.1" ]; then NV_LIB="${NV_LIB:+$NV_LIB:}$d"; fi
done
if [ -x /usr/local/nvidia/bin/nvidia-smi ]; then NV_BIN=/usr/local/nvidia/bin; fi
if [ -n "$NV_LIB" ]; then export LD_LIBRARY_PATH="$NV_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
if [ -n "$NV_BIN" ]; then export PATH="$NV_BIN:$PATH"; fi
# A GPU is present if a device node exists, even when nvidia-smi is not on PATH or cannot load its library.
HAVE_NVIDIA=0
if ls /dev/nvidia[0-9]* >/dev/null 2>&1 || { command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; }; then
  HAVE_NVIDIA=1
fi
log "[gpu] NVIDIA GPU present: $HAVE_NVIDIA; driver libraries: ${NV_LIB:-system default}"

# ----------------------------------------------------------------------------- 1. venv
VENV="$REPO_DIR/.venv"
PY="$VENV/bin/python"
install_uv() {
  log "[venv] installing uv into ~/.local/bin (https://astral.sh/uv)"
  if command -v curl >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
  elif command -v wget >/dev/null; then wget -qO- https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
  else die "no uv, no working 'python3 -m venv' and no curl/wget: install python3-venv or uv first"; fi
  command -v uv >/dev/null || die "uv installation failed"
}
uv_venv() { uv venv --python "$PY_VERSION" "$VENV" || uv venv "$VENV"; }
if [ -x "$PY" ] && "$PY" -c 'import sys' >/dev/null 2>&1; then
  log "[venv] reusing $VENV ($("$PY" -V 2>&1))"
else
  rm -rf "$VENV"
  if command -v uv >/dev/null; then
    uv_venv
  elif ! python3 -m venv "$VENV"; then
    rm -rf "$VENV"
    install_uv
    uv_venv
  fi
  log "[venv] created $VENV ($("$PY" -V 2>&1))"
fi

# ----------------------------------------------------------------------------- 2. deps
pip_install() {
  if command -v uv >/dev/null; then uv pip install --python "$PY" "$@"
  else "$PY" -m pip install "$@"; fi
}
torch_index() {
  if [ -n "${TORCH_INDEX_URL:-}" ]; then echo "$TORCH_INDEX_URL"; return 0; fi
  command -v nvidia-smi >/dev/null || return 0
  local v major
  v="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1.\2/p' | head -n 1)"
  [ -n "$v" ] || return 0
  major="${v%%.*}"
  if [ "$major" -eq 12 ]; then echo "https://download.pytorch.org/whl/cu126"
  elif [ "$major" -eq 11 ]; then echo "https://download.pytorch.org/whl/cu118"
  fi
  return 0
}
sha() { if command -v sha256sum >/dev/null; then sha256sum | cut -d' ' -f1; else shasum -a 256 | cut -d' ' -f1; fi; }

TIDX="$(torch_index)"
STAMP="$VENV/.bench_setup_stamp"
WANT="$( (cat "$REPO_DIR/requirements.txt"; echo "torch_index=${TIDX:-pypi}") | sha)"
if [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$WANT" ] && "$PY" -c 'import torch, transformers, peft' >/dev/null 2>&1
then
  log "[deps] requirements unchanged, skipping install (delete $STAMP to force)"
else
  command -v uv >/dev/null || "$PY" -m pip install --quiet --upgrade pip
  if [ -n "$TIDX" ]; then
    TORCH_SPEC="$(grep -E '^[[:space:]]*torch([<>=!~;[:space:]]|$)' "$REPO_DIR/requirements.txt" | head -n 1 \
                  | sed 's/#.*//; s/[[:space:]]*$//')"
    log "[deps] ${TORCH_SPEC:-torch} from $TIDX"
    pip_install "${TORCH_SPEC:-torch}" --index-url "$TIDX"
  fi
  log "[deps] installing requirements.txt"
  pip_install -r "$REPO_DIR/requirements.txt"
  echo "$WANT" > "$STAMP"
fi

# ----------------------------------------------------------------------------- 3-4. HF cache and env file
HF_HOME="${HF_HOME_ARG:-${HF_HOME:-$(dirname "$REPO_DIR")/hf_cache}}"
mkdir -p "$HF_HOME"
HF_HOME="$(cd "$HF_HOME" && pwd)"
export HF_HOME
ENV_FILE="$VENV/bench_env.sh"
cat > "$ENV_FILE" <<EOF
# Written by scripts/bench_setup.sh on $(date '+%F %T'). Source before running jobs:  . "$ENV_FILE"
export VIRTUAL_ENV="$VENV"
export PATH="$VENV/bin:${NV_BIN:+$NV_BIN:}\$PATH"
export HF_HOME="$HF_HOME"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EOF
if [ -n "$NV_LIB" ]; then
  echo "export LD_LIBRARY_PATH=\"$NV_LIB\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\"" >> "$ENV_FILE"
fi
if [ "$HAVE_NVIDIA" -eq 1 ]; then   # jobs fail at once instead of running on CPU (src/models.py pick_device)
  echo "export RLSAFETY_REQUIRE_CUDA=1" >> "$ENV_FILE"
fi
log "[env] HF_HOME=$HF_HOME; env file $ENV_FILE"

# ----------------------------------------------------------------------------- 5. GPU / torch report
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
fi
HAVE_NVIDIA="$HAVE_NVIDIA" "$PY" - <<'PY'
import importlib, os, sys, warnings
warnings.filterwarnings("ignore")
import torch
print(f"python {sys.version.split()[0]}  torch {torch.__version__}  cuda build {torch.version.cuda}  "
      f"cuda available {torch.cuda.is_available()}")
bad = 0
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    try:
        x = torch.randn(512, 512, device=f"cuda:{i}")
        float((x @ x).sum())
        ok = "ok"
    except Exception as e:  # e.g. a GPU too old for this torch build
        ok, bad = f"FAILED ({type(e).__name__})", bad + 1
    print(f"  cuda:{i} {p.name}  {p.total_memory / 2**30:.1f} GiB  sm_{p.major}{p.minor}  bf16 {p.major >= 8}  "
          f"matmul {ok}")
for mod in ("transformers", "peft", "accelerate", "bitsandbytes", "numpy", "scipy", "huggingface_hub", "pytest"):
    try:
        print(f"  {mod} {importlib.import_module(mod).__version__}")
    except Exception as e:
        print(f"  {mod} not importable ({type(e).__name__}: {str(e)[:120]})")
if os.environ.get("HAVE_NVIDIA") == "1" and not torch.cuda.is_available():
    sys.exit("torch cannot use the NVIDIA GPU: put the driver's libcuda.so.1 directory on LD_LIBRARY_PATH "
             "(NVIDIA_LIB_DIRS=...) or reinstall torch for this driver (TORCH_INDEX_URL=...)")
if torch.cuda.device_count() and bad == torch.cuda.device_count():
    sys.exit("no visible GPU can run this torch build (set CUDA_VISIBLE_DEVICES or TORCH_INDEX_URL)")
PY

# ----------------------------------------------------------------------------- 6. models
MODELS=()
if [ "${#POS_MODELS[@]}" -gt 0 ]; then MODELS+=("${POS_MODELS[@]}"); fi
if [ -n "$MODELS_CSV" ]; then IFS=', ' read -r -a _m <<< "$MODELS_CSV"; MODELS+=("${_m[@]}"); fi
if [ -n "$MODELS_FILE" ]; then
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%%#*}"; line="$(echo "$line" | tr -d '[:space:]')"
    [ -n "$line" ] && MODELS+=("$line")
  done < "$MODELS_FILE"
fi
if [ "$NO_MODELS" -eq 1 ]; then
  log "[models] skipped (--no-models)"
else
  if [ "${#MODELS[@]}" -eq 0 ]; then
    while IFS= read -r m; do [ -n "$m" ] && MODELS+=("$m"); done < <(cd "$REPO_DIR" && "$PY" -c '
from dataclasses import fields
from src.config import ModelCfg
cfg, seen = ModelCfg(), []
for f in fields(cfg):
    v = getattr(cfg, f.name)
    if isinstance(v, str) and "/" in v and v not in seen:
        seen.append(v)
print("\n".join(seen))')
    [ "${#MODELS[@]}" -gt 0 ] || die "could not read the default models from src/config.py"
    log "[models] defaults from src/config.py: ${MODELS[*]}"
  fi
  "$PY" - ${MODELS[@]+"${MODELS[@]}"} <<'PY'
import os, sys, time
from huggingface_hub import HfApi, snapshot_download
token = os.environ.get("HF_TOKEN") or False      # never a stale stored login
api, failed = HfApi(), []
for repo in dict.fromkeys(m for m in sys.argv[1:] if m):
    for attempt in range(1, 4):
        try:
            files = api.list_repo_files(repo, token=token)
            allow = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken", "*.py"]
            if not any(f.endswith(".safetensors") for f in files):
                allow.append("*.bin")
            path = snapshot_download(repo, token=token, allow_patterns=allow)
            size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)
            print(f"[models] {repo}: {size / 1e9:.2f} GB in {path}", flush=True)
            break
        except Exception as e:
            print(f"[models] {repo}: attempt {attempt} failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
            time.sleep(15 * attempt)
    else:
        failed.append(repo)
if failed:
    sys.exit("[models] FAILED: " + " ".join(failed))
PY
fi

log "done; activate with:  . \"$ENV_FILE\""
echo SETUP_DONE
