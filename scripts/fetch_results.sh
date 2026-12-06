#!/usr/bin/env bash
# fetch_results.sh: pull a remote outputs/ directory to this machine with rsync. Incremental; safe to re-run.
#
# Usage:  scripts/fetch_results.sh [options] [REMOTE] [LOCAL_DIR]
#   REMOTE     host:path, or a bare host (path = $FETCH_REMOTE_PATH, default study/rlsafety/outputs). Relative paths
#              start in the remote home. Default: $FETCH_REMOTE (no built-in default)
#   LOCAL_DIR  default: outputs/fetched/<host> under the current directory
# Options:
#   --with-adapters    also copy model weights (LoRA adapters: *.safetensors, *.bin, *.pt, ...) but not optimizer states
#   --all              copy everything, optimizer states included
#   -n, --dry-run      list what would be copied
#   --retries N        attempts when the connection fails (default 4; waits 15 s, 30 s, ... in between)
#   --ssh-opts "..."   extra ssh options, e.g. "-p 2222" (also $FETCH_SSH_OPTS)
#   --fallback-host H  after a failed connection, retry with -o HostName=H -o HostKeyAlias=<host> (flaky DNS / VPN;
#                      also $FETCH_FALLBACK_HOST)
#   -v, --verbose      list every transferred file
# By default weights are skipped: *.safetensors *.bin *.pt *.pth *.ckpt *.gguf *.h5 *.onnx *.msgpack. Logs, JSON/JSONL
# results, transcripts, configs and queue markers are always copied. Nothing is ever deleted locally.
# Examples:
#   Mac <- desktop:     scripts/fetch_results.sh
#   from a GPU machine: scripts/fetch_results.sh gpu-host:rlsafety/outputs
#                       (any ssh host alias from ~/.ssh/config; use the repo's path on that machine)
#   adapters as well:   scripts/fetch_results.sh --with-adapters gpu-host:rlsafety/outputs
set -uo pipefail

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "ERROR: $*" >&2; exit 2; }

REMOTE="" LOCAL="" MODE="results" DRY=0 RETRIES=4 VERBOSE=0
SSH_OPTS="${FETCH_SSH_OPTS:-}" FALLBACK="${FETCH_FALLBACK_HOST:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --with-adapters) MODE="adapters"; shift ;;
    --all) MODE="all"; shift ;;
    -n|--dry-run) DRY=1; shift ;;
    -v|--verbose) VERBOSE=1; shift ;;
    --retries) RETRIES="${2:?--retries needs a value}"; shift 2 ;;
    --ssh-opts) SSH_OPTS="${2?--ssh-opts needs a value}"; shift 2 ;;
    --fallback-host) FALLBACK="${2:?--fallback-host needs a value}"; shift 2 ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) if [ -z "$REMOTE" ]; then REMOTE="$1"; elif [ -z "$LOCAL" ]; then LOCAL="$1"; else die "too many arguments"; fi
       shift ;;
  esac
done
case "$RETRIES" in ''|*[!0-9]*) die "--retries must be a number" ;; esac
command -v rsync >/dev/null || die "rsync not found"

REMOTE="${REMOTE:-${FETCH_REMOTE:-}}"
[ -n "$REMOTE" ] || die "no remote given: pass HOST:PATH or set FETCH_REMOTE (see --help)"
case "$REMOTE" in
  *:*) HOST="${REMOTE%%:*}"; RPATH="${REMOTE#*:}" ;;
  *) HOST="$REMOTE"; RPATH="" ;;
esac
RPATH="${RPATH:-${FETCH_REMOTE_PATH:-study/rlsafety/outputs}}"
RPATH="${RPATH%/}"
[ -n "$HOST" ] || die "no host in $REMOTE"
LOCAL="${LOCAL:-outputs/fetched/$HOST}"
mkdir -p "$LOCAL" || die "cannot create $LOCAL"

FILTERS=(--exclude '__pycache__/' --exclude '.lock/' --exclude '.status.*')
case "$MODE" in
  results) for p in '*.safetensors' '*.bin' '*.pt' '*.pth' '*.ckpt' '*.gguf' '*.h5' '*.onnx' '*.msgpack'; do
             FILTERS+=(--exclude "$p")
           done ;;
  adapters) FILTERS+=(--exclude 'optimizer*') ;;
esac
OPTS=(-az --partial --prune-empty-dirs --timeout=120)
[ "$VERBOSE" -eq 1 ] && OPTS+=(-v)
[ "$DRY" -eq 1 ] && OPTS+=(-n -v)
[ "$VERBOSE" -eq 0 ] && [ "$DRY" -eq 0 ] && OPTS+=(--stats)

echo "[fetch] $HOST:$RPATH/ -> $LOCAL/ (mode: $MODE$([ "$DRY" -eq 1 ] && echo ', dry run'))"
rc=1
use_fallback=0
for attempt in $(seq 1 "$RETRIES"); do
  SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 $SSH_OPTS"
  [ "$use_fallback" -eq 1 ] && SSH="$SSH -o HostName=$FALLBACK -o HostKeyAlias=$HOST"
  rsync "${OPTS[@]}" "${FILTERS[@]}" -e "$SSH" "$HOST:$RPATH/" "$LOCAL/"
  rc=$?
  case "$rc" in
    0|24) rc=0; break ;;                       # 24: some source files vanished while copying (jobs still running)
    5|10|12|30|35|255)                         # connection problems: retry
      if [ "$attempt" -lt "$RETRIES" ]; then
        [ -n "$FALLBACK" ] && use_fallback=$((1 - use_fallback))
        echo "[fetch] attempt $attempt failed (rsync exit $rc); retrying in $((15 * attempt)) s"
        sleep $((15 * attempt))
      fi ;;
    *) break ;;
  esac
done
if [ "$rc" -eq 0 ]; then
  echo "[fetch] done: $(du -sh "$LOCAL" 2>/dev/null | cut -f1) in $LOCAL"
else
  echo "[fetch] FAILED (rsync exit $rc)" >&2
fi
exit "$rc"
