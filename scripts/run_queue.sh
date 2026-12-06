#!/usr/bin/env bash
# run_queue.sh: run the commands of a queue file one after another. Resumable; continues after failures.
#
# Usage:  scripts/run_queue.sh QUEUE_FILE
#   Detached, from the repo root:
#     mkdir -p outputs/logs && setsid nohup scripts/run_queue.sh queue.txt > outputs/logs/queue.log 2>&1 < /dev/null &
#
# Queue file: one shell command per line; blank lines and lines starting with # are skipped. "name: command" names a
# job (name = letters, digits, . _ - followed by a colon and a space); otherwise the job id is L<line number>:
#     s3_seed0: python -m src.train_grpo train --train.arm S3 --train.seed 0
#     python -m src.train_grpo screen            # job id L2
# Each job runs as `bash -c "command"` from the repo root, in its own process group, with stdin from /dev/null, after
# sourcing the env file written by scripts/bench_setup.sh (.venv/bench_env.sh: venv, HF_HOME) when it exists.
#   outputs/logs/<id>.log      the job's output (appended; a header and a footer per attempt)
#   outputs/queue/<id>.done    written when the job exits 0; otherwise outputs/queue/<id>.failed (with the exit code)
#   outputs/queue/status.txt   runner state, current job with its start time, counts; rewritten at every change
# Restarting skips jobs that have a .done file (delete it to re-run a job) and retries failed or interrupted ones.
# Unnamed job ids follow line numbers, so name jobs if you will insert lines above them. The queue file is re-read
# before every job: jobs can be appended or commented out while the runner works. One runner per output directory
# (lock directory outputs/queue/.lock). SIGTERM / SIGINT stop the current job's process group and then the runner;
# that job is retried next time. Exit status: 0 if no job failed in this run.
# Environment: QUEUE_OUT (default <repo>/outputs), QUEUE_ENV (env file to source), QUEUE_KILL_GRACE (seconds between
# SIGTERM and SIGKILL for a job, default 30).
set -uo pipefail

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
if [ $# -ne 1 ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then usage; exit 2; fi
[ -f "$1" ] || { echo "queue file not found: $1" >&2; exit 2; }
QUEUE="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${QUEUE_OUT:-$ROOT/outputs}"
LOGS="$OUT/logs"
QDIR="$OUT/queue"
ENV_FILE="${QUEUE_ENV:-$ROOT/.venv/bench_env.sh}"
GRACE="${QUEUE_KILL_GRACE:-30}"
HOST="$(hostname)"
mkdir -p "$LOGS" "$QDIR" || exit 1
HAVE_SETSID=0
command -v setsid >/dev/null 2>&1 && HAVE_SETSID=1

ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*"; }
fmt_dur() { printf '%dh%02dm%02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }

# ----------------------------------------------------------------------------- lock (one runner per output dir)
LOCK="$QDIR/.lock"
OWN_LOCK=0
take_lock() {
  local pid="" host=""
  if mkdir "$LOCK" 2>/dev/null; then
    echo "$$ $HOST" > "$LOCK/owner"; OWN_LOCK=1; return 0
  fi
  [ -f "$LOCK/owner" ] && read -r pid host < "$LOCK/owner"
  if [ -z "$pid" ] || { [ "$host" = "$HOST" ] && ! kill -0 "$pid" 2>/dev/null; }; then
    say "removing stale lock (pid ${pid:-?})"
    rm -rf "$LOCK"
    if mkdir "$LOCK" 2>/dev/null; then echo "$$ $HOST" > "$LOCK/owner"; OWN_LOCK=1; return 0; fi
  fi
  echo "another runner holds $LOCK (pid ${pid:-?} on ${host:-?}); exiting" >&2
  return 1
}
release_lock() { [ "$OWN_LOCK" = 1 ] && rm -rf "$LOCK"; OWN_LOCK=0; }

# ----------------------------------------------------------------------------- queue parsing
# Prints "id<TAB>command" for every job line, in file order ("!dup<TAB>id<TAB>line" for a repeated id).
list_jobs() {
  local n=0 line id cmd seen=" "
  while IFS= read -r line || [ -n "$line" ]; do
    n=$((n + 1))
    line="${line%$'\r'}"
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [ -z "$line" ] && continue
    case "$line" in \#*) continue ;; esac
    if [[ "$line" =~ ^([A-Za-z0-9_.-]+):[[:space:]]+(.+)$ ]]; then
      id="${BASH_REMATCH[1]}"; cmd="${BASH_REMATCH[2]}"
    else
      id="L$n"; cmd="$line"
    fi
    case "$seen" in *" $id "*) printf '!dup\t%s\t%s\n' "$id" "$n"; continue ;; esac
    seen="$seen$id "
    printf '%s\t%s\n' "$id" "$cmd"
  done < "$QUEUE"
}

# Sets NEXT_ID / NEXT_CMD (first job not done and not yet attempted in this run) and the counts.
scan() {
  local id cmd
  NEXT_ID=""; NEXT_CMD=""; N_DONE=0; N_FAILED=0; N_PENDING=0; N_TOTAL=0
  while IFS=$'\t' read -r id cmd; do
    if [ "$id" = "!dup" ]; then
      case "$WARNED" in
        *" $cmd "*) ;;
        *) WARNED="$WARNED$cmd "; say "WARNING: repeated job id ${cmd%%$'\t'*} on line ${cmd#*$'\t'} is ignored" ;;
      esac
      continue
    fi
    N_TOTAL=$((N_TOTAL + 1))
    if [ -e "$QDIR/$id.done" ]; then N_DONE=$((N_DONE + 1)); continue; fi
    case "$ATTEMPTED" in *" $id "*) N_FAILED=$((N_FAILED + 1)); continue ;; esac
    N_PENDING=$((N_PENDING + 1))
    if [ -z "$NEXT_ID" ]; then NEXT_ID="$id"; NEXT_CMD="$cmd"; fi
  done < <(list_jobs)
}

write_status() {   # state [id cmd started]
  local tmp="$QDIR/.status.$$"
  {
    echo "state:    $1"
    echo "queue:    $QUEUE"
    echo "runner:   pid $$ on $HOST, since $RUNNER_START"
    echo "updated:  $(ts)"
    if [ $# -ge 4 ]; then
      echo "current:  $2"
      echo "started:  $4"
      echo "command:  $3"
      echo "log:      $LOGS/$2.log"
    fi
    echo "counts:   done=$N_DONE failed=$N_FAILED pending=$N_PENDING total=$N_TOTAL (failed = in this run)"
    if [ -n "$LAST" ]; then echo "last:     $LAST"; fi
  } > "$tmp"
  mv -f "$tmp" "$QDIR/status.txt"
}

# ----------------------------------------------------------------------------- jobs
signal_job() {   # SIG pid: the job's whole process group when it has one
  if [ "$HAVE_SETSID" = 1 ]; then
    kill -"$1" -- "-$2" 2>/dev/null || kill -"$1" "$2" 2>/dev/null
  else                       # no setsid (macOS): the job's shell, then the children it had
    local kids
    kids="$(pgrep -P "$2" 2>/dev/null | tr '\n' ' ')"
    kill -"$1" "$2" 2>/dev/null
    [ -z "$kids" ] || kill -"$1" $kids 2>/dev/null
  fi
  return 0
}

alive() {   # pid exists and is not a zombie
  local st
  st="$(ps -o stat= -p "$1" 2>/dev/null | tr -d ' ')"
  [ -n "$st" ] && [ "${st#Z}" = "$st" ]
}

on_signal() {
  local sig="$1" code="$2" i=0
  trap '' TERM INT
  say "received SIG$sig; stopping ${CUR_ID:-no job}"
  if [ -n "$CHILD" ]; then
    signal_job TERM "$CHILD"
    while [ "$i" -lt "$GRACE" ] && alive "$CHILD"; do sleep 1; i=$((i + 1)); done
    signal_job KILL "$CHILD"           # whatever is left of the job's process group
    wait "$CHILD" 2>/dev/null
    echo "===== $(ts) job $CUR_ID interrupted by SIG$sig (it will be retried)" >> "$LOGS/$CUR_ID.log"
    LAST="$CUR_ID interrupted by SIG$sig"
  fi
  write_status "interrupted"
  exit "$code"
}

run_job() {
  local id="$1" cmd="$2" log="$LOGS/$1.log" start started rc dur
  [ "$id" = "queue" ] && say "WARNING: job id 'queue' shares outputs/logs/queue.log with the runner's own log"
  rm -f "$QDIR/$id.failed"
  start=$(date +%s); started="$(ts)"
  CUR_ID="$id"
  write_status "running" "$id" "$cmd" "$started"
  say "start $id: $cmd"
  printf '===== %s start job %s on %s (queue %s)\n$ %s\n' "$started" "$id" "$HOST" "$QUEUE" "$cmd" >> "$log"
  local launcher=""
  [ "$HAVE_SETSID" = 1 ] && launcher="setsid"   # own process group, so signal_job reaches the job's children
  ( cd "$ROOT" && { [ ! -f "$ENV_FILE" ] || . "$ENV_FILE"; } && exec $launcher bash -c "$cmd" ) \
    >> "$log" 2>&1 < /dev/null &
  CHILD=$!
  wait "$CHILD"
  rc=$?
  CHILD=""
  dur=$(( $(date +%s) - start ))
  if [ "$rc" -eq 0 ]; then
    printf 'id: %s\ncommand: %s\nstarted: %s\nfinished: %s\nseconds: %s\nhost: %s\n' \
      "$id" "$cmd" "$started" "$(ts)" "$dur" "$HOST" > "$QDIR/$id.done"
    LAST="$id ok after $(fmt_dur "$dur")"
  else
    printf 'id: %s\ncommand: %s\nexit: %s\nstarted: %s\nfinished: %s\nseconds: %s\nhost: %s\n' \
      "$id" "$cmd" "$rc" "$started" "$(ts)" "$dur" "$HOST" > "$QDIR/$id.failed"
    LAST="$id FAILED (exit $rc) after $(fmt_dur "$dur")"
  fi
  echo "===== $(ts) end job $id: exit $rc after $(fmt_dur "$dur")" >> "$log"
  say "end $id: exit $rc after $(fmt_dur "$dur")"
  ATTEMPTED="$ATTEMPTED$id "
  CUR_ID=""
}

# ----------------------------------------------------------------------------- main
RUNNER_START="$(ts)"; ATTEMPTED=" "; WARNED=" "; LAST=""; CHILD=""; CUR_ID=""
N_DONE=0; N_FAILED=0; N_PENDING=0; N_TOTAL=0
take_lock || exit 1
trap release_lock EXIT
trap 'on_signal TERM 143' TERM
trap 'on_signal INT 130' INT
say "runner pid $$ on $HOST: queue $QUEUE, outputs $OUT, env file $([ -f "$ENV_FILE" ] && echo "$ENV_FILE" || echo -)"
while :; do
  scan
  if [ -z "$NEXT_ID" ]; then
    write_status "finished"
    say "queue finished: done=$N_DONE failed=$N_FAILED total=$N_TOTAL"
    break
  fi
  run_job "$NEXT_ID" "$NEXT_CMD"
done
[ "$N_FAILED" -eq 0 ]
