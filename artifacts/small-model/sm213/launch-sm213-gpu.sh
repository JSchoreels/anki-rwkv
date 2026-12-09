#!/usr/bin/env bash
# Big app curve scoring (SM213): the two Big two-head models scored three ways in one scorer pass each (published
# residual curve, app today = mixture alone, app fixed = residual + monotone rule from 1 day; sm213_score.py), on the
# 732 set and the 765 decisive users, then the CPU read-out (sm213_report.py). One detached launcher; every GPU step is
# one scripts/r01_queue.py ticket (owner sm213, claim gpu, cap 0.8; retry passes at 0.92 for memory only), purpose
# prefix "Big app curve scoring (SM213): ".
#
# WAITS FIRST until SM210's launcher log ends with "SM210 DONE" or "SM210 STOP" (checked every 5 minutes).
#
#   DRYRUN=1 bash launch-sm213-gpu.sh     (prints the tickets, runs nothing, does not wait for SM210)
#   bash launch-sm213-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume: scored users kept)
#   stop: touch C:/Users/jonat/workspace/wt/big-app-curve/artifacts/small-model/sm213/gpu/STOP  (a running scoring
#         finishes its ticket; no new ticket starts; running this launcher again resumes)
# Log patterns: done "SM213 DONE", stopped or failed "SM213 STOP" (cause on an earlier line starting "STOP:").
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL, else STOP.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window.
# Do not edit wt/sm213-run (the scorer tree) or this folder's scripts while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
SR=C:/Users/jonat/workspace/wt/sm213-run            # scorer tree, detached at SM187's scorer commit
SCORE_COMMIT=05c20ad5                                # 3709e917 + HELDOUT_EXTRA_LABEL_DB
S=C:/Users/jonat/workspace/wt/big-app-curve/artifacts/small-model/sm213
G=$S/gpu
WRAP=$S/sm213_score.py
BLOCK=$SR/artifacts/small-model/sm135/sm135_block.py   # quiet.json windows (scope all / gpu)
WAIT_LOG=C:/Users/jonat/workspace/wt/sm210/artifacts/small-model/sm210/gpu/launch-sm210-gpu.log
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187/users-decisive-big.json
LABELS=C:/Users/jonat/workspace/wt/sm187/work/label-db-decisive-big
REL=C:/Users/jonat/workspace/wt/sm91s2/artifacts/small-model/sm91s2-big-showtime/expertium/big-showtime/master.pth
REL_SHA=67ee8e9b0d0169733242c40646e0d2e5637845a25775762002ffc4e6396f9590
SES=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm187-big-ses/expertium/big-showtime/master.pth
SES_SHA=88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e
LOG=$G/launch-sm213-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Big app curve scoring (SM213): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-150}   # hard cap in GPU minutes (expected about 75: 4 x 13-18 min + smoke + retries)
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm213-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm213 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM213 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
used_minutes() { "$PY" -X utf8 -c "
import json, sys
try:
    print(round(sum(json.loads(l)['minutes'] for l in open(sys.argv[1]) if l.strip())))
except FileNotFoundError:
    print(0)" "$MINF" | tr -d '\r'; }
note_minutes() {  # note_minutes WHAT T0_FILE: GPU minutes from the ticket's own start (written by the command) to now
  local t0; t0=$(cat "$2" 2>/dev/null | tr -d '\r'); [ -n "$t0" ] || return 0
  "$PY" -X utf8 -c "import json, sys, time; print(json.dumps({'what': sys.argv[1], 'start': int(sys.argv[2]), 'minutes': round((time.time() - int(sys.argv[2])) / 60, 1)}))" "$1" "$t0" >> "$MINF"
  rm -f "$2"
}
wait_free() {  # wait_free MINUTES: until no quiet window is on or starts within MINUTES
  local b
  while true; do
    stopped && { log "STOP file present"; return 1; }
    b=$(block)
    case "$b" in NOW*) log "quiet window on ($b); waiting"; sleep 300; continue;; esac
    [ "${b#NEXT }" -ge $(( $1 + 5 )) ] && return 0
    log "next quiet window in ${b#NEXT } min (< $1 + 5 min needed); waiting"; sleep 300
  done
}
budget_ok() {  # budget_ok MINUTES: the minutes used + MINUTES fit in BUDGET_TOTAL
  [ "$DRYRUN" = 1 ] && return 0
  [ $(( $(used_minutes) + $1 )) -le "$BUDGET_TOTAL" ] && return 0
  log "STOP: GPU budget: $(used_minutes) of $BUDGET_TOTAL minutes used, $1 more expected"; return 1
}
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket; the command records its own start time
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || return 1
  budget_ok "$minutes" || return 1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm213 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm213/launch-sm213-gpu.sh (branch big-app-curve)" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
envof() { [ -n "$1" ] && echo "SM179_INPUTS=$1" || echo "-u SM179_INPUTS"; }
users_for() {  # users_for ROWS LABEL: users with a benchmark row of that label
  "$PY" -X utf8 -c "
import json, sys
n = set()
try:
    for r in map(json.loads, open(sys.argv[1], encoding='utf-8')):
        if 'benchmark' in r and r['label'] == sys.argv[2]: n.add(r['user_id'])
except FileNotFoundError:
    pass
print(len(n))" "$1" "$2" | tr -d '\r'
}
score() {  # score SET TAG PTH INPUTS MINUTES: REF through fork::, show-time inputs, three curves; retry passes at 0.92
  local set=$1 tag=$2 pth=$3 m=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target xl=""
  case "$set" in
    decisive) pool=2225; users=$USERSDEC; rows=$G/sm213-rows-decisive.jsonl; target=765; xl="HELDOUT_EXTRA_LABEL_DB=$LABELS";;
    732) pool=732; users=$USERS732; rows=$G/sm213-rows-732.jsonl; target=723;;
  esac
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/w8+s8hx8@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag (REF, fork::, inputs ${m:-none}, three curves) on the $set set, pass $pass, cap $cap" -- bash -c "cd $SR && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS $(envof "$m") $xl PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap SM213_TREE=$SR $PY -X utf8 $WRAP --pool $pool --users-file $users --model $tag=fork::$pth --only $tag/w8+s8hx8 --inputs e2s-query --deleted-cards neighbour --nonfinite-rows --time-limit 7200 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag ($set): $(users_for "$rows" "$tag/w8+s8hx8@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
# 0. wait for SM210 (its launcher log must end with SM210 DONE or SM210 STOP)
if [ "$DRYRUN" != 1 ]; then
  while true; do
    stopped && die "STOP file present while waiting for SM210"
    last=$(grep -v '^[[:space:]]*$' "$WAIT_LOG" 2>/dev/null | tail -n 1 | tr -d '\r')
    case "$last" in *"SM210 DONE"*|*"SM210 STOP"*) log "SM210 ended: $last"; break;; esac
    [ -e "$G/.waiting" ] || { log "waiting for SM210 (last line of its log: ${last:0:160})"; touch "$G/.waiting"; }
    sleep 300
  done
  rm -f "$G/.waiting"
fi
# preconditions: CPU proofs, the scorer tree clean at its commit, the SM213 scripts committed, both checkpoints unchanged
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-rule.json'))['ok'] and json.load(open(r'$S/check-cpu-sm213.json'))['ok'] else 1)" || die "CPU proofs not OK (check-rule.json / check-cpu-sm213.json)"
[ -z "$(git -C "$SR" status --porcelain rwkv scripts expertium)" ] || die "scorer tree $SR has source edits"
[ "$(git -C "$SR" rev-parse --short=8 HEAD | tr -d '\r')" = "$SCORE_COMMIT" ] || die "scorer tree HEAD is not $SCORE_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm213_score.py sm213_report.py launch-sm213-gpu.sh users-smoke.json ../../../release/package/big/reference/app_curve.py)" ] || die "sm213 files have uncommitted edits"
[ "$DRYRUN" = 1 ] || [ "$(sha256sum "$REL" | cut -c1-64)" = "$REL_SHA" ] || die "the show-time big model (SM91s2) master changed"
[ "$DRYRUN" = 1 ] || [ "$(sha256sum "$SES" | cut -c1-64)" = "$SES_SHA" ] || die "Big with session inputs (SM187) master changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), scorer tree $SCORE_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. GPU smoke: 3 small 732-set users with the show-time big model; published fields must reproduce SM187's rows
if [ ! -e "$G/smoke-ok" ]; then
  q 8 "GPU smoke (sm91s2-big-release, 3 small 732-set users; published fields vs SM187's rows)" -- bash -c "cd $SR && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM179_INPUTS PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=0.8 SM213_TREE=$SR $PY -X utf8 $WRAP --pool 732 --users-file $S/users-smoke.json --model sm91s2-big-release=fork::$REL --only sm91s2-big-release/w8+s8hx8 --inputs e2s-query --deleted-cards neighbour --nonfinite-rows --time-limit 900 --out $G/smoke-rows.jsonl" >> "$G/smoke.out" 2>&1 || die "GPU smoke scoring failed ($G/smoke.out)"
  if [ "$DRYRUN" != 1 ]; then
    "$PY" -X utf8 "$S/sm213_report.py" smoke "$G/smoke-rows.jsonl" >> "$G/smoke.out" 2>&1 || die "GPU smoke check failed ($G/smoke.out)"
    touch "$G/smoke-ok"; log "smoke: $(grep 'SM213 smoke' "$G/smoke.out" | tail -1 | tr -d '\r' | cut -c1-300)"
  fi
fi
# 2. scoring: 732 set, then the decisive users (SM187's ticket lengths: 13 / 16 min per model, no dump here)
score 732 sm91s2-big-release "$REL" "" 18 || die "scoring sm91s2-big-release on the 732 set"
score 732 sm187-big-ses "$SES" session 18 || die "scoring sm187-big-ses on the 732 set"
score decisive sm91s2-big-release "$REL" "" 22 || die "scoring sm91s2-big-release on the decisive users"
score decisive sm187-big-ses "$SES" session 22 || die "scoring sm187-big-ses on the decisive users"
# 3. read-out (CPU)
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm213_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 complete, 2 a model/set without rows): see $S/sm213-result.md"
fi
log "GPU minutes used: $(used_minutes)"
log "SM213 DONE"
