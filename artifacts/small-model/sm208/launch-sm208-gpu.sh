#!/usr/bin/env bash
# Big cool-down without the review type (SM208): every GPU step, then the CPU read-out (design.md). One detached
# launcher; every GPU step is one scripts/r01_queue.py ticket (owner sm208, claim gpu, cap 0.8; scorer retry passes at
# 0.92 for memory only), purpose prefix "Big cool-down without the review type (SM208): ".
# Order: trainer smoke of the arm; G1 (SM187's epoch retrained to its 400-user snapshot, compared bit for bit); the
# scorer smoke; the arm's epoch (z22); scoring (arm: 732 set REF / T24 / F6 + decisive REF, input 22 zeroed; control
# SM187: 732 set T24 / F6); the read-out; a second seed only near the bar; the final read-out.
# If G1 fails and CONTROL_ARM=1 (default, design.md "Control"), the matched control arm (SM187's epoch retrained in
# full, sm208-big-ctl) is trained and scored after the arm, and no second seed runs.
#
#   DRYRUN=1 bash launch-sm208-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm208-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm208/artifacts/small-model/sm208/gpu/STOP  (a running epoch snapshots at
#         the next user boundary and exits; a running scorer ends its ticket; rerun this launcher to resume: the epoch
#         resumes from its last 50-user snapshot, scored users are kept, finished steps are skipped)
# Log patterns: done "SM208 DONE", stopped or failed "SM208 STOP" (cause on an earlier line starting "STOP:");
# first-seed read-out "SM208 scored: ...".
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL (1,200 = the hard cap of 20 GPU hours).
# Do not edit scripts/ expertium/ rwkv/ of wt/sm179-run or wt/sm206-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R1=C:/Users/jonat/workspace/wt/sm179-run          # training tree (SM187's, unchanged)
R1_COMMIT=cd220759
R2=C:/Users/jonat/workspace/wt/sm206-run          # scorer tree (SM187's sm187-run 05c20ad5 + SM206_ZERO_INPUTS)
R2_COMMIT=b4522fe9
S=C:/Users/jonat/workspace/wt/sm208/artifacts/small-model/sm208
G=$S/gpu
RS=$R1/artifacts/small-model
RUN=$S/sm208_run.py
PREP=$S/sm208_prepare.py
BLOCK=$R1/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive-big.json
LABELS=C:/Users/jonat/workspace/wt/sm187/work/label-db-decisive-big
TRACK=big-showtime
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
F6=w8+lr2.16.4q6x8
EDGES=0,1,3,5,9,16,32,128,300,1000
SM187=$RS/sm187-big-ses/expertium/$TRACK/master.pth
SM187_SHA=88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e
LOG=$G/launch-sm208-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Big cool-down without the review type (SM208): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-1200}   # hard cap (GPU minutes); first seed about 620-650, a second seed about +520
CONTROL_ARM=${CONTROL_ARM:-1}        # a failed G1 trains the matched control arm (design.md "Control")
MIN_EPOCH=${MIN_EPOCH:-440}          # SM187's epoch: 415.5 min training (14,855 reviews/s) + start-up
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm208-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm208 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM208 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
result_status() { R3="$RS/$1/expertium/$TRACK/result.json" "$PY" -X utf8 -c "
import json, os
p = os.environ['R3']
print(json.load(open(p)).get('status') if os.path.exists(p) else 'none')" | tr -d '\r'; }
done_in() { [ "$(result_status "$1")" = complete ]; }
left_minutes() {  # left_minutes FOLDER: MIN_EPOCH x the share of reviews not yet behind the latest snapshot, + 15
  "$PY" -X utf8 -c "
import json, sys
from pathlib import Path
f = Path(sys.argv[1]); total = json.load(open(f / 'decay.json'))['training_reviews_after_trims']
done = 0
for p in [f / 'expertium' / '$TRACK' / 'snapshots' / 'latest.json'] + sorted(f.glob('attempts/*/expertium/$TRACK/snapshots/latest.json')):
    try:
        s = json.load(open(p)); s = json.load(open(p.parent / s['latest'] / 'snapshot.json')) if 'latest' in s else s
        done = max(done, int(s.get('review_presentations', 0)))
    except Exception:
        pass
print(int(int(sys.argv[2]) * (1 - done / total)) + 15)" "$RS/$1" "$MIN_EPOCH" 2>/dev/null | tr -d '\r' || echo "$MIN_EPOCH"; }
used_minutes() { "$PY" -X utf8 -c "
import json, sys
try:
    print(round(sum(json.loads(l)['minutes'] for l in open(sys.argv[1]) if l.strip())))
except FileNotFoundError:
    print(0)" "$MINF" | tr -d '\r'; }
note_minutes() {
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
budget_ok() {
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
  "$PY" "$QUEUE" run --owner sm208 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm208/launch-sm208-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
cool() {  # cool FOLDER [STOP_AT_FILE]: one epoch in wt/sm179-run (resumes from its last snapshot) until complete (or,
          # with STOP_AT_FILE, until that file exists: then a snapshot stop); snapshot stop on STOP / a quiet window
  local f=$1 stop_at=${2:-} pid b why sent minutes
  while ! done_in "$f"; do
    stopped && { log "STOP file present"; return 1; }
    [ -n "$stop_at" ] && [ -e "$stop_at" ] && return 0
    if [ -n "$stop_at" ]; then minutes=45; elif [ "$DRYRUN" = 1 ]; then minutes=$MIN_EPOCH; else minutes=$(left_minutes "$f"); fi
    wait_free 30 || return 1
    budget_ok "$minutes" || return 1
    if [ "$DRYRUN" = 1 ]; then log "DRYRUN epoch $f in $R1 (~$minutes min${stop_at:+, until $(basename "$(dirname "$stop_at")")})"
      echo "    cmd: env SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 $PY -X utf8 $RUN run --out $RS/$f" >> "$LOG"; return 0; fi
    log "train: $f in $R1 (session inputs, expected ~$minutes min${stop_at:+, until $(basename "$(dirname "$stop_at")")})"
    ( cd "$R1" && "$PY" "$QUEUE" run --owner sm208 --purpose "${P}train $f" --claim gpu --expected-minutes "$minutes" \
      --launched-by "detached launcher sm208/launch-sm208-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0-$f" \
      env -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u RWKV_NO_JIT -u SM206_ZERO_INPUTS SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 "$PY" -X utf8 "$RUN" run --out "$RS/$f" ) >> "$G/train-$f.out" 2>&1 &
    pid=$!
    sent=0
    while kill -0 "$pid" 2>/dev/null; do
      b=$(block); why=""
      stopped && why="STOP file"
      { [[ "$b" == NOW* ]] || { [[ "$b" == NEXT* ]] && [ "${b#NEXT }" -le 2 ]; }; } && why="quiet window ($b)"
      [ -n "$stop_at" ] && [ -e "$stop_at" ] && why="reached $(basename "$(dirname "$stop_at")")"
      if [ -n "$why" ] && [ $sent = 0 ]; then
        log "snapshot stop of $f ($why)"; ( cd "$R1" && env SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 "$PY" -X utf8 "$RUN" stop --out "$RS/$f" > /dev/null 2>&1 ); sent=1
      fi
      sleep 30
    done
    wait "$pid"; local rc=$?; note_minutes "train $f" "$G/.t0-$f"; log "exit $rc: train $f"
    [ -n "$stop_at" ] && [ -e "$stop_at" ] && return 0
    done_in "$f" && break
    [ $sent = 0 ] && { log "STOP: $f ended without completing and without a stop request (see $G/train-$f.out)"; return 1; }
  done
  [ "$DRYRUN" = 1 ] || log "$f complete: $("$PY" -X utf8 -c "import json; r=json.load(open(r'$RS/$f/expertium/$TRACK/result.json')); a=(r.get('expertium_catch_up') or {}).get('architecture') or {}; print(f\"{r.get('review_presentations',0):,} reviews, {r.get('training_seconds',0)/60:.1f} min, {r.get('reviews_per_second',0):,.0f} reviews/s (SM187 14,855), peak allocated {r.get('peak_allocated_mib',0):,.0f} MiB, architecture {a.get('name')}, teacher in result {'distillation' in (r.get('expertium_catch_up') or {})}\")" | tr -d '\r')"
  return 0
}
prep() {  # prep ARM: the folder (once) and the pair check
  [ "$DRYRUN" = 1 ] && return 0
  if [ ! -f "$RS/sm208-big-$1/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p1 --arm "$1" >> "$LOG" 2>&1 || { log "STOP: prepare of sm208-big-$1 failed"; return 1; }
  fi
  "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed (sm208-big-$1)"; return 1; }
}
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
score() {  # score SET TAG PTH ZERO MINUTES LABEL...: one scorer run per pass (all labels; finished users are skipped),
           # fork::, session + show-time inputs, SM187's flags; ZERO=22 sets SM206_ZERO_INPUTS=22, "-" leaves it unset
  local set=$1 tag=$2 pth=$3 zero=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target xl="" ze="" only="" lab
  shift 5
  case "$set" in
    decisive) pool=2225; users=$USERSDEC; rows=$G/sm208-rows-decisive.jsonl; target=765; xl="HELDOUT_EXTRA_LABEL_DB=$LABELS";;
    732) pool=732; users=$USERS732; rows=$G/sm208-rows-732.jsonl; target=723;;
  esac
  zword=read; [ "$zero" = 22 ] && { ze="SM206_ZERO_INPUTS=22"; zword=zeroed; }
  for lab in "$@"; do only="$only --only $tag/$lab"; done
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    if [ "$DRYRUN" = 1 ]; then n=0; else
      n=$target; for lab in "$@"; do m=$(users_for "$rows" "$tag/$lab@e2s-query"); [ "$m" -lt "$n" ] && n=$m; done
    fi
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag ($set): no progress in the last pass, $n users on its least-scored label; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $* (input 22 $zword, session inputs) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM206_ZERO_INPUTS -u HELDOUT_EXTRA_LABEL_DB SM179_INPUTS=session $ze $xl PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=fork::$pth $only --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 10800 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    for lab in "$@"; do log "$tag $lab ($set): $(users_for "$rows" "$tag/$lab@e2s-query") users scored (target $target)"; done
    cap=0.92; minutes=15
  done
  return 0
}
end_of() { echo "$RS/sm208-big-$1/expertium/$TRACK/master.pth"; }
score_arm() {  # score_arm TAG: the arm's rule scorings with input 22 zeroed
  score 732 "$1" "$(end_of "$1")" 22 85 $REF $T24 $F6 && score decisive "$1" "$(end_of "$1")" 22 25 $REF
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL, CONTROL_ARM=$CONTROL_ARM)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm208.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
for t in "$R1 $R1_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ "$DRYRUN" = 1 ] || [ -z "$(git -C "$S" status --porcelain -- sm208_run.py sm208_prepare.py sm208_updates.py sm208_check.py sm208_gpu_check.py sm208_report.py launch-sm208-gpu.sh users-decisive-big.json design.md)" ] || die "sm208 files have uncommitted edits"
[ "$(sha256sum "$SM187" | cut -c1-64)" = "$SM187_SHA" ] || die "Big with session inputs (SM187) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. trainer smoke of the arm
prep z22 || die "prepare sm208-big-z22"
if [ ! -e "$G/smoke-trainer-ok" ]; then
  q 8 "trainer smoke of sm208-big-z22 (2 users x 512 reviews, scratch copy)" -- bash -c "cd $R1 && env -u RWKV_NO_JIT -u SM206_ZERO_INPUTS SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 $PY -X utf8 $RUN smoke --out $RS/sm208-big-z22" >> "$G/smoke.out" 2>&1 \
    || die "trainer smoke of sm208-big-z22 failed (see $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-trainer-ok"; log "trainer smoke: $(grep '"smoke"' "$G/smoke.out" | tail -1 | cut -c1-240 | tr -d '\r')"; }
fi
# 2. G1: SM187's epoch reproduced to its 400-user snapshot
prep ctlcheck || die "prepare sm208-big-ctlcheck"
if [ ! -e "$G/g1-done" ]; then
  snap=$RS/sm208-big-ctlcheck/expertium/$TRACK/snapshots/users-00400/snapshot.json
  ls "$RS"/sm208-big-ctlcheck/attempts/*/expertium/$TRACK/snapshots/users-00400/snapshot.json > /dev/null 2>&1 || cool sm208-big-ctlcheck "$snap" || die "G1 training"
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: sm208_check.py ctl"; else
    "$PY" -X utf8 "$S/sm208_check.py" ctl >> "$LOG" 2>&1 && echo pass > "$G/g1-done" || echo fail > "$G/g1-done"
  fi
fi
G1=$(cat "$G/g1-done" 2>/dev/null | tr -d '\r'); G1=${G1:-pass}
log "control reproduction (G1, SM187's epoch to 400 users, wt/sm179-run): $G1"
if [ "$G1" != pass ]; then
  [ "$CONTROL_ARM" = 1 ] || die "G1 failed (gpu/check-ctl-sm208.json) and CONTROL_ARM=0"
  log "G1 failed: the matched control arm sm208-big-ctl will be trained after the arm (design.md \"Control\")"
fi
# 3. scorer smoke
if [ ! -e "$G/smoke-ok" ]; then
  q 12 "GPU smoke (the scorer reproduces SM187's committed REF rows and SM206's zeroed rows)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm208_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm208.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
# 4. the arm's epoch and its scoring; the control's T24 / F6 rows (SM187, the switch unset)
cool sm208-big-z22 || die "train sm208-big-z22"
score_arm z22 || die "scoring z22"
if [ "$G1" = pass ]; then
  score 732 sm187-big-ses "$SM187" - 60 $T24 $F6 || die "scoring the control SM187 at T24 / F6"
else
  prep ctl || die "prepare sm208-big-ctl"
  cool sm208-big-ctl || die "train sm208-big-ctl"
  score 732 ctl "$(end_of ctl)" - 85 $REF $T24 $F6 && score decisive ctl "$(end_of ctl)" - 25 $REF || die "scoring ctl"
fi
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm208_report.py report ) > "$G/report-interim.out" 2>&1
  log "SM208 scored: $(grep -m1 '^\*\*Verdict' "$S/sm208-result.md" 2>/dev/null | tr -d '\r')"
fi
log "first seed done; GPU minutes so far $(used_minutes)"
# 5. a second seed, only near the bar, only with a reproduced control, only if it fits the budget
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm208_report.py near ) > "$G/near.out" 2>&1
  rc=$?; SEED2=$(grep -o 'SECOND_SEED=[a-z0-9]*' "$G/near.out" | tail -1 | cut -d= -f2 | tr -d '\r')
  log "near-bar check exit $rc (0 = a second seed due, 1 = none, 2 = pending): SECOND_SEED=$SEED2"
  [ "$rc" = 2 ] && die "near-bar check pending (missing users or non-finite rows; see gpu/near.out)"
else
  SEED2=${DRYRUN_SEED2:-z22}
fi
if [ "$SEED2" = z22 ]; then
  need=$(( MIN_EPOCH + 110 ))
  if [ "$G1" != pass ]; then
    log "SECOND SEED DUE, NOT RUN: G1 failed, the budget went to the matched control arm"
  elif [ "$DRYRUN" != 1 ] && [ $(( $(used_minutes) + need )) -gt "$BUDGET_TOTAL" ]; then
    log "SECOND SEED DUE, NOT RUN: $(used_minutes) + $need > $BUDGET_TOTAL GPU minutes (rerun with BUDGET_TOTAL=$(( $(used_minutes) + need )) to run it)"
  else
    log "second seed of the arm (training_seed 2026, rows reshuffled with random.Random(2026))"
    prep z22s2 || die "prepare sm208-big-z22s2"
    cool sm208-big-z22s2 || die "train sm208-big-z22s2"
    score_arm z22s2 || die "scoring z22s2"
  fi
fi
# 6. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm208_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep -m1 '^\*\*Verdict' "$S/sm208-result.md" 2>/dev/null | tr -d '\r')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM208 DONE"
