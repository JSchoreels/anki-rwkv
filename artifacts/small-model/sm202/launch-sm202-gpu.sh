#!/usr/bin/env bash
# Wider card and note adapters (SM202, Logic's r16cn): every GPU step, then the CPU read-out (design.md). SM201's
# launcher pattern; run tree wt/sm202-run (read-only while this runs). One detached launcher; every GPU step is one
# scripts/r01_queue.py ticket (owner sm202, claim gpu, cap 0.8; scorer retry passes 0.92 for memory only), purpose
# prefix "Wider card and note adapters (SM202): ".
#
#   DRYRUN=1 bash launch-sm202-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm202-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm202/artifacts/small-model/sm202/gpu/STOP  (checked between tickets; a
#         running training finishes its ticket (about 45-55 min, no snapshots); a stopped or failed training restarts)
# Log patterns: done "SM202 DONE", stopped or failed "SM202 STOP" (cause on an earlier line starting "STOP:").
# Order: GPU smoke; seed 2025: train the control (SM189's extra-pass recipe, stock) and the rank-16 arm; score both on
# the 732 set (REF + T24) and the decisive users (REF); "sm202_report.py near": only if a first-seed effect lies within
# 0.03% of the 0.05% bar (in [-0.08%, -0.02%]) on a rule set, seed 2026 of both arms (train + the same scorings); read-out.
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL (600 = the 10 h hard cap), else STOP.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm202-run
RUN_COMMIT=${RUN_COMMIT_OVERRIDE:-b538cad0}
S=C:/Users/jonat/workspace/wt/sm202/artifacts/small-model/sm202
G=$S/gpu
W=C:/Users/jonat/workspace/wt/sm202/work
TR=$W/sm202-train
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$R/scripts/small_model_heldout.py
TRAIN=$R/scripts/sm189_train.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
BASE=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/$TRACK/master.pth
BASE_SHA=8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19
CTL189=C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-b-ctl/master.pth
CTL189_SHA=e0816e5a752c880193ad2e3aa46c6022d3862fefaec387838f7caa45a9bf80b0
STEP0=$W/sm202-check/step0-r16-merged.pth
ARCH=w64-c1-d2p1u1
ARCH16=w64-c1-d2p1u1-r16cn
MAXREV=81920
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
LOG=$G/launch-sm202-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Wider card and note adapters (SM202): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-600}
mkdir -p "$G" "$TR"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm202-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm202 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM202 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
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
budget_ok() {  # budget_ok MINUTES: the minutes used + MINUTES fit in BUDGET_TOTAL
  [ "$DRYRUN" = 1 ] && return 0
  [ $(( $(used_minutes) + $1 )) -le "$BUDGET_TOTAL" ]
}
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket; the command records its own start time
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || return 1
  budget_ok "$minutes" || { log "STOP: GPU budget: $(used_minutes) of $BUDGET_TOTAL minutes used, $minutes more expected for: $purpose"; return 1; }
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min; GPU minutes so far $(used_minutes))"
  "$PY" "$QUEUE" run --owner sm202 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm202/launch-sm202-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
train() {  # train NAME SEED MINUTES [EXTRA...]: one ticket (no snapshots: a failed or stopped run restarts from scratch)
  local name=$1 seed=$2 minutes=$3; shift 3
  local extra="$*"
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  q "$minutes" "train $name (SM189's extra-pass recipe from the SM183 Instant-Only session base, seed $seed, max $MAXREV reviews${extra:+, $extra})" -- \
    bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS -u SM189_ZERO_GATE -u SM189_SOURCE -u SM201_GRADE_PROBES -u SM201_GRADE_OUT SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $TRAIN --arm ctl --base $BASE --out $TR/$name --max-reviews $MAXREV --workers 6 --memory-fraction 0.8 --log-every 100 --seed $seed $extra" >> "$G/train-$name.out" 2>&1 || return 1
  [ "$DRYRUN" = 1 ] && return 0
  [ "$(status_of "$name")" = complete ] || { log "STOP: $name did not complete (see $G/train-$name.out)"; return 1; }
  cp "$TR/$name/result.json" "$G/train-$name-result.json"
  log "$name complete: $(tail -1 "$G/train-$name.out" | tr -d '\r' | cut -c1-240)"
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
score() {  # score SET TAG ARCH PTH MINUTES LABEL...: one model per ticket (labels in one pass); retry passes for memory
  local set=$1 tag=$2 arch=$3 pth=$4 minutes=$5; shift 5
  local labels="$*" cap=0.8 pass n nmin prev=-1 pool users rows target only="" l
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; target=765;;
    732) pool=732; users=$USERS732; target=723;;
  esac
  rows=$G/sm202-rows-$set.jsonl
  for l in $labels; do only="$only --only $tag/$l"; done
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    nmin=999999
    for l in $labels; do
      n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$l@e2s-query"); [ "$n" -lt "$nmin" ] && nmin=$n
    done
    [ "$nmin" -ge "$target" ] && break
    [ "$nmin" = "$prev" ] && { log "$tag $labels ($set): no progress in the last pass, $nmin users; moving on"; break; }
    prev=$nmin
    q "$minutes" "scoring $tag at ${labels// /+} (session inputs) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE -u SM201_GRADE_PROBES -u SM201_GRADE_OUT SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$arch:$pth $only --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    for l in $labels; do log "$tag $l ($set): $(users_for "$rows" "$tag/$l@e2s-query") users (target $target)"; done
    cap=0.92
  done
  return 0
}
arm_pair() {  # arm_pair SUFFIX SEED: train + score the control and the rank-16 arm of one seed
  local suf=$1 seed=$2
  train sm202-ctl$suf "$seed" 55 || die "train sm202-ctl$suf"
  train sm202-r16$suf "$seed" 60 --lora-rank 16 --lora-lr-group new || die "train sm202-r16$suf"
  score 732 ctl$suf $ARCH "$TR/sm202-ctl$suf/master.pth" 30 $REF $T24 || die "score ctl$suf 732"
  score 732 r16$suf $ARCH16 "$TR/sm202-r16$suf/master.pth" 30 $REF $T24 || die "score r16$suf 732"
  score decisive ctl$suf $ARCH "$TR/sm202-ctl$suf/master.pth" 22 $REF || die "score ctl$suf decisive"
  score decisive r16$suf $ARCH16 "$TR/sm202-r16$suf/master.pth" 22 $REF || die "score r16$suf decisive"
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm202_gpu_check.py sm202_report.py sm202_check.py launch-sm202-gpu.sh users-decisive.json design.md check-cpu-sm202.json)" ] || die "sm202 files have uncommitted edits"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['pass'] else 1)" "$S/check-cpu-sm202.json" || die "the CPU proof check-cpu-sm202.json did not pass"
[ "$(sha256sum "$BASE" | cut -c1-64)" = "$BASE_SHA" ] || die "six-layer Tiny Instant-Only with session inputs (SM183) changed"
[ "$(sha256sum "$CTL189" | cut -c1-64)" = "$CTL189_SHA" ] || die "six-layer Tiny Instant-Only + pass (SM189 b-ctl) changed"
[ -s "$STEP0" ] || die "missing the step-0 checkpoint of the CPU proofs ($STEP0): rerun sm202_check.py cpu"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. GPU smoke
if [ ! -e "$G/smoke-ok" ]; then
  q 25 "GPU smoke (training memory and speed of the control and the rank-16 arm at 81,920 reviews on the longest gate user, SM189 b-ctl's committed rows reproduced, rank-16 layout on the GPU scorer)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm202_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm202.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-500)"; }
fi

# 2. seed 2025: control and rank-16 arm
arm_pair "" 2025
log "seed 2025 done; GPU minutes so far $(used_minutes)"

# 3. second seed only near the bar
if [ "$DRYRUN" = 1 ]; then log "DRYRUN: sm202_report.py near -> assume near (second seed)"; NEAR=0
else
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm202_report.py near ) > "$G/near.out" 2>&1; NEAR=$?
  log "near-bar check exit $NEAR (0 = second seed due, 1 = not, 2 = pending): $(tail -1 "$G/near.out" | tr -d '\r' | cut -c1-400)"
fi
if [ "$NEAR" = 0 ]; then
  arm_pair "-s2" 2026
  log "seed 2026 done; GPU minutes so far $(used_minutes)"
fi

# 4. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm202_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep -m1 '^\*\*' "$S/sm202-result.md" 2>/dev/null | tr -d '\r')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM202 DONE"
