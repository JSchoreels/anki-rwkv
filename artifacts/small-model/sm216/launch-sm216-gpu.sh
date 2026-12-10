#!/usr/bin/env bash
# Recall-weighted instant loss (SM216): every GPU step, then the CPU read-out (design.md). One detached launcher; every
# GPU step is one scripts/r01_queue.py ticket (owner sm216, claim gpu, cap 0.8; scorer retry passes at 0.92 for memory
# only), purpose prefix "Recall-weighted instant loss (SM216): ". SM197's Instant-Only extra pass (sm195_train.py
# --loss instant through sm216_train.py) and SM197's scoring, no cool-down pass.
#
#   DRYRUN=1 bash launch-sm216-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm216-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm216/artifacts/small-model/sm216/gpu/STOP  (a running extra pass or
#         scoring finishes its ticket; no new ticket starts; running this launcher again resumes: finished extra passes
#         and scored users are kept, an unfinished extra pass restarts from scratch)
# Log patterns: done "SM216 DONE", stopped or failed "SM216 STOP" (cause on an earlier line starting "STOP:");
# "G1 control reproduction: bitwise|near|fail"; "SM216 Tiny scored: SMALL=run|skip ..." after the three Tiny models.
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL, else STOP.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window.
# Do not edit scripts/ expertium/ rwkv/ of wt/sm195-run or wt/sm179-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R1=C:/Users/jonat/workspace/wt/sm179-run          # holds the bases (sm204tio, sm205sio, SM185 Instant-Only); not run here
R1_COMMIT=cd220759
R2=C:/Users/jonat/workspace/wt/sm195-run          # extra pass + scorer run tree (SM197's)
R2_COMMIT=7b7a86c7
S=C:/Users/jonat/workspace/wt/sm216/artifacts/small-model/sm216
G=$S/gpu
TR=C:/Users/jonat/workspace/wt/sm216/work/sm216-train
RS=$R1/artifacts/small-model
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
WRAP=$S/sm216_train.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
TINY=w64-c1-d2p1u1
SMALL=w64
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
F6=w8+lr2.16.4q6x8
EDGES=0,1,3,5,9,16,32,128,300,1000
BASE_TIO=$RS/sm204-io-lo-p2/expertium/$TRACK/master.pth          # next-family Tiny Instant-Only (sm204tio)
BASE_TIO_SHA=2e2d8b16d2c2b60b478714d0bbeb78dca5556c916bec90adb8a4d7da6b8ce080
BASE_SIO=$RS/sm205-io-lo-p2/expertium/$TRACK/master.pth          # next-family Small Instant-Only (sm205sio)
BASE_SIO_SHA=27311904cfaf1418a7d024848c8ae6c51036b72ead9544661691f0e0d9b19487
BASE_G1=$RS/sm185-io-ses-p2/expertium/$TRACK/master.pth          # SM197's Small Instant-Only extra-pass base (G1)
BASE_G1_SHA=aa6e61ce67d07358337c98496d0ab68aa9e40acb11534de4c03242bdef8990b8
MAXREV_TINY=81920               # SM189 / SM197's Tiny review cap per user
MAXREV_SMALL=40960              # SM197 sio's review cap per user
G1_USERS=1000
LOG=$G/launch-sm216-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Recall-weighted instant loss (SM216): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-720}   # hard cap in GPU minutes (expected about 600 with the Small part, 280 without)
mkdir -p "$G" "$TR"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm216-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm216 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM216 STOP"; exit 1; }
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
  "$PY" "$QUEUE" run --owner sm216 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm216/launch-sm216-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
extra() {  # extra NAME ARCH BASE MAXREV KAPPA MINUTES: SM197's Instant-Only extra pass (seed 2025) through the wrapper
           # with kappa KAPPA; one ticket, no snapshots: a failed or stopped run restarts
  local name=$1 arch=$2 base=$3 maxrev=$4 kappa=$5 minutes=$6
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  [ "$DRYRUN" = 1 ] || [ -s "$base" ] || { log "STOP: missing base $base"; return 1; }
  rm -rf "$TR/$name"
  [ "$DRYRUN" = 1 ] || : > "$G/train-$name.out"
  q "$minutes" "train $name (extra pass: SM197's Instant-Only recipe, $arch, loss instant, kappa $kappa, session inputs, 5,000 gate users, max $maxrev reviews, seed 2025)" -- \
    bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $WRAP --kappa $kappa --arm ctl --arch $arch --loss instant --source user_id:0 --base $base --out $TR/$name --max-reviews $maxrev --seed 2025 --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
  [ "$DRYRUN" = 1 ] && return 0
  [ "$(status_of "$name")" = complete ] || { log "STOP: $name did not complete (see $G/train-$name.out)"; return 1; }
  cp "$TR/$name/result.json" "$G/train-$name-result.json"
  log "$name complete: $(grep '"status"' "$G/train-$name.out" | tail -1 | tr -d '\r' | cut -c1-240)"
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
score() {  # score SET TAG ARCH PTH LABEL MINUTES: SM197's scoring (one model per ticket; retry passes for memory)
  local set=$1 tag=$2 arch=$3 pth=$4 label=$5 minutes=$6 cap=0.8 pass n prev=-1 pool users rows target
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm216-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm216-rows-732.jsonl; target=723;;
  esac
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (session inputs) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$arch:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}
tiny_arm() {  # tiny_arm TAG KAPPA: train sm216-TAG from sm204tio, then score it (732 REF, decisive REF, 732 T24)
  extra "sm216-$1" $TINY "$BASE_TIO" $MAXREV_TINY "$2" 60 || die "train sm216-$1"
  local M=$TR/sm216-$1/master.pth
  score 732 "$1" $TINY "$M" $REF 15 && score decisive "$1" $TINY "$M" $REF 22 && score 732 "$1" $TINY "$M" $T24 18 \
    || die "scoring $1"
}
small_arm() {  # small_arm TAG KAPPA: train sm216-TAG from sm205sio, then score it (732 REF, decisive REF, 732 F6)
  extra "sm216-$1" $SMALL "$BASE_SIO" $MAXREV_SMALL "$2" 80 || die "train sm216-$1"
  local M=$TR/sm216-$1/master.pth
  score 732 "$1" $SMALL "$M" $REF 20 && score decisive "$1" $SMALL "$M" $REF 25 && score 732 "$1" $SMALL "$M" $F6 25 \
    || die "scoring $1"
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm216.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
for t in "$R1 $R1_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ -z "$(git -C "$S" status --porcelain -- sm216_train.py sm216_check.py sm216_gpu_check.py sm216_report.py launch-sm216-gpu.sh users-decisive.json design.md)" ] || die "sm216 files have uncommitted edits"
[ "$(sha256sum "$BASE_TIO" | cut -c1-64)" = "$BASE_TIO_SHA" ] || die "next-family Tiny Instant-Only (sm204tio) changed"
[ "$(sha256sum "$BASE_SIO" | cut -c1-64)" = "$BASE_SIO_SHA" ] || die "next-family Small Instant-Only (sm205sio) changed"
[ "$(sha256sum "$BASE_G1" | cut -c1-64)" = "$BASE_G1_SHA" ] || die "Small Instant-Only with session inputs (SM185) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. GPU smoke: the kappa 0.2 extra pass on the longest gate user (Tiny and Small); the scorer reproduces committed rows
if [ ! -e "$G/smoke-ok" ]; then
  q 20 "GPU smoke (kappa 0.2 extra pass on the longest gate user, Tiny and Small; committed rows of sm204tio and sm205sio reproduced)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm216_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm216.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-500)"; }
fi
# 2. G1: SM197's Small Instant-Only extra pass (SM185 base, same command, wrapper at kappa 1) on its first 1,000 users,
#    compared line by line with SM197's own log
if [ ! -e "$G/g1-done" ]; then
  if [ "$(status_of sm216-g1)" != stopped-after-users ]; then
    rm -rf "$TR/sm216-g1"; [ "$DRYRUN" = 1 ] || : > "$G/train-sm216-g1.out"
    q 20 "G1: SM197's Small Instant-Only extra pass (SM185 base) rerun on its first $G1_USERS users, kappa 1" -- \
      bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $WRAP --kappa 1 --stop-after-users $G1_USERS --arm ctl --arch $SMALL --loss instant --source user_id:0 --base $BASE_G1 --out $TR/sm216-g1 --max-reviews $MAXREV_SMALL --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-sm216-g1.out" 2>&1 || die "G1 training"
  fi
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: sm216_check.py ctl"; else
    "$PY" -X utf8 "$S/sm216_check.py" ctl > "$G/g1.out" 2>&1
    grep -o 'G1=[a-z]*' "$G/g1.out" | tail -1 | cut -d= -f2 | tr -d '\r' > "$G/g1-done"
  fi
fi
G1=$(cat "$G/g1-done" 2>/dev/null | tr -d '\r'); G1=${G1:-bitwise}
log "G1 control reproduction: $G1 ($(head -1 "$G/g1.out" 2>/dev/null | cut -c1-300 | tr -d '\r'))"
case "$G1" in
  bitwise|near) ;;
  *) die "G1 failed: the rerun does not follow SM197's Small Instant-Only extra pass (gpu/check-ctl-sm216.json)";;
esac
# 3. Tiny: the matched control (stock loss), then kappa 0.5 and kappa 0.2, all from sm204tio
tiny_arm tc 1
tiny_arm tk5 0.5
tiny_arm tk2 0.2
# 4. interim gate for the Small part (pre-registered): run it only if a Tiny comparison reaches -0.01% (732 REF)
if [ "$DRYRUN" = 1 ]; then SMALLGO=run; else
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm216_report.py interim tiny ) > "$G/interim-tiny.out" 2>&1
  SMALLGO=$(grep -o 'SMALL=[a-z]*' "$G/interim-tiny.out" | tail -1 | cut -d= -f2 | tr -d '\r')
fi
log "SM216 Tiny scored: SMALL=${SMALLGO:-?} ($(head -1 "$G/interim-tiny.out" 2>/dev/null | tr -d '\r' | cut -c1-300))"
case "$SMALLGO" in
  run) small_arm sc 1; small_arm sk5 0.5; small_arm sk2 0.2;;
  skip) [ "$DRYRUN" = 1 ] || touch "$G/small-skipped"; log "Small part skipped by the pre-registered interim gate";;
  *) die "interim report failed ($G/interim-tiny.out)";;
esac
# 5. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm216_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(tr -d '\r' < "$G/report.out" | tr '\n' ' ' | cut -c1-900)"
fi
log "GPU minutes used: $(used_minutes)"
log "SM216 DONE"
