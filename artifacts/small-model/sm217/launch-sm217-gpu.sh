#!/usr/bin/env bash
# Recall-weighted loss on both Tiny instant models (SM217): every GPU step, then the CPU read-out (design.md). One
# detached launcher; every GPU step is one scripts/r01_queue.py ticket (owner sm217, claim gpu, cap 0.8; scorer retry
# passes at 0.92 for memory only), purpose prefix "Recall-weighted Tiny ensemble (SM217): ".
#   Instant-Only arms: SM197's Instant-Only extra pass through SM216's wrapper (sm216_train.py, byte-identical).
#   Two-head arms: SM209 arm X2's extra pass (curve weight 2) through sm217_train.py (recall-weighted instant term).
#
#   DRYRUN=1 bash launch-sm217-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm217-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm217/artifacts/small-model/sm217/gpu/STOP  (a running ticket finishes; no
#         new ticket starts; running this launcher again resumes: finished extra passes and scored users are kept, an
#         unfinished extra pass restarts from scratch)
# Log patterns: done "SM217 DONE", stopped or failed "SM217 STOP" (cause on an earlier line starting "STOP:");
# "smoke: {...}"; "SM217 seed a scored: PICK=<io>,<th>|none"; "Small part: run|skip (...)".
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL, else STOP (the optional Small arm is
# skipped instead when it does not fit).
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window.
# Do not edit scripts/ expertium/ rwkv/ of wt/sm195-run or wt/sm179-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R1=C:/Users/jonat/workspace/wt/sm179-run          # holds sm204tio, sm205sio; not run here
R1_COMMIT=cd220759
R2=C:/Users/jonat/workspace/wt/sm195-run          # extra pass + scorer run tree (SM197's)
R2_COMMIT=7b7a86c7
S=C:/Users/jonat/workspace/wt/sm217/artifacts/small-model/sm217
G=$S/gpu
TR=C:/Users/jonat/workspace/wt/sm217/work/sm217-train
DUMP=C:/Users/jonat/workspace/wt/sm217/work/sm217-dump/e732   # per-review dumps (dataset-derived: never committed)
RS=$R1/artifacts/small-model
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
WRAP_IO=$S/sm216_train.py
WRAP_TH=$S/sm217_train.py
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
BASE_TTH=C:/Users/jonat/workspace/wt/sm209/work/sm209-train/sm209-x2/master.pth   # next-family Tiny two-head (sm209tth)
BASE_TTH_SHA=ec767ed658ed2a50ea134c85e36481c08291452569309e80e3f2985411f2bc33
BASE_SIO=$RS/sm205-io-lo-p2/expertium/$TRACK/master.pth          # next-family Small Instant-Only (sm205sio)
BASE_SIO_SHA=27311904cfaf1418a7d024848c8ae6c51036b72ead9544661691f0e0d9b19487
TK2=C:/Users/jonat/workspace/wt/sm216/work/sm216-train/sm216-tk2/master.pth      # SM216 arm k2 (seed a)
TK2_SHA=224010cabd2ffb2a662bfc7b1a1fefbf7d3b9972e87c683c7e9feea9dc7c7c85
MAXREV_TINY=81920               # SM189 / SM197 / SM209's Tiny review cap per user
MAXREV_SMALL=40960              # SM197 sio's review cap per user
LOG=$G/launch-sm217-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Recall-weighted Tiny ensemble (SM217): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-720}   # hard cap in GPU minutes (expected about 640 with the seed check, Small skipped)
mkdir -p "$G" "$TR" "$DUMP"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm217-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm217 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM217 STOP"; exit 1; }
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
  "$PY" "$QUEUE" run --owner sm217 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm217/launch-sm217-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
train() {  # train NAME KIND BASE KAPPA SEED: one extra pass (one ticket, no snapshots: a failed or stopped run restarts)
           # KIND io = Tiny Instant-Only (sm216_train.py, --loss instant); th = Tiny two-head (sm217_train.py, --loss
           # both, curve weight 2); sio = Small Instant-Only (sm216_train.py, 40,960 reviews)
  local name=$1 kind=$2 base=$3 kappa=$4 seed=$5 cmd arch maxrev what
  case "$kind" in
    io) cmd="$WRAP_IO --kappa $kappa"; arch=$TINY; maxrev=$MAXREV_TINY; what="SM197's Instant-Only recipe, loss instant";;
    th) cmd="$WRAP_TH --kappa $kappa --curve-weight 2"; arch=$TINY; maxrev=$MAXREV_TINY; what="SM209 X2's recipe, loss both, curve weight 2";;
    sio) cmd="$WRAP_IO --kappa $kappa"; arch=$SMALL; maxrev=$MAXREV_SMALL; what="SM197's Instant-Only recipe, loss instant";;
  esac
  local loss=instant; [ "$kind" = th ] && loss=both
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  [ "$DRYRUN" = 1 ] || [ -s "$base" ] || { log "STOP: missing base $base"; return 1; }
  rm -rf "$TR/$name"
  [ "$DRYRUN" = 1 ] || : > "$G/train-$name.out"
  q $([ "$kind" = sio ] && echo 80 || echo 60) "train $name (extra pass: $what, kappa $kappa, $arch, session inputs, 5,000 gate users, max $maxrev reviews, seed $seed)" -- \
    bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $cmd --arm ctl --arch $arch --loss $loss --source user_id:0 --base $base --out $TR/$name --max-reviews $maxrev --seed $seed --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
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
score() {  # score SET TAG ARCH PTH LABEL MINUTES: SM197's scoring (one model per ticket; retry passes for memory);
           # Tiny at T24 on the 732 set also writes the per-review dump (ensemble)
  local set=$1 tag=$2 arch=$3 pth=$4 label=$5 minutes=$6 cap=0.8 pass n prev=-1 pool users rows target dump=""
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm217-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm217-rows-732.jsonl; target=723;;
  esac
  [ "$set" = 732 ] && [ "$label" = "$T24" ] && dump="--dump $DUMP"
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (session inputs) on the $set set${dump:+ with dump}, pass $pass, cap $cap" -- bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$arch:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES $dump --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}
arm() {  # arm TAG KIND BASE KAPPA SEED: train sm217-TAG, then score it (Tiny: 732 REF, decisive REF, 732 T24 + dump)
  local tag=$1 kind=$2
  train "sm217-$tag" "$kind" "$3" "$4" "$5" || die "train sm217-$tag"
  local M=$TR/sm217-$tag/master.pth
  if [ "$kind" = sio ]; then
    score 732 "$tag" $SMALL "$M" $REF 20 && score decisive "$tag" $SMALL "$M" $REF 25 && score 732 "$tag" $SMALL "$M" $F6 25 \
      || die "scoring $tag"
  else
    score 732 "$tag" $TINY "$M" $REF 15 && score decisive "$tag" $TINY "$M" $REF 22 && score 732 "$tag" $TINY "$M" $T24 20 \
      || die "scoring $tag"
  fi
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm217.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
for t in "$R1 $R1_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ -z "$(git -C "$S" status --porcelain -- sm216_train.py sm217_train.py sm217_check.py sm217_gpu_check.py sm217_report.py launch-sm217-gpu.sh users-decisive.json design.md)" ] || die "sm217 files have uncommitted edits"
[ "$(sha256sum "$BASE_TIO" | cut -c1-64)" = "$BASE_TIO_SHA" ] || die "next-family Tiny Instant-Only (sm204tio) changed"
[ "$(sha256sum "$BASE_TTH" | cut -c1-64)" = "$BASE_TTH_SHA" ] || die "next-family Tiny two-head (sm209tth) changed"
[ "$(sha256sum "$BASE_SIO" | cut -c1-64)" = "$BASE_SIO_SHA" ] || die "next-family Small Instant-Only (sm205sio) changed"
[ "$(sha256sum "$TK2" | cut -c1-64)" = "$TK2_SHA" ] || die "SM216 arm k2 changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. GPU smoke: both K = 0 extra passes on the longest gate user; the scorer + dump reproduce the shipped T24 rows/dumps
if [ ! -e "$G/smoke-ok" ]; then
  q 20 "GPU smoke (K 0 extra passes on the longest gate user, two-head and Instant-Only; scorer + dump reproduce the shipped Tiny T24 rows and SM214's dumps)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm217_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm217.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-600)"; }
fi
# 2. SM216 arm k2 (seed a): its T24 dump on the 732 set (rows must reproduce SM216's)
score 732 tk2 $TINY "$TK2" $T24 20 || die "scoring tk2 (dump)"
# 3. seed a: Instant-Only K 0; two-head control (K 1) and K 0.2, K 0 (all curve weight 2)
arm tk0 io "$BASE_TIO" 0 2025
arm thc th "$BASE_TTH" 1 2025
arm thk2 th "$BASE_TTH" 0.2 2025
arm thk0 th "$BASE_TTH" 0 2025
# 4. the seed-a pick (pre-registered rule, sm217_report.py pick), then seed b (2026) of its new members
if [ "$DRYRUN" = 1 ]; then PICK=tk0,thk0; else
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm217_report.py pick ) > "$G/pick.out" 2>&1
  PICK=$(grep -o 'PICK=[^ ]*' "$G/pick.out" | tail -1 | cut -d= -f2 | tr -d '\r')
fi
log "SM217 seed a scored: PICK=${PICK:-?} ($(head -1 "$G/pick.out" 2>/dev/null | tr -d '\r' | cut -c1-400))"
case "$PICK" in
  none) log "no seed-a pair is GO: no seed b";;
  pending|"") die "pick report failed or pending ($G/pick.out)";;
  *)
    for m in ${PICK/,/ }; do
      case "$m" in
        tk2) arm tk2b io "$BASE_TIO" 0.2 2026;;
        tk0) arm tk0b io "$BASE_TIO" 0 2026;;
        thk2) arm thk2b th "$BASE_TTH" 0.2 2026;;
        thk0) arm thk0b th "$BASE_TTH" 0 2026;;
        sm204tio|sm209tth) ;;
        *) die "unknown pick member $m";;
      esac
    done;;
esac
# 5. optional, lowest priority: Small Instant-Only K 0 (only if it fits the budget; skipped otherwise, not a STOP)
if [ "$DRYRUN" = 1 ] || [ $(( $(used_minutes) + 150 )) -le "$BUDGET_TOTAL" ] || [ "$(status_of sm217-sk0)" = complete ]; then
  log "Small part: run (GPU minutes used $(used_minutes))"
  arm sk0 sio "$BASE_SIO" 0 2025
else
  [ "$DRYRUN" = 1 ] || touch "$G/small-skipped"
  log "Small part: skip (budget: $(used_minutes) of $BUDGET_TOTAL minutes used, about 150 needed)"
fi
# 6. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm217_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(tr -d '\r' < "$G/report.out" | tr '\n' ' ' | cut -c1-900)"
fi
log "GPU minutes used: $(used_minutes)"
log "SM217 DONE"
