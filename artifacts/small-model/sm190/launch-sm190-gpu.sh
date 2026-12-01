#!/usr/bin/env bash
# Five-layer Tiny with write-back (SM190): every GPU step, then the CPU read-out (design.md). One detached launcher
# (SM189's pattern); every GPU step is one scripts/r01_queue.py ticket (owner sm190, claim gpu, cap 0.8; scorer retry
# passes 0.92 for memory only), purpose prefix "Five-layer Tiny with write-back (SM190): ".
#
#   DRYRUN=1 bash launch-sm190-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm190-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm190/artifacts/small-model/sm190/gpu/STOP  (no new ticket starts; a running
#         training is not interrupted (about 45-90 min, no snapshots); a stopped or failed training restarts from scratch)
# Log patterns: done "SM190 DONE", stopped or failed "SM190 STOP" (cause on an earlier line starting "STOP:").
# Order: GPU smoke (training memory, scorer on the GPU path); arm B (session base, decides): five-layer + writers
# (b5-wb), its scorings 732 REF / decisive REF / 732 T24, then the five-layer without writers (b5-ctl) and its scorings;
# arm A (the release base) if the budget allows: a5-wb (732 REF / T24), then a5-ctl; the read-out. The six-layer
# comparison models are SM189's rows (b-ctl, b-wb, a-ctl, a-wb), reused read-only after `sm190_report.py verify`.
# Budget: BUDGET_TOTAL GPU minutes (default 660 = 11 h hard stop): no ticket starts beyond it; arm A's a5-wb starts only
# if at most ARM_A_GATE minutes (default 330) were used, a5-ctl only if at most ARM_A_CTL_GATE (default 480).
# Do not edit scripts/ expertium/ rwkv/ of the run tree (wt/sm190-run) while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm190-run
RUN_COMMIT=${RUN_COMMIT_OVERRIDE:-9ed021a8}
S=C:/Users/jonat/workspace/wt/sm190/artifacts/small-model/sm190
G=$S/gpu
W=C:/Users/jonat/workspace/wt/sm190/work
TR=$W/sm190-train
DUMP=$W/sm190-dump
CHECK=$W/sm190-check
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$R/scripts/small_model_heldout.py
TRAIN=$R/scripts/sm189_train.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
FIVE=w64-c1-d1p1u1
DROP=rwkv_modules.1.blocks.1.
BASE_A=C:/Users/jonat/workspace/wt/sm130/artifacts/small-model/sm130-io-dec2ep32k-p2/expertium/$TRACK/master.pth
BASE_A_SHA=23f037282379199bd113a5297737c920fcbefd702b7b76eecc0095b8a31186a2
BASE_B=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/$TRACK/master.pth
BASE_B_SHA=8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
MAXREV=81920
LOG=$G/launch-sm190-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Five-layer Tiny with write-back (SM190): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-660}
ARM_A_GATE=${ARM_A_GATE:-330}
ARM_A_CTL_GATE=${ARM_A_CTL_GATE:-480}
mkdir -p "$G" "$TR" "$DUMP"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm190-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM190 STOP"; exit 1; }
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
    stopped && return 1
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
  budget_ok 0 || { log "STOP: GPU budget used ($(used_minutes) of $BUDGET_TOTAL minutes) before: $purpose"; return 1; }
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm190 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm190/launch-sm190-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
envof() { [ -n "$1" ] && echo "SM179_INPUTS=$1" || echo "-u SM179_INPUTS"; }
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
train() {  # train NAME ARM BASE INPUTS MINUTES: one ticket, the five-layer cut of BASE (no snapshots: restarts from scratch)
  local name=$1 arm=$2 base=$3 m=$4 minutes=$5
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  q "$minutes" "train $name (five-layer $FIVE, $arm, inputs ${m:-none}, SM189's recipe, 5,000 gate users, max $MAXREV reviews)" -- \
    bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START $(envof "$m") PYTORCH_JIT=0 $PY -X utf8 $TRAIN --arm $arm --base $base --arch $FIVE --drop $DROP --out $TR/$name --max-reviews $MAXREV --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
  [ "$DRYRUN" = 1 ] && return 0
  [ "$(status_of "$name")" = complete ] || { log "STOP: $name did not complete (see $G/train-$name.out)"; return 1; }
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
score() {  # score SET TAG LABEL INPUTS WRITERS MINUTES: one model per ticket; dumps (all scope) for REF; retry passes
  local set=$1 tag=$2 label=$3 m=$4 wr=$5 minutes=$6 cap=0.8 pass n prev=-1 pool users rows target extra="" pth
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm190-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm190-rows-732.jsonl; target=723;;
  esac
  pth=$TR/sm190-$tag/master.pth
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  [ -n "$wr" ] && extra="SM189_WRITERS=$wr SM189_PICARD=3"
  local dumpflags=""
  [ "$label" = "$REF" ] && dumpflags="--dump $DUMP/$set --dump-scope all"
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (five-layer, inputs ${m:-none}${wr:+, writers K=3}) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_SOURCE -u SM189_WRITER_WEIGHTS $(envof "$m") $extra PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$FIVE:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES $dumpflags --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}

log "launch (DRYRUN=$DRYRUN)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm190.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm190_check.py sm190_gpu_check.py sm190_report.py launch-sm190-gpu.sh users-decisive.json design.md)" ] || die "sm190 files have uncommitted edits"
[ "$(sha256sum "$BASE_A" | cut -c1-64)" = "$BASE_A_SHA" ] || die "the release six-layer Tiny Instant-Only (SM130) changed"
[ "$(sha256sum "$BASE_B" | cut -c1-64)" = "$BASE_B_SHA" ] || die "six-layer Tiny Instant-Only with session inputs (SM183) changed"
for f in six-zeroed.pth five-cut.pth writers-init.pth; do [ -s "$CHECK/$f" ] || die "missing $CHECK/$f (rerun sm190_check.py cpu)"; done
( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm190_report.py verify ) >> "$G/verify.out" 2>&1 || die "SM189 rows/checkpoints for reuse not verified (see $G/verify.out)"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT, SM189 reuse verified, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. GPU smoke: training memory at 81,920 reviews (five-layer write-back), scorer five-layer == six-layer zeroed on the GPU
if [ ! -e "$G/smoke-ok" ]; then
  q 20 "GPU smoke (five-layer write-back training memory on the longest gate user, scorer five-layer = six-layer with deck:1 zeroed on 3 users)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm190_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm190.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-300)"; }
fi
# 2. arm B (decides): five-layer with writers, scored; then five-layer without writers, scored
train sm190-b5-wb wb "$BASE_B" session 90 || die "train sm190-b5-wb"
WB_B=$TR/sm190-b5-wb/writers.pth
score 732 b5-wb $REF session "$WB_B" 25 || die "scoring b5-wb REF 732"
score decisive b5-wb $REF session "$WB_B" 30 || die "scoring b5-wb REF decisive"
score 732 b5-wb $T24 session "$WB_B" 55 || die "scoring b5-wb T24 732"
log "five-layer write-back scored; GPU minutes so far $(used_minutes)"
train sm190-b5-ctl ctl "$BASE_B" session 45 || die "train sm190-b5-ctl"
score 732 b5-ctl $REF session "" 12 || die "scoring b5-ctl REF 732"
score decisive b5-ctl $REF session "" 20 || die "scoring b5-ctl REF decisive"
score 732 b5-ctl $T24 session "" 15 || die "scoring b5-ctl T24 732"
log "arm B scored; GPU minutes so far $(used_minutes)"
[ "$DRYRUN" = 1 ] || { ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm190_report.py report --no-dumps ) > "$G/report-b.out" 2>&1; log "arm B read-out (no dumps): $(grep -m3 '^\*\*' "$S/sm190-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"; }
# 3. arm A (the release base), if the budget allows
if [ "$DRYRUN" = 1 ] || [ "$(used_minutes)" -le "$ARM_A_GATE" ]; then
  train sm190-a5-wb wb "$BASE_A" "" 90 || die "train sm190-a5-wb"
  WB_A=$TR/sm190-a5-wb/writers.pth
  score 732 a5-wb $REF "" "$WB_A" 25 || die "scoring a5-wb REF 732"
  score 732 a5-wb $T24 "" "$WB_A" 55 || die "scoring a5-wb T24 732"
  if [ "$DRYRUN" = 1 ] || [ "$(used_minutes)" -le "$ARM_A_CTL_GATE" ]; then
    train sm190-a5-ctl ctl "$BASE_A" "" 45 || die "train sm190-a5-ctl"
    score 732 a5-ctl $REF "" "" 12 || die "scoring a5-ctl REF 732"
    score 732 a5-ctl $T24 "" "" 15 || die "scoring a5-ctl T24 732"
  else
    log "a5-ctl skipped: $(used_minutes) GPU minutes used (> $ARM_A_CTL_GATE)"
  fi
else
  log "arm A skipped: arm B used $(used_minutes) GPU minutes (> $ARM_A_GATE); a follow-up if the main session wants it"
fi
# 4. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm190_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep -m3 '^\*\*' "$S/sm190-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM190 DONE"
