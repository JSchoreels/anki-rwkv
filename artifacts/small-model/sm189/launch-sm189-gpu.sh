#!/usr/bin/env bash
# Top-down write-back to card and note states (SM189): every GPU step, then the CPU read-out (design.md). One detached
# launcher (SM188's pattern); every GPU step is one scripts/r01_queue.py ticket (owner sm189, claim gpu, cap 0.8; scorer
# retry passes 0.92 for memory only), purpose prefix "Top-down write-back (SM189): ".
#
#   DRYRUN=1 bash launch-sm189-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm189-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm189/artifacts/small-model/sm189/gpu/STOP  (no new ticket starts; a running
#         training is not interrupted (about 1-2 h, no snapshots); a stopped or failed training restarts from scratch)
# Log patterns: done "SM189 DONE", stopped or failed "SM189 STOP" (cause on an earlier line starting "STOP:").
# Order: waits until SM188's launcher logged "SM188 DONE" (it writes no launcher-end marker), or until gpu/GO exists
# (the main session's override, e.g. after an SM188 STOP it does not resume). Then: GPU smoke (kernel, memory, scorer),
# arm B (session base, decides): control + writers, scoring 732 REF / decisive REF / 732 T24; arm A (the release) if the
# budget allows: control + writers, 732 REF / T24; the Picard K = 4 check; the read-out.
# Budget: BUDGET_TOTAL GPU minutes (default 1200 = 20 h, the stop line of the brief): no ticket starts beyond it; arm A
# starts only if arm B (smoke included) used at most ARM_A_GATE minutes (default 420), so the total stays near 12 h.
# Do not edit scripts/ expertium/ rwkv/ of the run tree (wt/sm189-run) while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm189-run
RUN_COMMIT=${RUN_COMMIT_OVERRIDE:-37b5561b}
S=C:/Users/jonat/workspace/wt/sm189/artifacts/small-model/sm189
G=$S/gpu
W=C:/Users/jonat/workspace/wt/sm189/work
TR=$W/sm189-train
DUMP=$W/sm189-dump
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$R/scripts/small_model_heldout.py
TRAIN=$R/scripts/sm189_train.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
BASE_A=C:/Users/jonat/workspace/wt/sm130/artifacts/small-model/sm130-io-dec2ep32k-p2/expertium/$TRACK/master.pth
BASE_A_SHA=23f037282379199bd113a5297737c920fcbefd702b7b76eecc0095b8a31186a2
BASE_B=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/$TRACK/master.pth
BASE_B_SHA=8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19
SM188LOG=C:/Users/jonat/workspace/wt/sm188/artifacts/small-model/sm188/gpu/launch-sm188-gpu.log
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
LOG=$G/launch-sm189-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Top-down write-back (SM189): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-1200}
ARM_A_GATE=${ARM_A_GATE:-420}       # arm A starts only if arm B used at most this many GPU minutes (12 h target)
mkdir -p "$G" "$TR" "$DUMP"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm189-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM189 STOP"; exit 1; }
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
  "$PY" "$QUEUE" run --owner sm189 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm189/launch-sm189-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
envof() { [ -n "$1" ] && echo "SM179_INPUTS=$1" || echo "-u SM179_INPUTS"; }
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
train() {  # train NAME ARM BASE INPUTS MINUTES: one ticket (no snapshots: a failed or stopped run restarts from scratch)
  local name=$1 arm=$2 base=$3 m=$4 minutes=$5 maxrev
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  maxrev=$(cat "$G/max-reviews" 2>/dev/null | tr -d '\r'); maxrev=${maxrev:-163840}
  q "$minutes" "train $name ($arm, inputs ${m:-none}, Logic's EXP-010 recipe, 5,000 gate users, max $maxrev reviews)" -- \
    bash -c "cd $R && env $(envof "$m") -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START PYTORCH_JIT=0 $PY -X utf8 $TRAIN --arm $arm --base $base --out $TR/$name --max-reviews $maxrev --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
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
score() {  # score SET TAG LABEL INPUTS WRITERS MINUTES [K]: one model per ticket; dumps (all scope) for REF; retry passes
  local set=$1 tag=$2 label=$3 m=$4 wr=$5 minutes=$6 k=${7:-3} cap=0.8 pass n prev=-1 pool users rows target extra="" pth
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm189-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm189-rows-732.jsonl; target=723;;
    732k4) pool=732; users=$G/users-k4.json; rows=$G/sm189-rows-732-k4.jsonl; target=60;;
  esac
  case "$tag" in a-*|b-*) pth=$TR/sm189-$tag/master.pth;; esac
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  [ -n "$wr" ] && extra="SM189_WRITERS=$wr SM189_PICARD=$k"
  local dumpflags=""
  [ "$label" = "$REF" ] && [ "$set" != 732k4 ] && dumpflags="--dump $DUMP/$set --dump-scope all"
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (inputs ${m:-none}${wr:+, writers K=$k}) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE $(envof "$m") $extra PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:w64-c1-d2p1u1:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES $dumpflags --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}
wait_sm188() {
  [ "$DRYRUN" = 1 ] && return 0
  local said=0
  while ! grep -q "SM188 DONE" "$SM188LOG" 2>/dev/null; do
    stopped && return 1
    [ -e "$G/GO" ] && { log "gpu/GO present: starting without SM188 DONE"; return 0; }
    if [ $said = 0 ]; then log "waiting for SM188's launcher (\"SM188 DONE\" in $SM188LOG, or touch $G/GO)"; said=1; fi
    if [ $said = 1 ] && tail -1 "$SM188LOG" 2>/dev/null | grep -q "SM188 STOP"; then
      log "SM188 logged STOP; still waiting (its resume, or gpu/GO from the main session)"; said=2
    fi
    sleep 120
  done
  log "SM188 DONE seen; starting"
}

log "launch (DRYRUN=$DRYRUN)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm189.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm189_check.py sm189_gpu_check.py sm189_report.py launch-sm189-gpu.sh users-decisive.json design.md)" ] || die "sm189 files have uncommitted edits"
[ "$(sha256sum "$BASE_A" | cut -c1-64)" = "$BASE_A_SHA" ] || die "the release six-layer Tiny Instant-Only (SM130) changed"
[ "$(sha256sum "$BASE_B" | cut -c1-64)" = "$BASE_B_SHA" ] || die "six-layer Tiny Instant-Only with session inputs (SM183) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

wait_sm188 || die "stopped while waiting for SM188"
# 1. GPU smoke: kernel beyond 4,096 steps, training memory (163,840 or 81,920 reviews), scorer hook on the GPU path
if [ ! -e "$G/smoke-ok" ]; then
  q 35 "GPU smoke (NVRTC long-T check, write-back training memory on the longest gate user, scorer hook on 3 users)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm189_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm189.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-300)"; }
fi
# 2. arm B (decides): the session model, control and writers, then its scorings
train sm189-b-ctl ctl "$BASE_B" session 75 || die "train sm189-b-ctl"
train sm189-b-wb wb "$BASE_B" session 150 || die "train sm189-b-wb"
WB_B=$TR/sm189-b-wb/writers.pth
score 732 b-ctl $REF session "" 25 || die "scoring b-ctl REF 732"
score 732 b-wb $REF session "$WB_B" 70 || die "scoring b-wb REF 732"
score decisive b-ctl $REF session "" 30 || die "scoring b-ctl REF decisive"
score decisive b-wb $REF session "$WB_B" 80 || die "scoring b-wb REF decisive"
score 732 b-ctl $T24 session "" 25 || die "scoring b-ctl T24 732"
score 732 b-wb $T24 session "$WB_B" 70 || die "scoring b-wb T24 732"
log "arm B scored; GPU minutes so far $(used_minutes)"
# 3. arm A (reproduction on the release), if the budget allows
if [ "$DRYRUN" = 1 ] || [ "$(used_minutes)" -le "$ARM_A_GATE" ]; then
  train sm189-a-ctl ctl "$BASE_A" "" 75 || die "train sm189-a-ctl"
  train sm189-a-wb wb "$BASE_A" "" 150 || die "train sm189-a-wb"
  WB_A=$TR/sm189-a-wb/writers.pth
  score 732 a-ctl $REF "" "" 25 || die "scoring a-ctl REF 732"
  score 732 a-wb $REF "" "$WB_A" 70 || die "scoring a-wb REF 732"
  score 732 a-ctl $T24 "" "" 25 || die "scoring a-ctl T24 732"
  score 732 a-wb $T24 "" "$WB_A" 70 || die "scoring a-wb T24 732"
else
  log "arm A skipped: arm B used $(used_minutes) GPU minutes (> $ARM_A_GATE); a follow-up if the main session wants it"
fi
# 4. Picard depth check: arm B writers at K = 4 on the first 60 users of the 732 set (REF)
[ "$DRYRUN" = 1 ] || "$PY" -X utf8 -c "import json; u=json.load(open(r'$USERS732')); u=u['users'] if isinstance(u, dict) else u; json.dump({'users': sorted(u)[:60]}, open(r'$G/users-k4.json', 'w'))"
score 732k4 b-wb $REF session "$WB_B" 15 4 || log "Picard K = 4 check failed (see $G/score.out); going on"
# 5. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm189_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep -m2 '^\*\*' "$S/sm189-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM189 DONE"
