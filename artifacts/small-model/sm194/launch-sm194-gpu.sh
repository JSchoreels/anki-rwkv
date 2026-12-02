#!/usr/bin/env bash
# obezag's creation-time inputs (SM194) and the DQ07 scoring check: every GPU step, then the CPU read-out (design.md).
# One detached launcher (SM189's / SM193's pattern); every GPU step is one scripts/r01_queue.py ticket (owner sm194,
# claim gpu, cap 0.8; scorer retry passes 0.92 for memory only), purpose prefix "Creation-time inputs screen (SM194): ".
#
#   DRYRUN=1 bash launch-sm194-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm194-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm194/artifacts/small-model/sm194/gpu/STOP  (no new ticket starts; a running
#         training is not interrupted (about 45-55 min, no snapshots); a stopped or failed training restarts from scratch)
# Log patterns: done "SM194 DONE", stopped or failed "SM194 STOP" (cause on an earlier line starting "STOP:").
# Order: GPU smoke (arm training memory, control reproduction from the new run tree, arm scorers, DQ07 scorers);
# DQ07: SM189's b-ctl rescored on the 732 set at REF with SM194_IDS64=codes and =notes (failures are logged, not fatal);
# arm "b-create" (SM194_INPUTS=create) trained with SM189's control recipe (seed 2025), scored 732 REF / decisive REF /
# 732 T24; arm "b-sib" (SM194_INPUTS=sib) the same; the read-out. The control is SM189's b-ctl (rows reused read-only
# after `sm194_report.py verify`).
# Budget: BUDGET_TOTAL GPU minutes (default 300 = 5 h hard stop): no ticket starts beyond it.
# Do not edit scripts/ expertium/ rwkv/ of the run tree (wt/sm194-run, 1ad7cd22) while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm194-run
RUN_COMMIT=1ad7cd22
S=C:/Users/jonat/workspace/wt/sm194/artifacts/small-model/sm194
G=$S/gpu
W=C:/Users/jonat/workspace/wt/sm194/work
TR=$W/sm194-train
DUMP=$W/sm194-dump
BCTL=C:/Users/jonat/workspace/wt/sm189/work/sm189-train/sm189-b-ctl/master.pth
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$R/scripts/small_model_heldout.py
TRAIN=$R/scripts/sm189_train.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
BASE_B=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm183-io-ses-p2/expertium/$TRACK/master.pth
BASE_B_SHA=8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
MAXREV=81920
LOG=$G/launch-sm194-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Creation-time inputs screen (SM194): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-300}
mkdir -p "$G" "$TR" "$DUMP"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm194-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM194 STOP"; exit 1; }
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
  stopped && { log "STOP: gpu/STOP present before: $purpose"; return 1; }
  wait_free "$minutes" || { log "STOP: gpu/STOP present while waiting for: $purpose"; return 1; }
  budget_ok "$minutes" || { log "STOP: GPU budget ($(used_minutes) of $BUDGET_TOTAL minutes used, $minutes more expected) before: $purpose"; return 1; }
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm194 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm194/launch-sm194-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
train() {  # train NAME MODE MINUTES: SM189's b-ctl command (seed 2025) with SM194_INPUTS=MODE (no snapshots: restarts from scratch)
  local name=$1 mode=$2 minutes=$3
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  q "$minutes" "train $name (SM189 control recipe, six-layer, session base, seed 2025, max $MAXREV reviews, SM194_INPUTS=$mode)" -- \
    bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM193_INPUTS -u SM194_IDS64 SM179_INPUTS=session SM194_INPUTS=$mode PYTORCH_JIT=0 $PY -X utf8 $TRAIN --arm ctl --base $BASE_B --out $TR/$name --max-reviews $MAXREV --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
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
score() {  # score SET TAG MODE LABEL MINUTES [IDS64]: one model per ticket (SM189's b-ctl scoring); dumps (all scope) for an arm at REF; retry passes
  local set=$1 tag=$2 mode=$3 label=$4 minutes=$5 ids=${6:-} cap=0.8 pass n prev=-1 pool users rows target pth
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm194-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm194-rows-732.jsonl; target=723;;
  esac
  if [ -n "$ids" ]; then pth=$BCTL; else pth=$TR/sm194-$tag/master.pth; fi
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  local dumpflags=""
  [ "$label" = "$REF" ] && [ -z "$ids" ] && dumpflags="--dump $DUMP/$set --dump-scope all"
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (inputs session + SM194 '$mode', SM194_IDS64 '$ids') on the $set set, pass $pass, cap $cap" -- bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_PICARD -u SM189_SOURCE -u SM189_WRITER_WEIGHTS -u SM193_INPUTS SM179_INPUTS=session SM194_INPUTS=$mode SM194_IDS64=$ids PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:w64-c1-d2p1u1:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES $dumpflags --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}

log "launch (DRYRUN=$DRYRUN)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm194.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm194_common.py sm194_check.py sm194_stats.py sm194_join.py sm194_gpu_check.py sm194_report.py launch-sm194-gpu.sh users-decisive.json design.md check-cpu-sm194.json stats-sm194.json join-check.json)" ] || die "sm194 files have uncommitted edits"
[ "$(sha256sum "$BASE_B" | cut -c1-64)" = "$BASE_B_SHA" ] || die "six-layer Tiny Instant-Only with session inputs (SM183) changed"
( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm194_report.py verify ) >> "$G/verify.out" 2>&1 || die "SM189 b-ctl rows/training for reuse not verified (see $G/verify.out)"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT, SM189 b-ctl verified, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. GPU smoke: arm training memory at 81,920 reviews, control reproduction from the new run tree, scorer with a wider input
if [ ! -e "$G/smoke-ok" ]; then
  q 15 "GPU smoke (arm trainings on the longest gate user, control reproduction on 3 users, arm and DQ07 scorers on 1 user)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm194_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm194.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-300)"; }
fi
# 2. DQ07: SM189's b-ctl rescored with int64 ids (codes), then with one note per deleted card (notes); not fatal
for spec in "b-ctl-ids64 codes" "b-ctl-notes64 notes"; do
  set -- $spec
  score 732 "$1" "" $REF 14 "$2" || log "DQ07 $1 scoring failed (see $G/score.out); continuing with the arms"
done
log "DQ07 scored; GPU minutes so far $(used_minutes)"
# 3. the two arms, each trained then scored as SM189 scored b-ctl
for spec in "b-create create" "b-sib sib"; do
  set -- $spec
  tag=$1; mode=$2
  train "sm194-$tag" "$mode" 55 || die "train sm194-$tag"
  score 732 "$tag" "$mode" $REF 15 || die "scoring $tag REF 732"
  score decisive "$tag" "$mode" $REF 22 || die "scoring $tag REF decisive"
  score 732 "$tag" "$mode" $T24 17 || die "scoring $tag T24 732"
  log "$tag scored; GPU minutes so far $(used_minutes)"
done
# 4. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm194_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep -m4 '^\*\*' "$S/sm194-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM194 DONE"
