#!/usr/bin/env bash
# Filtered Tiny recipe comparison (SM226). See HANDOFF.md for launch and recovery.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R1=C:/Users/jonat/workspace/wt/sm221-run
R1_COMMIT=5bacb654
R5=C:/Users/jonat/workspace/wt/sm226-run
R5_COMMIT=5bacb654
R2=C:/Users/jonat/workspace/wt/sm195-run          # extra pass + scorer run tree (SM197's)
R2_COMMIT=7b7a86c7
S=C:/Users/jonat/.codex/worktrees/sm226/anki-rwkv/artifacts/small-model/sm226
G=$S/gpu
RUN=$S/sm226_run.py
PREP=$S/sm226_prepare.py
TR=C:/Users/jonat/.codex/worktrees/sm226/anki-rwkv/work/sm226-train
DUMP=C:/Users/jonat/.codex/worktrees/sm226/anki-rwkv/work/sm226-dump/e732   # per-review dumps (dataset-derived: never committed)
RS=$R5/artifacts/small-model
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
WRAP_IO=$S/sm226_extra.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
TINY=w64-c1-d2p1u1
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
MAXREV_TINY=81920
TIO=C:/Users/jonat/workspace/wt/sm217/work/sm217-train/sm217-tk0b/master.pth     # shipped Tiny Instant-Only (sm217tio)
TIO_SHA=fb453127053689ce4dce00df5c7fcb1ab14ea84f2848b1746377eebe8e2d8beb
TTH=C:/Users/jonat/workspace/wt/sm217/work/sm217-train/sm217-thk2b/master.pth    # shipped Tiny two-head (sm217tth)
TTH_SHA=33f946e2c2b4982826d941223ca5706f7577de57f5550e8b11ffff780343c4d6
LOG=$G/launch-sm226-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Filtered Tiny recipe comparison (SM226): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=1000    # hard cap in GPU minutes (expected about 850)
MIN_PASS=155            # one cool-down pass: SM204 arm I's took about 150 min
mkdir -p "$G" "$TR" "$DUMP"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm226-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm226 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM226 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ] || [ -e C:/Users/jonat/workspace/anki-rwkv/artifacts/factory-page/codex/PAUSE ]; }
result_status() { R3="$RS/$1/expertium/$TRACK/result.json" "$PY" -X utf8 -c "
import json, os
p = os.environ['R3']
print(json.load(open(p)).get('status') if os.path.exists(p) else 'none')" | tr -d '\r'; }
done_in() { [ "$(result_status "$1")" = complete ]; }
used_minutes() { "$PY" -X utf8 -c "
import json, sys
try:
    import math; print(math.ceil(sum(json.loads(l)['minutes'] for l in open(sys.argv[1]) if l.strip())))
except FileNotFoundError:
    print(0)" "$MINF" | tr -d '\r'; }
note_minutes() {  # note_minutes WHAT T0_FILE: GPU minutes from the ticket's own start (written by the command) to now
  local t0; t0=$(cat "$2" 2>/dev/null | tr -d '\r'); [ -n "$t0" ] || return 0
  "$PY" -X utf8 -c "import json, sys, time; print(json.dumps({'what': sys.argv[1], 'start': int(sys.argv[2]), 'minutes': (time.time() - int(sys.argv[2])) / 60}))" "$1" "$t0" >> "$MINF"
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
  log "GPU budget: $(used_minutes) of $BUDGET_TOTAL minutes used, $1 more expected"; return 1
}
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket; the command records its own start time
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || return 1
  budget_ok "$minutes" || { log "STOP: GPU budget"; return 1; }
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm226 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm226/launch-sm226-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
cool() {  # cool FOLDER MINUTES [STOP_AT_FILE]: one cool-down pass in wt/sm226-run (resumes from a snapshot) until
          # complete (or, with STOP_AT_FILE, until that file exists: then a snapshot stop); snapshot stop on STOP / a
          # quiet window
  local f=$1 minutes=$2 stop_at=${3:-} pid b why sent
  while ! done_in "$f"; do
    stopped && { log "STOP file present"; return 1; }
    [ -n "$stop_at" ] && [ -e "$stop_at" ] && return 0
    wait_free 30 || return 1
    budget_ok "$minutes" || { log "STOP: GPU budget"; return 1; }
    if [ "$DRYRUN" = 1 ]; then log "DRYRUN cool-down pass $f in $R5 (~$minutes min${stop_at:+, until $(basename "$(dirname "$stop_at")")})"
      echo "    cmd: env SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R5 $PY -X utf8 $RUN run --out $RS/$f" >> "$LOG"; return 0; fi
    log "train: $f in $R5 (session inputs, expected ~$minutes min${stop_at:+, until $(basename "$(dirname "$stop_at")")})"
    ( cd "$R5" && "$PY" "$QUEUE" run --owner sm226 --purpose "${P}train $f" --claim gpu --expected-minutes "$minutes" \
      --launched-by "detached launcher sm226/launch-sm226-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0-$f" \
      env -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u RWKV_NO_JIT SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R5 "$PY" -X utf8 "$RUN" run --out "$RS/$f" ) >> "$G/train-$f.out" 2>&1 &
    pid=$!
    sent=0; spent=$(used_minutes)
    while kill -0 "$pid" 2>/dev/null; do
      b=$(block); why=""
      stopped && why="STOP file"
      if [ -s "$G/.t0-$f" ] && [ $(( $(date +%s) - $(cat "$G/.t0-$f") )) -ge $(( (BUDGET_TOTAL - spent - 2) * 60 )) ]; then
        why="GPU budget"
      fi
      { [[ "$b" == NOW* ]] || { [[ "$b" == NEXT* ]] && [ "${b#NEXT }" -le 2 ]; }; } && why="quiet window ($b)"
      [ -n "$stop_at" ] && [ -e "$stop_at" ] && why="reached $(basename "$(dirname "$stop_at")")"
      if [ -n "$why" ] && [ $sent = 0 ]; then
        log "snapshot stop of $f ($why)"; ( cd "$R5" && env SM179_INPUTS=session SM179_CODE=$R5 "$PY" -X utf8 "$RUN" stop --out "$RS/$f" > /dev/null 2>&1 ); sent=1
      fi
      sleep 30
    done
    wait "$pid"; local rc=$?; note_minutes "train $f" "$G/.t0-$f"; log "exit $rc: train $f"
    [ -n "$stop_at" ] && [ -e "$stop_at" ] && return 0
    done_in "$f" && break
    [ $sent = 0 ] && { log "STOP: $f ended without completing and without a stop request (see $G/train-$f.out)"; return 1; }
  done
  [ "$DRYRUN" = 1 ] || log "$f complete: $("$PY" -X utf8 -c "import json; r=json.load(open(r'$RS/$f/expertium/$TRACK/result.json')); print(f\"{r.get('review_presentations',0):,} reviews, {r.get('training_seconds',0)/60:.1f} min, {r.get('reviews_per_second',0):,.0f} reviews/s, peak allocated {r.get('peak_allocated_mib',0):,.0f} MiB, update offset end {r.get('update_offset_end')}, instant_recall_kappa {r.get('instant_recall_kappa')}\")" | tr -d '\r')"
  return 0
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
extra() {  # extra NAME BASE: sm217tio's extra pass (SM197's Instant-Only recipe through SM216's wrapper, kappa 0,
           # seed 2026), one ticket, no snapshots: a failed or stopped run restarts
  local name=$1 base=$2
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  [ "$DRYRUN" = 1 ] || [ -s "$base" ] || { log "STOP: missing base $base"; return 1; }
  if [ "$DRYRUN" != 1 ] && [ -e "$TR/$name" ]; then
    log "STOP: incomplete extra pass at $TR/$name, preserve it for inspection"; return 1
  fi
  [ "$DRYRUN" = 1 ] || : > "$G/train-$name.out"
  q 60 "train $name (extra pass: SM197's Instant-Only recipe, loss instant, kappa 0, $TINY, session inputs, 5,000 gate users, max $MAXREV_TINY reviews, seed 2026)" -- \
    bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $WRAP_IO --kappa 0 --arm ctl --arch $TINY --loss instant --source user_id:0 --base $base --out $TR/$name --max-reviews $MAXREV_TINY --seed 2026 --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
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
score() {  # score SET TAG PTH LABEL MINUTES: SM217's scoring (one model per ticket; retry passes for memory); T24 on
           # the 732 set also writes the per-review dump (ensemble). Targets: the users the reference run (sm217tio =
           # SM217 tk0b) scored: 723 of the 732 set, 761 of the 765 decisive users (4 long users run out of memory)
  local set=$1 tag=$2 pth=$3 label=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target dump=""
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm226-rows-decisive.jsonl; target=761;;
    732) pool=732; users=$USERS732; rows=$G/sm226-rows-732.jsonl; target=723;;
  esac
  [ "$set" = 732 ] && [ "$label" = "$T24" ] && dump="--dump $DUMP"
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (session inputs) on the $set set${dump:+ with dump}, pass $pass, cap $cap" -- bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$TINY:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES $dump --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}
unset SM179_TIME_DATA GPU_R01_SHARED_DATA_PATH GPU_BATCH1_DATA_PATH SM216_RUN_TREE RWKV_NO_JIT EXPERTIUM_END_TO_START SM11_INPUTS
log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -B -X utf8 -c "import json; assert json.load(open(r'$S/check-cpu-sm226.json'))['ok']" || die "CPU proof failed"
"$PY" -B -X utf8 "$PREP" check1 stock >> "$LOG" 2>&1 || die "stock input verification"
"$PY" -B -X utf8 "$PREP" check1 mix >> "$LOG" 2>&1 || die "input verification"
env SM179_INPUTS=session PYTORCH_JIT=0 "$PY" -B -X utf8 "$WRAP_IO" --verify-worker >> "$LOG" 2>&1 || die "filtered worker"
for t in "$R1 $R1_COMMIT" "$R5 $R5_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ -z "$(git -C "$S" status --porcelain -- sm226_run.py sm226_check.py sm226_cpu.py sm226_extra.py sm226_gpu_check.py sm226_parity.py sm226_prepare.py sm226_report.py sm226_updates.py launch-sm226-gpu.sh check-cpu-sm226.json users-decisive.json design.md HANDOFF.md)" ] || die "sm226 files have uncommitted edits"
[ "$(sha256sum "$TIO" | cut -c1-64)" = "$TIO_SHA" ] || die "shipped Tiny Instant-Only (sm217tio) changed"
[ "$(sha256sum "$TTH" | cut -c1-64)" = "$TTH_SHA" ] || die "shipped Tiny two-head (sm217tth) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $R5_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"


if [ ! -e "$G/parity-ok" ]; then
  q 18 "GPU stock loss and checkpoint parity on revised inputs" -- "$PY" -B -X utf8 "$S/sm226_parity.py" >> "$G/smoke.out" 2>&1 || die "GPU parity (smoke.out)"
  [ "$DRYRUN" = 1 ] || touch "$G/parity-ok"
fi
if [ ! -e "$G/smoke-ok" ]; then
  q 20 "GPU smoke (K 0 extra pass on the longest gate user from sm217tio; scorer + dump reproduce the shipped Tiny T24 rows and dumps)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm226_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm226.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi

for arm in stock mix; do
  for n in 1 2; do
    f=sm226-$arm-p$n
    if [ "$DRYRUN" != 1 ]; then
      if [ "$n" = 2 ] && [ ! -e "$RS/$f/decay.json" ]; then
        "$PY" -B -X utf8 "$PREP" p2 "$arm" >> "$LOG" 2>&1 || die "prepare $f"
      fi
      "$PY" -B -X utf8 "$PREP" check$n "$arm" >> "$LOG" 2>&1 || die "input check $f"
    fi
    cool "$f" $MIN_PASS || die "training $f"
    [ "$DRYRUN" = 1 ] || "$PY" -B -X utf8 "$S/sm226_check.py" "$arm" "$n" >> "$LOG" 2>&1 || die "exposure check $f"
  done
  END=$RS/sm226-$arm-p2/expertium/$TRACK/master.pth
  tag=${arm}x
  extra "sm226-$tag" "$END" || die "extra pass $tag"
  [ "$DRYRUN" = 1 ] || "$PY" -B -X utf8 "$S/sm226_check.py" "$arm" extra >> "$LOG" 2>&1 || die "extra lineage $tag"
  M=$TR/sm226-$tag/master.pth
  score 732 "$tag" "$M" $REF 15 && score decisive "$tag" "$M" $REF 22 && score 732 "$tag" "$M" $T24 20 && score 732 "$arm" "$END" $REF 15 || die "scoring $arm"
done
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -B -X utf8 sm226_report.py ) > "$G/report.out" 2>&1 || die "readout pending (report.out)"
fi
log "GPU minutes used: $(used_minutes)"
if [ "$DRYRUN" = 1 ]; then log "dry run complete"; else log "SM226 DONE"; fi
