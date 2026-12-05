#!/usr/bin/env bash
# Labels-only cool-down (SM203): every GPU step, then the CPU read-out (design.md). One detached launcher; every GPU step
# is one scripts/r01_queue.py ticket (owner sm203, claim gpu, cap 0.8; scorer retry passes at 0.92 for memory only),
# purpose prefix "Labels-only cool-down (SM203): ". SM183's cool-down steps + SM197's extra-pass and scoring steps.
#
#   DRYRUN=1 bash launch-sm203-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm203-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm203/artifacts/small-model/sm203/gpu/STOP  (a running cool-down pass
#         snapshots at the next user boundary and exits; a running extra pass finishes its ticket; no new ticket starts;
#         running this launcher again resumes: cool-down passes from their last snapshot, an extra pass from scratch)
# Log patterns: done "SM203 DONE", stopped or failed "SM203 STOP" (cause on an earlier line starting "STOP:").
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL, else STOP.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window; a
# running cool-down pass is snapshot-stopped <= 2 min before one and resumed after it.
# Do not edit scripts/ expertium/ rwkv/ of wt/sm179-run or wt/sm195-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R1=C:/Users/jonat/workspace/wt/sm179-run          # cool-down run tree (SM183's)
R1_COMMIT=cd220759
R2=C:/Users/jonat/workspace/wt/sm195-run          # extra pass + scorer run tree (SM197's)
R2_COMMIT=7b7a86c7
S=C:/Users/jonat/workspace/wt/sm203/artifacts/small-model/sm203
G=$S/gpu
TR=C:/Users/jonat/workspace/wt/sm203/work/sm203-train
RS=$R1/artifacts/small-model
RUN=$S/sm203_run.py
PREP=$S/sm203_prepare.py
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
TRAIN=$R2/scripts/sm195_train.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
TINY=w64-c1-d2p1u1
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
BASE_SM183=$RS/sm183-th-ses-p2/expertium/$TRACK/master.pth
BASE_SM183_SHA=39e59bb35ac528187c902b426da6ae7045e7efd8b192bcddb01bd5a1f83f1326
SM197_TTH=C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-tth-ctl/master.pth
SM197_TTH_SHA=aac37db7f65039f4acc3e1ac716ce81d86e1e71479db8f850bd350a0214b248f
MAXREV=81920                    # SM197 tth's review cap per user
LOG=$G/launch-sm203-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Labels-only cool-down (SM203): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-1080}   # hard cap in GPU minutes (first seed about 480-530, second seed about +450)
MIN_PASS=${MIN_PASS:-165}            # one cool-down pass: SM183's took 150 / 150 min with the teacher (64.9k / 64.5k reviews/s)
mkdir -p "$G" "$TR"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm203-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm203 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM203 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
result_status() { R3="$RS/$1/expertium/$TRACK/result.json" "$PY" -X utf8 -c "
import json, os
p = os.environ['R3']
print(json.load(open(p)).get('status') if os.path.exists(p) else 'none')" | tr -d '\r'; }
done_in() { [ "$(result_status "$1")" = complete ]; }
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
  "$PY" "$QUEUE" run --owner sm203 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm203/launch-sm203-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
cool() {  # cool FOLDER MINUTES [STOP_AT_FILE]: one cool-down pass (resumes from a snapshot) until complete (or, with
          # STOP_AT_FILE, until that file exists: then a snapshot stop); snapshot stop on STOP / a quiet window
  local f=$1 minutes=$2 stop_at=${3:-} pid b why sent
  while ! done_in "$f"; do
    stopped && { log "STOP file present"; return 1; }
    [ -n "$stop_at" ] && [ -e "$stop_at" ] && return 0
    wait_free 30 || return 1
    budget_ok "$minutes" || return 1
    if [ "$DRYRUN" = 1 ]; then log "DRYRUN cool-down pass $f (~$minutes min${stop_at:+, until $(basename "$(dirname "$stop_at")")})"
      echo "    cmd: env SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 $PY -X utf8 $RUN run --out $RS/$f" >> "$LOG"; return 0; fi
    log "train: $f (session inputs, expected ~$minutes min${stop_at:+, until $(basename "$(dirname "$stop_at")")})"
    ( cd "$R1" && "$PY" "$QUEUE" run --owner sm203 --purpose "${P}train $f" --claim gpu --expected-minutes "$minutes" \
      --launched-by "detached launcher sm203/launch-sm203-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0-$f" \
      env -u EXPERTIUM_END_TO_START -u SM11_INPUTS SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 "$PY" -X utf8 "$RUN" run --out "$RS/$f" ) >> "$G/train-$f.out" 2>&1 &
    pid=$!
    sent=0
    while kill -0 "$pid" 2>/dev/null; do
      b=$(block); why=""
      stopped && why="STOP file"
      { [[ "$b" == NOW* ]] || { [[ "$b" == NEXT* ]] && [ "${b#NEXT }" -le 2 ]; }; } && why="quiet window ($b)"
      [ -n "$stop_at" ] && [ -e "$stop_at" ] && why="reached $(basename "$(dirname "$stop_at")")"
      if [ -n "$why" ] && [ $sent = 0 ]; then
        log "snapshot stop of $f ($why)"; ( cd "$R1" && env SM179_INPUTS=session SM179_CODE=$R1 "$PY" -X utf8 "$RUN" stop --out "$RS/$f" > /dev/null 2>&1 ); sent=1
      fi
      sleep 30
    done
    wait "$pid"; local rc=$?; note_minutes "train $f" "$G/.t0-$f"; log "exit $rc: train $f"
    [ -n "$stop_at" ] && [ -e "$stop_at" ] && return 0
    done_in "$f" && break
    [ $sent = 0 ] && { log "STOP: $f ended without completing and without a stop request (see $G/train-$f.out)"; return 1; }
  done
  [ "$DRYRUN" = 1 ] || log "$f complete: $("$PY" -X utf8 -c "import json; r=json.load(open(r'$RS/$f/expertium/$TRACK/result.json')); print(f\"{r.get('review_presentations',0):,} reviews, {r.get('training_seconds',0)/60:.1f} min, {r.get('reviews_per_second',0):,.0f} reviews/s, peak allocated {r.get('peak_allocated_mib',0):,.0f} MiB, update offset end {r.get('update_offset_end')}, teacher in result {'distillation' in (r.get('expertium_catch_up') or {})}\")" | tr -d '\r')"
  return 0
}
pass2() {  # pass2 ARM: prepare p2 from the finished p1 (once), pair check, train
  local a=$1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: $PREP p2 --arm $a; pair"; cool "sm203-th-$a-p2" $MIN_PASS; return 0; fi
  if [ ! -f "$RS/sm203-th-$a-p2/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p2 --arm $a --root "$R1" >> "$LOG" 2>&1 || { log "STOP: pass-2 prepare of sm203-th-$a failed"; return 1; }
  fi
  "$PY" -X utf8 "$PREP" pair --root "$R1" >> "$LOG" 2>&1 || { log "STOP: pair check failed after the pass-2 prepare of sm203-th-$a"; return 1; }
  cool "sm203-th-$a-p2" $MIN_PASS
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
extra() {  # extra NAME BASE SEED: SM197 tth's extra pass (one ticket, no snapshots: a failed or stopped run restarts)
  local name=$1 base=$2 seed=$3
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  [ "$DRYRUN" = 1 ] || [ -s "$base" ] || { log "STOP: missing base $base"; return 1; }
  rm -rf "$TR/$name"
  q 60 "train $name (extra pass: SM197 tth's recipe, loss both, session inputs, 5,000 gate users, max $MAXREV reviews, seed $seed)" -- \
    bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $TRAIN --arm ctl --arch $TINY --loss both --source user_id:0 --base $base --out $TR/$name --max-reviews $MAXREV --seed $seed --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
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
score() {  # score SET TAG PTH LABEL MINUTES: SM197's scoring (one model per ticket; retry passes for memory)
  local set=$1 tag=$2 pth=$3 label=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm203-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm203-rows-732.jsonl; target=723;;
  esac
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (session inputs) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$TINY:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}
score3() {  # score3 TAG PTH: the three rule scorings (732 REF, decisive REF, 732 T24)
  score 732 "$1" "$2" $REF 15 && score decisive "$1" "$2" $REF 22 && score 732 "$1" "$2" $T24 18
}
lo_end() { echo "$RS/sm203-th-$1-p2/expertium/$TRACK/master.pth"; }

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm203.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
"$PY" -X utf8 "$PREP" pair --root "$R1" >> "$LOG" 2>&1 || die "pair check failed"
for t in "$R1 $R1_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ -z "$(git -C "$S" status --porcelain -- sm203_run.py sm203_prepare.py sm203_updates.py sm203_check.py sm203_gpu_check.py sm203_report.py launch-sm203-gpu.sh users-decisive.json design.md)" ] || die "sm203 files have uncommitted edits"
[ "$(sha256sum "$BASE_SM183" | cut -c1-64)" = "$BASE_SM183_SHA" ] || die "six-layer Tiny two-head with session inputs (SM183) changed"
[ "$(sha256sum "$SM197_TTH" | cut -c1-64)" = "$SM197_TTH_SHA" ] || die "the SM197 extra-pass model changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. trainer smoke of the labels-only pass 1 (expertium_decay smoke: 2 users x 512 reviews, scratch copy)
if [ ! -e "$G/smoke-trainer-ok" ]; then
  q 8 "trainer smoke of sm203-th-lo-p1 (2 users x 512 reviews, scratch copy)" -- bash -c "cd $R1 && env SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 $PY -X utf8 $RUN smoke --out $RS/sm203-th-lo-p1" >> "$G/smoke.out" 2>&1 \
    || die "trainer smoke failed (see $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-trainer-ok"; log "trainer smoke: $(grep '"smoke"' "$G/smoke.out" | tail -1 | cut -c1-240 | tr -d '\r')"; }
fi
# 2. G1: SM183's pass 1 (teacher on) reproduced in the run tree to its 400-user snapshot, compared bit for bit
G1SNAP=$RS/sm203-th-ctlcheck/expertium/$TRACK/snapshots/users-00400/snapshot.json
g1_in_attempt() { ls "$RS"/sm203-th-ctlcheck/attempts/*/expertium/$TRACK/snapshots/users-00400/snapshot.json > /dev/null 2>&1; }
if [ ! -e "$G/g1-done" ]; then
  g1_in_attempt || cool sm203-th-ctlcheck 15 "$G1SNAP" || die "G1 training"
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: sm203_check.py ctl"; else
    "$PY" -X utf8 "$S/sm203_check.py" ctl >> "$LOG" 2>&1 && echo pass > "$G/g1-done" || echo fail > "$G/g1-done"
  fi
fi
G1=$(cat "$G/g1-done" 2>/dev/null | tr -d '\r'); G1=${G1:-pass}
log "G1 control reproduction: $G1"
[ "$G1" = pass ] || die "G1 failed: the run tree does not reproduce SM183's teacher cool-down (gpu/check-ctl-sm203.json); the main session decides whether to retrain the control"
# 3. GPU smoke: extra-pass memory, the scorer reproduces both controls' committed rows
if [ ! -e "$G/smoke-ok" ]; then
  q 15 "GPU smoke (extra-pass memory on the longest gate user, committed control rows reproduced at REF and T24)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm203_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm203.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
# 4. arm A: the labels-only cool-down (two passes), scored
cool sm203-th-lo-p1 $MIN_PASS || die "train sm203-th-lo-p1"
pass2 lo || die "pass 2 of sm203-th-lo"
score3 lo "$(lo_end lo)" || die "scoring lo"
# 5. arm D: one extra pass on top (SM197 tth's recipe), scored
extra sm203-lo1 "$(lo_end lo)" 2025 || die "train sm203-lo1"
score3 lo1 "$TR/sm203-lo1/master.pth" || die "scoring lo1"
log "first seed done; GPU minutes so far $(used_minutes)"
# 6. second seed, only near the bar (sm203_report.py near)
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm203_report.py near ) > "$G/near.out" 2>&1
  rc=$?; SEED2=$(grep -o 'SECOND_SEED=[a-z0-9]*' "$G/near.out" | tail -1 | cut -d= -f2 | tr -d '\r')
  log "near-bar check exit $rc (0 = second seed due, 1 = not, 2 = pending): $(head -1 "$G/near.out" | cut -c1-400 | tr -d '\r')"
  [ "$rc" = 2 ] && die "near-bar check pending (missing users or non-finite rows; see gpu/near.out)"
else
  SEED2=${DRYRUN_SEED2:-lo}
fi
if [ "$SEED2" = lo ]; then
  [ "$DRYRUN" = 1 ] || [ -f "$RS/sm203-th-lo-s2-p1/decay.json" ] || "$PY" -X utf8 "$PREP" p1 --arm lo-s2 --root "$R1" >> "$LOG" 2>&1 || die "prepare sm203-th-lo-s2-p1"
  cool sm203-th-lo-s2-p1 $MIN_PASS || die "train sm203-th-lo-s2-p1"
  pass2 lo-s2 || die "pass 2 of sm203-th-lo-s2"
  score3 lo-s2 "$(lo_end lo-s2)" || die "scoring lo-s2"
  extra sm203-lo1-s2 "$(lo_end lo-s2)" 2026 || die "train sm203-lo1-s2"
  score3 lo1-s2 "$TR/sm203-lo1-s2/master.pth" || die "scoring lo1-s2"
elif [ "$SEED2" = lo1 ]; then
  extra sm203-lo1-s2 "$(lo_end lo)" 2026 || die "train sm203-lo1-s2"
  score3 lo1-s2 "$TR/sm203-lo1-s2/master.pth" || die "scoring lo1-s2"
fi
# 7. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm203_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep -m2 '^\*\*' "$S/sm203-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM203 DONE"
