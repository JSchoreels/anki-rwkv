#!/usr/bin/env bash
# Recall-only cool-down for the Tiny Instant-Only (SM221): every GPU step, then the CPU read-out (design.md). One
# detached launcher; every GPU step is one scripts/r01_queue.py ticket (owner sm221, claim gpu, cap 0.8; scorer retry
# passes at 0.92 for memory only), purpose prefix "Recall-only Tiny cool-down (SM221): ".
#   Cool-down: SM204 arm I's labels-only two-pass cool-down of the Tiny Instant-Only (wt/sm221-run = cd220759 + the
#   opt-in "instant_recall_kappa" switch), at instant_recall_kappa 0 (binary recall LogLoss only).
#   Extra pass: SM217 tk0b's (= sm217tio's) recall-only extra pass, unchanged (sm216_train.py --kappa 0, seed 2026,
#   wt/sm195-run), from the new cool-down's end.
#
#   DRYRUN=1 bash launch-sm221-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm221-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm221/artifacts/small-model/sm221/gpu/STOP  (a running cool-down pass
#         snapshots at the next user boundary and exits; any other running ticket finishes; no new ticket starts;
#         running this launcher again resumes: cool-down passes from their last snapshot, finished steps and scored
#         users are kept, an unfinished extra pass restarts from scratch)
# Log patterns: done "SM221 DONE", stopped or failed "SM221 STOP" (cause on an earlier line starting "STOP:");
# "smoke: {...}"; "control reproduction (G1 ...): pass|fail".
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL, else STOP (the report-only scoring of the
# cool-down end is skipped instead when it does not fit).
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window; a
# running cool-down pass is snapshot-stopped <= 2 min before one and resumed after it.
# Do not edit scripts/ expertium/ rwkv/ of wt/sm221-run, wt/sm179-run or wt/sm195-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R1=C:/Users/jonat/workspace/wt/sm179-run          # SM204 arm I's tree (its passes are G1's reference; not run here)
R1_COMMIT=cd220759
R5=C:/Users/jonat/workspace/wt/sm221-run          # the cool-down run tree (cd220759 + opt-in instant_recall_kappa)
R5_COMMIT=5bacb654
R2=C:/Users/jonat/workspace/wt/sm195-run          # extra pass + scorer run tree (SM197's)
R2_COMMIT=7b7a86c7
S=C:/Users/jonat/workspace/wt/sm221/artifacts/small-model/sm221
G=$S/gpu
RUN=$S/sm221_run.py
PREP=$S/sm221_prepare.py
TR=C:/Users/jonat/workspace/wt/sm221/work/sm221-train
DUMP=C:/Users/jonat/workspace/wt/sm221/work/sm221-dump/e732   # per-review dumps (dataset-derived: never committed)
RS=$R5/artifacts/small-model
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
WRAP_IO=$S/sm216_train.py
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
LOG=$G/launch-sm221-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Recall-only Tiny cool-down (SM221): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-570}    # hard cap in GPU minutes (expected about 505)
MIN_PASS=${MIN_PASS:-165}            # one cool-down pass: SM204 arm I's took about 150 min
mkdir -p "$G" "$TR" "$DUMP"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm221-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm221 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM221 STOP"; exit 1; }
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
  log "GPU budget: $(used_minutes) of $BUDGET_TOTAL minutes used, $1 more expected"; return 1
}
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket; the command records its own start time
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || return 1
  budget_ok "$minutes" || { log "STOP: GPU budget"; return 1; }
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm221 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm221/launch-sm221-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
cool() {  # cool FOLDER MINUTES [STOP_AT_FILE]: one cool-down pass in wt/sm221-run (resumes from a snapshot) until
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
    ( cd "$R5" && "$PY" "$QUEUE" run --owner sm221 --purpose "${P}train $f" --claim gpu --expected-minutes "$minutes" \
      --launched-by "detached launcher sm221/launch-sm221-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0-$f" \
      env -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u RWKV_NO_JIT SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R5 "$PY" -X utf8 "$RUN" run --out "$RS/$f" ) >> "$G/train-$f.out" 2>&1 &
    pid=$!
    sent=0
    while kill -0 "$pid" 2>/dev/null; do
      b=$(block); why=""
      stopped && why="STOP file"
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
pass2() {  # pass2: prepare rk0-p2 from the finished rk0-p1 (once), pair check, train
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: $PREP p2 --arm rk0; pair"; cool sm221-rk0-p2 $MIN_PASS; return 0; fi
  if [ ! -f "$RS/sm221-rk0-p2/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p2 --arm rk0 >> "$LOG" 2>&1 || { log "STOP: pass-2 prepare of sm221-rk0 failed"; return 1; }
  fi
  "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed after the pass-2 prepare"; return 1; }
  cool sm221-rk0-p2 $MIN_PASS
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
extra() {  # extra NAME BASE: sm217tio's extra pass (SM197's Instant-Only recipe through SM216's wrapper, kappa 0,
           # seed 2026), one ticket, no snapshots: a failed or stopped run restarts
  local name=$1 base=$2
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  [ "$DRYRUN" = 1 ] || [ -s "$base" ] || { log "STOP: missing base $base"; return 1; }
  rm -rf "$TR/$name"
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
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm221-rows-decisive.jsonl; target=761;;
    732) pool=732; users=$USERS732; rows=$G/sm221-rows-732.jsonl; target=723;;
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
trainer_smoke() {  # trainer_smoke FOLDER: sm221_run.py smoke (2 users, scratch copy; checks the recorded kappa), once
  local f=$1
  [ -e "$G/smoke-trainer-$f-ok" ] && return 0
  q 8 "trainer smoke of $f (2 users, scratch copy, checks instant_recall_kappa in result.json)" -- bash -c "cd $R5 && env -u RWKV_NO_JIT -u EXPERTIUM_END_TO_START -u SM11_INPUTS SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R5 $PY -X utf8 $RUN smoke --out $RS/$f" >> "$G/smoke.out" 2>&1 \
    || { log "STOP: trainer smoke of $f failed (see $G/smoke.out)"; return 1; }
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-trainer-$f-ok"; log "trainer smoke $f: $(grep '"smoke"' "$G/smoke.out" | tail -1 | cut -c1-300 | tr -d '\r')"; }
}
control_check() {  # G1: SM204 arm I's pass 1 retrained on wt/sm221-run's default path to its 400-user snapshot
  local f=sm221-ctlcheck snap res
  snap=$RS/$f/expertium/$TRACK/snapshots/users-00400/snapshot.json
  if [ ! -e "$G/g1-done" ]; then
    ls "$RS"/$f/attempts/*/expertium/$TRACK/snapshots/users-00400/snapshot.json > /dev/null 2>&1 || cool "$f" 15 "$snap" || return 1
    if [ "$DRYRUN" = 1 ]; then log "DRYRUN: sm221_check.py ctl"; else
      "$PY" -X utf8 "$S/sm221_check.py" ctl >> "$LOG" 2>&1 && echo pass > "$G/g1-done" || echo fail > "$G/g1-done"
    fi
  fi
  res=$(cat "$G/g1-done" 2>/dev/null | tr -d '\r'); res=${res:-pass}
  log "control reproduction (G1, wt/sm221-run default path vs SM204 arm I pass 1 at 400 users): $res"
  [ "$res" = pass ]
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm221.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
"$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || die "pair check failed"
for t in "$R1 $R1_COMMIT" "$R5 $R5_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ -z "$(git -C "$S" status --porcelain -- sm221_run.py sm221_prepare.py sm221_updates.py sm221_check.py sm221_gpu_check.py sm221_report.py sm216_train.py launch-sm221-gpu.sh users-decisive.json design.md)" ] || die "sm221 files have uncommitted edits"
[ "$(sha256sum "$TIO" | cut -c1-64)" = "$TIO_SHA" ] || die "shipped Tiny Instant-Only (sm217tio) changed"
[ "$(sha256sum "$TTH" | cut -c1-64)" = "$TTH_SHA" ] || die "shipped Tiny two-head (sm217tth) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $R5_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. smokes: cool-down trainer smoke (K 0 recorded), G1 (default path bit for bit), GPU smoke (extra pass + scorer/dump)
trainer_smoke sm221-rk0-p1 || die "trainer smoke sm221-rk0-p1"
control_check || die "G1 failed or did not finish: wt/sm221-run's default path does not reproduce SM204 arm I's pass 1 (gpu/check-ctl-sm221.json)"
if [ ! -e "$G/smoke-ok" ]; then
  q 20 "GPU smoke (K 0 extra pass on the longest gate user from sm217tio; scorer + dump reproduce the shipped Tiny T24 rows and dumps)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm221_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm221.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
# 2. the recall-only cool-down (two passes)
cool sm221-rk0-p1 $MIN_PASS || die "train sm221-rk0-p1"
pass2 || die "pass 2 of sm221-rk0"
END=$RS/sm221-rk0-p2/expertium/$TRACK/master.pth
# 3. the recall-only extra pass from the cool-down end, scored on the three rule sets (+ T24 dump)
extra sm221-rk0x "$END" || die "train sm221-rk0x"
M=$TR/sm221-rk0x/master.pth
score 732 rk0x "$M" $REF 15 && score decisive rk0x "$M" $REF 22 && score 732 rk0x "$M" $T24 20 || die "scoring rk0x"
# 4. report only: the cool-down end before the extra pass (732 REF), if the budget allows
if budget_ok 15; then score 732 rk0 "$END" $REF 15 || log "rk0 report-only scoring failed (not part of the rule)"
else log "rk0 report-only scoring skipped (budget)"; fi
# 5. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm221_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(tail -1 "$G/report.out" | tr -d '\r')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM221 DONE"
