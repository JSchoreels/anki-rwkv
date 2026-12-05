#!/usr/bin/env bash
# The teacher only where it helps (SM204): every GPU step, then the CPU read-out (design.md). One detached launcher;
# every GPU step is one scripts/r01_queue.py ticket (owner sm204, claim gpu, cap 0.8; scorer retry passes at 0.92 for
# memory only), purpose prefix "Teacher only where it helps (SM204): ". Arm I first (wt/sm179-run), then arm C
# (wt/sm204-run), so a problem in C does not block I.
#
#   DRYRUN=1 bash launch-sm204-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm204-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm204/artifacts/small-model/sm204/gpu/STOP  (a running cool-down pass
#         snapshots at the next user boundary and exits; a running scoring finishes its ticket; no new ticket starts;
#         running this launcher again resumes: cool-down passes from their last snapshot, finished steps are skipped)
# Log patterns: done "SM204 DONE", stopped or failed "SM204 STOP" (cause on an earlier line starting "STOP:");
# arm I read out early: "SM204 I scored".
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL, else STOP.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window; a
# running cool-down pass is snapshot-stopped <= 2 min before one and resumed after it.
# Do not edit scripts/ expertium/ rwkv/ of wt/sm179-run, wt/sm204-run or wt/sm195-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R1=C:/Users/jonat/workspace/wt/sm179-run          # arm I's cool-down run tree (SM183's, unchanged)
R1_COMMIT=cd220759
R4=C:/Users/jonat/workspace/wt/sm204-run          # arm C's cool-down run tree (cd220759 + opt-in "heads": "curve")
R4_COMMIT=2c944cef
R2=C:/Users/jonat/workspace/wt/sm195-run          # scorer run tree (SM197's)
R2_COMMIT=7b7a86c7
S=C:/Users/jonat/workspace/wt/sm204/artifacts/small-model/sm204
G=$S/gpu
RUN=$S/sm204_run.py
PREP=$S/sm204_prepare.py
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
TINY=w64-c1-d2p1u1
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
CTL_IO=$R1/artifacts/small-model/sm183-io-ses-p2/expertium/$TRACK/master.pth
CTL_IO_SHA=8756f467bc367a4bccc34d615c92eb1d7825c8b35fe0d498aa1c4aa12e7cfb19
CTL_TH=$R1/artifacts/small-model/sm183-th-ses-p2/expertium/$TRACK/master.pth
CTL_TH_SHA=39e59bb35ac528187c902b426da6ae7045e7efd8b192bcddb01bd5a1f83f1326
LOG=$G/launch-sm204-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Teacher only where it helps (SM204): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-1620}   # hard cap in GPU minutes (first seeds about 720-830, each second seed about +390)
MIN_PASS=${MIN_PASS:-165}            # one cool-down pass: SM183's took about 150 min (SM203's labels-only: 149)
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm204-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm204 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM204 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
tree_of() { case "$1" in sm204-io-*) echo "$R1";; sm204-th-*) echo "$R4";; *) echo "?";; esac; }
rs_of() { echo "$(tree_of "$1")/artifacts/small-model"; }
result_status() { R3="$(rs_of "$1")/$1/expertium/$TRACK/result.json" "$PY" -X utf8 -c "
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
  "$PY" "$QUEUE" run --owner sm204 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm204/launch-sm204-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
cool() {  # cool FOLDER MINUTES [STOP_AT_FILE]: one cool-down pass in the folder's run tree (resumes from a snapshot)
          # until complete (or, with STOP_AT_FILE, until that file exists: then a snapshot stop); snapshot stop on
          # STOP / a quiet window
  local f=$1 minutes=$2 stop_at=${3:-} pid b why sent tree rs
  tree=$(tree_of "$f"); rs=$(rs_of "$f")
  while ! done_in "$f"; do
    stopped && { log "STOP file present"; return 1; }
    [ -n "$stop_at" ] && [ -e "$stop_at" ] && return 0
    wait_free 30 || return 1
    budget_ok "$minutes" || return 1
    if [ "$DRYRUN" = 1 ]; then log "DRYRUN cool-down pass $f in $tree (~$minutes min${stop_at:+, until $(basename "$(dirname "$stop_at")")})"
      echo "    cmd: env SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$tree $PY -X utf8 $RUN run --out $rs/$f" >> "$LOG"; return 0; fi
    log "train: $f in $tree (session inputs, expected ~$minutes min${stop_at:+, until $(basename "$(dirname "$stop_at")")})"
    ( cd "$tree" && "$PY" "$QUEUE" run --owner sm204 --purpose "${P}train $f" --claim gpu --expected-minutes "$minutes" \
      --launched-by "detached launcher sm204/launch-sm204-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0-$f" \
      env -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u RWKV_NO_JIT SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$tree "$PY" -X utf8 "$RUN" run --out "$rs/$f" ) >> "$G/train-$f.out" 2>&1 &
    pid=$!
    sent=0
    while kill -0 "$pid" 2>/dev/null; do
      b=$(block); why=""
      stopped && why="STOP file"
      { [[ "$b" == NOW* ]] || { [[ "$b" == NEXT* ]] && [ "${b#NEXT }" -le 2 ]; }; } && why="quiet window ($b)"
      [ -n "$stop_at" ] && [ -e "$stop_at" ] && why="reached $(basename "$(dirname "$stop_at")")"
      if [ -n "$why" ] && [ $sent = 0 ]; then
        log "snapshot stop of $f ($why)"; ( cd "$tree" && env SM179_INPUTS=session SM179_CODE=$tree "$PY" -X utf8 "$RUN" stop --out "$rs/$f" > /dev/null 2>&1 ); sent=1
      fi
      sleep 30
    done
    wait "$pid"; local rc=$?; note_minutes "train $f" "$G/.t0-$f"; log "exit $rc: train $f"
    [ -n "$stop_at" ] && [ -e "$stop_at" ] && return 0
    done_in "$f" && break
    [ $sent = 0 ] && { log "STOP: $f ended without completing and without a stop request (see $G/train-$f.out)"; return 1; }
  done
  [ "$DRYRUN" = 1 ] || log "$f complete: $("$PY" -X utf8 -c "import json; r=json.load(open(r'$rs/$f/expertium/$TRACK/result.json')); print(f\"{r.get('review_presentations',0):,} reviews, {r.get('training_seconds',0)/60:.1f} min, {r.get('reviews_per_second',0):,.0f} reviews/s, peak allocated {r.get('peak_allocated_mib',0):,.0f} MiB, update offset end {r.get('update_offset_end')}, teacher in result {(r.get('expertium_catch_up') or {}).get('distillation', {}).get('heads', 'both') if 'distillation' in (r.get('expertium_catch_up') or {}) else False}\")" | tr -d '\r')"
  return 0
}
pass1() {  # pass1 ARM: prepare p1 (once, for the second seeds), pair check, train
  local a=$1
  if [ "$DRYRUN" != 1 ] && [ ! -f "$(rs_of "sm204-$a-p1")/sm204-$a-p1/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p1 --arm $a >> "$LOG" 2>&1 || { log "STOP: pass-1 prepare of sm204-$a failed"; return 1; }
  fi
  [ "$DRYRUN" = 1 ] || "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed (sm204-$a-p1)"; return 1; }
  cool "sm204-$a-p1" $MIN_PASS
}
pass2() {  # pass2 ARM: prepare p2 from the finished p1 (once), pair check, train
  local a=$1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: $PREP p2 --arm $a; pair"; cool "sm204-$a-p2" $MIN_PASS; return 0; fi
  if [ ! -f "$(rs_of "sm204-$a-p2")/sm204-$a-p2/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p2 --arm $a >> "$LOG" 2>&1 || { log "STOP: pass-2 prepare of sm204-$a failed"; return 1; }
  fi
  "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed after the pass-2 prepare of sm204-$a"; return 1; }
  cool "sm204-$a-p2" $MIN_PASS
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
score() {  # score SET TAG PTH LABEL MINUTES: SM197's / SM203's scoring (one model per ticket; retry passes for memory)
  local set=$1 tag=$2 pth=$3 label=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm204-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm204-rows-732.jsonl; target=723;;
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
end_of() { echo "$(rs_of "sm204-$1-p2")/sm204-$1-p2/expertium/$TRACK/master.pth"; }
trainer_smoke() {  # trainer_smoke FOLDER: expertium_decay smoke (2 users x 512 reviews, scratch copy), once
  local f=$1 tree; tree=$(tree_of "$f")
  [ -e "$G/smoke-trainer-$f-ok" ] && return 0
  q 8 "trainer smoke of $f (2 users x 512 reviews, scratch copy)" -- bash -c "cd $tree && env -u RWKV_NO_JIT SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$tree $PY -X utf8 $RUN smoke --out $(rs_of "$f")/$f" >> "$G/smoke.out" 2>&1 \
    || { log "STOP: trainer smoke of $f failed (see $G/smoke.out)"; return 1; }
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-trainer-$f-ok"; log "trainer smoke $f: $(grep '"smoke"' "$G/smoke.out" | tail -1 | cut -c1-240 | tr -d '\r')"; }
}
control_check() {  # control_check CHAIN: SM183's pass 1 reproduced to its 400-user snapshot, compared bit for bit
  local c=$1 f="sm204-$1-ctlcheck" rs snap res
  rs=$(rs_of "$f"); snap=$rs/$f/expertium/$TRACK/snapshots/users-00400/snapshot.json
  if [ ! -e "$G/g1-$c-done" ]; then
    ls "$rs"/$f/attempts/*/expertium/$TRACK/snapshots/users-00400/snapshot.json > /dev/null 2>&1 || cool "$f" 15 "$snap" || return 1
    if [ "$DRYRUN" = 1 ]; then log "DRYRUN: sm204_check.py ctl --arm $c"; else
      "$PY" -X utf8 "$S/sm204_check.py" ctl --arm $c >> "$LOG" 2>&1 && echo pass > "$G/g1-$c-done" || echo fail > "$G/g1-$c-done"
    fi
  fi
  res=$(cat "$G/g1-$c-done" 2>/dev/null | tr -d '\r'); res=${res:-pass}
  log "control reproduction ($c, $([ "$c" = io ] && echo "G1, wt/sm179-run" || echo "G1c, wt/sm204-run default path")): $res"
  [ "$res" = pass ]
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm204.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
"$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || die "pair check failed"
for t in "$R1 $R1_COMMIT" "$R4 $R4_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ -z "$(git -C "$S" status --porcelain -- sm204_run.py sm204_prepare.py sm204_updates.py sm204_check.py sm204_gpu_check.py sm204_report.py launch-sm204-gpu.sh users-decisive.json design.md)" ] || die "sm204 files have uncommitted edits"
[ "$(sha256sum "$CTL_IO" | cut -c1-64)" = "$CTL_IO_SHA" ] || die "six-layer Tiny Instant-Only with session inputs (SM183) changed"
[ "$(sha256sum "$CTL_TH" | cut -c1-64)" = "$CTL_TH_SHA" ] || die "six-layer Tiny two-head with session inputs (SM183) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $R4_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. arm I smokes: trainer smoke, G1 (Instant-Only control reproduction), GPU scorer smoke
trainer_smoke sm204-io-lo-p1 || die "trainer smoke sm204-io-lo-p1"
control_check io || die "G1 failed or did not finish: wt/sm179-run does not reproduce SM183's Instant-Only teacher cool-down (gpu/check-ctl-io-sm204.json); the main session decides whether to retrain the control"
if [ ! -e "$G/smoke-ok" ]; then
  q 15 "GPU smoke (the scorer reproduces both controls' committed rows at REF and T24)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm204_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm204.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
# 2. arm I: the Instant-Only labels-only cool-down (two passes), scored; interim read-out
pass1 io-lo || die "train sm204-io-lo-p1"
pass2 io-lo || die "pass 2 of sm204-io-lo"
score3 io-lo "$(end_of io-lo)" || die "scoring io-lo"
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm204_report.py report ) > "$G/report-interim.out" 2>&1
  log "SM204 I scored: $(grep -m1 '^\*\*I:' "$S/sm204-result.md" 2>/dev/null | tr -d '\r')"
fi
# 3. arm C smokes: trainer smoke in wt/sm204-run, G1c (the switch's default path reproduces SM183's two-head pass 1)
trainer_smoke sm204-th-kc-p1 || die "trainer smoke sm204-th-kc-p1"
control_check th || die "G1c failed or did not finish: wt/sm204-run's default path does not reproduce SM183's two-head teacher cool-down (gpu/check-ctl-th-sm204.json); arm I's result stands"
# 4. arm C: the teacher on the curve head only (two passes), scored
pass1 th-kc || die "train sm204-th-kc-p1"
pass2 th-kc || die "pass 2 of sm204-th-kc"
score3 th-kc "$(end_of th-kc)" || die "scoring th-kc"
log "first seeds done; GPU minutes so far $(used_minutes)"
# 5. second seeds, only near the bar (sm204_report.py near)
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm204_report.py near ) > "$G/near.out" 2>&1
  rc=$?; SEED2=$(grep -o 'SECOND_SEED=[a-z0-9,-]*' "$G/near.out" | tail -1 | cut -d= -f2 | tr -d '\r')
  log "near-bar check exit $rc (0 = a second seed due, 1 = none, 2 = pending): SECOND_SEED=$SEED2"
  [ "$rc" = 2 ] && die "near-bar check pending (missing users or non-finite rows; see gpu/near.out)"
else
  SEED2=${DRYRUN_SEED2:-io-lo,th-kc}
fi
for a in io-lo th-kc; do
  case ",$SEED2," in *",$a,"*) ;; *) continue;; esac
  log "second seed of $a (training_seed 2026, rows reshuffled)"
  pass1 $a-s2 || die "train sm204-$a-s2-p1"
  pass2 $a-s2 || die "pass 2 of sm204-$a-s2"
  score3 $a-s2 "$(end_of $a-s2)" || die "scoring $a-s2"
done
# 6. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm204_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep '^\*\*' "$S/sm204-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM204 DONE"
