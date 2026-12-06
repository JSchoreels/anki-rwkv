#!/usr/bin/env bash
# Labels-only cool-down for the Small Instant-Only (SM205): every GPU step, then the CPU read-out (design.md). One
# detached launcher; every GPU step is one scripts/r01_queue.py ticket (owner sm205, claim gpu, cap 0.8; scorer retry
# passes at 0.92 for memory only), purpose prefix "Labels-only cool-down for the Small Instant-Only (SM205): ".
# One arm (io-lo), trained in SM185's run tree wt/sm179-run unchanged, scored in SM197's scorer tree wt/sm195-run.
#
#   DRYRUN=1 bash launch-sm205-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm205-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205/gpu/STOP  (a running cool-down pass
#         snapshots at the next user boundary and exits; a running scoring finishes its ticket; no new ticket starts;
#         running this launcher again resumes: cool-down passes from their last snapshot, finished steps are skipped)
# Log patterns: done "SM205 DONE", stopped or failed "SM205 STOP" (cause on an earlier line starting "STOP:");
# first seed read out: "SM205 scored"; a due second seed that does not fit the budget: "SECOND SEED DUE, NOT RUN".
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL, else STOP. A second seed starts only if
# its whole expected length (2 passes + scoring) fits.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window; a
# running cool-down pass is snapshot-stopped <= 2 min before one and resumed after it.
# Do not edit scripts/ expertium/ rwkv/ of wt/sm179-run or wt/sm195-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R1=C:/Users/jonat/workspace/wt/sm179-run          # the cool-down run tree (SM185's, unchanged)
R1_COMMIT=cd220759
R2=C:/Users/jonat/workspace/wt/sm195-run          # scorer run tree (SM197's)
R2_COMMIT=7b7a86c7
S=C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205
G=$S/gpu
RUN=$S/sm205_run.py
PREP=$S/sm205_prepare.py
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
SMALL=w64
REF=w8+s8hx8
F6=w8+lr2.16.4q6x8
EDGES=0,1,3,5,9,16,32,128,300,1000
CTL_IO=$R1/artifacts/small-model/sm185-io-ses-p2/expertium/$TRACK/master.pth
CTL_IO_SHA=aa6e61ce67d07358337c98496d0ab68aa9e40acb11534de4c03242bdef8990b8
NF_SIO=C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-sio-ctl/master.pth
NF_SIO_SHA=d4cdf423a38e0869703016428418e06c6858bb82f5d6d1aed20a86de4b3b7e8e
LOG=$G/launch-sm205-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Labels-only cool-down for the Small Instant-Only (SM205): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-1300}   # hard cap in GPU minutes (first seed about 760; a second seed about +720)
MIN_PASS=${MIN_PASS:-360}            # one cool-down pass: SM185's Small Instant-Only passes took 337.7 / 337.0 min
SEED2_MIN=${SEED2_MIN:-780}          # a whole second seed (2 x MIN_PASS + scoring), checked before it starts
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm205-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm205 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM205 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
tree_of() { case "$1" in sm205-io-*) echo "$R1";; *) echo "?";; esac; }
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
  "$PY" "$QUEUE" run --owner sm205 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm205/launch-sm205-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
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
    ( cd "$tree" && "$PY" "$QUEUE" run --owner sm205 --purpose "${P}train $f" --claim gpu --expected-minutes "$minutes" \
      --launched-by "detached launcher sm205/launch-sm205-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0-$f" \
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
  [ "$DRYRUN" = 1 ] || log "$f complete: $("$PY" -X utf8 -c "import json; r=json.load(open(r'$rs/$f/expertium/$TRACK/result.json')); print(f\"{r.get('review_presentations',0):,} reviews, {r.get('training_seconds',0)/60:.1f} min, {r.get('reviews_per_second',0):,.0f} reviews/s, peak allocated {r.get('peak_allocated_mib',0):,.0f} MiB, update offset end {r.get('update_offset_end')}, teacher in result {'distillation' in (r.get('expertium_catch_up') or {})}\")" | tr -d '\r')"
  return 0
}
pass1() {  # pass1 ARM: prepare p1 (once, for the second seeds), pair check, train
  local a=$1
  if [ "$DRYRUN" != 1 ] && [ ! -f "$(rs_of "sm205-$a-p1")/sm205-$a-p1/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p1 --arm $a >> "$LOG" 2>&1 || { log "STOP: pass-1 prepare of sm205-$a failed"; return 1; }
  fi
  [ "$DRYRUN" = 1 ] || "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed (sm205-$a-p1)"; return 1; }
  cool "sm205-$a-p1" $MIN_PASS
}
pass2() {  # pass2 ARM: prepare p2 from the finished p1 (once), pair check, train
  local a=$1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: $PREP p2 --arm $a; pair"; cool "sm205-$a-p2" $MIN_PASS; return 0; fi
  if [ ! -f "$(rs_of "sm205-$a-p2")/sm205-$a-p2/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p2 --arm $a >> "$LOG" 2>&1 || { log "STOP: pass-2 prepare of sm205-$a failed"; return 1; }
  fi
  "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed after the pass-2 prepare of sm205-$a"; return 1; }
  cool "sm205-$a-p2" $MIN_PASS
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
score() {  # score SET TAG PTH LABEL MINUTES: SM197's / SM204's scoring (one model per ticket; retry passes for memory)
  local set=$1 tag=$2 pth=$3 label=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm205-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm205-rows-732.jsonl; target=723;;
  esac
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (session inputs) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$SMALL:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}
score3() {  # score3 TAG PTH: the three rule scorings (732 REF, decisive REF, 732 F6); SM197 measured 12 / 17 / 16 min
  score 732 "$1" "$2" $REF 18 && score decisive "$1" "$2" $REF 24 && score 732 "$1" "$2" $F6 22
}
end_of() { echo "$(rs_of "sm205-$1-p2")/sm205-$1-p2/expertium/$TRACK/master.pth"; }
trainer_smoke() {  # trainer_smoke FOLDER: expertium_decay smoke (2 users x 512 reviews, scratch copy), once
  local f=$1 tree; tree=$(tree_of "$f")
  [ -e "$G/smoke-trainer-$f-ok" ] && return 0
  q 8 "trainer smoke of $f (2 users x 512 reviews, scratch copy)" -- bash -c "cd $tree && env -u RWKV_NO_JIT SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$tree $PY -X utf8 $RUN smoke --out $(rs_of "$f")/$f" >> "$G/smoke.out" 2>&1 \
    || { log "STOP: trainer smoke of $f failed (see $G/smoke.out)"; return 1; }
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-trainer-$f-ok"; log "trainer smoke $f: $(grep '"smoke"' "$G/smoke.out" | tail -1 | cut -c1-240 | tr -d '\r')"; }
}
control_check() {  # control_check: SM185's Small Instant-Only pass 1 reproduced to its 400-user snapshot, bit for bit (G1)
  local c=io f="sm205-io-ctlcheck" rs snap res
  rs=$(rs_of "$f"); snap=$rs/$f/expertium/$TRACK/snapshots/users-00400/snapshot.json
  if [ ! -e "$G/g1-$c-done" ]; then
    ls "$rs"/$f/attempts/*/expertium/$TRACK/snapshots/users-00400/snapshot.json > /dev/null 2>&1 || cool "$f" 30 "$snap" || return 1
    if [ "$DRYRUN" = 1 ]; then log "DRYRUN: sm205_check.py ctl"; else
      "$PY" -X utf8 "$S/sm205_check.py" ctl >> "$LOG" 2>&1 && echo pass > "$G/g1-$c-done" || echo fail > "$G/g1-$c-done"
    fi
  fi
  res=$(cat "$G/g1-$c-done" 2>/dev/null | tr -d '\r'); res=${res:-pass}
  log "control reproduction (io, G1, wt/sm179-run): $res"
  [ "$res" = pass ]
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm205.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
"$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || die "pair check failed"
for t in "$R1 $R1_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ -z "$(git -C "$S" status --porcelain -- sm205_run.py sm205_prepare.py sm205_updates.py sm205_check.py sm205_gpu_check.py sm205_report.py launch-sm205-gpu.sh users-decisive.json design.md)" ] || die "sm205 files have uncommitted edits"
[ "$(sha256sum "$CTL_IO" | cut -c1-64)" = "$CTL_IO_SHA" ] || die "Small Instant-Only with session inputs (SM185) changed"
[ "$(sha256sum "$NF_SIO" | cut -c1-64)" = "$NF_SIO_SHA" ] || die "next-family Small Instant-Only (sm197sio) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. smokes: trainer smoke, G1 (the control reproduction), GPU scorer smoke
trainer_smoke sm205-io-lo-p1 || die "trainer smoke sm205-io-lo-p1"
control_check || die "G1 failed or did not finish: wt/sm179-run does not reproduce SM185's Small Instant-Only teacher cool-down (gpu/check-ctl-io-sm205.json); the main session decides whether to retrain the control"
if [ ! -e "$G/smoke-ok" ]; then
  q 15 "GPU smoke (the scorer reproduces the control's committed rows at REF and F6)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm205_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm205.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
# 2. the arm: the Small Instant-Only labels-only cool-down (two passes), scored; first-seed read-out
pass1 io-lo || die "train sm205-io-lo-p1"
pass2 io-lo || die "pass 2 of sm205-io-lo"
score3 io-lo "$(end_of io-lo)" || die "scoring io-lo"
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm205_report.py report ) > "$G/report-interim.out" 2>&1
  log "SM205 scored: $(grep -m1 '^\*\*S:' "$S/sm205-result.md" 2>/dev/null | tr -d '\r')"
fi
log "first seed done; GPU minutes so far $(used_minutes)"
# 3. a second seed, only near the bar (sm205_report.py near) and only if the whole seed fits the budget
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm205_report.py near ) > "$G/near.out" 2>&1
  rc=$?; SEED2=$(grep -o 'SECOND_SEED=[a-z0-9,-]*' "$G/near.out" | tail -1 | cut -d= -f2 | tr -d '\r')
  log "near-bar check exit $rc (0 = a second seed due, 1 = none, 2 = pending): SECOND_SEED=$SEED2"
  [ "$rc" = 2 ] && die "near-bar check pending (missing users or non-finite rows; see gpu/near.out)"
else
  SEED2=${DRYRUN_SEED2:-io-lo}
fi
case ",$SEED2," in
  *",io-lo,"*)
    if [ "$DRYRUN" != 1 ] && [ $(( $(used_minutes) + SEED2_MIN )) -gt "$BUDGET_TOTAL" ]; then
      log "SECOND SEED DUE, NOT RUN: $(used_minutes) of $BUDGET_TOTAL GPU minutes used, a second seed needs about $SEED2_MIN; the main session decides (rerun with BUDGET_TOTAL=$(( $(used_minutes) + SEED2_MIN + 20 )) to run it)"
    else
      log "second seed of io-lo (training_seed 2026, rows reshuffled)"
      pass1 io-lo-s2 || die "train sm205-io-lo-s2-p1"
      pass2 io-lo-s2 || die "pass 2 of sm205-io-lo-s2"
      score3 io-lo-s2 "$(end_of io-lo-s2)" || die "scoring io-lo-s2"
    fi;;
esac
# 4. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm205_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep '^\*\*' "$S/sm205-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM205 DONE"
