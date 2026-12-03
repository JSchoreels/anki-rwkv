#!/usr/bin/env bash
# One extra training pass on Big with session inputs (SM198): every GPU step, then the CPU read-out (design.md). One
# detached launcher (SM188's, adapted); every GPU step is one scripts/r01_queue.py ticket (owner sm198, claim gpu;
# training at the recipe's cap 0.8, scorer 0.8 then 0.92 only for memory retry passes), purpose prefix
# "One extra pass on Big with session inputs (SM198): ".
# Order: GPU smoke (sm198_gpu_check.py) -> train sm198-big-io-pass (Big Instant-Only with session inputs (SM188) + one
# pass) -> score it (732 REF, decisive REF, 732 F6) and its start at 732 F6 -> if the budget allows: train
# sm198-big-th-pass (Big two-head with session inputs (SM187) + one pass) -> score it and its start -> report.
#
#   DRYRUN=1 bash launch-sm198-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm198-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm198/artifacts/small-model/sm198/gpu/STOP  (a running training snapshots
#         at the next user boundary (snapshots every 50 users) and exits; no new ticket starts; rerunning resumes)
# Log patterns: done "SM198 DONE", stopped or failed "SM198 STOP" (cause on an earlier line starting "STOP:").
# Budget: BUDGET_TOTAL GPU minutes (default 720 = the 12 h hard stop): no ticket starts if the minutes used so far plus
# its expected minutes would cross it; the two-head arm starts only if used + TH_MINUTES (its training and scoring) fit.
# Breaks: quiet.json windows of scope all / gpu (sm135_block.py): no ticket starts inside or within its expected length
# of a window; a running training is snapshot-stopped <= 2 min before one and resumed after it.
# Do not edit scripts/ expertium/ rwkv/ of the run tree (wt/sm179-run) or the scorer tree (wt/sm187-run) while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm179-run
RUN_COMMIT=cd220759
SR=C:/Users/jonat/workspace/wt/sm187-run
SCORE_COMMIT=05c20ad5
S=C:/Users/jonat/workspace/wt/sm198/artifacts/small-model/sm198
G=$S/gpu
RUN=$S/sm198_run.py
PREP=$S/sm198_prepare.py
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$SR/scripts/small_model_heldout.py
RS=$R/artifacts/small-model
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive-big.json
LABELS=C:/Users/jonat/workspace/wt/sm187/work/label-db-decisive-big   # the Big decisive users' labels (SM187)
START_IO=$RS/sm188-big-ses-e2/expertium/big-inst/master.pth
START_TH=$RS/sm187-big-ses/expertium/big-showtime/master.pth
IMPL=4654d729cade8325867c0cd961c615dbad26e11d9889d4f81791edf9555c1009
REF=w8+s8hx8
F6=w8+lr2.16.4q6x8
EDGES=0,1,3,5,9,16,32,128,300,1000
LOG=$G/launch-sm198-gpu.log
MINF=$G/gpu-minutes.jsonl
P="One extra pass on Big with session inputs (SM198): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-720}   # GPU minutes in all (12 h hard stop)
MIN_TRAIN=${MIN_TRAIN:-190}         # one pass: 10,819 updates, 136.8M reviews at about 13-15k reviews/s + start-up
TH_MINUTES=${TH_MINUTES:-300}       # the two-head arm: training + its four scorings
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm198-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; [ "$DRYRUN" = 1 ] || read_out; log "SM198 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
result_status() { R2="$RS/$1/expertium/$2/result.json" "$PY" -X utf8 -c "
import json, os
p = os.environ['R2']
print(json.load(open(p)).get('status') if os.path.exists(p) else 'none')" | tr -d '\r'; }
done_in() { [ "$(result_status "$1" "$2")" = complete ]; }
used_minutes() { "$PY" -X utf8 -c "
import json, sys
try:
    print(round(sum(json.loads(l)['minutes'] for l in open(sys.argv[1]))))
except FileNotFoundError:
    print(0)" "$MINF" | tr -d '\r'; }
fits() { [ $(( $(used_minutes) + $1 )) -le "$BUDGET_TOTAL" ]; }
note_minutes() {  # note_minutes WHAT T0_FILE: GPU minutes from the ticket's own start (written by the command) to now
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
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket; the command records its own start time for the GPU minutes
  local minutes=$1 purpose=$2; shift 3
  fits "$minutes" || { log "STOP: budget: $(used_minutes) GPU minutes used + $minutes expected > $BUDGET_TOTAL ($purpose)"; return 1; }
  wait_free "$minutes" || return 1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm198 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm198/launch-sm198-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
train() {  # train FOLDER TRACK MINUTES: run (resumes from a snapshot) until complete; snapshot stop on STOP / a quiet window
  local f=$1 track=$2 minutes=$3 pid b why sent
  while ! done_in "$f" "$track"; do
    stopped && return 1
    if [ ! -d "$RS/$f/expertium" ] && ! fits "$minutes"; then log "STOP: budget: $(used_minutes) GPU minutes used + $minutes expected > $BUDGET_TOTAL (train $f)"; return 1; fi
    wait_free 30 || return 1
    if [ "$DRYRUN" = 1 ]; then log "DRYRUN train $f (SM179_INPUTS=session, ~$minutes min)"
      echo "    cmd: env SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R $PY -X utf8 $RUN run --out $RS/$f" >> "$LOG"; return 0; fi
    log "train: $f (SM179_INPUTS=session, expected ~$minutes min)"
    ( cd "$R" && "$PY" "$QUEUE" run --owner sm198 --purpose "${P}train $f" --claim gpu --expected-minutes "$minutes" \
      --launched-by "detached launcher sm198/launch-sm198-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0-$f" \
      env SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R PYTORCH_JIT=0 "$PY" -X utf8 "$RUN" run --out "$RS/$f" ) >> "$G/train-$f.out" 2>&1 &
    pid=$!
    sent=0
    while kill -0 "$pid" 2>/dev/null; do
      b=$(block); why=""
      stopped && why="STOP file"
      { [[ "$b" == NOW* ]] || { [[ "$b" == NEXT* ]] && [ "${b#NEXT }" -le 2 ]; }; } && why="quiet window ($b)"
      if [ -n "$why" ] && [ $sent = 0 ]; then
        log "snapshot stop of $f ($why)"; ( cd "$R" && env SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R "$PY" -X utf8 "$RUN" stop --out "$RS/$f" > /dev/null 2>&1 ); sent=1
      fi
      sleep 30
    done
    wait "$pid"; local rc=$?; note_minutes "train $f" "$G/.t0-$f"; log "exit $rc: train $f"
    done_in "$f" "$track" && break
    [ $sent = 0 ] && { log "STOP: $f ended without completing and without a stop request (see $G/train-$f.out)"; return 1; }
  done
  [ "$DRYRUN" = 1 ] && return 0
  cp "$RS/$f/expertium/$track/result.json" "$G/train-$f-result.json"
  log "$f complete: $("$PY" -X utf8 -c "import json; r=json.load(open(r'$G/train-$f-result.json')); print(f\"{r.get('review_presentations',0):,} reviews, {r.get('updates')} updates, {r.get('training_seconds',0)/60:.1f} min, {r.get('reviews_per_second',0):,.0f} reviews/s, peak allocated {r.get('peak_allocated_mib',0):,.0f} MiB, reserved {r.get('peak_reserved_mib',0):,.0f} MiB, trainer {str(r.get('implementation_sha256'))[:8]}\")" | tr -d '\r')"
  [ "$("$PY" -X utf8 -c "import json; print(json.load(open(r'$G/train-$f-result.json')).get('implementation_sha256'))" | tr -d '\r')" = "$IMPL" ] \
    || { log "STOP: $f trained with another trainer implementation than the starting models ($IMPL)"; return 1; }
  return 0
}
users_for() {  # users_for ROWS LABEL: users with a benchmark row of that label
  "$PY" -X utf8 -c "
import json, sys
n = set()
try:
    for raw in open(sys.argv[1], 'rb'):
        try:
            r = json.loads(raw.decode('utf-8', errors='replace'))
        except ValueError:
            continue
        if 'benchmark' in r and r['label'] == sys.argv[2]: n.add(r['user_id'])
except FileNotFoundError:
    pass
print(len(n))" "$1" "$2" | tr -d '\r'
}
score() {  # score SET TAG PTH FORMAT MINUTES: through fork::, show-time inputs, session flag, no dump; retry passes at 0.92
  local set=$1 tag=$2 pth=$3 fmt=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target xl="" tl=7200
  case "$set" in
    decisive) pool=2225; users=$USERSDEC; rows=$G/sm198-rows-decisive.jsonl; target=765; xl="HELDOUT_EXTRA_LABEL_DB=$LABELS";;
    732) pool=732; users=$USERS732; rows=$G/sm198-rows-732.jsonl; target=723;;
  esac
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$fmt@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $fmt ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag ($fmt, fork::, session inputs) on the $set set, pass $pass, cap $cap" -- bash -c "cd $SR && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS SM179_INPUTS=session $xl PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=fork::$pth --only $tag/$fmt $SCORE_FLAGS --time-limit $tl --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $fmt ($set): $(users_for "$rows" "$tag/$fmt@e2s-query") users scored (target $target)"
    cap=0.92; minutes=20; tl=2400
  done
  return 0
}
read_out() {  # the CPU report (about a minute)
  [ "$DRYRUN" = 1 ] && { log "DRYRUN report"; return 0; }
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm198_report.py report ) > "$G/report.out" 2>&1
  local rc=$?
  log "report exit $rc (0 decided, 2 pending): $(grep '^\*\*' "$S/sm198-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
}

log "launch (DRYRUN=$DRYRUN)"
# preconditions: CPU proofs, the pair check, both trees clean at their commits, the SM198 scripts committed
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm198.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
"$PY" -X utf8 "$PREP" pair --root "$R" >> "$LOG" 2>&1 || die "pair check failed"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$SR" status --porcelain rwkv scripts expertium)" ] || die "scorer tree has source edits"
[ "$(git -C "$SR" rev-parse --short=8 HEAD | tr -d '\r')" = "$SCORE_COMMIT" ] || die "scorer tree HEAD is not $SCORE_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm198_run.py sm198_prepare.py sm198_report.py sm198_check.py sm198_gpu_check.py launch-sm198-gpu.sh users-decisive-big.json design.md)" ] || die "sm198 files have uncommitted edits"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT, scorer tree $SCORE_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"
SCORE_FLAGS="--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES"

# 1. GPU smoke: trainer smoke of both pass folders, memory / speed probes, scorer reproduction of committed rows
if [ ! -e "$G/smoke-ok" ]; then
  q 25 "GPU smoke (trainer smoke x2, 40-user memory / speed probes x2, scorer reproduces SM187 / SM188 REF and SM152 F6 rows)" -- bash -c "cd $S && $PY -X utf8 sm198_gpu_check.py" >> "$G/smoke.out" 2>&1 \
    || die "GPU smoke failed (see $G/smoke.out and $G/check-gpu-sm198.json)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(grep -h '"s2_probe\|sm198_gpu_check' "$G/smoke.out" | tail -3 | tr -d '\r' | tr '\n' ' ')"; }
fi
# 2. Big Instant-Only with session inputs (SM188) + one pass
train sm198-big-io-pass big-inst $MIN_TRAIN || die "train sm198-big-io-pass"
IO=$RS/sm198-big-io-pass/expertium/big-inst/master.pth
score 732 io-pass "$IO" $REF 20 || die "scoring io-pass REF on the 732 set"
score decisive io-pass "$IO" $REF 20 || die "scoring io-pass REF on the decisive set"
score 732 io-pass "$IO" $F6 35 || die "scoring io-pass F6 on the 732 set"
score 732 start-sm188 "$START_IO" $F6 35 || die "scoring start-sm188 F6 on the 732 set"
read_out
# 3. Big two-head with session inputs (SM187) + one pass, if the budget allows
if [ "$DRYRUN" = 1 ] || done_in sm198-big-th-pass big-showtime || [ -d "$RS/sm198-big-th-pass/expertium" ] || fits "$TH_MINUTES"; then
  train sm198-big-th-pass big-showtime $MIN_TRAIN || die "train sm198-big-th-pass"
  TH=$RS/sm198-big-th-pass/expertium/big-showtime/master.pth
  score 732 th-pass "$TH" $REF 20 || die "scoring th-pass REF on the 732 set"
  score decisive th-pass "$TH" $REF 20 || die "scoring th-pass REF on the decisive set"
  score 732 th-pass "$TH" $F6 35 || die "scoring th-pass F6 on the 732 set"
  score 732 start-sm187 "$START_TH" $F6 35 || die "scoring start-sm187 F6 on the 732 set"
else
  log "two-head arm not started (budget: $(used_minutes) GPU minutes used + $TH_MINUTES > $BUDGET_TOTAL): Big Instant-Only only"
fi
read_out
log "GPU minutes used: $(used_minutes)"
log "SM198 DONE"
