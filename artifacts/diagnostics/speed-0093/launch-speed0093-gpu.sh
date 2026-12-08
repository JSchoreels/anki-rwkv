#!/usr/bin/env bash
# Speed checks 0093 (design.md): precision screen (TF32, BF16 autocast) + F22 ordinary execution on the production
# cool-down path, six-layer Tiny two-head with session inputs (SM183 recipe) then Small two-head (SM185 recipe).
# One detached launcher. It first WAITS until the SM208 launcher log ends with "SM208 DONE|STOP" and the GPU queue is
# empty (speed_wait.py). Then every GPU step is one scripts/r01_queue.py ticket (owner speed0093, claim gpu; timing
# blocks with --timing; memory cap 0.8 from the production options / HELDOUT_GPU_MEMORY_FRACTION).
#   DRYRUN=1 bash launch-speed0093-gpu.sh   (prints the tickets, runs nothing, no waiting)
#   bash launch-speed0093-gpu.sh            (detached: see HANDOFF.md for the WMI line; rerun = resume, finished runs,
#                                             smokes and scored users are skipped)
#   stop: touch C:/Users/jonat/workspace/wt/speed-0093/artifacts/diagnostics/speed-0093/gpu/STOP (stops between runs)
# Log patterns: "SPEED0093 DONE"; stopped or failed "SPEED0093 STOP" (cause on an earlier line starting "STOP:");
# "SPEED0093 gate passed" when the waiting ends; "SPEED0093 tiny read" after the Tiny part.
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL (360 GPU minutes).
# Do not edit scripts/ expertium/ rwkv/ of wt/speed-run (cd220759, unchanged) while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
S=C:/Users/jonat/workspace/wt/speed-0093/artifacts/diagnostics/speed-0093
G=$S/gpu
RT=C:/Users/jonat/workspace/wt/speed-run            # run tree (cd220759 = SM183's / SM208's trainer, unchanged)
R2=C:/Users/jonat/workspace/wt/sm195-run            # Tiny/Small scorer tree (SM197's / SM204's / SM207's), 7b7a86c7
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
LOG=$G/launch-speed0093-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Speed checks 0093 (precision screen + F22, production cool-down path): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-360}
HO_USERS=150
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-speed0093-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[speed0093 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SPEED0093 STOP"; exit 1; }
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
wait_free() {  # wait_free MINUTES: until no quiet window (scope all/gpu) is on or starts within MINUTES
  local b
  while true; do
    stopped && { log "STOP file present"; return 1; }
    b=$(block)
    case "$b" in NOW*) log "quiet window on ($b); waiting"; sleep 300; continue;; esac
    [ "${b#NEXT }" -ge $(( $1 + 5 )) ] && return 0
    log "next quiet window in ${b#NEXT } min (< $1 + 5 min needed); waiting"; sleep 300
  done
}
budget_ok() {
  [ "$DRYRUN" = 1 ] && return 0
  [ $(( $(used_minutes) + $1 )) -le "$BUDGET_TOTAL" ] && return 0
  log "STOP: GPU budget: $(used_minutes) of $BUDGET_TOTAL minutes used, $1 more expected"; return 1
}
q() {  # q MINUTES TIMING(0|1) PURPOSE -- CMD...: one queue ticket; the command records its own start time
  local minutes=$1 timing=$2 purpose=$3 extra=""; shift 4
  wait_free "$minutes" || return 1
  budget_ok "$minutes" || return 1
  [ "$timing" = 1 ] && extra="--timing"
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min${extra:+, timing}): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min${extra:+, timing})"
  "$PY" "$QUEUE" run --owner speed0093 --purpose "$P$purpose" --claim gpu $extra --expected-minutes "$minutes" \
    --launched-by "detached launcher speed-0093/launch-speed0093-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
arch() { case "$1" in tiny) echo w64-c1-d2p1u1;; small) echo w64;; esac; }
blocks() { case "$1" in tiny) echo 6;; small) echo 4;; esac; }
block_minutes() { case "$1" in tiny) echo 14;; small) echo 24;; esac; }
score_minutes() { case "$1" in tiny) echo 20;; small) echo 35;; esac; }
status() { "$PY" -X utf8 -c "
import json, sys
sys.path.insert(0, sys.argv[1])
import speed_run as s
p = s.folder(sys.argv[2], sys.argv[3], int(sys.argv[4])) / 'expertium' / s.ARMS[sys.argv[3]] / 'result.json'
print(json.load(open(p)).get('status') if p.exists() else 'none')" "$S" "$1" "$2" "$3" | tr -d '\r'; }
block_done() {  # block_done MODEL B: every arm complete or marked failed
  local arm
  for arm in C T A N; do
    [ "$(status $1 $arm $2)" = complete ] || [ -e "$G/fail-$1-$arm" ] || return 1
  done
  return 0
}
smoke() {  # smoke MODEL ARM: the trainer smoke (2 users x 512 reviews, scratch copy), once per arm
  local m=$1 arm=$2
  { [ -e "$G/smoke-$m-$arm-ok" ] || [ -e "$G/fail-$m-$arm" ]; } && return 0
  q 6 0 "trainer smoke $m arm $arm (2 users x 512 reviews, scratch copy)" -- bash -c "cd $RT && env -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u RWKV_NO_JIT SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour PYTHONDONTWRITEBYTECODE=1 $PY -X utf8 $S/speed_run.py smoke --model $m --arm $arm" >> "$G/smoke-$m-$arm.out" 2>&1
  local rc=$?
  [ "$DRYRUN" = 1 ] && return 0
  if [ "$rc" = 0 ]; then
    touch "$G/smoke-$m-$arm-ok"; log "smoke $m $arm: $(grep '"smoke"' "$G/smoke-$m-$arm.out" | tail -1 | cut -c1-220 | tr -d '\r')"
    return 0
  fi
  [ "$arm" = C ] && { log "STOP: the control smoke of $m failed (see $G/smoke-$m-$arm.out)"; return 1; }
  echo "smoke exit $rc" > "$G/fail-$m-$arm"
  log "smoke $m $arm FAILED (exit $rc); arm skipped: $(grep -E 'Error|error' "$G/smoke-$m-$arm.out" | tail -1 | cut -c1-220 | tr -d '\r')"
  return 0
}
users_for() {
  "$PY" -X utf8 -c "
import json, sys
n = set()
try:
    for r in map(json.loads, open(sys.argv[1], encoding='utf-8')):
        if r.get('benchmark') and r['label'] == sys.argv[2]: n.add(r['user_id'])
except FileNotFoundError:
    pass
print(len(n))" "$1" "$2" | tr -d '\r'
}
score() {  # score MODEL: block-1 checkpoints of every finished arm, fp32, 150 users of the 732 set (2 passes max)
  local m=$1 pass arm models="" only="" rows=$G/speed0093-heldout-$1.jsonl cap=0.8 need n prev=-1
  for pass in 1 2; do
    models=""; only=""; need=0
    for arm in C T A N; do
      [ "$DRYRUN" = 1 ] || [ "$(status $m $arm 1)" = complete ] || continue
      n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$m-$arm/fp32@e2s-query")
      [ "$n" -ge "$HO_USERS" ] && continue
      need=$((need + 1))
      models="$models --model $m-$arm=expertium:$(arch $m):$("$PY" -X utf8 "$S/speed_run.py" case --model $m --arm $arm --block 1 | tr -d '\r')/master.pth"
      only="$only --only $m-$arm/fp32"
    done
    [ "$need" = 0 ] && break
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$m-C/fp32@e2s-query")
    [ "$n" = "$prev" ] && [ "$pass" = 2 ] && { log "held-out $m: no progress in pass 1; moving on"; break; }
    prev=$n
    q "$(score_minutes $m)" 0 "quick held-out $m ($HO_USERS users of the 732 set, fp32, show-time inputs), pass $pass, cap $cap" -- \
      bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool 732 --users-file $USERS732 --count $HO_USERS $models --variants fp32 $only --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --time-limit $(( $(score_minutes $m) * 60 - 300 )) --out $rows" >> "$G/score-$m.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "held-out $m: $(for arm in C T A N; do echo -n "$arm $(users_for "$rows" "$m-$arm/fp32@e2s-query") "; done)users scored (target $HO_USERS)"
    cap=0.92
  done
  return 0
}
model_part() {  # model_part MODEL: prepare, smokes, timing blocks, held-out
  local m=$1 arm b cpu i
  for b in $(seq 1 "$(blocks $m)"); do for arm in C T A N; do
    "$PY" -X utf8 "$S/speed_run.py" prepare --model $m --arm $arm --block $b > /dev/null || die "prepare $m $arm b$b failed"
  done; done
  for arm in C T A N; do smoke $m $arm || die "smoke step $m $arm (see the line above)"; done
  for b in $(seq 1 "$(blocks $m)"); do
    [ "$DRYRUN" != 1 ] && block_done $m $b && continue
    stopped && die "STOP file present"
    for i in $(seq 1 10); do   # R01 replicate rule: system CPU <= 10% before a timing block (at most 10 minutes)
      [ "$DRYRUN" = 1 ] && break
      cpu=$("$PY" -X utf8 "$S/speed_wait.py" cpu); crc=$?; cpu=${cpu//$'\r'/}   # no pipe: $? is python's exit status
      [ "$crc" = 0 ] && break
      [ "$i" = 10 ] && log "system CPU still ${cpu}% after 10 minutes; block $m b$b starts anyway (noted)"
      sleep 55
    done
    q "$(block_minutes $m)" 1 "timing block $m b$b (C/T/A/N, $(blocks $m) blocks)" -- bash "$S/speed_block.sh" $m $b \
      || die "timing block $m b$b failed (control run failed or STOP; see $LOG and $G/train-$m-*-b$b.out)"
  done
  score $m || die "held-out scoring of $m failed (see $G/score-$m.out)"
  [ "$DRYRUN" = 1 ] || ( cd "$S" && "$PY" -X utf8 speed_report.py > "$G/report-$m.out" 2>&1 )
}

log "launcher start (pid $$, DRYRUN=$DRYRUN, budget $BUDGET_TOTAL GPU min, $(used_minutes) used)"
if [ "$DRYRUN" != 1 ]; then
  n=0
  while true; do
    stopped && die "STOP file present (before the gate)"
    # no pipe here: with "| tr" the status would be tr's (always 0); the first launch at 19:40 passed the gate wrongly
    e=$("$PY" -X utf8 "$S/speed_wait.py" ended); erc=$?; e=${e//$'\r'/}
    qq=$("$PY" -X utf8 "$S/speed_wait.py" queue); qrc=$?; qq=${qq//$'\r'/}
    [ "$erc" = 0 ] && [ "$qrc" = 0 ] && { log "SPEED0093 gate passed: $e; $qq"; break; }
    [ $((n % 12)) = 0 ] && log "waiting: $e; $qq"
    n=$((n + 1)); sleep 300
  done
fi
model_part tiny
log "SPEED0093 tiny read: $(grep -E '^\| ' "$G/report-tiny.out" 2>/dev/null | tail -4 | cut -c1-160 | tr '\n' ' ' | tr -d '\r')"
model_part small
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && "$PY" -X utf8 speed_report.py > "$G/report.out" 2>&1 ); rc=$?
  log "report exit $rc (0 = every run present, 2 = some missing): $S/speed0093-result.md"
fi
log "GPU minutes used: $(used_minutes) of $BUDGET_TOTAL"
log "SPEED0093 DONE"
