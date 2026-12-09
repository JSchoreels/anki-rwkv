#!/usr/bin/env bash
# Speed checks 0094 (design.md): F22 (ordinary execution, "nondeterministic": true) longer exactness check on the
# production cool-down path: Big two-head with session inputs (SM187 recipe) F22 to 400 users (reference: SM208's G1 /
# SM187), six-layer Tiny two-head with session inputs (SM183 recipe) F22 to 1,200 users (reference: the recorded pass
# 2), Small two-head with session inputs (SM185 recipe) exact + F22 to 400 users; then, budget permitting, a Tiny exact
# arm to 1,200 users (same-session speed reference only).
# One detached launcher; every GPU step is one scripts/r01_queue.py ticket (owner speed0094, claim gpu; training runs
# with --timing; memory cap 0.8 = the production option gpu_memory_fraction of every folder).
#   DRYRUN=1 bash launch-speed0094-gpu.sh   (prints the tickets, runs nothing)
#   bash launch-speed0094-gpu.sh            (detached: see HANDOFF.md for the WMI line; rerun = resume: finished runs and
#                                            smokes are skipped; a run cut mid-way is moved aside and restarted)
#   stop: touch C:/Users/jonat/workspace/wt/speed-0094/artifacts/diagnostics/speed-0094/gpu/STOP (between runs)
# Log patterns: "SPEED0094 DONE"; stopped or failed "SPEED0094 STOP" (cause on an earlier line starting "STOP:");
# "SPEED0094 <model>: PASS|FAIL ..." after each F22 run.
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL (180 GPU minutes, the hard cap).
# Do not edit scripts/ expertium/ rwkv/ of wt/speed-run (cd220759, unchanged) while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
S=C:/Users/jonat/workspace/wt/speed-0094/artifacts/diagnostics/speed-0094
G=$S/gpu
RT=C:/Users/jonat/workspace/wt/speed-run            # run tree (cd220759 = SM183's / SM185's / SM187's trainer, unchanged)
RT_COMMIT=cd220759
BLOCK=C:/Users/jonat/workspace/wt/sm195-run/artifacts/small-model/sm135/sm135_block.py
WAITPY=C:/Users/jonat/workspace/wt/speed-0093/artifacts/diagnostics/speed-0093/speed_wait.py   # "cpu" only
LOG=$G/launch-speed0094-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Speed checks 0094 (F22 longer exactness check, production cool-down path): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-180}
EXTRA_LIMIT=${EXTRA_LIMIT:-150}    # the optional Tiny exact arm only if used + its minutes <= this
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-speed0094-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[speed0094 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SPEED0094 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
ER() { "$PY" -X utf8 "$S/exact_run.py" "$@" | tr -d '\r'; }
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
  "$PY" "$QUEUE" run --owner speed0094 --purpose "$P$purpose" --claim gpu $extra --expected-minutes "$minutes" \
    --launched-by "detached launcher speed-0094/launch-speed0094-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
ENVS="env -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u RWKV_NO_JIT -u SM206_ZERO_INPUTS -u PYTORCH_JIT SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour PYTHONDONTWRITEBYTECODE=1"
minutes_of() { case "$1-$2" in big-*) echo 40;; tiny-*) echo 28;; small-*) echo 20;; esac; }
smoke() {  # smoke MODEL ARM: the trainer smoke (2 users x 512 reviews, scratch copy), once per arm
  local m=$1 arm=$2 rc
  { [ -e "$G/smoke-$m-$arm-ok" ] || [ -e "$G/fail-$m-$arm" ]; } && return 0
  q 6 0 "trainer smoke $m arm $arm (2 users x 512 reviews, scratch copy)" -- bash -c "cd $RT && $ENVS $PY -X utf8 $S/exact_run.py smoke --model $m --arm $arm" >> "$G/smoke-$m-$arm.out" 2>&1
  rc=$?
  [ "$DRYRUN" = 1 ] && return 0
  stopped && return 1
  if [ "$rc" = 0 ]; then
    touch "$G/smoke-$m-$arm-ok"; log "smoke $m $arm: $(grep '"smoke"' "$G/smoke-$m-$arm.out" | tail -1 | cut -c1-220 | tr -d '\r')"
    return 0
  fi
  echo "smoke exit $rc" > "$G/fail-$m-$arm"
  log "smoke $m $arm FAILED (exit $rc; see gpu/smoke-$m-$arm.out): $(grep -E 'Error|error' "$G/smoke-$m-$arm.out" | tail -1 | cut -c1-220 | tr -d '\r')"
  return 0
}
summary() { "$PY" -X utf8 -c "
import json, sys
sys.path.insert(0, sys.argv[1])
import exact_run as e
r = json.load(open(e.case(sys.argv[2], sys.argv[3]) / 'result.json'))
rps = r.get('reviews_per_second')
print(f\"status {r.get('status')}, {r.get('updates', 0):,} updates, {r.get('review_presentations', 0):,} reviews, \"
      + (f\"{r.get('training_seconds', 0):.1f} s, {rps:,.0f} reviews/s, \" if rps else '(stopped after the target snapshot) ')
      + f\"peak allocated {r.get('peak_allocated_mib') or 0:,.0f} MiB\")" "$S" "$1" "$2" | tr -d '\r'; }
train() {  # train MODEL ARM: one run (skipped when done; a cut run is moved aside and restarted)
  local m=$1 arm=$2 st rc cpu crc i minutes
  minutes=$(minutes_of $m $arm)
  [ -e "$G/fail-$m-$arm" ] && { log "$m-$arm skipped (marked failed: $(cat "$G/fail-$m-$arm" | tr -d '\r'))"; return 0; }
  if [ "$DRYRUN" = 1 ]; then
    q "$minutes" 1 "train $m arm $arm" -- bash -c "cd $RT && $ENVS $PY -X utf8 $S/exact_run.py run --model $m --arm $arm"; return 0
  fi
  st=$(ER state --model $m --arm $arm)
  [ "$st" = done ] && { log "$m-$arm already done; skipped"; return 0; }
  if [ "$st" = partial ]; then
    log "$m-$arm has a cut run; moved aside: $(ER aside --model $m --arm $arm 2>&1 | tail -1)"
    [ "$(ER state --model $m --arm $arm)" = none ] || die "could not move the cut run of $m-$arm aside (a trainer alive?)"
  fi
  ER prepare --model $m --arm $arm > /dev/null || die "prepare $m-$arm failed"
  for i in $(seq 1 10); do   # R01 replicate rule: system CPU <= 10% before a timing run (at most 10 minutes)
    cpu=$("$PY" -X utf8 "$WAITPY" cpu); crc=$?; cpu=${cpu//$'\r'/}   # no pipe: $? is python's exit status
    [ "$crc" = 0 ] && break
    [ "$i" = 10 ] && log "system CPU still ${cpu}% after 10 minutes; $m-$arm starts anyway (noted)"
    sleep 55
  done
  q "$minutes" 1 "train $m arm $arm ($( [ $arm = N ] && echo F22 || echo exact ), system CPU ${cpu}% before)" -- \
    bash -c "cd $RT && $ENVS $PY -X utf8 $S/exact_run.py run --model $m --arm $arm" >> "$G/train-$m-$arm.out" 2>&1
  rc=$?
  stopped && [ "$(ER state --model $m --arm $arm)" != done ] && die "STOP file present ($m-$arm not finished)"
  if [ "$(ER state --model $m --arm $arm)" = done ]; then
    log "$m-$arm complete: $(summary $m $arm)"
  else
    echo "run exit $rc" > "$G/fail-$m-$arm"
    log "$m-$arm FAILED (exit $rc; see gpu/train-$m-$arm.out): $(grep -E 'Error|error' "$G/train-$m-$arm.out" | tail -1 | cut -c1-200 | tr -d '\r')"
  fi
  ( cd "$S" && "$PY" -X utf8 exact_check.py report > "$G/report.out" 2>&1 )
  grep -E "^SPEED0094 $m:" "$G/report.out" | tr -d '\r' | while read -r line; do log "$line"; done
  return 0
}

log "launcher start (pid $$, DRYRUN=$DRYRUN, budget $BUDGET_TOTAL GPU min, $(used_minutes) used)"
[ -z "$(git -C "$RT" status --porcelain rwkv scripts expertium)" ] || die "run tree $RT has source edits"
[ "$(git -C "$RT" rev-parse --short=8 HEAD | tr -d '\r')" = "$RT_COMMIT" ] || die "run tree $RT HEAD is not $RT_COMMIT"
[ "$DRYRUN" = 1 ] || [ -z "$(git -C "$S" status --porcelain -- exact_run.py exact_check.py launch-speed0094-gpu.sh design.md)" ] || die "speed-0094 files have uncommitted edits"
( cd "$S" && "$PY" -X utf8 exact_check.py selftest >> "$LOG" 2>&1 ) || die "comparator selftest failed (selftest-speed0094.json)"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RT_COMMIT, comparator selftest ok"
for ma in big-N tiny-N small-C small-N tiny-C; do
  ER prepare --model ${ma%-*} --arm ${ma#*-} > /dev/null || die "prepare $ma failed"
done
for ma in big-N tiny-N small-C small-N; do smoke ${ma%-*} ${ma#*-} || die "smoke step $ma (STOP file or budget)"; done
for ma in big-N tiny-N small-C small-N; do train ${ma%-*} ${ma#*-}; done
# optional: same-session Tiny exact arm (speed reference only; the exactness reference is the recorded run)
if [ "$DRYRUN" = 1 ] || [ "$(ER state --model tiny --arm C)" = done ] || [ $(( $(used_minutes) + $(minutes_of tiny C) )) -le "$EXTRA_LIMIT" ]; then
  smoke tiny C || die "smoke step tiny-C"
  [ -e "$G/fail-tiny-C" ] || train tiny C
else
  log "optional Tiny exact arm not run: $(used_minutes) GPU minutes used, limit $EXTRA_LIMIT for it"
fi
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && "$PY" -X utf8 exact_check.py report > "$G/report.out" 2>&1 ); rc=$?
  log "report exit $rc (0 = every F22 run present, 2 = some missing): $S/speed0094-result.md"
  grep -E "^SPEED0094 (big|tiny|small):" "$G/report.out" | tr -d '\r' | while read -r line; do log "final: $line"; done
  log "GPU minutes used: $(used_minutes) of $BUDGET_TOTAL"
  [ "$rc" = 0 ] || die "some F22 runs are missing or failed (see the lines above and gpu/fail-*)"
fi
log "SPEED0094 DONE"
