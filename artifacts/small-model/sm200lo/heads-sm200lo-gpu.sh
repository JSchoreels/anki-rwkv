#!/usr/bin/env bash
# export-instant-lo: the answer-time heads of the SM200 recipe re-fitted on the two labels-only Instant-Only models of the
#   next family (D-1206-01, D-1206-02): the six-layer Tiny Instant-Only with session inputs cooled down without the
#   teacher (SM204 arm I, fork key sm204tio) and the Small Instant-Only with session inputs cooled down without the teacher
#   (SM205, sm205sio). A head reads its frozen trunk's states, so each new trunk needs its own head and the SM200 go checks
#   again. This file is artifacts/small-model/sm200/launch-sm200-gpu.sh (design: artifacts/small-model/sm200/design.md,
#   unchanged recipe and rules) with only: the tree (wt/export-instant-lo), the models, the output tag (sm200lo, via
#   SM117_RUN / SM125_TAG), the waits (SM207, then factory_idle_check.py IDLE) and one extra GPU ticket: the 732-set check
#   of the Tiny instant-ensemble weight refit for the pair (sm197tth, sm204tio) (export-instant-lo/ens, SM160's protocol,
#   as rc-next-family/work/ens/launch-ens-gpu.sh did for the sm189tio pair).
#   A. per model: smoke -> head training -> grade-unchanged check (bitwise) -> scoring on the 732 set -> decide (gate);
#   B. SM120 scoring -> per-review dump -> CPU recalibration (background, 1 thread) -> report.
#   Every Python child runs with SM179_INPUTS=session PYTORCH_JIT=0.
# Name: deliberately not "launch-sm*" / "run-sm*" / "launch_*": scripts/factory_idle_check.py counts processes with those
#   names as BUSY, and this launcher waits for IDLE (a launcher matching them would wait for itself forever).
# Order: wait for the LAST line of SM207's launcher log to be "SM207 DONE" or "SM207 STOP" (polling 5 min), then for
#   factory_idle_check.py to print IDLE (polling 2 min); GPU smoke R (sm200lo_gpu_check.py: SM204 / SM205's committed REF
#   rows reproduced); per model (Tiny sm204tio, Small sm205sio) A and B; the ensemble 732 ticket; recalibrations; reports.
# Before every ticket: STOP file, quiet.json windows (sm135_block.py), GPU budget (used + expected <= BUDGET_TOTAL = 360
#   min; plan about 230: Tiny 86, Small 97 (SM200's minutes), ensemble 25-40). GPU cap 0.8 (0.92 only for retry passes).
# Log: artifacts/small-model/sm200lo/gpu/heads-sm200lo-gpu.log, last line "SM200LO DONE" or "SM200LO STOP".
#   dry run  DRYRUN=1 bash C:/Users/jonat/workspace/wt/export-instant-lo/artifacts/small-model/sm200lo/heads-sm200lo-gpu.sh
#   launch   WMI hidden (artifacts/small-model/export-instant-lo/HANDOFF.md); resume = the launch command again
#   stop     touch C:/Users/jonat/workspace/wt/export-instant-lo/artifacts/small-model/sm200lo/gpu/STOP
# Do not edit scripts/ expertium/ rwkv/ of wt/export-instant-lo while it runs. Masters read only (sm179-run, sm197).
set -u
export PATH=/usr/bin:/mingw64/bin:$PATH
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
WT=C:/Users/jonat/workspace/wt/export-instant-lo
SM=$WT/artifacts/small-model
S=$SM/sm200lo
G=$S/gpu
W=$S/work
SIN=$SM/sm117          # SM117 inputs (plan, priors, baselines, user lists), read only
RT=sm200lo-recal       # recalibration outputs: $SM/sm200lo-recal/{gpu,rows,work}, sm200lo-recal-result.{md,json}
RS=$SM/$RT
HD120=$SM/sm120        # SM120 rows of the new keys land in sm120/gpu/sm120-<key>-rows.jsonl (as SM140)
BLOCK=$SM/sm135/sm135_block.py
CHECK125=$SM/sm125/check-cpu.json
SM207LOG=C:/Users/jonat/workspace/wt/sm207/artifacts/small-model/sm207/gpu/launch-sm207-gpu.log
IDLECHECK=C:/Users/jonat/workspace/anki-rwkv/scripts/factory_idle_check.py
ENS=$SM/export-instant-lo/ens                                   # ensemble scripts (committed)
ENSD=${ENS_DIR:-C:/Users/jonat/workspace/rc-instant-lo/work/ens}  # ensemble data (dumps: dataset-derived, outside the repo)
TTH=C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-tth-ctl/master.pth
ILO=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm204-io-lo-p2/expertium/E89-F65e-F77a/master.pth
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
H="$PY -X utf8 $WT/scripts/sm117_head.py"
R="$PY -X utf8 $WT/scripts/sm125_recal.py"
F120="$PY -X utf8 $WT/scripts/sm120_fast.py"
SC=$WT/scripts/small_model_heldout.py
MODELS=${MODELS:-"sm204tio sm205sio"}
NAME="Answer-time heads for the labels-only Instant-Only models (SM200 recipe, export-instant-lo)"
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-360}
mkdir -p "$G" "$W" "$RS/gpu" "$RS/rows" "$RS/work" "$HD120/gpu"
LOG=$G/heads-sm200lo-gpu.log
MINF=$G/gpu-minutes.jsonl
P=sm200lo
if [ "$DRYRUN" = 1 ]; then LOG=$G/heads-sm200lo-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; P=sm200lo-dryrun; : > "$LOG"; : > "$MINF"; fi
export DRYRUN SM179_INPUTS=session PYTORCH_JIT=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export SM125_TAG=$RT SM125_MODELS="$MODELS" SM125_TITLE="# Rolling recalibration for the labels-only Instant-Only models (SM200 recipe): result"
export SM117_RUN=sm200lo SM117_TITLE="# Answer-time heads for the labels-only Instant-Only models (SM200 recipe): result"
unset HELDOUT_GPU_MEMORY_FRACTION SM11_GPU_MEMORY_FRACTION RWKV_DELETED_CARDS EXPERTIUM_END_TO_START SM11_INPUTS \
      SM189_WRITERS SM189_ZERO_GATE SM189_SOURCE HELDOUT_EXTRA_LABEL_DB   # cap 0.8 (the scripts' default)
log() { echo "[sm200lo $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
die() { log "STOP: $*"; log "SM200LO STOP"; exit 1; }
stopped() { [ -e "$G/STOP" ]; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
nap() { [ "$DRYRUN" = 1 ] || sleep "$1"; }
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
FREE=100000
wait_free() {  # wait_free MINUTES: until no quiet window is on or starts within MINUTES + 5 (sets FREE = minutes to the next one)
  local b
  while true; do
    stopped && { log "STOP file present"; return 1; }
    b=$(block)
    case "$b" in
      NOW*) [ "$DRYRUN" = 1 ] && { log "DRYRUN: inside a quiet window ($b)"; FREE=100000; return 0; }
            log "quiet window on ($b); waiting"; nap 300; continue;;
      NEXT*) FREE=${b#NEXT }
             [ "$FREE" -ge $(( $1 + 5 )) ] && return 0
             [ "$DRYRUN" = 1 ] && { log "DRYRUN: next quiet window in $FREE min"; FREE=100000; return 0; }
             log "next quiet window in $FREE min (< $1 + 5 min needed); waiting"; nap 300;;
      *) log "window check failed: $b"; nap 300;;
    esac
  done
}
BUDGET_HIT=0
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket (window, STOP and budget checked first); the command records its start
  local minutes=$1 purpose=$2 rc; shift 3
  wait_free "$minutes" || return 1
  if [ "$DRYRUN" != 1 ] && [ $(( $(used_minutes) + minutes )) -gt "$BUDGET_TOTAL" ]; then
    BUDGET_HIT=1; log "STOP: GPU budget: $(used_minutes) of $BUDGET_TOTAL minutes used, $minutes more expected for: $purpose"; return 1
  fi
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min; GPU minutes so far $(used_minutes))"
  "$PY" "$QUEUE" run --owner export-instant-lo --purpose "$NAME: $purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher export-instant-lo sm200lo/heads-sm200lo-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
count_users() { F="$1" "$PY" -X utf8 -c "
import json, os
from pathlib import Path
p = Path(os.environ['F'])
print(len({r['user_id'] for r in map(json.loads, open(p, encoding='utf-8')) if 'error' not in r}) if p.exists() else 0)" | tr -d '\r'; }
train_done() { [ -f "$1/head.pth" ] && [ -f "$1/master.pth" ] && J="$1/train.json" "$PY" -X utf8 -c "
import json, os, sys
sys.exit(0 if json.load(open(os.environ['J'])).get('status') == 'complete' else 1)" 2>/dev/null; }
budget() {  # budget KIND STEP -> expected minutes (fork = the Big models); SM117 / SM119 / SM138 / SM140 values
  case "$1:$2" in
    fork:smoke) echo 20;; *:smoke) echo 12;;
    fork:train) echo 170;; *:train) echo 90;;
    fork:grade) echo 15;; *:grade) echo 10;;
    fork:score) echo 45;; *:score) echo 30;;
    fork:f120) echo 40;; *:f120) echo 30;;
    fork:dump) echo 45;; *:dump) echo 30;;
    *:retry) echo 15;;
  esac
}
head_dir() { echo "$SM/$P-$1-head"; }

# ---------------------------------------------------------------- 0. waits (SM207 ended, then the factory idle)
sm207_ended() {  # the last non-empty line of SM207's launcher log is "SM207 DONE" or "SM207 STOP"
  [ -f "$SM207LOG" ] && grep -v '^[[:space:]]*$' "$SM207LOG" | tail -1 | tr -d '\r' | grep -qE 'SM207 (DONE|STOP)[[:space:]]*$'
}
wait_sm207() {
  [ -e "$G/sm207-ended" ] && return 0
  [ "$DRYRUN" = 1 ] && { log "DRYRUN: would wait for the last line of $SM207LOG to be SM207 DONE / STOP (now: $(tail -1 "$SM207LOG" 2>/dev/null | tr -d '\r' | cut -c1-120))"; return 0; }
  log "waiting for SM207 DONE / STOP as the last line of $SM207LOG (polling every 5 min)"
  while ! sm207_ended; do stopped && return 1; sleep 300; done
  log "SM207 ended: $(grep -v '^[[:space:]]*$' "$SM207LOG" | tail -1 | tr -d '\r')"
  date +%s > "$G/sm207-ended"
}
wait_idle() {  # factory_idle_check.py: IDLE (exit 4) = no queue ticket, GPU unloaded, no launcher / scorer alive, no window
  [ -e "$G/idle-seen" ] && return 0
  local v n=0
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: would wait for IDLE (now: $("$PY" -X utf8 "$IDLECHECK" 2>/dev/null | head -1 | tr -d '\r'))"; return 0; fi
  while true; do
    stopped && return 1
    v=$("$PY" -X utf8 "$IDLECHECK" 2>/dev/null | head -1 | tr -d '\r')
    [[ "$v" == IDLE* ]] && break
    [ $((n % 15)) = 0 ] && log "waiting for the factory to be idle (polling every 2 min): $v"
    n=$((n + 1)); sleep 120
  done
  log "factory idle: $v"; touch "$G/idle-seen"
}

# ---------------------------------------------------------------- preconditions
preconditions() {
  local f key
  "$PY" -X utf8 "$BLOCK" selftest >> "$LOG" 2>&1 || { log "STOP: block selftest failed"; return 1; }
  for f in "$SIN/plan.json" "$SIN/priors.json" "$SIN/time-baselines.jsonl" "$SIN/grade-users.json" "$SIN/smoke-users.json" \
           "$USERS732" "$HD120/priors.json" "$CHECK125" "$S/check-cpu-sm200lo.json" "$ENS/ens_report.py" "$TTH" "$ILO"; do
    [ -f "$f" ] || { log "STOP: missing $f"; return 1; }
  done
  R2="$CHECK125" "$PY" -X utf8 -c "import json, os, sys; sys.exit(0 if json.load(open(os.environ['R2']))['pass'] else 1)" \
    || { log "STOP: the SM125 CPU check did not pass ($CHECK125)"; return 1; }
  local cp; cp=$(R2="$S/check-cpu-sm200lo.json" M="$MODELS" "$PY" -X utf8 -c "import json, os; r = json.load(open(os.environ['R2'])); ok = r['passed'] and not r['partial'] and set(os.environ['M'].split()) <= set(r['models']); print('PASS' if ok else 'FAIL', len(r['checks']), 'checks,', r['seconds'], 's')" 2>&1 | tr -d '\r')
  [[ "$cp" == PASS* ]] || { log "STOP: the CPU proof check-cpu-sm200lo.json did not pass: $cp"; return 1; }
  log "CPU proof: $cp (check-cpu-sm200lo.json)"
  for key in $MODELS; do
    $H info --model "$key" > /dev/null 2>> "$LOG" || { log "STOP: $key master missing, sha256 differs or SM179_INPUTS wrong"; return 1; }
  done
  if [ "$DRYRUN" != 1 ] && [ -n "$(git -C "$WT" status --porcelain -- scripts expertium rwkv artifacts/small-model/sm200lo/heads-sm200lo-gpu.sh artifacts/small-model/sm200lo/sm200lo_gpu_check.py artifacts/small-model/export-instant-lo/ens)" ]; then
    log "STOP: uncommitted changes in scripts/ expertium/ rwkv/, the launcher, the GPU check or the ensemble scripts"; return 1; fi
  return 0
}

# ---------------------------------------------------------------- GPU smoke R (recorded rows reproduced, all six)
smoke_rows() {
  [ -e "$G/smoke-rows-ok" ] && return 0
  q 12 "GPU smoke R: the committed REF rows of the two frozen models (SM204 / SM205) reproduced on 3 users (session inputs, cap 0.8)" -- \
    bash -c "cd $WT && $PY -X utf8 $S/sm200lo_gpu_check.py $MODELS" >> "$G/smoke-rows.out" 2>&1 \
    || { log "STOP: GPU smoke R failed (see $G/smoke-rows.out, $G/check-gpu-sm200lo.json)"; return 1; }
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-rows-ok"; log "GPU smoke R: $(tail -1 "$G/smoke-rows.out" | tr -d '\r' | cut -c1-400)"; }
}

# ---------------------------------------------------------------- A. head per model (SM138's steps, unchanged)
model_steps() {  # smoke -> head training -> grade check (each once)
  local key=$1
  eval "$($H info --model "$key" | tr -d '\r')"
  local TR SMK; TR=$(head_dir "$key"); SMK=$W/smoke-$P-$key
  if [ ! -e "$G/smoke-ok-$P-$key" ]; then
    rm -rf "$SMK-train" "$SMK-time.jsonl" "$SMK-time.hist" "$SMK-grade-rows.jsonl" "$SMK-grade-dump"
    echo '{"users": [2388, 4676]}' > "$W/smoke-grade-users.json"
    q "$(budget "$KIND" smoke)" "$MNAME: smoke (head training on 4 users: 3 small + the longest cut at 400k, peak GPU memory; time scoring of 3 users; grade check of 2 users)" -- \
      bash -c "$H train --model $key --out $SMK-train --max-users 3 --smoke-longest --buffer-rows 20000 --batch 1024 --log-every 5 \
        && $H score --model $key --head-dir $SMK-train --users-file $SIN/smoke-users.json --out $SMK-time.jsonl \
        && $PY -X utf8 $SC --pool 732 --users-file $W/smoke-grade-users.json --model $key-rel=$SPEC --only $key-rel/w8+s8 --inputs e2s-query --time-limit 2400 --split-existing --deleted-cards neighbour --dump $SMK-grade-dump --out $SMK-grade-rows.jsonl \
        && $PY -X utf8 $SC --pool 732 --users-file $W/smoke-grade-users.json --model $key-trunk=$SPECPFX$SMK-train/master.pth --only $key-trunk/w8+s8 --inputs e2s-query --time-limit 2400 --split-existing --deleted-cards neighbour --dump $SMK-grade-dump --out $SMK-grade-rows.jsonl" \
      >> "$G/check-$key.out" 2>&1 || { log "STOP: $key smoke failed (see $G/check-$key.out)"; return 1; }
    if [ "$DRYRUN" != 1 ]; then
      local gline sk first
      gline=$($H gradecompare --model "$key" --rows "$SMK-grade-rows.jsonl" --dump "$SMK-grade-dump" --rel-tag "$key-rel" --new-tag "$key-trunk" \
        --users-file "$W/smoke-grade-users.json" --out "$G/smoke-grade-check-$key.json" 2>&1 | tr -d '\r' | tail -1)
      [[ "$gline" == *"bitwise True"* ]] || { log "STOP: $key smoke grade check not bitwise equal: $gline"; return 1; }
      first=$(grep '\[sm117-train\] step 1:' "$G/check-$key.out" | tr -d '\r' | tail -1)
      [ -n "$first" ] || { log "STOP: $key smoke printed no [sm117-train] step 1 line"; return 1; }
      train_done "$SMK-train" || { log "STOP: $key smoke head training did not complete"; return 1; }
      sk=$(R2="$SMK-train/train.json" "$PY" -X utf8 -c "import json, os; t = json.load(open(os.environ['R2'])); print(len(t['skipped']), t['peak_gpu_gib'], t['seconds_this_run'], t['skipped'][:1])" | tr -d '\r')
      if [ "${sk%% *}" != 0 ]; then
        if [ "$KIND" = fork ]; then log "WARNING: $key smoke skipped users (the training records skips; reported): $sk"
        else log "STOP: $key smoke head training skipped users (OOM or preparation): $sk"; return 1; fi
      fi
      log "$key smoke head training: skipped / peak GiB / seconds: $sk"
      [ "$(count_users "$SMK-time.jsonl")" = 3 ] || { log "STOP: $key time-scorer smoke did not score 3 users"; return 1; }
      touch "$G/smoke-ok-$P-$key"; log "$key smoke: $first; $gline"
    fi
  fi
  if ! train_done "$TR"; then
    q "$(budget "$KIND" train)" "$MNAME: head training (1,991 users, first 400k reviews each, show-time + session inputs, same-day reviews included, head + explicit-only ablation)" -- \
      $H train --model "$key" --out "$TR" --buffer-rows "$BUFFER" >> "$G/train-$key.out" 2>&1 \
      || { log "STOP: $key head training ticket failed (see $G/train-$key.out; a relaunch resumes from $TR/resume.pt)"; return 1; }
    if [ "$DRYRUN" != 1 ]; then
      train_done "$TR" || { log "STOP: $key head training did not complete (relaunch resumes from $TR/resume.pt)"; return 1; }
      log "$key head training: $(grep '\[sm117-train\] complete' "$G/train-$key.out" | tr -d '\r' | tail -1 | cut -c1-300)"
    fi
  fi
  if [ ! -e "$G/grade-ok-$P-$key" ] && [ ! -e "$G/grade-done-$P-$key" ]; then
    # two separate scorer processes (each model first in its process), as SM117 / SM119 / SM138
    q "$(budget "$KIND" grade)" "$MNAME: grade check (the release vs the trunk after head training, 5 users, show-time scorer rows and dumps bitwise)" -- \
      bash -c "$PY -X utf8 $SC --pool 732 --users-file $SIN/grade-users.json --model $key-rel=$SPEC --only $key-rel/w8+s8 --inputs e2s-query --time-limit 2400 --split-existing --deleted-cards neighbour --dump $G/grade-dump-$key --out $G/grade-rows-$key.jsonl && $PY -X utf8 $SC --pool 732 --users-file $SIN/grade-users.json --model $key-trunk=$SPECPFX$TR/master.pth --only $key-trunk/w8+s8 --inputs e2s-query --time-limit 2400 --split-existing --deleted-cards neighbour --dump $G/grade-dump-$key --out $G/grade-rows-$key.jsonl" \
      >> "$G/grade-$key.out" 2>&1 || { log "STOP: $key grade check ticket failed (see $G/grade-$key.out)"; return 1; }
    if [ "$DRYRUN" != 1 ]; then
      local line
      line=$($H gradecompare --model "$key" --rows "$G/grade-rows-$key.jsonl" --dump "$G/grade-dump-$key" --rel-tag "$key-rel" \
        --new-tag "$key-trunk" --users-file "$SIN/grade-users.json" --out "$G/grade-check-$key.json" 2>&1 | tr -d '\r' | tail -1)
      log "$line"; touch "$G/grade-done-$P-$key"
      [[ "$line" == *"bitwise True"* ]] && touch "$G/grade-ok-$P-$key" || log "$key grade check: NOT bitwise equal (the gate reports fail-grade)"
    fi
  fi
  return 0
}

score_model() {  # SM117 time scoring: pass 1 at cap 0.8, pass 2 (missing users only) at 0.92; then decide (CPU)
  local key=$1
  eval "$($H info --model "$key" | tr -d '\r')"
  local TR OUT; TR=$(head_dir "$key"); OUT=$G/$P-$key-rows.jsonl
  if [ "$DRYRUN" = 1 ] || [ "$(count_users "$OUT")" -lt 723 ]; then
    q "$(budget "$KIND" score)" "scoring $MNAME: answer time and P(recall within S seconds) on the 732 set (723 users, pass 1, cap 0.8)" -- \
      $H score --model "$key" --head-dir "$TR" --out "$OUT" >> "$G/score-$key.out" 2>&1 \
      || { log "STOP: $key scoring ticket failed (see $G/score-$key.out)"; return 1; }
  fi
  if [ "$DRYRUN" = 1 ] || [ "$(count_users "$OUT")" -lt 723 ]; then
    q "$(budget "$KIND" retry)" "scoring $MNAME: answer time and P(recall within S seconds) on the 732 set (missing users, pass 2, cap 0.92)" -- \
      env HELDOUT_GPU_MEMORY_FRACTION=0.92 $H score --model "$key" --head-dir "$TR" --out "$OUT" >> "$G/score-$key.out" 2>&1 \
      || { log "STOP: $key scoring pass 2 failed (see $G/score-$key.out)"; return 1; }
  fi
  [ "$DRYRUN" = 1 ] && { log "DRYRUN: then $H decide --model $key ..."; return 0; }
  local got out r; got=$(count_users "$OUT")
  log "$key scored users: $got of 723"
  [ "$got" -ge 700 ] || { log "STOP: $key scoring has only $got of 723 users after 2 passes (see $G/score-$key.out)"; return 1; }
  out=$(OMP_NUM_THREADS=2 $H decide --model "$key" --rows "$OUT" --grade-check "$G/grade-check-$key.json" --train-json "$TR/train.json" 2>&1); r=$?
  log "decide $key exit $r (0 pass, 3 gate fail): $(echo "$out" | tr -d '\r' | tail -1 | cut -c1-400)"
  return 0
}

# ---------------------------------------------------------------- B. rolling recalibration (SM140's steps, unchanged)
score120() {  # SM120's scoring step (the baselines + the dump check) for a model SM120 never scored
  local key=$1 OUTR=$HD120/gpu/sm120-$1-rows.jsonl got
  eval "$($H info --model "$key" | tr -d '\r')"
  if [ "$DRYRUN" = 1 ] || [ "$(count_users "$OUTR")" -lt 723 ]; then
    q "$(budget "$KIND" f120)" "SM120 scoring of $MNAME: P(Good or Easy), P(Easy), P(set and answered within S s) on the 732 set (723 users, pass 1, cap 0.8; the baselines of the recalibration)" -- \
      $F120 score --model "$key" --head-dir "$(head_dir "$key")" --out "$OUTR" >> "$G/score120-$key.out" 2>&1 \
      || { log "STOP: $key SM120 scoring ticket failed (see $G/score120-$key.out)"; return 1; }
  fi
  if [ "$DRYRUN" = 1 ] || [ "$(count_users "$OUTR")" -lt 723 ]; then
    q "$(budget "$KIND" retry)" "SM120 scoring of $MNAME (missing users, pass 2, cap 0.92)" -- \
      env HELDOUT_GPU_MEMORY_FRACTION=0.92 $F120 score --model "$key" --head-dir "$(head_dir "$key")" --out "$OUTR" >> "$G/score120-$key.out" 2>&1 \
      || { log "STOP: $key SM120 scoring pass 2 failed (see $G/score120-$key.out)"; return 1; }
  fi
  if [ "$DRYRUN" != 1 ]; then
    got=$(count_users "$OUTR"); log "$key SM120 sums scored users: $got of 723"
    [ "$got" -ge 700 ] || { log "STOP: $key SM120 scoring has only $got of 723 users after 2 passes"; return 1; }
  fi
  return 0
}
smoke_dump() {  # once, first model: 3 users (2388, 1952, 3922), dump sums equal the SM120 sums within 1e-5 (SM140's smoke)
  local key=$1 si=$W/smoke-dump-$1.jsonl
  [ -f "$G/smoke-dump-ok" ] && return 0
  rm -f "$si"; echo '{"users": [2388, 1952, 3922]}' > "$W/smoke-dump-users.json"
  q 12 "GPU smoke: dump of $key on 3 users vs its SM120 sums (cap 0.8)" -- \
    $R dump --model "$key" --head-dir "$(head_dir "$key")" --users-file "$W/smoke-dump-users.json" \
    --out-dir "$W/smoke-dump-$key" --index "$si" >> "$G/smoke-dump.out" 2>&1 || { log "STOP: dump smoke ticket failed (see $G/smoke-dump.out)"; return 1; }
  [ "$DRYRUN" = 1 ] && return 0
  ( cd "$WT" && K="$key" SI="$si" "$PY" -X utf8 -c "
import json, os, sys
sys.path.insert(0, '.')
from scripts.sm125_recal import sm120_rows, dump_matches_sm120
old = sm120_rows(os.environ['K'])
res = [dump_matches_sm120(json.loads(l), old[json.loads(l)['user_id']], tol=1e-5) for l in open(os.environ['SI'])]
print('smoke', res)
sys.exit(0 if len(res) == 3 and all(ok for ok, _ in res) else 1)" >> "$G/smoke-dump.out" 2>&1 ) || { log "STOP: dump smoke sums differ from SM120 (see $G/smoke-dump.out)"; return 1; }
  touch "$G/smoke-dump-ok"; log "dump smoke passed: $(tail -1 "$G/smoke-dump.out" | tr -d '\r' | cut -c1-200)"
}
dump_model() {  # pass 1 at cap 0.8, pass 2 (missing users only) at 0.92
  local key=$1 IX=$RS/gpu/dump-$1.jsonl got
  eval "$($H info --model "$key" | tr -d '\r')"
  if [ "$DRYRUN" = 1 ] || [ "$(count_users "$IX")" -lt 723 ]; then
    q "$(budget "$KIND" dump)" "per-review dump of $MNAME on the 732 set (723 users, pass 1, cap 0.8)" -- \
      $R dump --model "$key" --head-dir "$(head_dir "$key")" >> "$G/dump-$key.out" 2>&1 \
      || { log "STOP: $key dump ticket failed (see $G/dump-$key.out)"; return 1; }
  fi
  if [ "$DRYRUN" = 1 ] || [ "$(count_users "$IX")" -lt 723 ]; then
    q "$(budget "$KIND" retry)" "per-review dump of $MNAME on the 732 set (missing users, pass 2, cap 0.92)" -- \
      env HELDOUT_GPU_MEMORY_FRACTION=0.92 $R dump --model "$key" --head-dir "$(head_dir "$key")" >> "$G/dump-$key.out" 2>&1 \
      || { log "STOP: $key dump pass 2 failed (see $G/dump-$key.out)"; return 1; }
  fi
  if [ "$DRYRUN" != 1 ]; then
    got=$(count_users "$IX")
    log "$key dumped users: $got of 723 ($(du -sh "$RS/work/dump-$key" 2>/dev/null | cut -f1))"
    [ "$got" -ge 700 ] || { log "STOP: $key dump has only $got of 723 users after 2 passes"; return 1; }
  fi
  return 0
}
BG=""
recal_proc() {  # recal_proc KEY UNTIL: exit code in work/recal-KEY.rc, marker gpu/recal-ok-KEY on success
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $R recal --model "$1" --until "$2" >> "$G/recal-$1.out" 2>&1
  local rc=$?; echo "$rc" > "$W/recal-$1.rc"; [ "$rc" = 0 ] && touch "$G/recal-ok-$1"; return 0
}
start_recal() {  # background CPU recalibration right after the dump (1 thread, < 6 GB RAM), stopped 5 min before the next window
  local key=$1 b free until
  [ -f "$G/recal-ok-$key" ] && return 0
  [ "$DRYRUN" = 1 ] && { log "DRYRUN: background CPU recalibration of $key"; return 0; }
  b=$(block)
  case "$b" in NEXT*) free=${b#NEXT };; *) log "$key recalibration deferred (inside a window)"; return 0;; esac
  [ "$free" -lt 25 ] && { log "$key recalibration deferred ($free min to the next window)"; return 0; }
  until=$(( $(date +%s) + (free - 5) * 60 ))
  log "background CPU recalibration of $key (until $(date -d @$until '+%m-%d %H:%M'))"
  recal_proc "$key" "$until" &
  BG="$BG $!"
}
recal_all() {  # the pending models in parallel (1 process each, 1 thread), stopped 5 min before every window, resumed after it
  local rounds=0 key pending rc pids until
  while true; do
    stopped && return 1
    pending=""
    for key in $MODELS; do [ -f "$G/recal-ok-$key" ] || pending="$pending $key"; done
    [ -z "$pending" ] && return 0
    wait_free 20 || return 1
    [ "$DRYRUN" = 1 ] && { log "DRYRUN: CPU recalibration of$pending"; return 0; }
    until=$(( $(date +%s) + (FREE - 5) * 60 ))
    log "CPU recalibration of$pending (until $(date -d @$until '+%m-%d %H:%M'))"
    pids=""
    for key in $pending; do recal_proc "$key" "$until" & pids="$pids $!"; done
    wait $pids
    for key in $pending; do
      rc=$(cat "$W/recal-$key.rc" 2>/dev/null | tr -d '\r' || echo 1)
      case "$rc" in
        0) log "$key recalibrated: $(tail -1 "$G/recal-$key.out" | tr -d '\r' | cut -c1-160)";;
        3) log "$key recalibration paused before the window";;
        *) log "STOP: $key recalibration failed (exit $rc, see $G/recal-$key.out)"; return 1;;
      esac
    done
    rounds=$((rounds + 1)); [ "$rounds" -gt 20 ] && { log "STOP: recalibration did not finish in 20 rounds"; return 1; }
  done
}

# ---------------------------------------------------------------- C. Tiny instant ensemble, 732-set check (SM160 protocol)
ens_have() { F="$ENSD/rows-732.jsonl" "$PY" -X utf8 -c "
import json, os
from pathlib import Path
p = Path(os.environ['F']); got = {}
if p.exists():
    for raw in open(p, 'rb'):
        try: r = json.loads(raw.decode('utf-8', errors='replace'))
        except ValueError: continue
        if 'benchmark' in r or ('nonfinite' in r and 'error' not in r): got.setdefault(r.get('label'), set()).add(r['user_id'])
print(min(len(got.get(l, ())) for l in ('tth-ctl/w8+lr2.16.4q8x8@e2s-query', 'io-lo/w8+lr2.16.4q8x8@e2s-query')))" | tr -d '\r'; }
ens_732() {  # the weight was fitted on the 100 training users on the CPU before any 732 row (ens/run_wfit_cpu.sh)
  [ -e "$G/ens-done" ] && return 0
  { [ -e "$ENSD/WFIT-DONE" ] && [ -s "$ENSD/wfit-T24.json" ]; } || { log "STOP: no ensemble weight fit ($ENSD/WFIT-DONE, wfit-T24.json; run ens/run_wfit_cpu.sh)"; return 1; }
  local pass=0 r
  while [ "$DRYRUN" = 1 ] || [ "$(ens_have)" -lt 723 ]; do
    pass=$((pass + 1)); [ $pass -gt 4 ] && { log "STOP: ensemble 732 rows: $(ens_have) of 723 users after 4 passes"; return 1; }
    q 40 "Tiny instant ensemble (sm197tth + sm204tio): 732 set, 2 Tiny models, T24, per-review dump (pass $pass, cap 0.8)" -- \
      bash -c "cd $WT && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=0.8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -X utf8 $SC --pool 732 --users-file $USERS732 --model tth-ctl=expertium:w64-c1-d2p1u1:$TTH --model io-lo=expertium:w64-c1-d2p1u1:$ILO --only tth-ctl/w8+lr2.16.4q8x8 --only io-lo/w8+lr2.16.4q8x8 --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000 --dump $ENSD/dump/e732 --time-limit 5400 --out $ENSD/rows-732.jsonl" \
      >> "$G/ens-score.out" 2>&1 || { log "STOP: ensemble 732 ticket failed (see $G/ens-score.out)"; return 1; }
    [ "$DRYRUN" = 1 ] && return 0
    log "ensemble 732 pass $pass: $(ens_have) of 723 users"
  done
  ENS_DIR="$ENSD" "$PY" -X utf8 "$ENS/ens_report.py" report >> "$G/ens-report.out" 2>&1; r=$?
  log "ensemble report exit $r (0 valid, 3 not valid): $(tail -1 "$G/ens-report.out" | tr -d '\r' | cut -c1-400)"
  cp "$ENSD/ens-result.json" "$G/ens-result.json" 2>/dev/null
  touch "$G/ens-done"; return 0
}

reports() {  # head report (all gate files) and, when every recalibration is done, the recalibration report
  [ "$DRYRUN" = 1 ] && { log "DRYRUN: then $H report; $R report"; return 0; }
  local out r
  out=$($H report 2>&1); r=$?; log "head report exit $r: $(echo "$out" | tr -d '\r' | tail -1 | cut -c1-400)"
  if [ "$1" = final ]; then
    out=$($R report 2>&1); r=$?; log "recalibration report exit $r: $(echo "$out" | tr -d '\r' | tail -1 | cut -c1-400)"
    [ "$r" = 0 ] || return 1
  fi
  return 0
}
final_check() {
  local f key
  for key in $MODELS; do
    for f in "$S/$key-gate.json" "$HD120/gpu/sm120-$key-rows.jsonl" "$RS/gpu/dump-$key.jsonl" "$RS/rows/$RT-$key-recal.jsonl"; do
      [ -s "$f" ] || { log "STOP: expected output missing or empty: $f"; return 1; }
    done
    [ -e "$G/recal-ok-$key" ] || { log "STOP: expected output missing: $G/recal-ok-$key"; return 1; }
  done
  for f in "$S/sm200lo-result.md" "$S/sm200lo-result.json" "$RS/$RT-result.md" "$RS/$RT-result.json" "$G/ens-result.json"; do
    [ -s "$f" ] || { log "STOP: expected output missing or empty: $f"; return 1; }
  done
  return 0
}

# ---------------------------------------------------------------- main
cd "$WT" || exit 1
log "launch (DRYRUN=$DRYRUN, pid $$, $(git -C "$WT" log --oneline -1 | tr -d '\r' | cut -c1-100); models $MODELS; budget $BUDGET_TOTAL GPU min; GPU minutes so far $(used_minutes))"
rm -f "$W"/recal-*.rc
wait_sm207 || die "STOP file while waiting for SM207"
wait_idle || die "STOP file while waiting for the factory to be idle"
wait_free 5 || die "STOP file"
preconditions || die "preconditions"
rc=0
smoke_rows || rc=1
for key in $MODELS; do
  [ $rc -eq 0 ] || break
  model_steps "$key" && score_model "$key" && reports partial && score120 "$key" && smoke_dump "$key" && dump_model "$key" \
    && start_recal "$key" || rc=1
done
[ $rc -eq 0 ] && { ens_732 || rc=1; }
if [ -n "$BG" ]; then
  log "waiting for the background recalibrations"; wait $BG
  for key in $MODELS; do
    [ -f "$W/recal-$key.rc" ] || continue
    case "$(cat "$W/recal-$key.rc" | tr -d '\r')" in
      0) log "$key recalibrated: $(tail -1 "$G/recal-$key.out" | tr -d '\r' | cut -c1-160)";;
      3) log "$key recalibration paused before the window";;
      *) log "STOP: $key background recalibration failed (see $G/recal-$key.out)"; rc=1;;
    esac
  done
fi
if [ $rc -ne 0 ]; then
  [ "$BUDGET_HIT" = 1 ] && reports partial
  log "GPU minutes used: $(used_minutes)"
  die "ended with exit $rc (see the STOP line above)"
fi
recal_all || die "recalibration"
wait_free 20 || die "STOP file"
reports final || die "report"
[ "$DRYRUN" = 1 ] || final_check || die "final check"
log "GPU minutes used: $(used_minutes)"
[ "$DRYRUN" = 1 ] && { rm -rf "$SM"/sm200lo-dryrun-*-head; log "DRYRUN OK"; }
log "SM200LO DONE"
