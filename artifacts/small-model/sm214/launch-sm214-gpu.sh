#!/usr/bin/env bash
# Tiny export prep (SM214): the answer-time head (SM200 recipe) re-fitted on the curve-weighted extra-pass Tiny two-head
#   that replaces sm197tth in the next family (SM209 arm X2 seed a = fork key sm209tth; D-1209-03, D-1210-01), its
#   SM200 go checks (gate, recalibration), and the Tiny instant-ensemble weight refit for the new pair (sm209tth,
#   sm204tio) as D-1208-02 did for (sm197tth, sm204tio). This file is export-instant-lo's
#   artifacts/small-model/sm200lo/heads-sm200lo-gpu.sh (= SM200's launch-sm200-gpu.sh, recipe and rules unchanged) with
#   only: the trees (code + head outputs: run tree wt/sm214-run; launcher, logs, ensemble scripts: wt/sm214), the model
#   (one key), the output tag (sm214 via SM117_RUN, sm214-recal via SM125_TAG), the wait (SM213, no factory-idle wait:
#   the queue serializes tickets), the CPU weight fit started here in the background, the budget, and the CPU verdict
#   (sm214_verdict.py, design.md "Pass criteria") before the last line.
#   A. smoke -> head training -> grade-unchanged check (bitwise) -> scoring on the 732 set -> decide (gate);
#   B. SM120 scoring -> per-review dump -> CPU recalibration (background, 1 thread) -> report;
#   C. Tiny instant ensemble: CPU weight fit on SM160's 100 training users (background, started at launch), then the
#      732-set GPU ticket (2 Tiny models x 723 users, T24, dump) and ens_report.py report (SM160 go rule).
#   Every Python child runs with SM179_INPUTS=session PYTORCH_JIT=0. Scorers stay deterministic (no training here: the
#   head training is sm117_head.py's own trainer, unchanged; F22 concerns the cool-down trainer only).
# Order: start the CPU weight fit (ens/run_wfit_cpu.sh, unless WFIT-DONE); wait for the LAST line of SM213's launcher log
#   to be "SM213 DONE" or "SM213 STOP" (polling 5 min); GPU smoke R (sm214_gpu_check.py: SM209's committed x2 REF rows
#   reproduced on 3 users); A and B for sm209tth; C; recalibration; reports; final check; verdict.
# Before every ticket: STOP file, quiet.json windows (sm135_block.py), GPU budget (used + expected <= BUDGET_TOTAL = 160
#   min, about 1.5x the plan of ~105: SM200LO's Tiny minutes 79 + ensemble 25 + smokes 1). GPU cap 0.8 (0.92 only for
#   retry passes on missing users, as SM117 to SM200LO).
# Log: artifacts/small-model/sm214/gpu/launch-sm214-gpu.log, last line "SM214 DONE" or "SM214 STOP" (cause on an earlier
#   "STOP:" line); the verdict line "[sm214-verdict] READY|NEAR|NOT READY ..." comes just before "SM214 DONE".
#   dry run  DRYRUN=1 bash C:/Users/jonat/workspace/wt/sm214/artifacts/small-model/sm214/launch-sm214-gpu.sh
#   launch   WMI hidden (HANDOFF.md); resume = the launch command again (finished steps are skipped)
#   stop     touch C:/Users/jonat/workspace/wt/sm214/artifacts/small-model/sm214/gpu/STOP
# Do not edit scripts/ expertium/ rwkv/ of wt/sm214-run, nor this launcher, sm214_gpu_check.py, sm214_verdict.py or ens/
#   while it runs (the launcher refuses uncommitted changes there). Masters read only (wt/sm209 work, wt/sm179-run).
set -u
export PATH=/usr/bin:/mingw64/bin:$PATH
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
WT=C:/Users/jonat/workspace/wt/sm214-run          # run tree: code, head folders, gates, recalibration, SM120 rows
BT=C:/Users/jonat/workspace/wt/sm214              # branch sm214: launcher, logs, GPU check, ensemble scripts, verdict
SM=$WT/artifacts/small-model
S=$BT/artifacts/small-model/sm214
G=$S/gpu
W=$BT/work/sm214                                   # scratch (smoke folders), never committed
OUTH=$SM/sm214                                     # sm117_head.py OUT (SM117_RUN=sm214): gates, result, CPU proof
SIN=$SM/sm117          # SM117 inputs (plan, priors, baselines, user lists), read only
RT=sm214-recal         # recalibration outputs: $SM/sm214-recal/{gpu,rows,work}, sm214-recal-result.{md,json}
RS=$SM/$RT
HD120=$SM/sm120        # SM120 rows of the new key land in sm120/gpu/sm120-<key>-rows.jsonl (as SM140 / SM200)
BLOCK=$SM/sm135/sm135_block.py
CHECK125=$SM/sm125/check-cpu.json
SM213LOG=C:/Users/jonat/workspace/wt/big-app-curve/artifacts/small-model/sm213/gpu/launch-sm213-gpu.log
ENS=$S/ens                                                     # ensemble scripts (committed)
ENSD=${ENS_DIR:-$BT/work/ens}                                  # ensemble data (dumps: dataset-derived, never committed)
TTH=C:/Users/jonat/workspace/wt/sm209/work/sm209-train/sm209-x2/master.pth
TTH_SHA=ec767ed658ed2a50ea134c85e36481c08291452569309e80e3f2985411f2bc33
ILO=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model/sm204-io-lo-p2/expertium/E89-F65e-F77a/master.pth
ILO_SHA=2e2d8b16d2c2b60b478714d0bbeb78dca5556c916bec90adb8a4d7da6b8ce080
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
H="$PY -X utf8 $WT/scripts/sm117_head.py"
R="$PY -X utf8 $WT/scripts/sm125_recal.py"
F120="$PY -X utf8 $WT/scripts/sm120_fast.py"
SC=$WT/scripts/small_model_heldout.py
MODELS=${MODELS:-"sm209tth"}
NAME="Tiny export prep (SM214)"
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-160}
mkdir -p "$G" "$W" "$ENSD" "$RS/gpu" "$RS/rows" "$RS/work" "$HD120/gpu"
LOG=$G/launch-sm214-gpu.log
MINF=$G/gpu-minutes.jsonl
P=sm214
if [ "$DRYRUN" = 1 ]; then LOG=$G/launch-sm214-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; P=sm214-dryrun; : > "$LOG"; : > "$MINF"; fi
export DRYRUN SM179_INPUTS=session PYTORCH_JIT=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export SM125_TAG=$RT SM125_MODELS="$MODELS" SM125_TITLE="# Rolling recalibration for the SM209 arm X2 Tiny two-head (SM214, SM200 recipe): result"
export SM117_RUN=sm214 SM117_TITLE="# Answer-time head for the SM209 arm X2 Tiny two-head (SM214, SM200 recipe): result"
unset HELDOUT_GPU_MEMORY_FRACTION SM11_GPU_MEMORY_FRACTION RWKV_DELETED_CARDS EXPERTIUM_END_TO_START SM11_INPUTS \
      SM189_WRITERS SM189_ZERO_GATE SM189_SOURCE HELDOUT_EXTRA_LABEL_DB   # cap 0.8 (the scripts' default)
log() { echo "[sm214 $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
die() { log "STOP: $*"; log "SM214 STOP"; exit 1; }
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
  "$PY" "$QUEUE" run --owner sm214 --purpose "$NAME: $purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm214 artifacts/small-model/sm214/launch-sm214-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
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
budget() {  # budget KIND STEP -> expected minutes (fork = the Big models); SM117 / SM119 / SM138 / SM140 / SM200 values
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
head_dir() { echo "$SM/$P-$1-head"; }   # = scripts/sm120_fast.py HEAD_DIRS for SM214 (wt/sm214-run/artifacts/small-model/sm214-<key>-head)

# ---------------------------------------------------------------- C0. the CPU weight fit (background, started at launch)
WFIT_PID=""
start_wfit() {
  { [ -e "$ENSD/WFIT-DONE" ] && [ -s "$ENSD/wfit-T24.json" ]; } && { log "ensemble weight fit already done ($ENSD/wfit-T24.json)"; return 0; }
  [ "$DRYRUN" = 1 ] && { log "DRYRUN: would start the CPU weight fit: bash $ENS/run_wfit_cpu.sh (data $ENSD)"; return 0; }
  log "CPU weight fit started in the background: bash $ENS/run_wfit_cpu.sh (100 training users, 2 Tiny models, T24, 3 x 3 threads; data $ENSD)"
  ENS_DIR="$ENSD" bash "$ENS/run_wfit_cpu.sh" > "$G/wfit-cpu.out" 2>&1 &
  WFIT_PID=$!
}
wait_wfit() {
  [ "$DRYRUN" = 1 ] && return 0
  if [ -n "$WFIT_PID" ]; then log "waiting for the CPU weight fit (pid $WFIT_PID)"; wait "$WFIT_PID"; WFIT_PID=""; fi
  { [ -e "$ENSD/WFIT-DONE" ] && [ -s "$ENSD/wfit-T24.json" ]; } || { log "STOP: no ensemble weight fit ($ENSD/WFIT-DONE, wfit-T24.json; see $ENSD/fit.out, wfit-*.out)"; return 1; }
  cp "$ENSD/wfit-T24.json" "$G/wfit-T24.json"; cp "$ENSD/fit.out" "$G/wfit-fit.out"
  log "ensemble weight fit: $(grep '\[sm160\] w fit' "$ENSD/fit.out" | tr -d '\r' | tail -1)"
}

# ---------------------------------------------------------------- 0. wait (SM213 ended)
sm213_ended() {  # the last non-empty line of SM213's launcher log is "SM213 DONE" or "SM213 STOP"
  [ -f "$SM213LOG" ] && grep -v '^[[:space:]]*$' "$SM213LOG" | tail -1 | tr -d '\r' | grep -qE 'SM213 (DONE|STOP)[[:space:]]*$'
}
wait_sm213() {
  [ -e "$G/sm213-ended" ] && return 0
  [ "$DRYRUN" = 1 ] && { log "DRYRUN: would wait for the last line of $SM213LOG to be SM213 DONE / STOP (now: $(tail -1 "$SM213LOG" 2>/dev/null | tr -d '\r' | cut -c1-120))"; return 0; }
  log "waiting for SM213 DONE / STOP as the last line of $SM213LOG (polling every 5 min)"
  while ! sm213_ended; do stopped && return 1; sleep 300; done
  log "SM213 ended: $(grep -v '^[[:space:]]*$' "$SM213LOG" | tail -1 | tr -d '\r')"
  date +%s > "$G/sm213-ended"
}

# ---------------------------------------------------------------- preconditions
preconditions() {
  local f key
  "$PY" -X utf8 "$BLOCK" selftest >> "$LOG" 2>&1 || { log "STOP: block selftest failed"; return 1; }
  for f in "$SIN/plan.json" "$SIN/priors.json" "$SIN/time-baselines.jsonl" "$SIN/grade-users.json" "$SIN/smoke-users.json" \
           "$USERS732" "$HD120/priors.json" "$CHECK125" "$OUTH/check-cpu-sm214.json" "$ENS/ens_report.py" "$TTH" "$ILO" \
           "$S/sm214_gpu_check.py" "$S/sm214_verdict.py"; do
    [ -f "$f" ] || { log "STOP: missing $f"; return 1; }
  done
  [ "$(sha256sum "$TTH" | cut -d' ' -f1)" = "$TTH_SHA" ] || { log "STOP: $TTH sha256 differs from $TTH_SHA"; return 1; }
  [ "$(sha256sum "$ILO" | cut -d' ' -f1)" = "$ILO_SHA" ] || { log "STOP: $ILO sha256 differs from $ILO_SHA"; return 1; }
  R2="$CHECK125" "$PY" -X utf8 -c "import json, os, sys; sys.exit(0 if json.load(open(os.environ['R2']))['pass'] else 1)" \
    || { log "STOP: the SM125 CPU check did not pass ($CHECK125)"; return 1; }
  local cp; cp=$(R2="$OUTH/check-cpu-sm214.json" M="$MODELS" "$PY" -X utf8 -c "import json, os; r = json.load(open(os.environ['R2'])); ok = r['passed'] and not r['partial'] and set(os.environ['M'].split()) <= set(r['models']); print('PASS' if ok else 'FAIL', len(r['checks']), 'checks,', r['seconds'], 's')" 2>&1 | tr -d '\r')
  [[ "$cp" == PASS* ]] || { log "STOP: the CPU proof check-cpu-sm214.json did not pass: $cp"; return 1; }
  log "CPU proof: $cp (check-cpu-sm214.json)"
  for key in $MODELS; do
    $H info --model "$key" > /dev/null 2>> "$LOG" || { log "STOP: $key master missing, sha256 differs or SM179_INPUTS wrong"; return 1; }
  done
  if [ "$DRYRUN" != 1 ] && [ -n "$(git -C "$WT" status --porcelain -- scripts expertium rwkv)" ]; then
    log "STOP: uncommitted changes in scripts/ expertium/ rwkv/ of the run tree $WT"; return 1; fi
  if [ "$DRYRUN" != 1 ] && [ -n "$(git -C "$BT" status --porcelain -- artifacts/small-model/sm214/launch-sm214-gpu.sh artifacts/small-model/sm214/sm214_gpu_check.py artifacts/small-model/sm214/sm214_verdict.py artifacts/small-model/sm214/ens)" ]; then
    log "STOP: uncommitted changes in the launcher, the GPU check, the verdict or the ensemble scripts ($BT)"; return 1; fi
  return 0
}

# ---------------------------------------------------------------- GPU smoke R (recorded rows reproduced)
smoke_rows() {
  [ -e "$G/smoke-rows-ok" ] && return 0
  q 12 "GPU smoke R: SM209's committed x2 REF rows of the frozen model reproduced on 3 users (session inputs, cap 0.8)" -- \
    bash -c "cd $WT && $PY -X utf8 $S/sm214_gpu_check.py $MODELS" >> "$G/smoke-rows.out" 2>&1 \
    || { log "STOP: GPU smoke R failed (see $G/smoke-rows.out, $G/check-gpu-sm214.json)"; return 1; }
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
    # two separate scorer processes (each model first in its process), as SM117 / SM119 / SM138 / SM200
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
recal_all() {  # the pending models (1 process each, 1 thread), stopped 5 min before every window, resumed after it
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
print(min(len(got.get(l, ())) for l in ('x2/w8+lr2.16.4q8x8@e2s-query', 'io-lo/w8+lr2.16.4q8x8@e2s-query')))" | tr -d '\r'; }
ens_732() {  # the weight was fitted on the 100 training users on the CPU before any 732 row (ens/run_wfit_cpu.sh)
  [ -e "$G/ens-done" ] && return 0
  wait_wfit || return 1
  local pass=0 r
  while [ "$DRYRUN" = 1 ] || [ "$(ens_have)" -lt 723 ]; do
    pass=$((pass + 1)); [ $pass -gt 4 ] && { log "STOP: ensemble 732 rows: $(ens_have) of 723 users after 4 passes"; return 1; }
    q 40 "Tiny instant ensemble (sm209tth + sm204tio): 732 set, 2 Tiny models, T24, per-review dump (pass $pass, cap 0.8)" -- \
      bash -c "cd $WT && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=0.8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -X utf8 $SC --pool 732 --users-file $USERS732 --model x2=expertium:w64-c1-d2p1u1:$TTH --model io-lo=expertium:w64-c1-d2p1u1:$ILO --only x2/w8+lr2.16.4q8x8 --only io-lo/w8+lr2.16.4q8x8 --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000 --dump $ENSD/dump/e732 --time-limit 5400 --out $ENSD/rows-732.jsonl" \
      >> "$G/ens-score.out" 2>&1 || { log "STOP: ensemble 732 ticket failed (see $G/ens-score.out)"; return 1; }
    [ "$DRYRUN" = 1 ] && return 0
    log "ensemble 732 pass $pass: $(ens_have) of 723 users"
  done
  ENS_DIR="$ENSD" "$PY" -X utf8 "$ENS/ens_report.py" report >> "$G/ens-report.out" 2>&1; r=$?
  log "ensemble report exit $r (0 valid, 3 not valid): $(tail -1 "$G/ens-report.out" | tr -d '\r' | cut -c1-500)"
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
    for f in "$OUTH/$key-gate.json" "$HD120/gpu/sm120-$key-rows.jsonl" "$RS/gpu/dump-$key.jsonl" "$RS/rows/$RT-$key-recal.jsonl"; do
      [ -s "$f" ] || { log "STOP: expected output missing or empty: $f"; return 1; }
    done
    [ -e "$G/recal-ok-$key" ] || { log "STOP: expected output missing: $G/recal-ok-$key"; return 1; }
  done
  for f in "$OUTH/sm214-result.md" "$OUTH/sm214-result.json" "$RS/$RT-result.md" "$RS/$RT-result.json" "$G/ens-result.json"; do
    [ -s "$f" ] || { log "STOP: expected output missing or empty: $f"; return 1; }
  done
  return 0
}
verdict() {  # the pre-registered verdict (design.md): READY / NEAR / NOT READY; the launcher ends DONE in every case
  [ "$DRYRUN" = 1 ] && { log "DRYRUN: then $PY $S/sm214_verdict.py"; return 0; }
  local out r
  out=$(cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 "$S/sm214_verdict.py" 2>&1); r=$?
  log "verdict exit $r (0 READY, 4 NEAR, 3 NOT READY, 2 inputs missing): $(echo "$out" | tr -d '\r' | tail -1 | cut -c1-600)"
  [ "$r" = 2 ] && return 1
  return 0
}

# ---------------------------------------------------------------- main
cd "$WT" || exit 1
log "launch (DRYRUN=$DRYRUN, pid $$, run tree $(git -C "$WT" log --oneline -1 | tr -d '\r' | cut -c1-80), branch $(git -C "$BT" log --oneline -1 | tr -d '\r' | cut -c1-80); models $MODELS; budget $BUDGET_TOTAL GPU min; GPU minutes so far $(used_minutes))"
rm -f "$W"/recal-*.rc
preconditions || die "preconditions"
start_wfit
wait_sm213 || die "STOP file while waiting for SM213"
wait_free 5 || die "STOP file"
preconditions || die "preconditions (after the wait)"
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
if [ -n "$WFIT_PID" ]; then wait "$WFIT_PID"; fi
if [ $rc -ne 0 ]; then
  [ "$BUDGET_HIT" = 1 ] && reports partial
  log "GPU minutes used: $(used_minutes)"
  die "ended with exit $rc (see the STOP line above)"
fi
recal_all || die "recalibration"
wait_free 20 || die "STOP file"
reports final || die "report"
[ "$DRYRUN" = 1 ] || final_check || die "final check"
verdict || die "verdict inputs missing"
log "GPU minutes used: $(used_minutes)"
[ "$DRYRUN" = 1 ] && { rm -rf "$SM"/sm214-dryrun-*-head; log "DRYRUN OK"; }
log "SM214 DONE"
