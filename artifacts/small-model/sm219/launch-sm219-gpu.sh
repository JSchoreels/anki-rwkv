#!/usr/bin/env bash
# Tiny recall-weighted export prep (SM219): SM214's procedure (= D-1208-02 / D-1210-03) for the SM217 recall-weighted
#   Tiny pair picked by the main session 12-12 (seed 2026): two-head sm217tth = SM217 seed b of arm thk2 (sm209tth +
#   extra pass, K 0.2, curve weight 2) replacing sm209tth, and Instant-Only sm217tio = SM217 seed b of arm tk0 (sm204tio +
#   extra pass, K 0) replacing sm204tio. This file is wt/sm214's launch-sm214-gpu.sh (= SM200LO's heads launcher, recipe
#   and rules unchanged; the A and B sections are copied verbatim) with only: the trees (run tree wt/sm219-run; launcher,
#   logs, ensemble scripts: wt/sm219), the models (two keys), the output tags (SM117_RUN=sm219, SM125_TAG=sm219-recal),
#   no wait for another job (the queue serializes tickets), the ensemble training-user scoring as a GPU ticket (the GPU
#   is idle; SM214 ran it on the CPU while waiting for SM213), the member re-check tickets (part M), the budget, and the
#   verdict (sm219_verdict.py, design.md "Pass criteria") before the last line.
#   R. GPU smoke: the run tree's scorer reproduces SM217's committed REF rows of thk2b / tk0b on 3 users (1.5e-6);
#   W. ensemble weight fit: 100 training users (SM160's), both new models, T24, dump (GPU), then ens_report.py fit (CPU),
#      before any 732 ensemble row;
#   A. per model: smoke -> head training -> grade-unchanged check (bitwise) -> time scoring on the 732 set -> decide;
#   B. per model: SM120 scoring -> per-review dump -> CPU recalibration (background, 1 thread) -> report;
#   M. the trunks written back by the head training (head folder master.pth), scored with SM217's scorer flags: both at
#      732 T24 with the per-review dump (ensemble data), the two-head also at 732 REF and on the decisive users at REF
#      (the curve gate C1, the reproduction M1);
#   E. ens_report.py report (E1-E3).
#   Every Python child runs with SM179_INPUTS=session PYTORCH_JIT=0. Scorers stay deterministic (no model training here:
#   the head training is sm117_head.py's own trainer, unchanged; F22 concerns the cool-down trainer only).
# Before every ticket: STOP file, quiet.json windows (sm135_block.py), GPU budget (used + expected <= BUDGET_TOTAL = 380
#   min, about 1.5x the plan of ~245: SM214's Tiny head steps ~81 per model + member re-check ~65 + weight-fit data ~8 +
#   smokes ~3). GPU cap 0.8 (0.92 only for retry passes on missing users, as SM117 to SM217).
# Log: artifacts/small-model/sm219/gpu/launch-sm219-gpu.log, last line "SM219 DONE" or "SM219 STOP" (cause on an earlier
#   "STOP:" line); the verdict line "[sm219-verdict] READY|NEAR|NOT READY ..." comes just before "SM219 DONE".
#   dry run  DRYRUN=1 bash C:/Users/jonat/workspace/wt/sm219/artifacts/small-model/sm219/launch-sm219-gpu.sh
#   launch   WMI hidden (HANDOFF.md); resume = the launch command again (finished steps are skipped)
#   stop     touch C:/Users/jonat/workspace/wt/sm219/artifacts/small-model/sm219/gpu/STOP
# Do not edit scripts/ expertium/ rwkv/ of wt/sm219-run, nor this launcher, sm219_gpu_check.py, sm219_verdict.py or ens/
#   while it runs (the launcher refuses uncommitted changes there). Masters read only (wt/sm217 work tree).
set -u
export PATH=/usr/bin:/mingw64/bin:$PATH
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
WT=C:/Users/jonat/workspace/wt/sm219-run          # run tree: code, head folders, gates, recalibration, SM120 rows
BT=C:/Users/jonat/workspace/wt/sm219              # branch sm219: launcher, logs, GPU check, ensemble scripts, verdict
SM=$WT/artifacts/small-model
S=$BT/artifacts/small-model/sm219
G=$S/gpu
W=$BT/work/sm219                                   # scratch (smoke folders), never committed
OUTH=$SM/sm219                                     # sm117_head.py OUT (SM117_RUN=sm219): gates, result, CPU proof
SIN=$SM/sm117          # SM117 inputs (plan, priors, baselines, user lists), read only
RT=sm219-recal         # recalibration outputs: $SM/sm219-recal/{gpu,rows,work}, sm219-recal-result.{md,json}
RS=$SM/$RT
HD120=$SM/sm120        # SM120 rows of the new keys land in sm120/gpu/sm120-<key>-rows.jsonl (as SM140 / SM200 / SM214)
BLOCK=$SM/sm135/sm135_block.py
CHECK125=$SM/sm125/check-cpu.json
ENS=$S/ens                                                     # ensemble scripts (committed)
ENSD=${ENS_DIR:-$BT/work/ens}                                  # ensemble data (dumps: dataset-derived, never committed)
TTH=C:/Users/jonat/workspace/wt/sm217/work/sm217-train/sm217-thk2b/master.pth
TTH_SHA=33f946e2c2b4982826d941223ca5706f7577de57f5550e8b11ffff780343c4d6
TIO=C:/Users/jonat/workspace/wt/sm217/work/sm217-train/sm217-tk0b/master.pth
TIO_SHA=fb453127053689ce4dce00df5c7fcb1ab14ea84f2848b1746377eebe8e2d8beb
ARCH=w64-c1-d2p1u1
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json                                # = origin/sm217 d58f58a0 users-decisive.json (765 users)
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
H="$PY -X utf8 $WT/scripts/sm117_head.py"
R="$PY -X utf8 $WT/scripts/sm125_recal.py"
F120="$PY -X utf8 $WT/scripts/sm120_fast.py"
SC=$WT/scripts/small_model_heldout.py
MODELS=${MODELS:-"sm217tth sm217tio"}
NAME="Tiny recall-weighted export prep (SM219)"
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-380}
mkdir -p "$G" "$W" "$ENSD/dump" "$RS/gpu" "$RS/rows" "$RS/work" "$HD120/gpu"
LOG=$G/launch-sm219-gpu.log
MINF=$G/gpu-minutes.jsonl
P=sm219
if [ "$DRYRUN" = 1 ]; then LOG=$G/launch-sm219-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; P=sm219-dryrun; : > "$LOG"; : > "$MINF"; fi
export DRYRUN SM179_INPUTS=session PYTORCH_JIT=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export SM125_TAG=$RT SM125_MODELS="$MODELS" SM125_TITLE="# Rolling recalibration for the SM217 recall-weighted Tiny pair (SM219, SM200 recipe): result"
export SM117_RUN=sm219 SM117_TITLE="# Answer-time heads for the SM217 recall-weighted Tiny pair (SM219, SM200 recipe): result"
unset HELDOUT_GPU_MEMORY_FRACTION SM11_GPU_MEMORY_FRACTION RWKV_DELETED_CARDS EXPERTIUM_END_TO_START SM11_INPUTS \
      SM189_WRITERS SM189_ZERO_GATE SM189_SOURCE HELDOUT_EXTRA_LABEL_DB   # cap 0.8 (the scripts' default)
log() { echo "[sm219 $(date '+%m-%d %H:%M:%S')] $*" >> "$LOG"; }
die() { log "STOP: $*"; log "SM219 STOP"; exit 1; }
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
  "$PY" "$QUEUE" run --owner sm219 --purpose "$NAME: $purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm219 artifacts/small-model/sm219/launch-sm219-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
count_users() { F="$1" "$PY" -X utf8 -c "
import json, os
from pathlib import Path
p = Path(os.environ['F'])
print(len({r['user_id'] for r in map(json.loads, open(p, encoding='utf-8')) if 'error' not in r}) if p.exists() else 0)" | tr -d '\r'; }
count_label() {  # count_label ROWS LABEL...: the smallest number of users with a finished row (benchmark or nonfinite) over the labels
  F="$1" "$PY" -X utf8 -c "
import json, os, sys
from pathlib import Path
p = Path(os.environ['F']); got = {}
if p.exists():
    for raw in open(p, 'rb'):
        try: r = json.loads(raw.decode('utf-8', errors='replace'))
        except ValueError: continue
        if 'benchmark' in r or ('nonfinite' in r and 'error' not in r): got.setdefault(r.get('label'), set()).add(r['user_id'])
print(min(len(got.get(l, ())) for l in sys.argv[1:]))" "${@:2}" | tr -d '\r'; }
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
head_dir() { echo "$SM/$P-$1-head"; }   # = scripts/sm120_fast.py HEAD_DIRS for SM219 (wt/sm219-run/artifacts/small-model/sm219-<key>-head)
SCORE_ENV="env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4"

# ---------------------------------------------------------------- preconditions
preconditions() {
  local f key
  "$PY" -X utf8 "$BLOCK" selftest >> "$LOG" 2>&1 || { log "STOP: block selftest failed"; return 1; }
  for f in "$SIN/plan.json" "$SIN/priors.json" "$SIN/time-baselines.jsonl" "$SIN/grade-users.json" "$SIN/smoke-users.json" \
           "$USERS732" "$USERSDEC" "$HD120/priors.json" "$CHECK125" "$OUTH/check-cpu-sm219.json" "$ENS/ens_report.py" \
           "$ENS/users-wfit.json" "$TTH" "$TIO" "$S/sm219_gpu_check.py" "$S/sm219_verdict.py"; do
    [ -f "$f" ] || { log "STOP: missing $f"; return 1; }
  done
  [ "$(sha256sum "$TTH" | cut -d' ' -f1)" = "$TTH_SHA" ] || { log "STOP: $TTH sha256 differs from $TTH_SHA"; return 1; }
  [ "$(sha256sum "$TIO" | cut -d' ' -f1)" = "$TIO_SHA" ] || { log "STOP: $TIO sha256 differs from $TIO_SHA"; return 1; }
  R2="$CHECK125" "$PY" -X utf8 -c "import json, os, sys; sys.exit(0 if json.load(open(os.environ['R2']))['pass'] else 1)" \
    || { log "STOP: the SM125 CPU check did not pass ($CHECK125)"; return 1; }
  local cp; cp=$(R2="$OUTH/check-cpu-sm219.json" M="$MODELS" "$PY" -X utf8 -c "import json, os; r = json.load(open(os.environ['R2'])); ok = r['passed'] and not r['partial'] and set(os.environ['M'].split()) <= set(r['models']); print('PASS' if ok else 'FAIL', len(r['checks']), 'checks,', r['seconds'], 's')" 2>&1 | tr -d '\r')
  [[ "$cp" == PASS* ]] || { log "STOP: the CPU proof check-cpu-sm219.json did not pass: $cp"; return 1; }
  log "CPU proof: $cp (check-cpu-sm219.json)"
  for key in $MODELS; do
    $H info --model "$key" > /dev/null 2>> "$LOG" || { log "STOP: $key master missing, sha256 differs or SM179_INPUTS wrong"; return 1; }
  done
  if [ "$DRYRUN" != 1 ] && [ -n "$(git -C "$WT" status --porcelain -- scripts expertium rwkv)" ]; then
    log "STOP: uncommitted changes in scripts/ expertium/ rwkv/ of the run tree $WT"; return 1; fi
  if [ "$DRYRUN" != 1 ] && [ -n "$(git -C "$BT" status --porcelain -- artifacts/small-model/sm219/launch-sm219-gpu.sh artifacts/small-model/sm219/sm219_gpu_check.py artifacts/small-model/sm219/sm219_verdict.py artifacts/small-model/sm219/ens artifacts/small-model/sm219/users-decisive.json)" ]; then
    log "STOP: uncommitted changes in the launcher, the GPU check, the verdict, the ensemble scripts or the user list ($BT)"; return 1; fi
  return 0
}

# ---------------------------------------------------------------- GPU smoke R (recorded rows reproduced)
smoke_rows() {
  [ -e "$G/smoke-rows-ok" ] && return 0
  q 12 "GPU smoke R: SM217's committed thk2b / tk0b REF rows of the frozen models reproduced on 3 users (session inputs, cap 0.8)" -- \
    bash -c "cd $WT && $PY -X utf8 $S/sm219_gpu_check.py $MODELS" >> "$G/smoke-rows.out" 2>&1 \
    || { log "STOP: GPU smoke R failed (see $G/smoke-rows.out, $G/check-gpu-sm219.json)"; return 1; }
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-rows-ok"; log "GPU smoke R: $(grep '^{' "$G/smoke-rows.out" | tr -d '\r' | tail -1 | cut -c1-400)"; }
}

# ---------------------------------------------------------------- W. ensemble weight fit (100 training users, before any 732 ensemble row)
wfit() {
  { [ -e "$ENSD/WFIT-DONE" ] && [ -s "$ENSD/wfit-T24.json" ]; } && { log "ensemble weight fit already done ($ENSD/wfit-T24.json)"; return 0; }
  local pass=0 r
  while [ "$DRYRUN" = 1 ] || [ "$(count_label "$ENSD/rows-wfit.jsonl" "thk2b/$T24@e2s-query" "tk0b/$T24@e2s-query")" -lt 100 ]; do
    pass=$((pass + 1)); [ $pass -gt 3 ] && break
    local cap=0.8; [ $pass -gt 1 ] && cap=0.92
    q 15 "ensemble weight-fit data: SM160's 100 training users, sm217tth + sm217tio (pinned masters), T24, per-review dump (pass $pass, cap $cap)" -- \
      bash -c "cd $WT && $SCORE_ENV HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool 1500 --users-file $ENS/users-wfit.json --model thk2b=expertium:$ARCH:$TTH --model tk0b=expertium:$ARCH:$TIO --only thk2b/$T24 --only tk0b/$T24 --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --dump $ENSD/dump/wfit --time-limit 5400 --out $ENSD/rows-wfit.jsonl" \
      >> "$G/wfit-score.out" 2>&1 || { log "STOP: weight-fit scoring ticket failed (see $G/wfit-score.out)"; return 1; }
    [ "$DRYRUN" = 1 ] && return 0
    log "weight-fit data pass $pass: $(count_label "$ENSD/rows-wfit.jsonl" "thk2b/$T24@e2s-query" "tk0b/$T24@e2s-query") of 100 users"
  done
  ENS_DIR="$ENSD" OMP_NUM_THREADS=2 "$PY" -X utf8 "$ENS/ens_report.py" fit > "$ENSD/fit.out" 2>&1; r=$?
  cp "$ENSD/fit.out" "$G/wfit-fit.out"
  [ "$r" = 0 ] && [ -s "$ENSD/wfit-T24.json" ] || { log "STOP: ensemble weight fit failed (exit $r, see $G/wfit-fit.out)"; return 1; }
  cp "$ENSD/wfit-T24.json" "$G/wfit-T24.json"; touch "$ENSD/WFIT-DONE"
  log "ensemble weight fit: $(grep '\[sm160\] w fit' "$ENSD/fit.out" | tr -d '\r' | tail -1)"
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

# ---------------------------------------------------------------- M. member re-check: the trunks written back by the head training
# Deviation after launch (12-12, see design.md): the decisive target is "every user SM217 scored for the label"
# (SM217's committed rows at $SM217REF: 761 of 765; the same 4 long users run out of GPU memory for every Tiny model),
# counted on matched users, instead of a hard 765. The 732 set keeps its 723.
SM217REF=d58f58a0
count_sm217() {  # count_sm217 SET ROWS LABEL...: "HAVE TARGET MISSING" over SM217's scored users of each label (matched users)
  F="$2" GREF="$SM217REF:artifacts/small-model/sm217/gpu/sm217-rows-$1.jsonl" "$PY" -X utf8 -c "
import json, os, subprocess, sys
from pathlib import Path
def users(lines):
    got = {}
    for raw in lines:
        try: r = json.loads(raw)
        except ValueError: continue
        if 'benchmark' in r and 'label' in r: got.setdefault(r['label'].split('@')[0], set()).add(r['user_id'])
    return got
p = Path(os.environ['F'])
fresh = users(open(p, 'rb').read().decode('utf-8', errors='replace').splitlines()) if p.exists() else {}
ref = users(subprocess.run(['git', '-C', sys.argv[1], 'show', os.environ['GREF']], capture_output=True, check=True).stdout.decode('utf-8').splitlines())
labs = [l.split('@')[0] for l in sys.argv[2:]]
have = min(len(fresh.get(l, set()) & ref.get(l, set())) for l in labs)
target = min(len(ref.get(l, ())) for l in labs)
missing = max(len(ref.get(l, set()) - fresh.get(l, set())) for l in labs)
print(have, target, missing if target > 0 else 1)" "$BT" "${@:3}" | tr -d '\r'; }
mscore() {  # mscore STEP SET MINUTES MODELARGS ONLYARGS DUMPARGS LABEL...: passes until every label has its target users
  local step=$1 set=$2 minutes=$3 margs=$4 oargs=$5 dargs=$6; shift 6
  local pool users rows target pass=0 cap
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm219-rows-decisive.jsonl; target=sm217;;
    732) pool=732; users=$USERS732; rows=$G/sm219-rows-732.jsonl; target=723;;
  esac
  [ -e "$G/m-ok-$step" ] && return 0
  mdone() {  # true when every label has its target users
    if [ "$target" = sm217 ]; then local c; c=$(count_sm217 "$set" "$rows" "$@"); [ -n "$c" ] && [ "${c##* }" = 0 ]
    else [ "$(count_label "$rows" "$@")" -ge "$target" ]; fi; }
  mcount() {  # "N of T users" for the log
    if [ "$target" = sm217 ]; then local have tgt miss; read -r have tgt miss <<< "$(count_sm217 "$set" "$rows" "$@")"
      echo "$have of $tgt users SM217 scored (matched; $(count_label "$rows" "$@") of the 765 listed)"
    else echo "$(count_label "$rows" "$@") of $target users"; fi; }
  while [ "$DRYRUN" = 1 ] || ! mdone "$@"; do
    pass=$((pass + 1)); [ $pass -gt 3 ] && { log "STOP: member re-check $step: $(mcount "$@") after 3 passes"; return 1; }
    cap=0.8; [ $pass -gt 1 ] && cap=0.92
    q "$minutes" "member re-check $step: head-training trunks on the $set set ($*), pass $pass, cap $cap" -- \
      bash -c "cd $WT && $SCORE_ENV HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users $margs $oargs --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES $dargs --time-limit 9000 --out $rows" \
      >> "$G/m-score.out" 2>&1 || { log "STOP: member re-check ticket $step failed (see $G/m-score.out)"; return 1; }
    [ "$DRYRUN" = 1 ] && return 0
    log "member re-check $step pass $pass: $(mcount "$@")"
  done
  touch "$G/m-ok-$step"
}
members() {
  local TTR TIR; TTR=$(head_dir sm217tth)/master.pth; TIR=$(head_dir sm217tio)/master.pth
  [ "$DRYRUN" = 1 ] || { [ -f "$TTR" ] && [ -f "$TIR" ]; } || { log "STOP: head-training trunks missing ($TTR, $TIR)"; return 1; }
  mscore t24 732 30 "--model thk2b=expertium:$ARCH:$TTR --model tk0b=expertium:$ARCH:$TIR" "--only thk2b/$T24 --only tk0b/$T24" \
    "--dump $ENSD/dump/e732" "thk2b/$T24@e2s-query" "tk0b/$T24@e2s-query" || return 1
  mscore ref732 732 18 "--model thk2b=expertium:$ARCH:$TTR" "--only thk2b/$REF" "" "thk2b/$REF@e2s-query" || return 1
  mscore decisive decisive 25 "--model thk2b=expertium:$ARCH:$TTR" "--only thk2b/$REF" "" "thk2b/$REF@e2s-query" || return 1
}

# ---------------------------------------------------------------- E. ensemble report (E1-E3)
ens_report() {
  [ -e "$G/ens-done" ] && return 0
  [ "$DRYRUN" = 1 ] && { log "DRYRUN: then ENS_DIR=$ENSD $PY $ENS/ens_report.py report"; return 0; }
  local r
  ENS_DIR="$ENSD" OMP_NUM_THREADS=2 "$PY" -X utf8 "$ENS/ens_report.py" report >> "$G/ens-report.out" 2>&1; r=$?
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
    for f in "$OUTH/$key-gate.json" "$G/$P-$key-rows.jsonl" "$HD120/gpu/sm120-$key-rows.jsonl" "$RS/gpu/dump-$key.jsonl" "$RS/rows/$RT-$key-recal.jsonl"; do
      [ -s "$f" ] || { log "STOP: expected output missing or empty: $f"; return 1; }
    done
    [ -e "$G/recal-ok-$key" ] || { log "STOP: expected output missing: $G/recal-ok-$key"; return 1; }
  done
  for f in "$OUTH/sm219-result.md" "$OUTH/sm219-result.json" "$RS/$RT-result.md" "$RS/$RT-result.json" "$G/ens-result.json" \
           "$G/sm219-rows-732.jsonl" "$G/sm219-rows-decisive.jsonl"; do
    [ -s "$f" ] || { log "STOP: expected output missing or empty: $f"; return 1; }
  done
  return 0
}
verdict() {  # the pre-registered verdict (design.md): READY / NEAR / NOT READY; the launcher ends DONE in every case
  [ "$DRYRUN" = 1 ] && { log "DRYRUN: then $PY $S/sm219_verdict.py"; return 0; }
  local out r
  out=$(cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 "$S/sm219_verdict.py" 2>&1); r=$?
  log "verdict exit $r (0 READY, 4 NEAR, 3 NOT READY, 2 inputs missing): $(echo "$out" | tr -d '\r' | tail -1 | cut -c1-700)"
  [ "$r" = 2 ] && return 1
  return 0
}

# ---------------------------------------------------------------- main
cd "$WT" || exit 1
log "launch (DRYRUN=$DRYRUN, pid $$, run tree $(git -C "$WT" log --oneline -1 | tr -d '\r' | cut -c1-80), branch $(git -C "$BT" log --oneline -1 | tr -d '\r' | cut -c1-80); models $MODELS; budget $BUDGET_TOTAL GPU min; GPU minutes so far $(used_minutes))"
rm -f "$W"/recal-*.rc
preconditions || die "preconditions"
wait_free 5 || die "STOP file"
rc=0
smoke_rows || rc=1
[ $rc -eq 0 ] && { wfit || rc=1; }
for key in $MODELS; do
  [ $rc -eq 0 ] || break
  model_steps "$key" && score_model "$key" && reports partial && score120 "$key" && smoke_dump "$key" && dump_model "$key" \
    && start_recal "$key" || rc=1
done
[ $rc -eq 0 ] && { members || rc=1; }
[ $rc -eq 0 ] && { ens_report || rc=1; }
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
verdict || die "verdict inputs missing"
log "GPU minutes used: $(used_minutes)"
[ "$DRYRUN" = 1 ] && { rm -rf "$SM"/sm219-dryrun-*-head; log "DRYRUN OK"; }
log "SM219 DONE"
