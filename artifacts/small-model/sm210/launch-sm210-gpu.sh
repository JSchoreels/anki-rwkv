#!/usr/bin/env bash
# A Small two-head with the session-aware teacher, then the curve-weighted extra pass (SM210): every GPU step, then the
# CPU read-out (design.md). One detached launcher; every GPU step is one scripts/r01_queue.py ticket (owner sm210, claim
# gpu, cap 0.8; scorer retry passes at 0.92 for memory only), purpose prefix "Small session-teacher + curve-weighted
# extra pass (SM210): ". SM207's cool-down functions (arm T's recipe on SM185's Small folders) and SM209's extra-pass and
# scoring functions.
# Order: prepare + pair check, trainer smoke, GPU smoke, G1 (SM195 th-ctl's first 1,000 users rerun), cool-down pass 1,
# pass 2, the extra pass at curve weight 2 (arm X2), its three rule scorings, the read-out.
#
#   DRYRUN=1 bash launch-sm210-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm210-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm210/artifacts/small-model/sm210/gpu/STOP  (a running cool-down pass
#         snapshots at the next user boundary and exits; a running extra pass or scoring finishes its ticket; no new
#         ticket starts; running this launcher again resumes: cool-down passes from their last snapshot, finished steps
#         and scored users are kept, an unfinished extra pass restarts from scratch)
# Log patterns: done "SM210 DONE", stopped or failed "SM210 STOP" (cause on an earlier line starting "STOP:");
# "G1 control reproduction: bitwise|near|fail"; "SM210 cool-down done" after pass 2.
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL (840 = 14 GPU hours), else STOP.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window; a
# running cool-down pass is snapshot-stopped 2 minutes before a window and resumed after it.
# Do not edit scripts/ expertium/ rwkv/ of wt/sm179-run or wt/sm195-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R1=C:/Users/jonat/workspace/wt/sm179-run          # cool-down run tree (SM185's / SM207's, unchanged)
R1_COMMIT=cd220759
R2=C:/Users/jonat/workspace/wt/sm195-run          # extra pass + scorer run tree (SM195's / SM197's / SM209's)
R2_COMMIT=7b7a86c7
S=C:/Users/jonat/workspace/wt/sm210/artifacts/small-model/sm210
G=$S/gpu
TR=C:/Users/jonat/workspace/wt/sm210/work/sm210-train
RS=$R1/artifacts/small-model
RUN=$S/sm210_run.py
PREP=$S/sm210_prepare.py
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
WRAP=$S/sm210_train.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
SMALL=w64
REF=w8+s8hx8
F6=w8+lr2.16.4q6x8
EDGES=0,1,3,5,9,16,32,128,300,1000
T187=$RS/sm187-big-ses/expertium/big-showtime/master.pth
T187_SHA=88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e
BASE_SM185=$RS/sm185-th-ses-p2/expertium/$TRACK/master.pth
BASE_SM185_SHA=9504350c0baba2e72ce837c85ec5e979f71e429c134a9462cd70a2c97be0f656
STH=C:/Users/jonat/workspace/wt/sm195/work/sm195-train/sm195-th-ctl/master.pth
STH_SHA=73eebab2a72a4e862798f2091416ad850513f5381d9b6cac27446ec18dc7557f
MAXREV=40960                    # SM195 th-ctl's review cap per user
G1_USERS=1000
LOG=$G/launch-sm210-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Small session-teacher + curve-weighted extra pass (SM210): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-840}   # hard cap in GPU minutes (expected about 800)
MIN_PASS=${MIN_PASS:-360}           # one cool-down pass: SM185's took 337-339 min
mkdir -p "$G" "$TR"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm210-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm210 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM210 STOP"; exit 1; }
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
  "$PY" "$QUEUE" run --owner sm210 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm210/launch-sm210-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
cool() {  # cool FOLDER MINUTES: one cool-down pass in wt/sm179-run (resumes from a snapshot) until complete; snapshot stop on STOP / a quiet window (SM207's)
  local f=$1 minutes=$2 pid b why sent
  while ! done_in "$f"; do
    stopped && { log "STOP file present"; return 1; }
    wait_free 30 || return 1
    budget_ok "$minutes" || return 1
    if [ "$DRYRUN" = 1 ]; then log "DRYRUN cool-down pass $f in $R1 (~$minutes min)"
      echo "    cmd: env SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 $PY -X utf8 $RUN run --out $RS/$f" >> "$LOG"; return 0; fi
    log "train: $f in $R1 (session inputs, expected ~$minutes min)"
    ( cd "$R1" && "$PY" "$QUEUE" run --owner sm210 --purpose "${P}train $f" --claim gpu --expected-minutes "$minutes" \
      --launched-by "detached launcher sm210/launch-sm210-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0-$f" \
      env -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u RWKV_NO_JIT SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 "$PY" -X utf8 "$RUN" run --out "$RS/$f" ) >> "$G/train-$f.out" 2>&1 &
    pid=$!
    sent=0
    while kill -0 "$pid" 2>/dev/null; do
      b=$(block); why=""
      stopped && why="STOP file"
      { [[ "$b" == NOW* ]] || { [[ "$b" == NEXT* ]] && [ "${b#NEXT }" -le 2 ]; }; } && why="quiet window ($b)"
      if [ -n "$why" ] && [ $sent = 0 ]; then
        log "snapshot stop of $f ($why)"; ( cd "$R1" && env SM179_INPUTS=session SM179_CODE=$R1 "$PY" -X utf8 "$RUN" stop --out "$RS/$f" > /dev/null 2>&1 ); sent=1
      fi
      sleep 30
    done
    wait "$pid"; local rc=$?; note_minutes "train $f" "$G/.t0-$f"; log "exit $rc: train $f"
    done_in "$f" && break
    [ $sent = 0 ] && { log "STOP: $f ended without completing and without a stop request (see $G/train-$f.out)"; return 1; }
  done
  [ "$DRYRUN" = 1 ] || log "$f complete: $("$PY" -X utf8 -c "import json; r=json.load(open(r'$RS/$f/expertium/$TRACK/result.json')); d=(r.get('expertium_catch_up') or {}).get('distillation') or {}; print(f\"{r.get('review_presentations',0):,} reviews, {r.get('training_seconds',0)/60:.1f} min, {r.get('reviews_per_second',0):,.0f} reviews/s, peak allocated {r.get('peak_allocated_mib',0):,.0f} MiB, update offset end {r.get('update_offset_end')}, teacher sha256 {str(d.get('teacher_sha256'))[:12]}, replay {d.get('replay')}\")" | tr -d '\r')"
  return 0
}
pass1() {  # pass1 ARM: prepare p1 (once), pair check, train
  local a=$1
  if [ "$DRYRUN" != 1 ] && [ ! -f "$RS/sm210-$a-p1/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p1 --arm $a >> "$LOG" 2>&1 || { log "STOP: pass-1 prepare of sm210-$a failed"; return 1; }
  fi
  [ "$DRYRUN" = 1 ] || "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed (sm210-$a-p1)"; return 1; }
  cool "sm210-$a-p1" $MIN_PASS
}
pass2() {  # pass2 ARM: prepare p2 from the finished p1 (once), pair check, train
  local a=$1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: $PREP p2 --arm $a; pair"; cool "sm210-$a-p2" $MIN_PASS; return 0; fi
  if [ ! -f "$RS/sm210-$a-p2/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p2 --arm $a >> "$LOG" 2>&1 || { log "STOP: pass-2 prepare of sm210-$a failed"; return 1; }
  fi
  "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed after the pass-2 prepare of sm210-$a"; return 1; }
  cool "sm210-$a-p2" $MIN_PASS
}
trainer_smoke() {  # trainer_smoke FOLDER: expertium_decay smoke (2 users x 512 reviews, scratch copy), once
  local f=$1
  [ -e "$G/smoke-trainer-$f-ok" ] && return 0
  q 8 "trainer smoke of $f (2 users x 512 reviews, scratch copy)" -- bash -c "cd $R1 && env -u RWKV_NO_JIT SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 $PY -X utf8 $RUN smoke --out $RS/$f" >> "$G/smoke.out" 2>&1 \
    || { log "STOP: trainer smoke of $f failed (see $G/smoke.out)"; return 1; }
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-trainer-$f-ok"; log "trainer smoke $f: $(grep '"smoke"' "$G/smoke.out" | tail -1 | cut -c1-240 | tr -d '\r')"; }
}
prep1() {  # prep1 ARM: the pass-1 folder (once) and the pair check, before the trainer smoke
  [ "$DRYRUN" = 1 ] && return 0
  if [ ! -f "$RS/sm210-$1-p1/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p1 --arm $1 >> "$LOG" 2>&1 || { log "STOP: pass-1 prepare of sm210-$1 failed"; return 1; }
  fi
  "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed (sm210-$1-p1)"; return 1; }
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
extra() {  # extra NAME BASE WEIGHT: SM195 th-ctl's extra pass (SM197's sth: seed 2025, w64, --source user_id:2, max
           # 40,960 reviews) through the wrapper at curve weight WEIGHT; one ticket, no snapshots: a failed or stopped run restarts
  local name=$1 base=$2 w=$3
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  [ "$DRYRUN" = 1 ] || [ -s "$base" ] || { log "STOP: missing base $base"; return 1; }
  rm -rf "$TR/$name"
  [ "$DRYRUN" = 1 ] || : > "$G/train-$name.out"
  q 80 "train $name (extra pass: SM195 th-ctl's / SM197 sth's recipe, loss both, curve weight $w, session inputs, 5,000 gate users, max $MAXREV reviews, seed 2025)" -- \
    bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $WRAP --curve-weight $w --arch $SMALL --loss both --source user_id:2 --arm ctl --base $base --out $TR/$name --max-reviews $MAXREV --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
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
score() {  # score SET TAG PTH LABEL MINUTES: SM195's / SM197's scoring (one model per ticket; retry passes for memory)
  local set=$1 tag=$2 pth=$3 label=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm210-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm210-rows-732.jsonl; target=723;;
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
    cap=0.92; minutes=5   # retry passes score only the users left (SM195-SM209: 0.5-0.7 min each)
  done
  return 0
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm210.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
for t in "$R1 $R1_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ -z "$(git -C "$S" status --porcelain -- sm210_run.py sm210_prepare.py sm210_updates.py sm210_train.py sm210_check.py sm210_gpu_check.py sm210_report.py launch-sm210-gpu.sh users-decisive.json design.md)" ] || die "sm210 files have uncommitted edits"
[ "$(sha256sum "$T187" | cut -c1-64)" = "$T187_SHA" ] || die "Big with session inputs (SM187) changed"
[ "$(sha256sum "$BASE_SM185" | cut -c1-64)" = "$BASE_SM185_SHA" ] || die "Small two-head with session inputs (SM185) changed"
[ "$(sha256sum "$STH" | cut -c1-64)" = "$STH_SHA" ] || die "the next-family Small two-head (SM195 th-ctl) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. the pass-1 folder, the trainer smoke, the GPU smoke (curve-weighted extra pass memory; committed rows reproduced)
prep1 th-t187 || die "prepare sm210-th-t187-p1"
trainer_smoke sm210-th-t187-p1 || die "trainer smoke sm210-th-t187-p1"
if [ ! -e "$G/smoke-ok" ]; then
  q 15 "GPU smoke (curve weight 2 extra pass on the longest gate user; committed rows of SM195 th-ctl and SM185 reproduced)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm210_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm210.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
# 2. G1: SM195 th-ctl (the rule control) rerun on its first 1,000 users (same tree, base, seed, arguments; wrapper at
#    weight 1 = the stock trainer, CPU proof K2a / K2c) and compared with SM195's logged lines
if [ ! -e "$G/g1-done" ]; then
  rm -rf "$TR/sm210-g1"
  [ "$DRYRUN" = 1 ] || : > "$G/train-sm210-g1.out"
  q 25 "G1: SM195 th-ctl's extra pass rerun on its first $G1_USERS users (stock path, seed 2025)" -- \
    bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $WRAP --curve-weight 1 --stop-after-users $G1_USERS --arch $SMALL --loss both --source user_id:2 --arm ctl --base $BASE_SM185 --out $TR/sm210-g1 --max-reviews $MAXREV --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-sm210-g1.out" 2>&1 \
    || die "G1 training of sm210-g1 (see $G/train-sm210-g1.out)"
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: sm210_check.py ctl"; else
    "$PY" -X utf8 "$S/sm210_check.py" ctl > "$G/g1.out" 2>&1
    grep -o 'G1=[a-z]*' "$G/g1.out" | tail -1 | cut -d= -f2 | tr -d '\r' > "$G/g1-done"
  fi
fi
G1=$(cat "$G/g1-done" 2>/dev/null | tr -d '\r'); G1=${G1:-bitwise}
log "G1 control reproduction: $G1 ($(head -1 "$G/g1.out" 2>/dev/null | cut -c1-300 | tr -d '\r'))"
case "$G1" in
  bitwise|near) echo sth > "$G/control";;
  *) rm -f "$G/g1-done"; die "G1 failed: the rerun does not follow SM195 th-ctl's run (gpu/check-ctl-sm210.json)";;
esac
log "rule control: $(cat "$G/control" | tr -d '\r') (committed SM195 th-ctl rows)"
# 3. the Small two-head cool-down with the teacher Big with session inputs (SM187): two passes
pass1 th-t187 || die "train sm210-th-t187-p1"
pass2 th-t187 || die "pass 2 of sm210-th-t187"
log "SM210 cool-down done; GPU minutes so far $(used_minutes)"
# 4. arm X2: the cool-down's end + SM195 th-ctl's extra pass with curve weight 2; the three rule scorings
COOLED=$RS/sm210-th-t187-p2/expertium/$TRACK/master.pth
extra sm210-x2 "$COOLED" 2 || die "train sm210-x2"
X2=$TR/sm210-x2/master.pth
score 732 x2 "$X2" $REF 16 || die "scoring x2 (732 REF)"
score decisive x2 "$X2" $REF 22 || die "scoring x2 (decisive REF)"
score 732 x2 "$X2" $F6 20 || die "scoring x2 (732 F6)"
# 5. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm210_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep '^\*\*' "$S/sm210-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ' | cut -c1-900)"
fi
log "GPU minutes used: $(used_minutes)"
log "SM210 DONE"
