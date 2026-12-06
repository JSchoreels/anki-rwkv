#!/usr/bin/env bash
# A teacher with session inputs (SM207): every GPU step, then the CPU read-out (design.md). One detached launcher; it
# first WAITS until the Small Instant-Only labels-only cool-down (SM205) has ended ("SM205 DONE|STOP"), the review-type
# screen (SM206) has ended ("SM206 DONE|STOP") and the factory idle check says IDLE (sm207_wait.py: the check without
# the waiting SM206 / SM207 launchers themselves). Then every GPU step is one scripts/r01_queue.py ticket (owner sm207,
# claim gpu, cap 0.8; scorer retry passes at 0.92 for memory only), purpose prefix "A teacher with session inputs
# (SM207): ". Order: arm T (targets from Big with session inputs (SM187), the two-head cool-down, scoring), then arm I2
# (targets from Big Instant-Only with session inputs (SM188), the Instant-Only cool-down, scoring), then second seeds
# near the bar, then the read-out.
#
#   DRYRUN=1 bash launch-sm207-gpu.sh     (prints the tickets, runs nothing, no waiting)
#   bash launch-sm207-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm207/artifacts/small-model/sm207/gpu/STOP  (a running cool-down pass
#         snapshots at the next user boundary and exits; a running export stops starting users at its time limit only,
#         so cancel nothing: it ends its ticket; running this launcher again resumes: exports skip finished users,
#         cool-down passes resume from their last snapshot, finished steps are skipped)
# Log patterns: done "SM207 DONE", stopped or failed "SM207 STOP" (cause on an earlier line starting "STOP:");
# "SM207 gate passed" when the waiting ends; arm T read out early: "SM207 T scored".
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL (1,980; SM206 has 120: 2,100 together).
# Do not edit scripts/ expertium/ rwkv/ of wt/sm179-run, wt/sm187-run or wt/sm195-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R1=C:/Users/jonat/workspace/wt/sm179-run          # cool-down run tree (SM183's, unchanged)
R1_COMMIT=cd220759
RX=C:/Users/jonat/workspace/wt/sm187-run          # replay export tree (the tree that scored SM187 and SM188)
RX_COMMIT=05c20ad5
R2=C:/Users/jonat/workspace/wt/sm195-run          # Tiny scorer tree (SM197's / SM204's)
R2_COMMIT=7b7a86c7
S=C:/Users/jonat/workspace/wt/sm207/artifacts/small-model/sm207
G=$S/gpu
RS=$R1/artifacts/small-model
RUN=$S/sm207_run.py
PREP=$S/sm207_prepare.py
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
EXPORT=$RX/scripts/sm11_replay_export.py
RUN8K=C:/Users/jonat/workspace/wt/sm55/artifacts/small-model/sm55-final8k-run.json
CACHE=C:/Users/jonat/workspace/anki-rwkv/artifacts/cache/kd-replay
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
TINY=w64-c1-d2p1u1
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
T187=$RS/sm187-big-ses/expertium/big-showtime/master.pth
T187_SHA=88d288300a873cfd0efdcbdf780615e1a55d15abeece4d112c99a7e530ea828e
T188=$RS/sm188-big-ses-e2/expertium/big-inst/master.pth
T188_SHA=2f8d94eac043a87c38dd3cfe4535a8f654f1401c47c658d841ad2e58bb82ccc4
NEW187=$CACHE/sm187-big-ses-showtime-final8k-neighbour-e2s
NEW188=$CACHE/sm188-big-inst-ses-final8k-neighbour-e2s
CTL_TH=$RS/sm183-th-ses-p2/expertium/$TRACK/master.pth
CTL_TH_SHA=39e59bb35ac528187c902b426da6ae7045e7efd8b192bcddb01bd5a1f83f1326
CTL_IO=$RS/sm204-io-lo-p2/expertium/$TRACK/master.pth
CTL_IO_SHA=2e2d8b16d2c2b60b478714d0bbeb78dca5556c916bec90adb8a4d7da6b8ce080
SM206_LOG=C:/Users/jonat/workspace/wt/sm206/artifacts/small-model/sm206/gpu/launch-sm206-gpu.log
LOG=$G/launch-sm207-gpu.log
MINF=$G/gpu-minutes.jsonl
P="A teacher with session inputs (SM207): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-1980}   # hard cap in GPU minutes (first seeds about 1,150-1,250, each second seed about +390)
MIN_PASS=${MIN_PASS:-165}            # one cool-down pass: SM183's / SM204's took about 150 min
EXPORT_RATE=40000                    # reviews/s for planning (SM91s2's 8k targets: 45,576; SM99's 39,288)
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm207-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm207 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM207 STOP"; exit 1; }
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
note_minutes() {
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
budget_ok() {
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
  "$PY" "$QUEUE" run --owner sm207 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm207/launch-sm207-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
export_left() {  # export_left DIR: reviews of the 8,000 users without a target file yet
  "$PY" -X utf8 -c "
import json, sys
from pathlib import Path
run = json.load(open(sys.argv[1])); out = Path(sys.argv[2]) / 'users'
print(sum(run['review_counts'][str(u)] for u in run['train_users'] if not (out / f'{u}.npz').exists()))" "$RUN8K" "$1" | tr -d '\r'; }
targets() {  # targets CHANGE TEACHER DIR NAME: the replay targets from a session teacher (resumable), then the CPU checks
  local c=$1 t=$2 dir=$3 nm=$4 left minutes tl rc
  [ -e "$G/targets-$c-ok" ] && return 0
  while true; do
    stopped && { log "STOP file present"; return 1; }
    if [ "$DRYRUN" = 1 ]; then left=581942738; else left=$(export_left "$dir"); fi
    [ "$left" = 0 ] && break
    minutes=$(( left / EXPORT_RATE / 60 + 1 )); tl=$(( (minutes + 45) * 60 ))
    q $(( minutes + 10 )) "replay targets from $nm on show-time and session inputs, the 8,000 cool-down users ($left reviews left, ~$minutes min)" -- \
      bash -c "cd $RX && env -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u RWKV_NO_JIT -u HELDOUT_EXTRA_LABEL_DB SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM11_GPU_MEMORY_FRACTION=0.8 PYTHONDONTWRITEBYTECODE=1 $PY -X utf8 $EXPORT export --out $dir --run $RUN8K --teacher $t --inputs e2s-query --device cuda --time-limit $tl" >> "$G/export-$c.out" 2>&1
    rc=$?
    [ "$DRYRUN" = 1 ] && break
    [ "$rc" = 0 ] || [ "$rc" = 3 ] || { log "STOP: export ticket exit $rc (see $G/export-$c.out)"; return 1; }
    [ "$(export_left "$dir")" = "$left" ] && { log "STOP: the export made no progress (see $G/export-$c.out)"; return 1; }
    log "export ticket: $(grep 'pass finished' "$G/export-$c.out" | tail -1 | tr -d '\r' | cut -c1-200)"
  done
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: export status / verify --sample 8 (CPU) / sm207_check.py targets $c"; return 0; fi
  ( cd "$RX" && env -u EXPERTIUM_END_TO_START -u SM11_INPUTS SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour PYTHONDONTWRITEBYTECODE=1 "$PY" -X utf8 "$EXPORT" status --out "$dir" --run "$RUN8K" --inputs e2s-query ) >> "$G/export-$c.out" 2>&1 \
    || { log "STOP: export status of $dir not complete"; return 1; }
  ( cd "$RX" && env -u EXPERTIUM_END_TO_START -u SM11_INPUTS SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 "$PY" -X utf8 "$EXPORT" verify --out "$dir" --run "$RUN8K" --teacher "$t" --inputs e2s-query --sample 8 ) >> "$G/export-$c.out" 2>&1 \
    || { log "STOP: export verify of $dir failed (see $G/export-$c.out, $dir/verify.json)"; return 1; }
  "$PY" -X utf8 "$S/sm207_check.py" targets "$c" >> "$LOG" 2>&1 || { log "STOP: the new targets ($dir) are not the old targets' shape / NaN pattern / finite (gpu/check-targets-*-sm207.json)"; return 1; }
  cp "$dir/manifest.json" "$G/replay-manifest-$c.json"; cp "$dir/status.json" "$G/replay-status-$c.json"; cp "$dir/verify.json" "$G/replay-verify-$c.json"
  touch "$G/targets-$c-ok"; log "targets $c ok: $(tail -1 "$G/export-$c.out" | tr -d '\r' | cut -c1-200)"
}
cool() {  # cool FOLDER MINUTES: one cool-down pass in wt/sm179-run (resumes from a snapshot) until complete; snapshot stop on STOP / a quiet window
  local f=$1 minutes=$2 pid b why sent
  while ! done_in "$f"; do
    stopped && { log "STOP file present"; return 1; }
    wait_free 30 || return 1
    budget_ok "$minutes" || return 1
    if [ "$DRYRUN" = 1 ]; then log "DRYRUN cool-down pass $f in $R1 (~$minutes min)"
      echo "    cmd: env SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 $PY -X utf8 $RUN run --out $RS/$f" >> "$LOG"; return 0; fi
    log "train: $f in $R1 (session inputs, expected ~$minutes min)"
    ( cd "$R1" && "$PY" "$QUEUE" run --owner sm207 --purpose "${P}train $f" --claim gpu --expected-minutes "$minutes" \
      --launched-by "detached launcher sm207/launch-sm207-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0-$f" \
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
  if [ "$DRYRUN" != 1 ] && [ ! -f "$RS/sm207-$a-p1/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p1 --arm $a >> "$LOG" 2>&1 || { log "STOP: pass-1 prepare of sm207-$a failed"; return 1; }
  fi
  [ "$DRYRUN" = 1 ] || "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed (sm207-$a-p1)"; return 1; }
  cool "sm207-$a-p1" $MIN_PASS
}
pass2() {  # pass2 ARM: prepare p2 from the finished p1 (once), pair check, train
  local a=$1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: $PREP p2 --arm $a; pair"; cool "sm207-$a-p2" $MIN_PASS; return 0; fi
  if [ ! -f "$RS/sm207-$a-p2/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p2 --arm $a >> "$LOG" 2>&1 || { log "STOP: pass-2 prepare of sm207-$a failed"; return 1; }
  fi
  "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed after the pass-2 prepare of sm207-$a"; return 1; }
  cool "sm207-$a-p2" $MIN_PASS
}
users_for() {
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
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm207-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm207-rows-732.jsonl; target=723;;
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
score3() {  # the three rule scorings (732 REF, decisive REF, 732 T24)
  score 732 "$1" "$2" $REF 15 && score decisive "$1" "$2" $REF 22 && score 732 "$1" "$2" $T24 18
}
end_of() { echo "$RS/sm207-$1-p2/expertium/$TRACK/master.pth"; }
trainer_smoke() {  # trainer_smoke FOLDER: expertium_decay smoke (2 users x 512 reviews, scratch copy), once
  local f=$1
  [ -e "$G/smoke-trainer-$f-ok" ] && return 0
  q 8 "trainer smoke of $f (2 users x 512 reviews, scratch copy)" -- bash -c "cd $R1 && env -u RWKV_NO_JIT SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour SM179_CODE=$R1 $PY -X utf8 $RUN smoke --out $RS/$f" >> "$G/smoke.out" 2>&1 \
    || { log "STOP: trainer smoke of $f failed (see $G/smoke.out)"; return 1; }
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-trainer-$f-ok"; log "trainer smoke $f: $(grep '"smoke"' "$G/smoke.out" | tail -1 | cut -c1-240 | tr -d '\r')"; }
}
prep1() {  # prep1 ARM: the pass-1 folder (once) and the pair check, before the trainer smoke
  [ "$DRYRUN" = 1 ] && return 0
  if [ ! -f "$RS/sm207-$1-p1/decay.json" ]; then
    "$PY" -X utf8 "$PREP" p1 --arm $1 >> "$LOG" 2>&1 || { log "STOP: pass-1 prepare of sm207-$1 failed"; return 1; }
  fi
  "$PY" -X utf8 "$PREP" pair >> "$LOG" 2>&1 || { log "STOP: pair check failed (sm207-$1-p1)"; return 1; }
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm207.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
for t in "$R1 $R1_COMMIT" "$RX $RX_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ -z "$(git -C "$S" status --porcelain -- sm207_run.py sm207_prepare.py sm207_updates.py sm207_check.py sm207_replay_check.py sm207_gpu_check.py sm207_report.py sm207_wait.py launch-sm207-gpu.sh users-decisive.json design.md)" ] || die "sm207 files have uncommitted edits"
[ "$(sha256sum "$T187" | cut -c1-64)" = "$T187_SHA" ] || die "Big with session inputs (SM187) changed"
[ "$(sha256sum "$T188" | cut -c1-64)" = "$T188_SHA" ] || die "Big Instant-Only with session inputs (SM188) changed"
[ "$(sha256sum "$CTL_TH" | cut -c1-64)" = "$CTL_TH_SHA" ] || die "six-layer Tiny two-head with session inputs (SM183) changed"
[ "$(sha256sum "$CTL_IO" | cut -c1-64)" = "$CTL_IO_SHA" ] || die "six-layer Tiny Instant-Only labels-only cool-down (SM204 arm I) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $RX_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 0. wait for SM205 and SM206 to end and the factory to be idle (no GPU work before)
if [ "$DRYRUN" != 1 ]; then
  said=0
  until "$PY" -X utf8 "$S/sm207_wait.py" ended; do
    stopped && die "STOP file present while waiting for SM205 / SM206"
    [ $said = 0 ] && { log "waiting for SM205 and SM206 to end (SM205 DONE|STOP, SM206 DONE|STOP in their logs)"; said=1; }
    sleep 300
  done
  log "SM205 and SM206 have ended: $(grep -hE 'SM20[56] (DONE|STOP)' C:/Users/jonat/workspace/wt/sm205/artifacts/small-model/sm205/gpu/launch-sm205-gpu.log "$SM206_LOG" | tr -d '\r' | tr '\n' ' ')"
  said=0
  until v=$("$PY" -X utf8 "$S/sm207_wait.py" idle | head -1 | tr -d '\r'); [ "${v%% *}" = IDLE ]; do
    stopped && die "STOP file present while waiting for the idle check"
    [ $said = 0 ] && { log "waiting for the idle check to say IDLE: $v"; said=1; }
    sleep 300
  done
  log "SM207 gate passed: $v"
fi
# 1. arm T: targets from SM187, trainer smoke, scorer smoke, the two-head cool-down, scoring; interim read-out
targets t187 "$T187" "$NEW187" "Big with session inputs (SM187)" || die "targets from SM187"
prep1 th-t187 || die "prepare sm207-th-t187-p1"
trainer_smoke sm207-th-t187-p1 || die "trainer smoke sm207-th-t187-p1"
if [ ! -e "$G/smoke-ok" ]; then
  q 15 "GPU smoke (the scorer reproduces both controls' committed rows at REF and T24)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm207_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm207.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
pass1 th-t187 || die "train sm207-th-t187-p1"
pass2 th-t187 || die "pass 2 of sm207-th-t187"
score3 th-t187 "$(end_of th-t187)" || die "scoring th-t187"
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm207_report.py report ) > "$G/report-interim.out" 2>&1
  log "SM207 T scored: $(grep -m1 '^\*\*T:' "$S/sm207-result.md" 2>/dev/null | tr -d '\r')"
fi
# 2. arm I2: targets from SM188, trainer smoke, the Instant-Only cool-down, scoring
targets t188 "$T188" "$NEW188" "Big Instant-Only with session inputs (SM188)" || die "targets from SM188"
prep1 io-t188 || die "prepare sm207-io-t188-p1"
trainer_smoke sm207-io-t188-p1 || die "trainer smoke sm207-io-t188-p1"
pass1 io-t188 || die "train sm207-io-t188-p1"
pass2 io-t188 || die "pass 2 of sm207-io-t188"
score3 io-t188 "$(end_of io-t188)" || die "scoring io-t188"
log "first seeds done; GPU minutes so far $(used_minutes)"
# 3. second seeds, only near the bar (sm207_report.py near)
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm207_report.py near ) > "$G/near.out" 2>&1
  rc=$?; SEED2=$(grep -o 'SECOND_SEED=[a-z0-9,-]*' "$G/near.out" | tail -1 | cut -d= -f2 | tr -d '\r')
  log "near-bar check exit $rc (0 = a second seed due, 1 = none, 2 = pending): SECOND_SEED=$SEED2"
  [ "$rc" = 2 ] && die "near-bar check pending (missing users or non-finite rows; see gpu/near.out)"
else
  SEED2=${DRYRUN_SEED2:-th-t187,io-t188}
fi
for a in th-t187 io-t188; do
  case ",$SEED2," in *",$a,"*) ;; *) continue;; esac
  log "second seed of $a (training_seed 2026, rows reshuffled)"
  pass1 $a-s2 || die "train sm207-$a-s2-p1"
  pass2 $a-s2 || die "pass 2 of sm207-$a-s2"
  score3 $a-s2 "$(end_of $a-s2)" || die "scoring $a-s2"
done
# 4. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm207_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep '^\*\*' "$S/sm207-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM207 DONE"
