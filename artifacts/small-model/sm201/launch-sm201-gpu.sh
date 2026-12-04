#!/usr/bin/env bash
# Grade order in training for the next-family two-head models (SM201): every GPU step, then the CPU read-out
# (design.md). SM197's launcher pattern; run tree wt/sm201-run (read-only while this runs). One detached launcher; every
# GPU step is one scripts/r01_queue.py ticket (owner sm201, claim gpu, cap 0.8; scorer retry passes 0.92 for memory
# only), purpose prefix "Grade order in training (SM201): ".
#
#   DRYRUN=1 bash launch-sm201-gpu.sh     (prints the tickets, runs nothing, does not wait for SM200)
#   bash launch-sm201-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm201/artifacts/small-model/sm201/gpu/STOP  (checked between tickets; a
#         running training finishes its ticket (55-90 min, no snapshots); a stopped or failed training restarts)
# Log patterns: done "SM201 DONE", stopped or failed "SM201 STOP" (cause on an earlier line starting "STOP:").
# Order: wait for "SM200 DONE|STOP" (NEW lines of SM200's log only, polling every 5 min); GPU smoke; Tiny: reference
# order measures, arms g1 and g2 (train, 732 REF score + order), selection (sm201_report.py select), the selected arm's
# other sets; Small: reference order measures, the selected arm (train, 3 scorings, 3 order measures); read-out.
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL (840 = the 14 h hard stop), else STOP.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm201-run
RUN_COMMIT=${RUN_COMMIT_OVERRIDE:-a5d12524}
S=C:/Users/jonat/workspace/wt/sm201/artifacts/small-model/sm201
G=$S/gpu
W=C:/Users/jonat/workspace/wt/sm201/work
TR=$W/sm201-train
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$R/scripts/small_model_heldout.py
TRAIN=$R/scripts/sm195_train.py
MEAS=$R/scripts/sm201_measure.py
SM200LOG=C:/Users/jonat/workspace/wt/sm200/artifacts/small-model/sm200/gpu/launch-sm200-gpu.log
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
RS=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model
BASE_STH=$RS/sm185-th-ses-p2/expertium/$TRACK/master.pth
BASE_STH_SHA=9504350c0baba2e72ce837c85ec5e979f71e429c134a9462cd70a2c97be0f656
BASE_TTH=$RS/sm183-th-ses-p2/expertium/$TRACK/master.pth
BASE_TTH_SHA=39e59bb35ac528187c902b426da6ae7045e7efd8b192bcddb01bd5a1f83f1326
REF_STH=C:/Users/jonat/workspace/wt/sm195/work/sm195-train/sm195-th-ctl/master.pth
REF_STH_SHA=73eebab2a72a4e862798f2091416ad850513f5381d9b6cac27446ec18dc7557f
REF_TTH=C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-tth-ctl/master.pth
REF_TTH_SHA=aac37db7f65039f4acc3e1ac716ce81d86e1e71479db8f850bd350a0214b248f
SMALL=w64
TINY=w64-c1-d2p1u1
REF=w8+s8hx8
F6=w8+lr2.16.4q6x8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
PROBES=2000
LOG=$G/launch-sm201-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Grade order in training (SM201): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-840}
mkdir -p "$G" "$TR" "$W/measure-732" "$W/measure-decisive"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm201-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm201 $(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM201 STOP"; exit 1; }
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
  [ $(( $(used_minutes) + $1 )) -le "$BUDGET_TOTAL" ]
}
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket; the command records its own start time
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || return 1
  budget_ok "$minutes" || { log "STOP: GPU budget: $(used_minutes) of $BUDGET_TOTAL minutes used, $minutes more expected for: $purpose"; return 1; }
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min; GPU minutes so far $(used_minutes))"
  "$PY" "$QUEUE" run --owner sm201 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm201/launch-sm201-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
spec_of() { "$PY" -X utf8 -c "import json,sys; print(json.dumps(json.load(open(sys.argv[1]))['arms'][sys.argv[2]]['grade_order'], separators=(',', ':')))" "$S/arms.json" "$1" | tr -d '\r'; }
train() {  # train NAME ARCH BASE MAXREV ARM MINUTES: one ticket (no snapshots: a failed or stopped run restarts)
  local name=$1 arch=$2 base=$3 maxrev=$4 arm=$5 minutes=$6 spec
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  spec=$(spec_of "$arm")
  q "$minutes" "train $name ($arch, two-head loss + grade-order hinge arm $arm, session inputs, SM189's recipe without writers, 5,000 gate users, max $maxrev reviews)" -- \
    bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS -u SM201_GRADE_PROBES -u SM201_GRADE_OUT SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $TRAIN --arm ctl --arch $arch --loss both --source user_id:0 --base $base --out $TR/$name --max-reviews $maxrev --workers 6 --memory-fraction 0.8 --log-every 100 --grade-order '$spec'" >> "$G/train-$name.out" 2>&1 || return 1
  [ "$DRYRUN" = 1 ] && return 0
  [ "$(status_of "$name")" = complete ] || { log "STOP: $name did not complete (see $G/train-$name.out)"; return 1; }
  cp "$TR/$name/result.json" "$G/train-$name-result.json"
  log "$name complete: $(tail -1 "$G/train-$name.out" | tr -d '\r' | cut -c1-240)"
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
# run_scorer MODE SET TAG ARCH PTH MINUTES LABEL...: MODE score (plain rows, gpu/sm201-rows-SET.jsonl) or measure
# (SM201_GRADE_PROBES rows gpu/sm201-measure-rows-SET.jsonl + npz in work/measure-SET); retry passes for memory
run_scorer() {
  local mode=$1 set=$2 tag=$3 arch=$4 pth=$5 minutes=$6; shift 6
  local labels="$*" cap=0.8 pass n nmin prev=-1 pool users rows target only="" l extra="" what
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; target=765;;
    732) pool=732; users=$USERS732; target=723;;
  esac
  if [ "$mode" = score ]; then rows=$G/sm201-rows-$set.jsonl; what="scoring"
  else rows=$G/sm201-measure-rows-$set.jsonl; what="button-order measure ($PROBES what-if probes per user)"
       extra="SM201_GRADE_PROBES=$PROBES SM201_GRADE_OUT=$W/measure-$set"; fi
  for l in $labels; do only="$only --only $tag/$l"; done
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    nmin=999999
    for l in $labels; do
      n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$l@e2s-query"); [ "$n" -lt "$nmin" ] && nmin=$n
    done
    [ "$nmin" -ge "$target" ] && break
    [ "$nmin" = "$prev" ] && { log "$tag $labels ($set, $mode): no progress in the last pass, $nmin users; moving on"; break; }
    prev=$nmin
    q "$minutes" "$what of $tag at ${labels// /+} (session inputs) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE -u SM201_GRADE_PROBES -u SM201_GRADE_OUT SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $extra $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$arch:$pth $only --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 9000 --out $rows" >> "$G/$mode.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    for l in $labels; do log "$tag $l ($set, $mode): $(users_for "$rows" "$tag/$l@e2s-query") users (target $target)"; done
    cap=0.92
  done
  if [ "$mode" = measure ] && [ "$DRYRUN" != 1 ]; then   # the interval math on the CPU, beside the next GPU tickets
    for l in $labels; do
      OMP_NUM_THREADS=2 "$PY" -X utf8 "$MEAS" compute --out "$W/measure-$set" --label "$tag/$l@e2s-query" >> "$G/compute.out" 2>&1 &
    done
  fi
  return 0
}

# ---------------------------------------------------------------- 0. wait for SM200
wait_sm200() {
  [ -e "$G/sm200-ended" ] && return 0
  [ "$DRYRUN" = 1 ] && { log "DRYRUN: would wait for SM200 DONE / STOP (new lines of $SM200LOG)"; return 0; }
  local n0
  [ -f "$G/sm200-lines-at-launch" ] || wc -l < "$SM200LOG" | tr -d ' \r' > "$G/sm200-lines-at-launch"
  n0=$(cat "$G/sm200-lines-at-launch" | tr -d '\r')
  log "waiting for SM200 DONE / STOP (lines after $n0 of $SM200LOG; polling every 5 min)"
  while ! tail -n +$((n0 + 1)) "$SM200LOG" | grep -qE 'SM200 (DONE|STOP)[[:space:]]*$'; do
    stopped && return 1; sleep 300
  done
  log "SM200 ended: $(tail -n +$((n0 + 1)) "$SM200LOG" | grep -E 'SM200 (DONE|STOP)[[:space:]]*$' | tail -1)"
  date +%s > "$G/sm200-ended"
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm201_gpu_check.py sm201_report.py sm201_check.py launch-sm201-gpu.sh arms.json users-decisive.json design.md)" ] || die "sm201 files have uncommitted edits"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['pass'] else 1)" "$S/check-cpu-sm201.json" || die "the CPU proof check-cpu-sm201.json did not pass"
[ "$(sha256sum "$BASE_STH" | cut -c1-64)" = "$BASE_STH_SHA" ] || die "Small two-head with session inputs (SM185) changed"
[ "$(sha256sum "$BASE_TTH" | cut -c1-64)" = "$BASE_TTH_SHA" ] || die "six-layer Tiny two-head with session inputs (SM183) changed"
[ "$(sha256sum "$REF_STH" | cut -c1-64)" = "$REF_STH_SHA" ] || die "the reference Small two-head + pass (SM195 th-ctl) changed"
[ "$(sha256sum "$REF_TTH" | cut -c1-64)" = "$REF_TTH_SHA" ] || die "the reference six-layer Tiny two-head + pass (SM197 tth-ctl) changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"
wait_sm200 || die "STOP file while waiting for SM200"

# 1. GPU smoke
if [ ! -e "$G/smoke-ok" ]; then
  q 25 "GPU smoke (hinge training memory of Tiny at 81,920 and Small at 40,960 reviews on the longest gate user, references' committed rows reproduced, measure mode on 3 users)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm201_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm201.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-500)"; }
fi

# 2. Tiny: the reference's order, the two arms on the 732 set at REF, the selection
run_scorer measure 732 ref-tth $TINY "$REF_TTH" 35 $REF $T24 || die "reference Tiny order (732)"
run_scorer measure decisive ref-tth $TINY "$REF_TTH" 25 $REF || die "reference Tiny order (decisive)"
for arm in g1 g2; do
  train sm201-tiny-$arm $TINY "$BASE_TTH" 81920 $arm 65 || die "train sm201-tiny-$arm"
  M=$TR/sm201-tiny-$arm/master.pth
  run_scorer score 732 tg${arm#g} $TINY "$M" 15 $REF || die "score tg${arm#g} 732 REF"
  run_scorer measure 732 tg${arm#g} $TINY "$M" 20 $REF || die "order tg${arm#g} 732 REF"
done
if [ "$DRYRUN" = 1 ]; then SEL=g2; log "DRYRUN: selection (sm201_report.py select) -> assume g2"
else
  ( cd "$S" && OMP_NUM_THREADS=4 "$PY" -X utf8 sm201_report.py select ) >> "$G/select.out" 2>&1 || die "selection pending or failed (gpu/select.out)"
  SEL=$(cat "$G/selected-arm" | tr -d '\r'); log "selected arm: $SEL ($(tail -1 "$G/select.out" | tr -d '\r' | cut -c1-400))"
fi
M=$TR/sm201-tiny-$SEL/master.pth
TG=tg${SEL#g}
run_scorer score decisive $TG $TINY "$M" 22 $REF || die "score $TG decisive"
run_scorer score 732 $TG $TINY "$M" 18 $T24 || die "score $TG 732 T24"
run_scorer measure 732 $TG $TINY "$M" 22 $T24 || die "order $TG 732 T24"
run_scorer measure decisive $TG $TINY "$M" 25 $REF || die "order $TG decisive"
log "Tiny done; GPU minutes so far $(used_minutes)"

# 3. Small: the reference's order, the selected arm
run_scorer measure 732 ref-sth $SMALL "$REF_STH" 40 $REF $F6 || die "reference Small order (732)"
run_scorer measure decisive ref-sth $SMALL "$REF_STH" 25 $REF || die "reference Small order (decisive)"
train sm201-small-$SEL $SMALL "$BASE_STH" 40960 $SEL 90 || die "train sm201-small-$SEL"
M=$TR/sm201-small-$SEL/master.pth
SG=sg${SEL#g}
run_scorer score 732 $SG $SMALL "$M" 35 $REF $F6 || die "score $SG 732"
run_scorer score decisive $SG $SMALL "$M" 25 $REF || die "score $SG decisive"
run_scorer measure 732 $SG $SMALL "$M" 40 $REF $F6 || die "order $SG 732"
run_scorer measure decisive $SG $SMALL "$M" 25 $REF || die "order $SG decisive"
log "Small done; GPU minutes so far $(used_minutes)"

# 4. read-out (waits for the background interval math; the report computes anything missing)
if [ "$DRYRUN" != 1 ]; then
  wait   # the background interval math (children of this launcher)
  ( cd "$S" && OMP_NUM_THREADS=4 "$PY" -X utf8 sm201_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep -m4 '^\*\*' "$S/sm201-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM201 DONE"
