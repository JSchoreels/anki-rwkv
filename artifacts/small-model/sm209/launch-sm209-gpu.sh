#!/usr/bin/env bash
# Curve-weighted extra pass on the session-teacher Tiny (SM209): every GPU step, then the CPU read-out (design.md). One
# detached launcher; every GPU step is one scripts/r01_queue.py ticket (owner sm209, claim gpu, cap 0.8; scorer retry
# passes at 0.92 for memory only), purpose prefix "Curve-weighted extra pass (SM209): ". SM197 tth's extra-pass and
# scoring steps (SM203's launcher functions), no cool-down pass.
#
#   DRYRUN=1 bash launch-sm209-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm209-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm209/artifacts/small-model/sm209/gpu/STOP  (a running extra pass or
#         scoring finishes its ticket; no new ticket starts; running this launcher again resumes: finished extra passes
#         and scored users are kept, an unfinished extra pass restarts from scratch)
# Log patterns: done "SM209 DONE", stopped or failed "SM209 STOP" (cause on an earlier line starting "STOP:");
# "G1 control reproduction: bitwise|near|fail"; "SM209 X2 scored: ..." after both X2 seeds are scored.
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL, else STOP.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window.
# Do not edit scripts/ expertium/ rwkv/ of wt/sm195-run or wt/sm179-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R1=C:/Users/jonat/workspace/wt/sm179-run          # holds the bases (SM183, SM207 arm T); not run here
R1_COMMIT=cd220759
R2=C:/Users/jonat/workspace/wt/sm195-run          # extra pass + scorer run tree (SM197's)
R2_COMMIT=7b7a86c7
S=C:/Users/jonat/workspace/wt/sm209/artifacts/small-model/sm209
G=$S/gpu
TR=C:/Users/jonat/workspace/wt/sm209/work/sm209-train
RS=$R1/artifacts/small-model
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
STOCK=$R2/scripts/sm195_train.py
WRAP=$S/sm209_train.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
TINY=w64-c1-d2p1u1
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
BASE_SM183=$RS/sm183-th-ses-p2/expertium/$TRACK/master.pth
BASE_SM183_SHA=39e59bb35ac528187c902b426da6ae7045e7efd8b192bcddb01bd5a1f83f1326
BASE_T1=$RS/sm207-th-t187-p2/expertium/$TRACK/master.pth
BASE_T1_SHA=b3146611b6b7b257d9ebf1018fd933210dbb60f627acf9f5962d9c565b5cc893
BASE_T2=$RS/sm207-th-t187-s2-p2/expertium/$TRACK/master.pth
BASE_T2_SHA=052c00dca5ab27368fb4517a830d5cb18818a7b2000260660790e418ba30c396
SM197_TTH=C:/Users/jonat/workspace/wt/sm197/work/sm197-train/sm197-tth-ctl/master.pth
SM197_TTH_SHA=aac37db7f65039f4acc3e1ac716ce81d86e1e71479db8f850bd350a0214b248f
MAXREV=81920                    # SM197 tth's review cap per user
LOG=$G/launch-sm209-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Curve-weighted extra pass (SM209): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-720}   # hard cap in GPU minutes (expected about 560-620)
mkdir -p "$G" "$TR"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm209-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm209 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM209 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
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
  "$PY" "$QUEUE" run --owner sm209 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm209/launch-sm209-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
extra() {  # extra NAME BASE WEIGHT: SM197 tth's extra pass (seed 2025) with curve weight WEIGHT ("stock" = SM197's own
           # trainer, used for the control c1); one ticket, no snapshots: a failed or stopped run restarts
  local name=$1 base=$2 w=$3 cmd
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  [ "$DRYRUN" = 1 ] || [ -s "$base" ] || { log "STOP: missing base $base"; return 1; }
  rm -rf "$TR/$name"
  if [ "$w" = stock ]; then cmd="$STOCK"; else cmd="$WRAP --curve-weight $w"; fi
  [ "$DRYRUN" = 1 ] || : > "$G/train-$name.out"
  q 60 "train $name (extra pass: SM197 tth's recipe, loss both, curve weight $w, session inputs, 5,000 gate users, max $MAXREV reviews, seed 2025)" -- \
    bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $cmd --arm ctl --arch $TINY --loss both --source user_id:0 --base $base --out $TR/$name --max-reviews $MAXREV --seed 2025 --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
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
score() {  # score SET TAG PTH LABEL MINUTES: SM197's scoring (one model per ticket; retry passes for memory)
  local set=$1 tag=$2 pth=$3 label=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm209-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm209-rows-732.jsonl; target=723;;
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
score3() {  # score3 TAG PTH: the three rule scorings (732 REF, decisive REF, 732 T24)
  score 732 "$1" "$2" $REF 15 && score decisive "$1" "$2" $REF 22 && score 732 "$1" "$2" $T24 18
}
arm() {  # arm TAG BASE WEIGHT: train sm209-TAG, then score it
  extra "sm209-$1" "$2" "$3" || die "train sm209-$1"
  score3 "$1" "$TR/sm209-$1/master.pth" || die "scoring $1"
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm209.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
for t in "$R1 $R1_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ -z "$(git -C "$S" status --porcelain -- sm209_train.py sm209_check.py sm209_gpu_check.py sm209_report.py launch-sm209-gpu.sh users-decisive.json design.md)" ] || die "sm209 files have uncommitted edits"
[ "$(sha256sum "$BASE_SM183" | cut -c1-64)" = "$BASE_SM183_SHA" ] || die "six-layer Tiny two-head with session inputs (SM183) changed"
[ "$(sha256sum "$BASE_T1" | cut -c1-64)" = "$BASE_T1_SHA" ] || die "SM207 arm T (seed 2025) changed"
[ "$(sha256sum "$BASE_T2" | cut -c1-64)" = "$BASE_T2_SHA" ] || die "SM207 arm T (seed 2026) changed"
[ "$(sha256sum "$SM197_TTH" | cut -c1-64)" = "$SM197_TTH_SHA" ] || die "the SM197 extra-pass model changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. GPU smoke: the curve-weighted extra pass on the longest gate user; the scorer reproduces committed rows
if [ ! -e "$G/smoke-ok" ]; then
  q 15 "GPU smoke (curve weight 2 extra pass on the longest gate user; committed rows of SM197 tth and SM207 arm T reproduced)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm209_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm209.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
# 2. G1: the control (SM183 + SM197's extra pass, SM197's own trainer and command) retrained and compared with SM197's run
if [ ! -e "$G/g1-done" ]; then
  extra sm209-c1 "$BASE_SM183" stock || die "G1 training of sm209-c1"
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: sm209_check.py ctl"; echo bitwise > "$G/g1-done.dry"; else
    "$PY" -X utf8 "$S/sm209_check.py" ctl > "$G/g1.out" 2>&1
    grep -o 'G1=[a-z]*' "$G/g1.out" | tail -1 | cut -d= -f2 | tr -d '\r' > "$G/g1-done"
  fi
fi
G1=$(cat "$G/g1-done" 2>/dev/null | tr -d '\r'); G1=${G1:-bitwise}
log "G1 control reproduction: $G1 ($(head -1 "$G/g1.out" 2>/dev/null | cut -c1-300 | tr -d '\r'))"
case "$G1" in
  bitwise) echo sm197tth > "$G/control";;
  near) echo c1 > "$G/control"; score3 c1 "$TR/sm209-c1/master.pth" || die "scoring c1 (the retrained control)";;
  *) die "G1 failed: the retrained control does not follow SM197's run (gpu/check-ctl-sm209.json)";;
esac
log "rule control: $(cat "$G/control" | tr -d '\r')"
# 3. arm X2: SM207 arm T (both seeds) + the extra pass with curve weight 2
arm x2 "$BASE_T1" 2
arm x2-s2 "$BASE_T2" 2
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm209_report.py interim x2 ) > "$G/report-interim.out" 2>&1
  log "SM209 X2 scored: $(grep -m1 '^\*\*' "$G/report-interim.out" | tr -d '\r')"
fi
# 4. arm X1: SM207 arm T (both seeds) + the extra pass unchanged (wrapper at weight 1 = the stock path, CPU proof K1a)
arm x1 "$BASE_T1" 1
arm x1-s2 "$BASE_T2" 1
# 5. arm C2: SM183 + the extra pass with curve weight 2 (the curve weight alone on the next-family path)
arm c2 "$BASE_SM183" 2
# 6. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm209_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep '^\*\*' "$S/sm209-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ' | cut -c1-900)"
fi
log "GPU minutes used: $(used_minutes)"
log "SM209 DONE"
