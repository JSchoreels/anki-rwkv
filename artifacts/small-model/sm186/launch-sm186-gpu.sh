#!/usr/bin/env bash
# Session models at the shipped state formats (SM186): GPU smoke, three 732-set scorings, the CPU read-out (design.md).
# One detached launcher; every GPU step is one scripts/r01_queue.py ticket (owner sm186, claim gpu, cap 0.8; 0.92 only for
# scorer retry passes), purpose prefix "Session models at shipped formats (SM186): ". SM183's scoring pattern, no dumps.
#   DRYRUN=1 bash launch-sm186-gpu.sh   (prints the tickets, runs nothing)
#   stop: touch .../sm186/gpu/STOP (no new ticket starts); rerun = resume (scored users are kept)
# Log patterns: done "SM186 DONE", stopped or failed "SM186 STOP" (cause on an earlier line starting "STOP:").
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm186-run   # cd220759 + the SM152 codec files (a2554b1c), commit 2bf73744
RUN_COMMIT=2bf73744
S=C:/Users/jonat/workspace/wt/sm186/artifacts/small-model/sm186
G=$S/gpu
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$R/scripts/small_model_heldout.py
RS=C:/Users/jonat/workspace/wt/sm179-run/artifacts/small-model   # the session checkpoints
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
TRACK=E89-F65e-F77a
TINY=w64-c1-d2p1u1
SMALL=w64
T24=w8+lr2.16.4q8x8
F6=w8+lr2.16.4q6x8
REF=w8+s8hx8
EDGES=0,1,3,5,9,16,32,128,300,1000
LOG=$G/launch-sm186-gpu.log
ROWS=$G/sm186-rows-732.jsonl
P="Session models at shipped formats (SM186): "
DRYRUN=${DRYRUN:-0}
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm186-gpu-dryrun.log; : > "$LOG"; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM186 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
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
q() {  # q MINUTES PURPOSE -- CMD...
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || return 1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  local t0; t0=$(date +%s)
  "$PY" "$QUEUE" run --owner sm186 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm186/launch-sm186-gpu.sh" -- "$@"
  local rc=$?
  echo "{\"what\": \"$purpose\", \"start\": $t0, \"minutes\": $(( ($(date +%s) - t0) / 6 ))e-1}" >> "$G/gpu-minutes.jsonl"
  log "exit $rc: $purpose"; return $rc
}
envof() { [ -n "$1" ] && echo "SM179_INPUTS=$1" || echo "-u SM179_INPUTS"; }
FLAGS="--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES"
scorecmd() {  # scorecmd INPUTS POOL USERS OUT MODELSPEC ONLY...: one scorer call in the run tree
  local m=$1 pool=$2 users=$3 out=$4 spec=$5 cap=$6; shift 6
  local only=""; for o in "$@"; do only+=" --only $o"; done
  echo "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS $(envof "$m") PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $spec$only $FLAGS --time-limit 4200 --out $out"
}
users_for() {  # users_for LABEL: users with a benchmark row of that label in ROWS
  "$PY" -X utf8 -c "
import json, sys
n = set()
try:
    for r in map(json.loads, open(sys.argv[1], encoding='utf-8')):
        if 'benchmark' in r and r['label'] == sys.argv[2]: n.add(r['user_id'])
except FileNotFoundError:
    pass
print(len(n))" "$ROWS" "$1" | tr -d '\r'
}
score() {  # score TAG ARCH PTH FORMAT MINUTES: the new model at its shipped format, session inputs, 732 set
  local tag=$1 arch=$2 pth=$3 f=$4 minutes=$5 cap=0.8 pass n prev=-1
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$tag/$f@e2s-query")
    [ "$n" -ge 723 ] && break
    [ "$n" = "$prev" ] && { log "$tag: no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $f (session inputs) on the 732 set, pass $pass, cap $cap" -- \
      bash -c "$(scorecmd session 732 "$USERS732" "$ROWS" "$tag=expertium:$arch:$pth" $cap "$tag/$f") >> $G/score.out 2>&1" || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag: $(users_for "$tag/$f@e2s-query") users scored at $f (target 723)"
    cap=0.92
  done
}

log "launch (DRYRUN=$DRYRUN)"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm186_report.py launch-sm186-gpu.sh design.md users-smoke.json)" ] || die "sm186 files have uncommitted edits"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT"

TH=$RS/sm183-th-ses-p2/expertium/$TRACK/master.pth
IO=$RS/sm183-io-ses-p2/expertium/$TRACK/master.pth
SH=$RS/sm185-th-ses-p2/expertium/$TRACK/master.pth
REL_TH=C:/Users/jonat/workspace/wt/sm130/artifacts/small-model/sm130-th-dec2ep32k-p2/expertium/$TRACK/master.pth
REL_SH=C:/Users/jonat/workspace/wt/sm118/artifacts/small-model/sm118-e26-dec2ep32k-t91s2-p2/expertium/$TRACK/master.pth
SU=$S/users-smoke.json
SR=$G/smoke-rows.jsonl

# 1. smoke: release at format (flag unset) = SM148 / SM152; new at REF (session) = SM183 / SM185; new at format finite
if [ ! -e "$G/smoke-ok" ]; then
  q 6 "GPU smoke (3 users: release at T24 / F6, new models at REF and the shipped format)" -- bash -c "
    $(scorecmd "" 732 "$SU" "$SR" "sm130-th-dec2ep32k-t91s2=expertium:$TINY:$REL_TH" 0.8 "sm130-th-dec2ep32k-t91s2/$T24") &&
    $(scorecmd "" 732 "$SU" "$SR" "sm118-e26-dec2ep32k-t91s2=expertium:$SMALL:$REL_SH" 0.8 "sm118-e26-dec2ep32k-t91s2/$F6") &&
    $(scorecmd session 732 "$SU" "$SR" "sm183-th-ses=expertium:$TINY:$TH" 0.8 "sm183-th-ses/$REF" "sm183-th-ses/$T24") &&
    $(scorecmd session 732 "$SU" "$SR" "sm185-th-ses=expertium:$SMALL:$SH" 0.8 "sm185-th-ses/$REF" "sm185-th-ses/$F6")
  " >> "$G/smoke.out" 2>&1 || die "smoke scoring failed (see $G/smoke.out)"
  if [ "$DRYRUN" != 1 ]; then
    ( cd "$S" && "$PY" -X utf8 sm186_report.py smoke ) >> "$LOG" 2>&1 || die "smoke check failed (gpu/smoke-check.json)"
    touch "$G/smoke-ok"; log "smoke OK"
  fi
fi
# 2. the three new models at their shipped format
score sm183-th-ses $TINY "$TH" $T24 20 || die "scoring sm183-th-ses"
score sm183-io-ses $TINY "$IO" $T24 20 || die "scoring sm183-io-ses"
score sm185-th-ses $SMALL "$SH" $F6 25 || die "scoring sm185-th-ses"
# 3. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm186_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending)"
fi
log "SM186 DONE"
