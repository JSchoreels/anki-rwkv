#!/usr/bin/env bash
# Small recall-weighted seed check (SM220): every GPU step, then the CPU read-out (design.md). One detached launcher;
# every GPU step is one scripts/r01_queue.py ticket (owner sm220, claim gpu, cap 0.8; scorer retry passes at 0.92 for
# memory only), purpose prefix "Small recall-weighted seed check (SM220): ".
#   sk0b = SM217 arm sk0's exact command (SM197's Small Instant-Only extra pass through SM216's wrapper sm216_train.py,
#   byte-identical, --kappa 0, base sm205sio) with --seed 2026.
#
#   DRYRUN=1 bash launch-sm220-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm220-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm220/artifacts/small-model/sm220/gpu/STOP  (a running ticket finishes; no
#         new ticket starts; running this launcher again resumes: a finished extra pass and scored users are kept, an
#         unfinished extra pass restarts from scratch)
# Log patterns: done "SM220 DONE", stopped or failed "SM220 STOP" (cause on an earlier line starting "STOP:");
# "smoke: {...}"; "sk0b complete: ..."; "report exit N: ..." (0 decided, 2 pending).
# Every ticket needs (used minutes + its expected minutes) <= BUDGET_TOTAL (240, the hard GPU-minute cap), else STOP.
# Breaks: quiet.json windows (sm135_block.py): no ticket starts inside or within its expected length of a window.
# Do not edit scripts/ expertium/ rwkv/ of wt/sm195-run or wt/sm179-run while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
REPO=C:/Users/jonat/workspace/anki-rwkv
R1=C:/Users/jonat/workspace/wt/sm179-run          # holds sm205sio; not run here
R1_COMMIT=cd220759
R2=C:/Users/jonat/workspace/wt/sm195-run          # extra pass + scorer run tree (SM197's)
R2_COMMIT=7b7a86c7
S=C:/Users/jonat/workspace/wt/sm220/artifacts/small-model/sm220
G=$S/gpu
TR=C:/Users/jonat/workspace/wt/sm220/work/sm220-train
RS=$R1/artifacts/small-model
BLOCK=$R2/artifacts/small-model/sm135/sm135_block.py
SC=$R2/scripts/small_model_heldout.py
WRAP_IO=$S/sm216_train.py
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
TRACK=E89-F65e-F77a
SMALL=w64
REF=w8+s8hx8
F6=w8+lr2.16.4q6x8
EDGES=0,1,3,5,9,16,32,128,300,1000
BASE_SIO=$RS/sm205-io-lo-p2/expertium/$TRACK/master.pth          # next-family Small Instant-Only (sm205sio)
BASE_SIO_SHA=27311904cfaf1418a7d024848c8ae6c51036b72ead9544661691f0e0d9b19487
MAXREV_SMALL=40960              # SM197 sio's review cap per user (SM216 sc, SM217 sk0)
LOG=$G/launch-sm220-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Small recall-weighted seed check (SM220): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-240}   # hard cap in GPU minutes (expected about 115)
mkdir -p "$G" "$TR"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm220-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[sm220 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM220 STOP"; exit 1; }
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
  "$PY" "$QUEUE" run --owner sm220 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm220/launch-sm220-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
train() {  # train NAME BASE KAPPA SEED: one Small Instant-Only extra pass (one ticket, no snapshots: a failed or
           # stopped run restarts from scratch); SM217 sk0's command with only --out and --seed changed
  local name=$1 base=$2 kappa=$3 seed=$4
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  [ "$DRYRUN" = 1 ] || [ -s "$base" ] || { log "STOP: missing base $base"; return 1; }
  rm -rf "$TR/$name"
  [ "$DRYRUN" = 1 ] || : > "$G/train-$name.out"
  q 80 "train $name (extra pass: SM197's Instant-Only recipe, loss instant, kappa $kappa, $SMALL, session inputs, 5,000 gate users, max $MAXREV_SMALL reviews, seed $seed)" -- \
    bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $WRAP_IO --kappa $kappa --arm ctl --arch $SMALL --loss instant --source user_id:0 --base $base --out $TR/$name --max-reviews $MAXREV_SMALL --seed $seed --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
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
ref_users() {  # ref_users SET LABEL: users the reference run (SM217 sk0, origin/sm217) scored for that set and label
  git -C "$REPO" show "origin/sm217:artifacts/small-model/sm217/gpu/sm217-rows-$1.jsonl" | "$PY" -X utf8 -c "
import json, sys
n = set()
for line in sys.stdin:
    r = json.loads(line)
    if 'benchmark' in r and r['label'] == 'sk0/' + sys.argv[1] + '@e2s-query': n.add(r['user_id'])
print(len(n))" "$2" | tr -d '\r'
}
score() {  # score SET TAG PTH LABEL MINUTES: SM197's scoring (one model per ticket; up to 3 passes, retries at 0.92
           # for memory only); target = the users SM217's sk0 got on that set and label (723 / 761, not a hard 765)
  local set=$1 tag=$2 pth=$3 label=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm220-rows-decisive.jsonl;;
    732) pool=732; users=$USERS732; rows=$G/sm220-rows-732.jsonl;;
  esac
  target=$(ref_users "$set" "$label"); [ -n "$target" ] && [ "$target" -gt 0 ] || { log "STOP: no reference users for $set $label"; return 1; }
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label (session inputs) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS -u SM189_SOURCE SM179_INPUTS=session PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$SMALL:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target = SM217 sk0's)"
    cap=0.92
  done
  return 0
}

log "launch (DRYRUN=$DRYRUN, BUDGET_TOTAL=$BUDGET_TOTAL)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm220.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
for t in "$R1 $R1_COMMIT" "$R2 $R2_COMMIT"; do
  tree=${t% *}; want=${t#* }
  [ -z "$(git -C "$tree" status --porcelain rwkv scripts expertium)" ] || die "run tree $tree has source edits"
  [ "$(git -C "$tree" rev-parse --short=8 HEAD | tr -d '\r')" = "$want" ] || die "run tree $tree HEAD is not $want"
done
[ -z "$(git -C "$S" status --porcelain -- sm216_train.py sm220_check.py sm220_gpu_check.py sm220_report.py launch-sm220-gpu.sh users-decisive.json design.md)" ] || die "sm220 files have uncommitted edits"
[ "$(sha256sum "$BASE_SIO" | cut -c1-64)" = "$BASE_SIO_SHA" ] || die "next-family Small Instant-Only (sm205sio) changed"
[ "$(sha256sum "$WRAP_IO" | cut -c1-64)" = 2c2a39878e5899f5cf87f1183e0fa5cd6002332fdafe869a1a2ee80b41edfae8 ] || die "sm216_train.py changed"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run trees $R1_COMMIT / $R2_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 1. GPU smoke: the K 0 seed 2026 Small pass on the longest gate user; the scorer reproduces SM217's sk0 rows
if [ ! -e "$G/smoke-ok" ]; then
  q 20 "GPU smoke (Small K 0 seed 2026 extra pass on the longest gate user; scorer reproduces SM217 sk0's REF and F6 rows)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm220_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm220.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(grep '^{"ok"' "$G/smoke.out" | tail -1 | tr -d '\r' | cut -c1-600)"; }
fi
# 2. seed b of SM217 arm sk0: train, then score (732 REF, decisive REF, 732 F6 = the shipped Small format)
train sm220-sk0b "$BASE_SIO" 0 2026 || die "train sm220-sk0b"
M=$TR/sm220-sk0b/master.pth
score 732 sk0b "$M" $REF 20 || die "scoring sk0b 732 REF"
score decisive sk0b "$M" $REF 25 || die "scoring sk0b decisive REF"
score 732 sk0b "$M" $F6 25 || die "scoring sk0b 732 F6"
# 3. read-out (CPU)
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm220_report.py report ) > "$G/report.out" 2>&1
  rc=$?
  log "report exit $rc (0 decided, 2 pending): $(tr -d '\r' < "$G/report.out" | tr '\n' ' ' | cut -c1-900)"
fi
log "GPU minutes used: $(used_minutes)"
log "SM220 DONE"
