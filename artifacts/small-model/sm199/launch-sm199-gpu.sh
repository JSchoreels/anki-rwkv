#!/usr/bin/env bash
# Five-layer Tiny with a shared-bottleneck write-back (SM199), Option B (the matched from-scratch screen): every GPU
# step, then the CPU read-out (design.md sections 3-5). Suggested by Logic (Anki RWKV Discord). One detached launcher
# (SM190's pattern); every GPU step is one scripts/r01_queue.py ticket (owner sm199, claim gpu, cap 0.8; scorer retry
# passes 0.92 for memory only), purpose prefix "Five-layer Tiny with shared write-back (SM199): ".
#
#   DRYRUN=1 bash launch-sm199-gpu.sh     (prints the tickets, runs nothing, does not wait for SM198)
#   bash launch-sm199-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm199/artifacts/small-model/sm199/gpu/STOP  (no new ticket starts; a running
#         training is not interrupted (about 45-120 min, no snapshots); a stopped or failed training restarts from scratch)
# Log patterns: done "SM199 DONE", stopped or failed "SM199 STOP" (cause on an earlier line starting "STOP:").
# Start: waits (polling every 5 min) until the extra pass on Big (SM198) has ended: the last launch / end line of its log
# is "SM198 DONE" or "SM198 STOP". No GPU use before that.
# Order: GPU smoke (memory at 81,920 for both writer arms, else 40,960 for ALL arms; speed; scorer zero gate = stock at
# REF / T24) -> seed 2025: b25 (six-layer control) and a25 (five-layer + writer), each trained then scored (732 REF,
# decisive REF, 732 T24) -> interim read-out -> seed 2026: b26 and a26 (732 REF, decisive REF) -> c25 (six-layer + writer,
# report only; 732 REF, decisive REF, 732 T24) only if it fits the budget -> read-out (sm199_report.py report).
# Budget: BUDGET_TOTAL GPU minutes (default 840 = the 14 h hard stop): no ticket starts if the minutes used so far plus
# its expected minutes would cross it. Breaks: quiet.json windows (sm135_block.py) and gpu/STOP before every ticket.
# Do not edit scripts/ expertium/ rwkv/ of the run tree (wt/sm199-run) while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm199-run
RUN_COMMIT=${RUN_COMMIT_OVERRIDE:-a45887ad}
S=C:/Users/jonat/workspace/wt/sm199/artifacts/small-model/sm199
G=$S/gpu
W=C:/Users/jonat/workspace/wt/sm199/work
TR=$W/sm199-train
DUMP=$W/sm199-dump
CHECK=$W/sm199-check
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$R/scripts/small_model_heldout.py
TRAIN=$R/scripts/sm199_train.py
LOG198=C:/Users/jonat/workspace/wt/sm198/artifacts/small-model/sm198/gpu/launch-sm198-gpu.log
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive.json
USERSDEC_SHA=3edad607634df5a54c89224ae50fca3687437a0a3018df7c22dd7f7b79ee7c5f
FIVE=w64-c1-d1p1u1
SIX=w64-c1-d2p1u1
REF=w8+s8hx8
T24=w8+lr2.16.4q8x8
EDGES=0,1,3,5,9,16,32,128,300,1000
LOG=$G/launch-sm199-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Five-layer Tiny with shared write-back (SM199): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-840}
TRAIN_REVIEWS=222500000   # the 5,000 gate users at 81,920 reviews (SM189); an upper bound at 40,960
mkdir -p "$G" "$TR" "$DUMP"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm199-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM199 STOP"; exit 1; }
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
    stopped && return 1
    b=$(block)
    case "$b" in NOW*) log "quiet window on ($b); waiting"; sleep 300; continue;; esac
    [ "${b#NEXT }" -ge $(( $1 + 5 )) ] && return 0
    log "next quiet window in ${b#NEXT } min (< $1 + 5 min needed); waiting"; sleep 300
  done
}
fits() {  # fits MINUTES: the minutes used + MINUTES fit in BUDGET_TOTAL
  [ "$DRYRUN" = 1 ] && return 0
  [ $(( $(used_minutes) + $1 )) -le "$BUDGET_TOTAL" ]
}
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket; the command records its own start time
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || { log "STOP: gpu/STOP before: $purpose"; return 1; }
  fits "$minutes" || { log "STOP: GPU budget ($(used_minutes) used + $minutes expected > $BUDGET_TOTAL minutes) before: $purpose"; return 1; }
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm199 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm199/launch-sm199-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
sm198_ended() {  # the last launch / end line of SM198's log is an end line
  [ -f "$LOG198" ] && grep -E '\] launch \(DRYRUN=0\)|SM198 (DONE|STOP)' "$LOG198" | tail -1 | grep -qE 'SM198 (DONE|STOP)'
}
status_of() { [ -f "$TR/$1/result.json" ] && "$PY" -X utf8 -c "import json,sys; print(json.load(open(sys.argv[1])).get('status'))" "$TR/$1/result.json" | tr -d '\r' || echo none; }
train() {  # train TAG ARCH WRITER SEED MINUTES: one ticket, from scratch (no snapshots: restarts from scratch)
  local tag=$1 arch=$2 writer=$3 seed=$4 minutes=$5 name=sm199-$1
  [ "$(status_of "$name")" = complete ] && { log "$name already complete"; return 0; }
  q "$minutes" "train $tag ($arch, writer $writer, seed $seed, from scratch, 5,000 gate users, max $MAXREV reviews)" -- \
    bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START SM179_INPUTS=session PYTORCH_JIT=0 $PY -X utf8 $TRAIN --arch $arch --writer $writer --seed $seed --out $TR/$name --max-reviews $MAXREV --workers 6 --memory-fraction 0.8 --log-every 100" >> "$G/train-$name.out" 2>&1 || return 1
  [ "$DRYRUN" = 1 ] && return 0
  [ "$(status_of "$name")" = complete ] || { log "STOP: $name did not complete (see $G/train-$name.out)"; return 1; }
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
score() {  # score SET TAG ARCH LABEL WRITERS(0/1) MINUTES: one model per ticket; dumps (all scope) for REF; retry passes
  local set=$1 tag=$2 arch=$3 label=$4 wr=$5 minutes=$6 cap=0.8 pass n prev=-1 pool users rows target extra="" pth
  case "$set" in
    decisive) pool=1500; users=$USERSDEC; rows=$G/sm199-rows-decisive.jsonl; target=765;;
    732) pool=732; users=$USERS732; rows=$G/sm199-rows-732.jsonl; target=723;;
  esac
  pth=$TR/sm199-$tag/master.pth
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  [ "$wr" = 1 ] && extra="SM189_WRITERS=$TR/sm199-$tag/writers.pth SM189_PICARD=3"
  local dumpflags=""
  [ "$label" = "$REF" ] && dumpflags="--dump $DUMP/$set --dump-scope all"
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/$label@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag $label ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag at $label ($arch${extra:+, shared writer K=3}) on the $set set, pass $pass, cap $cap" -- bash -c "cd $R && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_SOURCE -u SM189_WRITER_WEIGHTS -u SM189_WRITERS SM179_INPUTS=session $extra PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=expertium:$arch:$pth --only $tag/$label --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES $dumpflags --time-limit 9000 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag $label ($set): $(users_for "$rows" "$tag/$label@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}
eta_line() {  # eta_line MINUTES_LEFT: the expected end, for the log
  "$PY" -X utf8 -c "import datetime, sys; print((datetime.datetime.now() + datetime.timedelta(minutes=int(sys.argv[1]))).strftime('%a %d %b %H:%M'))" "$1" | tr -d '\r'
}

log "launch (DRYRUN=$DRYRUN)"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm199.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm199_check.py sm199_gpu_check.py sm199_report.py launch-sm199-gpu.sh users-decisive.json design.md check-cpu-sm199.json)" ] || die "sm199 files have uncommitted edits"
[ "$(sha256sum "$USERSDEC" | cut -c1-64)" = "$USERSDEC_SHA" ] || die "users-decisive.json changed"
for f in five-cut.pth writers-init.pth; do [ -s "$CHECK/$f" ] || die "missing $CHECK/$f (rerun sm199_check.py cpu)"; done
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"

# 0. wait for the extra pass on Big (SM198) to end
if [ "$DRYRUN" = 1 ]; then
  log "DRYRUN: would wait for SM198 DONE / STOP in $LOG198"
else
  polls=0
  until sm198_ended; do
    stopped && die "gpu/STOP while waiting for SM198"
    [ $(( polls % 12 )) = 0 ] && log "waiting for the extra pass on Big (SM198) to end (SM198 DONE / STOP in its log; polling every 5 min)"
    polls=$(( polls + 1 ))
    sleep 300
  done
  log "SM198 ended: $(grep -E 'SM198 (DONE|STOP)' "$LOG198" | tail -1 | tr -d '\r')"
fi

# 1. GPU smoke: training memory (cap for all arms), speed, scorer zero gate = stock at REF / T24
if [ ! -e "$G/smoke-ok" ]; then
  q 25 "GPU smoke (writer arms' memory on the longest gate user at 81,920 / 40,960, 20-user speed probes, scorer zero gate = stock at REF and T24 on 3 users)" -- \
    bash -c "cd $S && PYTORCH_JIT=0 $PY -X utf8 sm199_gpu_check.py" >> "$G/smoke.out" 2>&1 || die "GPU smoke failed (gpu/check-gpu-sm199.json, $G/smoke.out)"
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-ok"; log "smoke: $(tail -1 "$G/smoke.out" | tr -d '\r' | cut -c1-400)"; }
fi
MAXREV=$([ "$DRYRUN" = 1 ] && echo 81920 || cat "$G/max-reviews" | tr -d '\r')
case "$MAXREV" in 81920|40960) ;; *) die "gpu/max-reviews is '$MAXREV'";; esac
# expected training minutes from the smoke's 20-user speed probes (x 1.15 + 5 start-up); defaults 110 / 50
read -r MIN_A MIN_B <<< "$("$PY" -X utf8 -c "
import json, sys
try:
    r = json.load(open(sys.argv[1]))
    a, b = r['G2b_a_20users']['reviews_per_second'], r['G2b_b_20users']['reviews_per_second']
    print(round(int(sys.argv[2]) / a / 60 * 1.15 + 5), round(int(sys.argv[2]) / b / 60 * 1.15 + 5))
except Exception:
    print(110, 50)" "$G/check-gpu-sm199.json" "$TRAIN_REVIEWS" | tr -d '\r')"
MIN_C=$(( MIN_A * 105 / 100 ))
LEFT=$(( MIN_B + 47 + MIN_A + 115 + MIN_B + 32 + MIN_A + 55 ))
log "cap $MAXREV reviews per user; expected training minutes a $MIN_A, b $MIN_B, c $MIN_C; primary arms left about $LEFT GPU min (+ c $(( MIN_C + 115 )) if it fits): ETA SM199 DONE about $(eta_line $(( LEFT + MIN_C + 115 + 20 ))) with c, $(eta_line $(( LEFT + 15 ))) without"

# 2. seed 2025: control b25, then five-layer + writer a25 (each scored 732 REF, decisive REF, 732 T24)
train b25 $SIX none 2025 "$MIN_B" || die "train b25"
score 732 b25 $SIX $REF 0 12 || die "scoring b25 REF 732"
score decisive b25 $SIX $REF 0 20 || die "scoring b25 REF decisive"
score 732 b25 $SIX $T24 0 15 || die "scoring b25 T24 732"
train a25 $FIVE shared24 2025 "$MIN_A" || die "train a25"
score 732 a25 $FIVE $REF 1 25 || die "scoring a25 REF 732"
score decisive a25 $FIVE $REF 1 30 || die "scoring a25 REF decisive"
score 732 a25 $FIVE $T24 1 60 || die "scoring a25 T24 732"
[ "$DRYRUN" = 1 ] || { ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm199_report.py report --no-dumps ) > "$G/report-2025.out" 2>&1; log "seed 2025 read-out (no dumps; seed 2026 pending), a25 vs b25 set / change / CI: $(grep 'primary seed 2025' "$S/sm199-result.md" 2>/dev/null | head -3 | cut -d'|' -f3,7,8 | tr -d '\r' | tr '\n' ';' | cut -c1-300)"; }
# 3. seed 2026: b26, a26 (732 REF, decisive REF)
train b26 $SIX none 2026 "$MIN_B" || die "train b26"
score 732 b26 $SIX $REF 0 12 || die "scoring b26 REF 732"
score decisive b26 $SIX $REF 0 20 || die "scoring b26 REF decisive"
train a26 $FIVE shared24 2026 "$MIN_A" || die "train a26"
score 732 a26 $FIVE $REF 1 25 || die "scoring a26 REF 732"
score decisive a26 $FIVE $REF 1 30 || die "scoring a26 REF decisive"
log "primary arms scored; GPU minutes so far $(used_minutes)"
# 4. c25 (report only), only if its training and three scorings fit the budget
if [ "$DRYRUN" = 1 ] || fits $(( MIN_C + 115 )); then
  train c25 $SIX shared24 2025 "$MIN_C" || die "train c25"
  score 732 c25 $SIX $REF 1 25 || die "scoring c25 REF 732"
  score decisive c25 $SIX $REF 1 30 || die "scoring c25 REF decisive"
  score 732 c25 $SIX $T24 1 60 || die "scoring c25 T24 732"
else
  log "c25 skipped: $(used_minutes) GPU minutes used + $(( MIN_C + 115 )) expected > $BUDGET_TOTAL (report only arm)"
fi
# 5. read-out
if [ "$DRYRUN" != 1 ]; then
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm199_report.py report ) > "$G/report.out" 2>&1
  log "report exit $? (0 decided, 2 pending): $(grep -m2 '^\*\*' "$S/sm199-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
fi
log "GPU minutes used: $(used_minutes)"
log "SM199 DONE"
