#!/usr/bin/env bash
# Big Instant-Only cool-down with session inputs (SM188): every GPU step, then the CPU read-out (design.md). One detached
# launcher (SM187's, adapted); every GPU step is one scripts/r01_queue.py ticket (owner sm188, claim gpu; training at the
# recipe's cap 0.8, scorer 0.8 then 0.92 only for memory retry passes), purpose prefix
# "Big Instant-Only cool-down with session inputs (SM188): ".
# Chain: Big Instant-Only = the show-time instant-only big model (SM99) = the show-time big model (SM91s2) + two
# instant-only big-model epochs (curve loss weight 0, shuffle seeds 2 and 3); the arm repeats both with the 6 session inputs.
#
#   DRYRUN=1 bash launch-sm188-gpu.sh     (prints the tickets, runs nothing)
#   bash launch-sm188-gpu.sh              (detached: see HANDOFF.md for the WMI line; rerun = resume)
#   stop: touch C:/Users/jonat/workspace/wt/sm188/artifacts/small-model/sm188/gpu/STOP  (a running training snapshots at
#         the next user boundary (snapshots every 50 users) and exits; no new ticket starts; running this launcher
#         again resumes)
# Log patterns: done "SM188 DONE", stopped or failed "SM188 STOP" (cause on an earlier line starting "STOP:"),
# control choice "G0 control reproduction:".
# Order: the launcher first waits for SM187's launcher to end (its gpu/launcher-end file), so SM187's decisive-set
# scoring tickets run first.
# Control: if G0 fails, the matched control arm (sm188-big-ctl-e1, -e2) runs after the session arm (pre-approved,
# design.md); CONTROL_ARM=0 turns that off. BUDGET_TOTAL (GPU minutes, default 1800 = 30 h): the control arm starts
# only if the minutes used so far + 2 x MIN_EPOCH fit.
# Breaks: quiet.json windows of scope all / gpu (sm135_block.py): no ticket starts inside or within its expected length
# of a window; a running training is snapshot-stopped <= 2 min before one and resumed after it.
# Do not edit scripts/ expertium/ rwkv/ of the run tree (wt/sm179-run) or the scorer tree (wt/sm187-run) while this runs.
set -u
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
QUEUE=C:/Users/jonat/workspace/anki-rwkv/scripts/r01_queue.py
R=C:/Users/jonat/workspace/wt/sm179-run
RUN_COMMIT=cd220759
SR=C:/Users/jonat/workspace/wt/sm187-run
SCORE_COMMIT=05c20ad5   # SM187's scorer tree + HELDOUT_EXTRA_LABEL_DB (11-30 decisive-set fix)
S=C:/Users/jonat/workspace/wt/sm188/artifacts/small-model/sm188
S187=C:/Users/jonat/workspace/wt/sm187/artifacts/small-model/sm187
G=$S/gpu
DUMP=C:/Users/jonat/workspace/wt/sm188/work/sm188-dump
RUN=$S/sm188_run.py
PREP=$S/sm188_prepare.py
BLOCK=$R/artifacts/small-model/sm135/sm135_block.py
SC=$SR/scripts/small_model_heldout.py
RS=$R/artifacts/small-model
USERS732=C:/Users/jonat/workspace/wt/sm72s/artifacts/small-model/sm72s/eval-users-732-fit.json
USERSDEC=$S/users-decisive-big.json
# the decisive users are train users of the 8k split: their labels are not in the run's label DB; SM187's
# sm187_labels.py built them with the same builder (wt/sm187 check-labels-*.json)
LABELS=C:/Users/jonat/workspace/wt/sm187/work/label-db-decisive-big
TRACK=big-inst
REL=C:/Users/jonat/workspace/wt/sm99/artifacts/small-model/sm99-big-inst-e2/expertium/$TRACK/master.pth
REL_SHA=c49e45d698194da033caa1231f598f875922a4a2a3e921714a3fd433d37e5768
EDGES=0,1,3,5,9,16,32,128,300,1000
LOG=$G/launch-sm188-gpu.log
MINF=$G/gpu-minutes.jsonl
P="Big Instant-Only cool-down with session inputs (SM188): "
DRYRUN=${DRYRUN:-0}
BUDGET_TOTAL=${BUDGET_TOTAL:-1800}   # GPU minutes in all (30 h)
CONTROL_ARM=${CONTROL_ARM:-1}        # pre-approved: a failed G0 runs the matched control arm
MIN_EPOCH=${MIN_EPOCH:-450}          # one epoch: SM187's session epoch 415.5 min (14,855 reviews/s) + start-up
mkdir -p "$G"
[ "$DRYRUN" = 1 ] && { LOG=$G/launch-sm188-gpu-dryrun.log; MINF=$G/gpu-minutes-dryrun.jsonl; : > "$LOG"; : > "$MINF"; }
END187=$S187/gpu/launcher-end   # SM187's launcher writes it at SM187 DONE / STOP
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "STOP: $*"; log "SM188 STOP"; exit 1; }
block() { "$PY" -X utf8 "$BLOCK" | tr -d '\r'; }
stopped() { [ -e "$G/STOP" ]; }
result_status() { R2="$RS/$1/expertium/$TRACK/result.json" "$PY" -X utf8 -c "
import json, os
p = os.environ['R2']
print(json.load(open(p)).get('status') if os.path.exists(p) else 'none')" | tr -d '\r'; }
done_in() { [ "$(result_status "$1")" = complete ]; }
used_minutes() { "$PY" -X utf8 -c "
import json, sys
try:
    print(round(sum(json.loads(l)['minutes'] for l in open(sys.argv[1]))))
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
    stopped && return 1
    b=$(block)
    case "$b" in NOW*) log "quiet window on ($b); waiting"; sleep 300; continue;; esac
    [ "${b#NEXT }" -ge $(( $1 + 5 )) ] && return 0
    log "next quiet window in ${b#NEXT } min (< $1 + 5 min needed); waiting"; sleep 300
  done
}
q() {  # q MINUTES PURPOSE -- CMD...: one queue ticket; the command records its own start time for the GPU minutes
  local minutes=$1 purpose=$2; shift 3
  wait_free "$minutes" || return 1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN ticket ($minutes min): $purpose"; echo "    cmd: $*" >> "$LOG"; return 0; fi
  log "ticket: $purpose (expected $minutes min)"
  "$PY" "$QUEUE" run --owner sm188 --purpose "$P$purpose" --claim gpu --expected-minutes "$minutes" \
    --launched-by "detached launcher sm188/launch-sm188-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0" "$@"
  local rc=$?; note_minutes "$purpose" "$G/.t0"; log "exit $rc: $purpose"; return $rc
}
envof() { [ -n "$1" ] && echo "SM179_INPUTS=$1" || echo "-u SM179_INPUTS"; }
train() {  # train FOLDER INPUTS MINUTES [STOP_AT_FILE]: run (resumes from a snapshot) until complete (or, with
           # STOP_AT_FILE, until that file exists: then a snapshot stop); snapshot stop on STOP / a quiet window
  local f=$1 m=$2 minutes=$3 stop_at=${4:-} pid b why sent e
  e=$(envof "$m")
  while ! done_in "$f"; do
    stopped && return 1
    [ -n "$stop_at" ] && [ -e "$stop_at" ] && return 0
    wait_free 30 || return 1
    if [ "$DRYRUN" = 1 ]; then log "DRYRUN train $f (SM179_INPUTS=${m:-unset}, ~$minutes min${stop_at:+, until $(basename "$(dirname "$stop_at")")})"
      echo "    cmd: env $e RWKV_DELETED_CARDS=neighbour SM179_CODE=$R $PY -X utf8 $RUN run --out $RS/$f" >> "$LOG"; return 0; fi
    log "train: $f (SM179_INPUTS=${m:-unset}, expected ~$minutes min${stop_at:+, until $(basename "$(dirname "$stop_at")")})"
    ( cd "$R" && "$PY" "$QUEUE" run --owner sm188 --purpose "${P}train $f" --claim gpu --expected-minutes "$minutes" \
      --launched-by "detached launcher sm188/launch-sm188-gpu.sh" -- bash -c 'date +%s > "$0"; exec "$@"' "$G/.t0-$f" \
      env $e RWKV_DELETED_CARDS=neighbour SM179_CODE=$R "$PY" -X utf8 "$RUN" run --out "$RS/$f" ) >> "$G/train-$f.out" 2>&1 &
    pid=$!
    sent=0
    while kill -0 "$pid" 2>/dev/null; do
      b=$(block); why=""
      stopped && why="STOP file"
      { [[ "$b" == NOW* ]] || { [[ "$b" == NEXT* ]] && [ "${b#NEXT }" -le 2 ]; }; } && why="quiet window ($b)"
      [ -n "$stop_at" ] && [ -e "$stop_at" ] && why="reached $(basename "$(dirname "$stop_at")")"
      if [ -n "$why" ] && [ $sent = 0 ]; then
        log "snapshot stop of $f ($why)"; ( cd "$R" && env $e RWKV_DELETED_CARDS=neighbour SM179_CODE=$R "$PY" -X utf8 "$RUN" stop --out "$RS/$f" > /dev/null 2>&1 ); sent=1
      fi
      sleep 30
    done
    wait "$pid"; local rc=$?; note_minutes "train $f" "$G/.t0-$f"; log "exit $rc: train $f"
    [ -n "$stop_at" ] && [ -e "$stop_at" ] && return 0
    done_in "$f" && break
    [ $sent = 0 ] && { log "STOP: $f ended without completing and without a stop request (see $G/train-$f.out)"; return 1; }
  done
  [ "$DRYRUN" = 1 ] || log "$f complete: $("$PY" -X utf8 -c "import json; r=json.load(open(r'$RS/$f/expertium/$TRACK/result.json')); print(f\"{r.get('review_presentations',0):,} reviews, {r.get('training_seconds',0)/60:.1f} min, {r.get('reviews_per_second',0):,.0f} reviews/s, peak allocated {r.get('peak_allocated_mib',0):,.0f} MiB, reserved {r.get('peak_reserved_mib',0):,.0f} MiB, process tree RSS {r.get('peak_process_tree_rss_mib',0):,.0f} MiB, update offset end {r.get('update_offset_end')}, trained {str(r.get('trained_parameter_sha256'))[:12]}\")" | tr -d '\r')"
  return 0
}
smoke() {  # smoke FOLDER INPUTS
  [ -e "$G/smoke-$1-ok" ] && return 0
  q 10 "trainer smoke of $1 (2 users x 512 reviews, scratch copy)" -- bash -c "cd $R && env $(envof "$2") RWKV_DELETED_CARDS=neighbour SM179_CODE=$R $PY -X utf8 $RUN smoke --out $RS/$1" >> "$G/smoke.out" 2>&1 \
    || { log "STOP: smoke of $1 failed (see $G/smoke.out)"; return 1; }
  [ "$DRYRUN" = 1 ] || { touch "$G/smoke-$1-ok"; log "smoke $1: $(grep '"smoke"' "$G/smoke.out" | tail -1 | cut -c1-200 | tr -d '\r')"; }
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
score() {  # score SET TAG PTH INPUTS MINUTES: REF through fork::, show-time inputs, with the dump; retry passes at 0.92
  local set=$1 tag=$2 pth=$3 m=$4 minutes=$5 cap=0.8 pass n prev=-1 pool users rows target dump xl=""
  case "$set" in
    decisive) pool=2225; users=$USERSDEC; rows=$G/sm188-rows-decisive.jsonl; target=765; xl="HELDOUT_EXTRA_LABEL_DB=$LABELS";;
    732) pool=732; users=$USERS732; rows=$G/sm188-rows-732.jsonl; target=723;;
  esac
  dump=$DUMP/$set
  [ "$DRYRUN" = 1 ] || [ -s "$pth" ] || { log "STOP: missing checkpoint $pth"; return 1; }
  for pass in 1 2 3; do
    n=$([ "$DRYRUN" = 1 ] && echo 0 || users_for "$rows" "$tag/w8+s8hx8@e2s-query")
    [ "$n" -ge "$target" ] && break
    [ "$n" = "$prev" ] && { log "$tag ($set): no progress in the last pass, $n users; moving on"; break; }
    prev=$n
    q "$minutes" "scoring $tag (REF, fork::, inputs ${m:-none}, dump) on the $set set, pass $pass, cap $cap" -- bash -c "cd $SR && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS $(envof "$m") $xl PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=$cap $PY -X utf8 $SC --pool $pool --users-file $users --model $tag=fork::$pth --only $tag/w8+s8hx8 $SCORE_FLAGS --dump $dump --time-limit 7200 --out $rows" >> "$G/score.out" 2>&1 || return 1
    [ "$DRYRUN" = 1 ] && break
    log "$tag ($set): $(users_for "$rows" "$tag/w8+s8hx8@e2s-query") users scored (target $target)"
    cap=0.92
  done
  return 0
}
long_users() {  # long_users SET TAG PTH INPUTS: the users that ran out of memory with --dump / --prior-buckets, rescored
                # without them (+ the longest scored user as an exact equality check), merged by sm188_long.py
  local set=$1 tag=$2 pth=$3 m=$4 uf=$G/users-$1-long-$2.json lf=$G/sm188-rows-$1-long.jsonl rows=$G/sm188-rows-$1.jsonl n pool users xl=""
  case "$set" in
    decisive) pool=2225; users=$USERSDEC; xl="HELDOUT_EXTRA_LABEL_DB=$LABELS";;
    732) pool=732; users=$USERS732;;
  esac
  [ "$DRYRUN" = 1 ] && { log "DRYRUN long_users $set $tag"; return 0; }
  n=$("$PY" -X utf8 "$S/sm188_long.py" users --tag "$tag" --rows "$rows" --users-file "$users" --out "$uf" | tr -d '\r')
  [ "$n" = 0 ] && return 0
  q 20 "scoring $tag (REF, fork::, inputs ${m:-none}, no dump, no prior buckets) on the $n $set-set users that ran out of memory + 1 check user, cap 0.92" -- bash -c "cd $SR && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS $(envof "$m") $xl PYTORCH_JIT=0 HELDOUT_GPU_MEMORY_FRACTION=0.92 $PY -X utf8 $SC --pool $pool --users-file $uf --model $tag=fork::$pth --only $tag/w8+s8hx8 --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --time-limit 3600 --out $lf" >> "$G/score.out" 2>&1 || return 1
  log "$tag ($set, long users): $("$PY" -X utf8 "$S/sm188_long.py" merge --tag "$tag" --rows "$rows" --long "$lf" --out "$uf" 2>&1 | tr -d '\r')"
}
read_out() {  # the CPU report (about a minute)
  [ "$DRYRUN" = 1 ] && { log "DRYRUN report"; return 0; }
  ( cd "$S" && OMP_NUM_THREADS=2 "$PY" -X utf8 sm188_report.py report ) > "$G/report.out" 2>&1
  local rc=$?
  log "report exit $rc (0 decided, 2 pending): $(grep -m2 '^\*\*' "$S/sm188-result.md" 2>/dev/null | tr -d '\r' | tr '\n' ' ')"
}
arm_end() { echo "$RS/sm188-big-$1-e2/expertium/$TRACK/master.pth"; }
g0() {  # the control reproduction check (once; result in gpu/g0-done)
  local snap=$RS/sm188-big-ctlcheck/expertium/$TRACK/snapshots/users-00100/snapshot.json
  [ -e "$G/g0-done" ] && return 0
  ls "$RS"/sm188-big-ctlcheck/attempts/*/expertium/$TRACK/snapshots/users-00100/snapshot.json > /dev/null 2>&1 \
    || train sm188-big-ctlcheck "" 25 "$snap" || return 1
  if [ "$DRYRUN" = 1 ]; then log "DRYRUN: sm188_check.py ctl"; return 0; fi
  "$PY" -X utf8 "$S/sm188_check.py" ctl >> "$LOG" 2>&1 && echo pass > "$G/g0-done" || echo fail > "$G/g0-done"
}
g0_result() { local r; r=$(cat "$G/g0-done" 2>/dev/null | tr -d '\r'); echo "${r:-pass}"; }

epoch2() {  # epoch2 ARM: prepare the arm's epoch-2 folder from its finished epoch 1 (once), then the pair check
  [ "$DRYRUN" = 1 ] && { log "DRYRUN: sm188_prepare.py p1 --epoch 2 --arm $1"; return 0; }
  [ -f "$RS/sm188-big-$1-e2/decay.json" ] || "$PY" -X utf8 "$PREP" p1 --epoch 2 --arm "$1" --root "$R" >> "$LOG" 2>&1 || return 1
  "$PY" -X utf8 "$PREP" pair --root "$R" >> "$LOG" 2>&1
}
wait_sm187() {  # SM187's decisive-set scoring tickets go first: wait until its launcher wrote gpu/launcher-end
  [ "$DRYRUN" = 1 ] && return 0
  [ -e "$END187" ] && return 0
  log "waiting for SM187's launcher to end ($END187)"
  while [ ! -e "$END187" ]; do stopped && return 1; sleep 120; done
  log "SM187's launcher ended; starting"
}

log "launch (DRYRUN=$DRYRUN)"
# preconditions: CPU proofs, the pair check, both trees clean at their commits, the SM188 scripts committed, the
# release model (control) unchanged, the decisive label DB checked
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S/check-cpu-sm188.json'))['all_ok'] else 1)" || die "CPU proofs not ALL OK"
"$PY" -X utf8 "$PREP" pair --root "$R" >> "$LOG" 2>&1 || die "pair check failed"
[ -z "$(git -C "$R" status --porcelain rwkv scripts expertium)" ] || die "run tree has source edits"
[ "$(git -C "$R" rev-parse --short=8 HEAD | tr -d '\r')" = "$RUN_COMMIT" ] || die "run tree HEAD is not $RUN_COMMIT"
[ -z "$(git -C "$SR" status --porcelain rwkv scripts expertium)" ] || die "scorer tree has source edits"
[ "$(git -C "$SR" rev-parse --short=8 HEAD | tr -d '\r')" = "$SCORE_COMMIT" ] || die "scorer tree HEAD is not $SCORE_COMMIT"
[ -z "$(git -C "$S" status --porcelain -- sm188_run.py sm188_prepare.py sm188_report.py sm188_check.py sm188_updates.py sm188_long.py launch-sm188-gpu.sh users-decisive-big.json design.md)" ] || die "sm188 files have uncommitted edits"
[ "$(sha256sum "$REL" | cut -c1-64)" = "$REL_SHA" ] || die "the show-time instant-only big model (SM99) master changed"
"$PY" -X utf8 -c "import json, sys; sys.exit(0 if json.load(open(r'$S187/check-labels-check.json'))['ok'] and json.load(open(r'$S187/check-labels-verify.json'))['ok'] else 1)" || die "decisive label DB not checked (sm187_labels.py check / verify)"
log "commit $(git -C "$S" rev-parse --short HEAD | tr -d '\r'), run tree $RUN_COMMIT, scorer tree $SCORE_COMMIT, GPU minutes so far $(used_minutes), budget $BUDGET_TOTAL"
SCORE_FLAGS="--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES"

# 0. SM187's scoring first
wait_sm187 || die "stopped while waiting for SM187"
# 1. trainer smoke of the session arm's epoch 1
smoke sm188-big-ses-e1 session || die "smoke"
# 2. G0: SM99's epoch 1 reproduced in the run tree (flag unset) to its 100-user snapshot, compared bit for bit
g0 || die "G0 training"
G0=$(g0_result)
log "G0 control reproduction: $G0 ($( [ "$G0" = pass ] && echo 'the show-time instant-only big model (SM99) is the control' || echo 'FAILED: the matched control arm sm188-big-ctl runs after the session arm'))"
if [ "$G0" != pass ] && [ "$CONTROL_ARM" != 1 ]; then
  die "G0 failed (check-ctl-sm188.json) and CONTROL_ARM=0"
fi
# 3. the session arm: epoch 1, then epoch 2 from its master
train sm188-big-ses-e1 session $MIN_EPOCH || die "train sm188-big-ses-e1"
epoch2 ses || die "prepare / pair sm188-big-ses-e2"
train sm188-big-ses-e2 session $MIN_EPOCH || die "train sm188-big-ses-e2"
# 3b. only if G0 failed: the matched control arm (same two epochs, flag unset, same run tree)
if [ "$G0" != pass ]; then
  U=$(used_minutes)
  [ "$DRYRUN" = 1 ] || done_in sm188-big-ctl-e1 || [ -d "$RS/sm188-big-ctl-e1/expertium" ] || [ $(( U + 2 * MIN_EPOCH )) -le "$BUDGET_TOTAL" ] \
    || die "control arm not started (budget: $U GPU minutes used + $(( 2 * MIN_EPOCH )) > $BUDGET_TOTAL)"
  [ "$DRYRUN" = 1 ] || [ -f "$RS/sm188-big-ctl-e1/decay.json" ] || "$PY" -X utf8 "$PREP" p1 --epoch 1 --arm ctl --root "$R" >> "$LOG" 2>&1 || die "prepare sm188-big-ctl-e1"
  [ "$DRYRUN" = 1 ] || "$PY" -X utf8 "$PREP" pair --root "$R" >> "$LOG" 2>&1 || die "pair check failed after preparing sm188-big-ctl-e1"
  train sm188-big-ctl-e1 "" $MIN_EPOCH || die "train sm188-big-ctl-e1"
  epoch2 ctl || die "prepare / pair sm188-big-ctl-e2"
  train sm188-big-ctl-e2 "" $MIN_EPOCH || die "train sm188-big-ctl-e2"
  CT=sm188-big-ctl; CTP=$(arm_end ctl)
else
  CT=sm99-big-inst-release; CTP=$REL
fi
# 4. scoring: 732 set, then the Big decisive users (control first, then the arm)
score 732 $CT "$CTP" "" 70 || die "scoring $CT on the 732 set"
score 732 sm188-big-ses "$(arm_end ses)" session 70 || die "scoring sm188-big-ses on the 732 set"
score decisive $CT "$CTP" "" 70 || die "scoring $CT on the Big decisive users"
score decisive sm188-big-ses "$(arm_end ses)" session 70 || die "scoring sm188-big-ses on the Big decisive users"
# 4b. users that ran out of memory with the dump: once more without it (memory only; the benchmark numbers are unchanged)
for st in 732 decisive; do
  long_users $st $CT "$CTP" "" || log "long-user rescoring of $CT on the $st set failed (see $G/score.out); going on"
  long_users $st sm188-big-ses "$(arm_end ses)" session || log "long-user rescoring of sm188-big-ses on the $st set failed (see $G/score.out); going on"
done
read_out
log "GPU minutes used: $(used_minutes)"
log "SM188 DONE"
