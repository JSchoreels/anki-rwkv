#!/usr/bin/env bash
# speed-0093: one timing block = one run of every arm of MODEL, in the order rotated by BLOCK (C T A N, T A N C, ...).
# Runs inside ONE r01_queue.py --timing ticket (launch-speed0093-gpu.sh). Skips runs already complete (resume after a
# reboot) and arms marked failed (gpu/fail-MODEL-ARM). A failed control run ends the block with exit 1; a failed
# candidate run marks its arm failed (its later runs are skipped) and the block goes on.
#   bash speed_block.sh MODEL BLOCK
set -u
MODEL=$1; BLOCK=$2
PY=C:/Users/jonat/workspace/anki-rwkv/.venv/Scripts/python.exe
S=C:/Users/jonat/workspace/wt/speed-0093/artifacts/diagnostics/speed-0093
G=$S/gpu
LOG=$G/launch-speed0093-gpu.log
log() { echo "[speed0093 $(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
status() { "$PY" -X utf8 -c "
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import speed_run as s
p = s.folder(sys.argv[2], sys.argv[3], int(sys.argv[4])) / 'expertium' / s.ARMS[sys.argv[3]] / 'result.json'
print(json.load(open(p)).get('status') if p.exists() else 'none')" "$S" "$MODEL" "$1" "$BLOCK" | tr -d '\r'; }
summary() { "$PY" -X utf8 -c "
import json, sys
sys.path.insert(0, sys.argv[1])
import speed_run as s
r = json.load(open(s.folder(sys.argv[2], sys.argv[3], int(sys.argv[4])) / 'expertium' / s.ARMS[sys.argv[3]] / 'result.json'))
print(f\"{r['review_presentations']:,} reviews, {r['training_seconds']:.1f} s, {r['reviews_per_second']:,.0f} reviews/s, peak allocated {r['peak_allocated_mib']:,.0f} MiB, weights {r['trained_parameter_sha256'][:12]}\")" "$S" "$MODEL" "$1" "$BLOCK" | tr -d '\r'; }
ARMS=(C T A N)
k=$(( (BLOCK - 1) % 4 ))
ORDER=("${ARMS[@]:$k}" "${ARMS[@]:0:$k}")
cpu=$("$PY" -X utf8 "$S/speed_wait.py" cpu | tr -d '\r'); log "block $MODEL b$BLOCK start (order ${ORDER[*]}), system CPU ${cpu}%"
for arm in "${ORDER[@]}"; do
  [ -e "$G/STOP" ] && { log "STOP file present; block $MODEL b$BLOCK left unfinished"; exit 1; }
  [ "$(status $arm)" = complete ] && { log "$MODEL-$arm-b$BLOCK already complete; skipped"; continue; }
  [ -e "$G/fail-$MODEL-$arm" ] && { log "$MODEL-$arm-b$BLOCK skipped (arm marked failed)"; continue; }
  "$PY" -X utf8 "$S/speed_run.py" prepare --model "$MODEL" --arm "$arm" --block "$BLOCK" > /dev/null || { log "prepare $MODEL-$arm-b$BLOCK failed"; exit 1; }
  ( env -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u RWKV_NO_JIT SM179_INPUTS=session RWKV_DELETED_CARDS=neighbour PYTHONDONTWRITEBYTECODE=1 \
      "$PY" -X utf8 "$S/speed_run.py" run --model "$MODEL" --arm "$arm" --block "$BLOCK" ) > "$G/train-$MODEL-$arm-b$BLOCK.out" 2>&1
  rc=$?
  if [ "$rc" = 0 ] && [ "$(status $arm)" = complete ]; then
    log "$MODEL-$arm-b$BLOCK complete: $(summary $arm)"
  else
    log "$MODEL-$arm-b$BLOCK FAILED (exit $rc; see gpu/train-$MODEL-$arm-b$BLOCK.out): $(grep -E 'Error|error' "$G/train-$MODEL-$arm-b$BLOCK.out" | tail -1 | cut -c1-200 | tr -d '\r')"
    [ "$arm" = C ] && exit 1
    echo "run b$BLOCK exit $rc" > "$G/fail-$MODEL-$arm"
  fi
done
log "block $MODEL b$BLOCK done"
exit 0
