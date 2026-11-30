#!/bin/bash
# Session inputs timing: before = fork main 3083f288f + the bench file only, after = rwkv-session-inputs.
# Release test binaries, synthetic collection, one rayon thread, alternating order, 3 rounds.
S=/c/Users/jonat/AppData/Local/Temp/claude/eefeeb6d2df69e2b/41a2947b-8da0-4ee6-a033-bc96eb42a697/scratchpad/si
cd /c/Users/jonat/workspace/wt/fork-lowrank-speed/rslib
probe() {
  echo "cpu_load_percent=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average" 2>/dev/null | tr -d '\r')"
}
export RAYON_NUM_THREADS=1 ANKI_RWKV_SESSION_BENCH_REVIEWS=1000000 ANKI_RWKV_SESSION_BENCH_CARDS=20000 ANKI_RWKV_SESSION_BENCH_REPLAY=20000 ANKI_RWKV_SESSION_BENCH_SAMPLES=5
for round in 1 2 3; do
  if [ $round = 2 ]; then order="after before"; else order="before after"; fi
  for b in $order; do
    echo "=== $(date '+%F %T') round=$round binary=$b"; probe
    $S/bin/rel-$b.exe --ignored --nocapture --exact rwkv::session_inputs_tests::rwkv_session_inputs_bench 2>&1 | grep -E "^(features|replay|reviews=)|panicked"
  done
done
echo "=== done $(date '+%F %T')"; probe
