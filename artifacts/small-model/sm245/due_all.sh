#!/bin/bash
# Fork due-count stability check on the copied histories h*.colpkg of $1 (scratch, aggregate output only). Skips finished ones.
export S="$1" D=C:/Users/jonat/workspace/wt/sm234-read/artifacts/small-model/sm245
one() { [ -s "$S/h$1.json" ] || bash $D/run_py.sh qt/tools/rwkv_due_stability.py --backup-copy "$S/h$1.colpkg" --models sm113 sm242io sm130io sm243io --output "$S/h$1.json" > "$S/h$1.out" 2>&1; }; export -f one
seq 0 21 | xargs -P 5 -I{} bash -c "one {}"; ls "$S"/*.json | wc -l
