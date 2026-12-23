"""Read-out for design.md: medians per setup, fix = new pair + SM113 alone, against today's pair."""
import json
from pathlib import Path
from statistics import median as M
H = Path(__file__).resolve().parent
for name in ("one", "default"):
    d = json.loads((H / f"result-{name}.json").read_text()); R = d["rows"]
    ms = lambda k, f: M(r[f][k] for r in R) / 1e6
    today, new, q = ({f: ms(k, f) for f in ("refresh_ns", "update_ns")} for k in range(3))
    one = M(r["one_card_ns"] for r in R) / 1e6
    rep = [min(x) / 1e9 for x in d["replay_ns"]]
    S = [r["saved"] for r in R if r["saved"]]
    sv = [[M(s[k][f] for s in S) / 1e6 for f in ("save_ns", "load_ns")] for k in range(3)]
    print(f"== {name} thread(s): {d['reviews']} reviews, {d['cards']} cards")
    print(" setup            answer ms  queue ms  replay s  reviews/s  save ms  load ms  bytes")
    for n, k, u in (("today", 0, today), ("new pair", 1, new), ("SM113 alone", 2, q)):
        print(f" {n:15} {u['update_ns']:9.3f} {u['refresh_ns']:9.2f} {rep[k]:9.2f} {d['reviews'] / rep[k]:10.0f} {sv[k][0]:8.2f} {sv[k][1]:8.2f} {d['bytes'][k]}")
    a = today["update_ns"] + today["refresh_ns"]
    b = new["update_ns"] + q["update_ns"] + q["refresh_ns"] + one
    print(f" one card on screen {one:.3f} ms | answer + refresh: today {a:.2f} ms, fix {b:.2f} ms, ratio {b / a:.3f} | added per answer {q['update_ns']:.3f} ms")
    print(f" replay fix/today {(rep[1] + rep[2]) / rep[0]:.3f} | state fix/today {(d['bytes'][1] + d['bytes'][2]) / d['bytes'][0]:.3f}")
    if name == "one":
        for k, n in ((0, "today"), (1, "new pair")):
            for s in (5, 60, 600):
                I = [i for r in R for i in r["idle"] if i["setup"] == k and i["seconds"] == s]
                print(f" idle {n:9} {s:4} s: due {[(i['before'], i['after']) for i in I]} same set {sum(i['same_set'] for i in I)}/{len(I)} same order {sum(i['same_order'] for i in I)}/{len(I)} same first {sum(i['same_first'] for i in I)}/{len(I)}")
    print(" due per setup, first and last answer", R[0]["due"], R[-1]["due"])
