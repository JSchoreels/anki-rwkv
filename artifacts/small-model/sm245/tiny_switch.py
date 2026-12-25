"""Second fork change: sm243io becomes Tiny's Instant-Only model (after sm243/design-gaps.md passes). Run in the fork worktree root."""
import json, re
from pathlib import Path
def ed(f, subs):
    p = Path(f); raw = p.read_bytes(); nl = "\r\n" if b"\r\n" in raw else "\n"; s = raw.decode("utf-8").replace("\r\n", "\n")
    for a, b in subs:
        assert s.count(a) == 1, (f, s.count(a), a[:100]); s = s.replace(a, b)
    p.write_bytes(s.replace("\n", nl).encode("utf-8"))
G = json.loads(Path(__file__).parent.parent.joinpath("sm243/gpu/readout-gaps.json").read_text()) if Path(__file__).parent.parent.joinpath("sm243/gpu/readout-gaps.json").exists() else None
ed("qt/aqt/rwkv_model.py", [("RWKV_TINY_INSTANT_MODEL = RWKV_TINY_INSTANT_MODEL_SM130\n", "RWKV_TINY_INSTANT_MODEL = RWKV_TINY_INSTANT_MODEL_SM243\n")])
T = "qt/tests/test_rwkv_model.py"
p = Path(T); raw = p.read_bytes(); nl = "\r\n" if b"\r\n" in raw else "\n"; s = raw.decode().replace("\r\n", "\n")
for a, b in (('    "tiny": ("sm130th", "sm130io"),\n}\nPREVIOUS', '    "tiny": ("sm130th", "sm243io"),\n}\nPREVIOUS'), ('        ("tiny", "tiny", ("sm130th", "sm130io")),\n', '        ("tiny", "tiny", ("sm130th", "sm243io")),\n'), ('("tiny", "sm130io"), ("legacy", "sm99")],', '("tiny", "sm243io"), ("legacy", "sm99")],')):
    assert s.count(a) == 1, a; s = s.replace(a, b)
i = s.index("def test_states_built_on_the_previous_model_rebuild_once("); st = s.rindex("@pytest.mark.parametrize", 0, i); blk = s[st:i]
blk = blk.replace('            RwkvRuntimeModels("sm130th", "sm130io"),\n        ),', '            RwkvRuntimeModels("sm130th", "sm243io"),\n        ),')
blk = blk.replace("    ],\n)\n", '''        # Tiny's Instant-Only model until 2026-12-26 (SM130).
        (
            {"rwkvModel": "tiny"},
            _deck_configs(curve=True, instant=True),
            RwkvRuntimeModels("sm130th", "sm130io"),
            RwkvRuntimeModels("sm130th", "sm243io"),
        ),
        (
            {"rwkvModel": "tiny"},
            _deck_configs(curve=False, instant=True),
            RwkvRuntimeModels("sm130io"),
            RwkvRuntimeModels("sm243io"),
        ),
    ],
)
'''); s = s[:st] + blk + s[i:]
i = s.index("def test_instant_only_runtime_reopens_once_a_preset_uses_curve("); st = s.rindex("@pytest.mark.parametrize", 0, i); s = s[:st] + s[st:i].replace('"sm130io"', '"sm243io"').replace("Instant-Only model (SM130)", "Instant-Only model (SM243)") + s[i:]
p.write_bytes(s.replace("\n", nl).encode())
p = Path("qt/tests/test_rwkv_model_switch.py"); p.write_bytes(p.read_bytes().replace(b'"sm130io"', b'"sm243io"'))
ed("docs/rwkv.MD", [("| Tiny | `tiny` | `sm130th` | `sm130io` |", "| Tiny | `tiny` | `sm130th` | `sm243io` |"), ("`sm242io` for Small or `sm130io` for Tiny)", "`sm242io` for Small or `sm243io` for Tiny)"), ("the Instant-Only model (0.69) and the two-head model (0.31).", "the Instant-Only model (0.74) and the two-head model (0.26).")])
f = lambda v: f"{-v[0]:.3f}% lower [{-v[2]:.3f}, {-v[1]:.3f}]"
extra = f" In the same comparison it is {f(G['previous']['change'])} at the previous answer. On 761 other users it is {f(G['wide']['change'])} when a card is shown." if G else " (GAPS PENDING)"
ed("RELEASE.md", [("- **More accurate RWKV-Instant for Small.** The default size predicts recall slightly better.", "- **More accurate RWKV-Instant for Small and Tiny.** Both sizes predict recall slightly better."),
    (" The new `sm243io` for Tiny is bundled for testing and is not a default yet.\n", "\n- Tiny's Instant-Only model is now `sm243io` (SM243) in place of `sm130io`, trained the same way. Tiny still blends it with `sm130th`, now at a weight of 0.74 instead of 0.69. Against the previous pair, Instant LogLoss is 0.123% lower [0.112, 0.135] when a card is shown (723 public users), and 0.119% with a second training seed." + extra + " Its answer-time head was refitted (SM245). `sm130io` stays bundled.\n")])
