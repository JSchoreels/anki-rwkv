"""Score Tiny with 20% grade weight in the extra pass (see design-extra.md). Detached; resumable."""
import run_read as r
r.CAP_MIN = r.used() + 45 if not (r.G / "extra-cap").exists() else float((r.G / "extra-cap").read_text())
(r.G / "extra-cap").write_text(str(r.CAP_MIN))
r.MODELS["keep"] = (r.TINY, r.ROOT / "artifacts/factory-page/codex/approved/SM233-EXTRA/extra/master.pth")
import hashlib
assert hashlib.sha256(r.MODELS["keep"][1].read_bytes()).hexdigest().startswith("54ce3f8c5cdab4c0")
r.log("EXTRA start")
for label, minutes in ((r.REF, 12), ("w8+lr2.16.4q8x8", 16)):
    key = f"keep/{label}@e2s-query"
    for cap in (0.8, 0.92, 0.92):
        n = len(r.load(r.ROWS).get(key, {}))
        if n >= r.TARGET: break
        r.score("keep", label, r.USERS, r.ROWS, minutes if n == 0 else 3, cap, dump=False)
    r.log(f"{key}: {len(r.load(r.ROWS).get(key, {}))} of {r.TARGET} users")
r.log("EXTRA DONE")
