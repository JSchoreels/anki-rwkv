"""Big Instant-Only cool-down with session inputs (SM188; copy of sm187_long.py, generic: either set): users that
ran out of GPU memory with --dump / --prior-buckets, rescored without them. SM187's note:

On 11-30 the 7 longest histories of the 723 fit users (296, 481, 510, 2073, 2267, 3735, 4852: 424k-531k reviews) ran out
of memory at cap 0.8 and twice at 0.92 for at least one of the two models, with --dump and --prior-buckets on. The
earlier SM139 scoring of the show-time instant-only big model (SM99) (no --dump, no --prior-buckets, same scorer flags
otherwise) fitted all 723 users, so the per-review dump and the bucket fields are the extra memory. The rule uses only
the benchmark LogLoss, which the dump does not change; this rescored the missing users without those two flags.

  users --tag T --rows R --users-file U --out F : F = the users of U without a benchmark row of T in R, plus the longest
                                                  user that has one (the equality check); prints the missing count
  merge --tag T --rows R --long L               : the check user's row in L must equal its row in R (benchmark and
                                                  split-existing fields, exactly); then the missing users' rows of L are
                                                  appended to R with "no_dump": true. Exit 1 if the check fails.
"""
import argparse
import json
import sys
from pathlib import Path

LABEL = "w8+s8hx8@e2s-query"
SAME = ("benchmark", "benchmark_existing", "benchmark_deleted", "curve_log_loss", "instant_log_loss", "curve_labels",
        "instant_labels", "inputs", "deleted_cards", "reviews")


def rows_of(path, label):
    out = {}
    if Path(path).exists():
        for raw in open(path, "rb"):
            try:
                r = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if r.get("label") == label and "benchmark" in r and "error" not in r:
                out[r["user_id"]] = r
    return out


def counts():
    run = json.loads(Path(r"C:\Users\jonat\workspace\anki-rwkv\artifacts\full-run\run-8k-20261013\run.json").read_text())
    return run["review_counts"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("users", "merge"))
    p.add_argument("--tag", required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--users-file", default="")
    p.add_argument("--out", default="")
    p.add_argument("--long", default="")
    a = p.parse_args()
    label = f"{a.tag}/{LABEL}"
    have = rows_of(a.rows, label)
    c = counts()
    if a.cmd == "users":
        d = json.loads(Path(a.users_file).read_text())
        users = [int(u) for u in (d["users"] if isinstance(d, dict) else d)]
        missing = [u for u in users if u not in have]
        check = max(have, key=lambda u: (c[str(u)], u)) if have else None
        Path(a.out).write_text(json.dumps({"users": missing + ([check] if missing and check else []), "missing": missing,
                                           "check_user": check}), encoding="utf-8")
        print(len(missing))
        return 0
    spec = json.loads(Path(a.out).read_text()) if a.out else None
    long = rows_of(a.long, label)
    check = spec["check_user"]
    if check not in long:
        print(f"check user {check} not rescored")
        return 1
    diff = [k for k in set(have[check]) | set(long[check]) if k in SAME and have[check].get(k) != long[check].get(k)]
    if diff:
        print(f"check user {check}: rows differ in {diff}")
        return 1
    new = [u for u in spec["missing"] if u in long and u not in have]
    with open(a.rows, "a", encoding="utf-8") as f:
        for u in new:
            f.write(json.dumps(dict(long[u], no_dump=True)) + "\n")
    print(f"check user {check} identical ({', '.join(k for k in SAME if k in long[check])}); added {len(new)} of "
          f"{len(spec['missing'])} users {new}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
