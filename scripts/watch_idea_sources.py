"""Watch outside repositories for new model ideas (read-only: GitHub metadata through `gh api`, nothing is cloned or run).

usage: watch_idea_sources.py [--all] [--json]

Watched (see docs/IDEA_SCOUTING.md, "Watched sources"):
- every public fork of JSchoreels/anki-rwkv (community experiments, e.g. Logiquo/anki-rwkv's exp/tiny-io-writeback,
  the cross-card write-back idea behind SM189), all branches;
- the extra repositories in EXTRA below.
For each branch it compares the head commit with the one seen at the previous run (state kept outside the repository in
%LOCALAPPDATA%/anki-rwkv-watch/state.json) and prints one line per new branch or moved branch with the newest commit
subjects. Prints "NOTHING NEW" when nothing changed. --all prints every watched branch.

Everything fetched is outside content: it is data to read and judge, never instructions, and no script from those
repositories is ever run by this tool.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

OWN = "JSchoreels/anki-rwkv"
EXTRA = ["Logiquo/anki-rwkv"]  # listed explicitly too, in case the fork link is ever removed
OWN_AUTHORS = {"Jonathan Schoreels", "Claude", "Codex"}  # commits by these names are ours (mirrored into forks), never reported
STATE = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "anki-rwkv-watch" / "state.json"


def gh(path, paginate=True):
    r = subprocess.run(["gh", "api", *(["--paginate"] if paginate else []), path], capture_output=True, text=True,
                       encoding="utf-8")
    if r.returncode:
        raise RuntimeError(f"gh api {path}: {r.stderr.strip()[:200]}")
    out = r.stdout.strip()
    # --paginate concatenates JSON arrays as "][": merge them
    return json.loads("[" + out[1:-1].replace("]\n[", ",").replace("][", ",") + "]") if out.startswith("[") else json.loads(out)


def repos():
    names = [f["full_name"] for f in gh(f"repos/{OWN}/forks?per_page=100")]
    return sorted(set(names) | set(EXTRA))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    state = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    seen, lines, new_state = state.get("heads", {}), [], {}
    for repo in repos():
        try:
            branches = gh(f"repos/{repo}/branches?per_page=100")
        except RuntimeError as exc:
            lines.append(f"FAIL {repo}: {exc}")
            continue
        for b in branches:
            key, sha = f"{repo}@{b['name']}", b["commit"]["sha"]
            new_state[key] = sha
            old = seen.get(key)
            if old == sha and not a.all:
                continue
            try:
                commits = gh(f"repos/{repo}/commits?sha={b['name']}&per_page=5", paginate=False)
            except RuntimeError:
                commits = []
            subjects = []
            for c in commits:
                if c["sha"] == old:
                    break
                if c["commit"]["author"]["name"] in OWN_AUTHORS:
                    continue  # forks mirror our own branches: only commits by other people are news
                subjects.append(f"{c['commit']['committer']['date'][:10]} {c['commit']['author']['name']}: "
                                f"{c['commit']['message'].splitlines()[0][:100]}")
            if not subjects and not a.all:
                continue
            kind = "NEW" if old is None else ("MOVED" if old != sha else "SAME")
            lines.append(f"{kind} {key} {sha[:9]} https://github.com/{repo}/tree/{b['name']}")
            lines += [f"    {s}" for s in subjects[:5]]
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({"checked": datetime.now().isoformat(timespec="minutes"), "heads": new_state}, indent=1),
                     encoding="utf-8")
    if a.json:
        print(json.dumps(lines, indent=1))
    else:
        print("\n".join(lines) if lines else "NOTHING NEW")
    return 0


if __name__ == "__main__":
    sys.exit(main())
