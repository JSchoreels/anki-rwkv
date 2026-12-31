"""Do the published donor counts agree? One line: OK ..., or FAIL ... with every number that is off. Reads only.

Run by scripts/donations_health.py (every 10 minutes) and by the factory's hourly check; no model or agent is involved.
Written after December 31, when the campaign page counted 1,200 people too few and nobody noticed (D-1231-01).

1. Campaign page against the donor IDs in the upload names: far fewer donors than IDs = different people were merged.
2. Private Hugging Face dataset against the page's add-on donors at the moment of the dataset's last update.
3. Public dataset against the page's count of publishable donors (a weekly version may lag behind, never lead).
The factory page and the home page read the same donations.json, so they need no check of their own.
--live also reads the donor count on the private dataset's own page (needs the Hugging Face login).
"""

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "anki-rwkv-donations"
DONOR_ID = re.compile(r"(?:^|[/:])anki-([0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})-", re.I)
MERGED_MAX = 0.05   # share of donor IDs that may turn out to be copies of another donor (2.3% on December 31)
PRIVATE_MAX = 0.01  # private dataset against the page
STALE_H = 6         # the private dataset is updated every hour
PUBLIC_LEAD = 0.01


def problems(page, history, ids, private, updated, public, now):
    """page: donations.json; ids: donor IDs with reviews; private: donors in the dataset, updated: its time (UTC);
    public: donors of the newest public version or None. Returns (problems, summary)."""
    out, d = [], page["donations"]
    addon = d["donors_by_source"]["campaign"]
    others = d["donors_with_reviews"] - addon
    if addon < (1 - MERGED_MAX) * ids:
        out.append(f"the page counts {addon:,} add-on donors but the uploads carry {ids:,} donor IDs: "
                   "different people may be merged")
    before = [p for p in history if datetime.fromisoformat(p["t"].replace("Z", "+00:00")) <= updated]
    then = (before[-1]["donors"] if before else 0) - others
    if abs(private - then) > PRIVATE_MAX * max(then, 1):
        out.append(f"the private dataset has {private:,} donors, the page had {then:,} add-on donors at that time")
    if now - updated > timedelta(hours=STALE_H):
        out.append(f"the private dataset was last updated {(now - updated).total_seconds() / 3600:.0f} hours ago")
    goal = (page.get("dataset_goals") or {}).get("donors")
    if public is not None and goal and public > (1 + PUBLIC_LEAD) * goal + 5:
        out.append(f"the public dataset has {public:,} donors, the page only {goal:,} publishable ones")
    return out, (f"page {d['donors_with_reviews']:,} donors ({addon:,} from the add-on, {ids:,} donor IDs), private "
                 f"dataset {private:,} (page at that time {then:,})" + (f", public dataset {public:,}" if public else ""))


def main():
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    data = REPO / "pages" / "data"
    files = load(HOME / "inventory-cache" / "index.json")["files"].values()
    ids = {m[1].lower() for f in files if f["source"] == "campaign" for s in f["subs"] if s["n"]
           and (m := DONOR_ID.search(s["label"]))}
    log = (HOME / "hf" / "push.log").read_text(encoding="utf-8")
    private = re.findall(r"^(\S+ \S+) PRIVATE DONE: (\d+) donors", log, re.M)[-1]
    public = re.findall(r"PUBLIC DONE: \S+, (\d+) donors", log)
    updated = datetime.fromisoformat(private[0]).astimezone(timezone.utc)
    bad, line = problems(load(data / "donations.json"), load(data / "donations-history.json"), len(ids),
                         int(private[1]), updated, int(public[-1]) if public else None, datetime.now(timezone.utc))
    if "--live" in sys.argv:
        r = subprocess.run([str(Path.home() / ".local/bin/hf.exe"), "datasets", "card",
                            "open-spaced-repetition/anki-revlogs-private"], capture_output=True, text=True,
                           encoding="utf-8", timeout=60)
        m = re.search(r"Updated [\d-]+: ([\d,]+) donors", r.stdout)
        if not m:
            bad.append("the private dataset's page could not be read")
        elif int(m[1].replace(",", "")) != int(private[1]):
            bad.append(f"the private dataset's page says {m[1]} donors, the last update pushed {int(private[1]):,}")
    print(f"FAIL donor counts: {'; '.join(bad)} | {line}" if bad else f"OK donor counts: {line}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
