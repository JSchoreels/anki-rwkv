"""Synthetic checks of check_donor_counts.problems; no donation data."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_donor_counts import problems  # noqa: E402

NOW = datetime(2026, 12, 31, 12, tzinfo=timezone.utc)


def page(total, addon, publishable=1_970):
    return {"donations": {"donors_with_reviews": total, "donors_by_source": {"campaign": addon}},
            "dataset_goals": {"donors": publishable}}


def run(total=11_659, addon=11_414, at_push=11_640, ids=11_574, private=11_390, hours=8, public=1_918):
    hist = [{"t": "2026-12-31T03:00Z", "donors": at_push}, {"t": "2026-12-31T11:00Z", "donors": total}]
    return problems(page(total, addon), hist, ids, private, NOW - timedelta(hours=hours), public, NOW)[0]


assert run() == []
assert "merged" in run(total=10_447, addon=10_236, at_push=10_436, private=10_190)[0]                 # the December 31 bug
assert "private dataset has 11,057" in run(private=11_057)[0]                                         # dataset behind the rule
assert "hours ago" in run(hours=8 + 24)[-1]                                                            # the daily update stopped
assert "public dataset" in run(public=2_100)[0]
assert run(total=12_000, addon=11_755, ids=11_900) == []                                               # new donors since the update
print("check_check_donor_counts: PASS")
