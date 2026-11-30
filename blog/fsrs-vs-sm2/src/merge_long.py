import html
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = (HERE / "long.body.html").read_text(encoding="utf-8")
rest = s.split("<details>", 1)[1]
old = (" The earlier workload simulation (117 users, 60 days, a different simulator): scheduling on the instant prediction "
       "cost 14.5% ± 7.4% more minutes per memorized card than FSRS-7 at the same retention; the answer-time variant was "
       "6.3% ± 3.7% cheaper at the same memorized cards on days 30 to 59, but not over the full 60 days.")
if old in rest:
    rest = rest.replace(old, "")
    rest = rest.replace('<p class="small">Code and numbers:',
                        "<h3>The earlier RWKV workload simulation</h3>\n<p>117 users, 60 simulated days, a different simulator "
                        "with daily re-syncing to the real review stream: scheduling directly on RWKV's instant prediction cost "
                        "14.5% &plusmn; 7.4% more minutes per memorized card than FSRS-7 at the same retention; a variant that "
                        "lowers the target for slow-answering cards was 6.3% &plusmn; 3.7% cheaper at the same memorized cards "
                        "on days 30 to 59, but not over the full 60 days.</p>\n<p class=\"small\">Code and numbers:")
s = (HERE / "long.main.html").read_text(encoding="utf-8") + "<details>" + rest
(HERE / "long.body.html").write_text(s, encoding="utf-8")
m = s.split("<details>")[0]
t = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"\{\{\w+\}\}", "", m)))
print("main words", len(t.split()), "| 14.5% count", s.count("14.5%"))
