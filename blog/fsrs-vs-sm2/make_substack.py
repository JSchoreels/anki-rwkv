"""Convert src/long.body.html into substack-long.md: plain Markdown for Substack (no custom HTML or JS).

Figures become ![alt](png/<name>.png) with a one-line caption under each (CAPTIONS below; png/ comes from
export_png.py), tables become Markdown tables, the Caveats box a normal section, and the "For the curious" <details>
block a normal section at the end. Only the tags used in the draft are handled.
usage: python make_substack.py
"""
import html
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

ALT = {
    "france": "Capital of France: chance of remembering over one year, SM-2 vs FSRS",
    "burkina": "Capital of Burkina Faso: chance of remembering over one year, SM-2 vs FSRS",
    "ratio_hist": "Share of users by workload change with FSRS at the same memorized",
    "retention_hist": "Share of users by real SM-2 retention, split into less and more work with FSRS",
    "bins": "Reviews per card per year by difficulty, SM-2 vs FSRS",
}
CAPTIONS = {
    "france": "An easy card: SM-2 reviews it at about 95% recall, FSRS at its 90% target, with fewer reviews.",
    "burkina": "A hard card: SM-2 lets recall drop to about 87%, FSRS reviews it a bit more often to stay near 90%.",
    "ratio_hist": "Share of the 3,433 users by workload change with FSRS at the same number of cards memorized; "
                  "triangles mark the averages.",
    "retention_hist": "Share of users by real SM-2 retention; orange = more work with FSRS than they actually did "
                      "(with Anki's 70% minimum; without it, 23% instead of 67% below 70%).",
    "bins": "Reviews per card per year by difficulty at the same total memorized, against SM-2 in the simulator.",
}


def inline(s):
    s = re.sub(r"<br\s*/?>", ", ", s)
    s = re.sub(r"<b>(.*?)</b>", r"**\1**", s, flags=re.S)
    s = re.sub(r"<i>(.*?)</i>", r"*\1*", s, flags=re.S)
    s = re.sub(r'<a href="([^"]+)">(.*?)</a>', r"[\2](\1)", s, flags=re.S)
    s = re.sub(r"<[^>]+>", "", s)
    return html.unescape(re.sub(r"\s+", " ", s)).strip()


def table(m):
    rows = re.findall(r"<tr>(.*?)</tr>", m.group(1), flags=re.S)
    cells = [[inline(c) for c in re.findall(r"<t[hd]>(.*?)</t[hd]>", r, flags=re.S)] for r in rows]
    out = ["| " + " | ".join(cells[0]) + " |", "|" + "---|" * len(cells[0])]
    out += ["| " + " | ".join(r) + " |" for r in cells[1:]]
    return "\n\n" + "\n".join(out) + "\n\n"


def figure(m):
    inner = m.group(0)
    names = re.findall(r"\{\{(\w+)\}\}", inner)
    cap = re.search(r"<figcaption>(.*?)</figcaption>", inner, flags=re.S)
    out = []
    for n in names:
        out.append(f"![{ALT[n]}](png/{n}.png)\n*{CAPTIONS[n]}*")
    if len(names) > 1 and cap:  # the two-capitals figure: keep its longer reading guide as a normal paragraph
        out.append("How to read the two capital charts: " + inline(cap.group(1)))
    return "\n\n" + "\n\n".join(out) + "\n\n"


def main():
    s = (HERE / "src" / "long.body.html").read_text(encoding="utf-8")
    s = s.replace('<span class="draft">Draft</span>', "")
    s = re.sub(r"<figure[^>]*>.*?</figure>", figure, s, flags=re.S)
    s = re.sub(r'<div class="tw"><table>(.*?)</table></div>', table, s, flags=re.S)
    s = s.replace('<div class="box">', "").replace("</div>", "")
    s = s.replace("<details>", "").replace("</details>", "")
    s = re.sub(r"<summary>(.*?)</summary>", lambda m: "\n\n## " + inline(m.group(1)) + "\n\n", s, flags=re.S)
    for lvl in (1, 2, 3):
        s = re.sub(rf"<h{lvl}[^>]*>(.*?)</h{lvl}>", lambda m, lvl=lvl: "\n\n" + "#" * lvl + " " + inline(m.group(1)) + "\n\n", s, flags=re.S)
    s = re.sub(r"</li>\s+<li>", "</li><li>", s)
    s = re.sub(r"<li>(.*?)</li>", lambda m: "\n- " + inline(m.group(1)), s, flags=re.S)
    s = re.sub(r"</?ul>", "\n\n", s)
    s = re.sub(r"<p[^>]*>(.*?)</p>", lambda m: "\n\n" + inline(m.group(1)) + "\n\n", s, flags=re.S)
    assert "<" not in re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s.replace("<70", "")), "unconverted tag left"
    s = re.sub(r"\n{3,}", "\n\n", s).strip() + "\n"
    (HERE / "substack-long.md").write_text(s, encoding="utf-8", newline="\n")
    print(len(s.split()), "words")


if __name__ == "__main__":
    main()
