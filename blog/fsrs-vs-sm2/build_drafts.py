"""Draft builder: inlines the chart SVGs (svg/ next to this file) into src/long.body.html and src/short.body.html
at their {{name}} placeholders and writes long.html and short.html next to this file.
usage: python build_drafts.py   (Python 3.9+, standard library only; runs from any directory)
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
SVG = HERE / "svg"

CSS = """
:root{color-scheme:light;--bg:#fcfcfb;--text:#1b1b1a;--muted:#52514e;--rule:#e2e1dc;--box:#f3f2ee;
--link:#1c5cab;--c-sm2:#eb6834;--c-fsrs:#2a78d6;--c-alt:#1baf7a;--grid:#e4e3df;--draft:#8a5a00;--draft-bg:#fff4dc}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#1a1a19;--text:#f0efec;
--muted:#c3c2b7;--rule:#3a3a37;--box:#242422;--link:#86b6ef;--c-sm2:#d95926;--c-fsrs:#3987e5;--c-alt:#199e70;
--grid:#34342f;--draft:#f0c060;--draft-bg:#3a2e12}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#1a1a19;--text:#f0efec;--muted:#c3c2b7;--rule:#3a3a37;--box:#242422;
--link:#86b6ef;--c-sm2:#d95926;--c-fsrs:#3987e5;--c-alt:#199e70;--grid:#34342f;--draft:#f0c060;--draft-bg:#3a2e12}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--text);font:18px/1.65 Georgia,"Iowan Old Style","Palatino Linotype",serif}
main{max-width:720px;margin:0 auto;padding:28px 16px 64px}
h1,h2,h3,.dek,figcaption,table,.box,.draft,summary,.legend{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
h1{font-size:1.9rem;line-height:1.2;margin:.4em 0 .3em}
h2{font-size:1.3rem;margin:2em 0 .5em}
h3{font-size:1.08rem;margin:1.6em 0 .4em}
p{margin:0 0 1em}
a{color:var(--link)}
.dek{font-size:1.08rem;line-height:1.5;color:var(--muted);margin-bottom:1.6em}
.draft{display:inline-block;font-size:.75rem;font-weight:600;letter-spacing:.06em;text-transform:uppercase;
color:var(--draft);background:var(--draft-bg);padding:2px 8px;border-radius:4px}
figure{margin:1.4em 0}
figcaption{font-size:.85rem;line-height:1.45;color:var(--muted);margin-top:.4em}
.chart{display:block;width:100%;max-width:560px;height:auto;margin:0 auto}
.chart text{fill:var(--text);font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.chart .ptitle{font-size:17px;font-weight:600}
.chart .tick{font-size:14.5px;fill:var(--muted)}
.chart .lab{font-size:16px}
.chart .val{font-size:14.5px;fill:var(--muted)}
.chart .grid{stroke:var(--grid);stroke-width:1}
.chart .target{stroke:var(--muted);stroke-width:1;stroke-dasharray:4 4}
.chart .missring{fill:var(--bg)}
.chart .sm2rep{fill:var(--c-sm2)} .chart .fsrsbar{fill:var(--c-fsrs)}
.hist .sm2rep{fill:var(--c-fsrs)} .hist .sm2act{fill:var(--c-alt)}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;justify-content:center;font-size:.85rem;color:var(--muted);margin:.2em 0 .4em}
.legend span::before{content:"";display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:-1px;background:var(--sw)}
.pair{display:grid;grid-template-columns:1fr;gap:8px}
.cards .pair{gap:22px}
.cards .legend{margin-bottom:.8em}
.legend .ico::before{content:none}
.legend .ico svg{vertical-align:-2px;margin-right:6px}
.cardhead,.takeaway{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.cardhead{font-size:1.02rem;margin:0 0 .15em}
.takeaway{font-size:.92rem;line-height:1.4;color:var(--muted);margin:0 0 .5em}
.chart.card{max-width:480px}
.chart .axl{font-size:13px;fill:var(--muted)}
.chart .ttick{font-size:13px;fill:var(--muted)}
.chart .avgline{stroke-width:1.6;stroke-dasharray:10 3 2 3}
.chart .alab{font-size:12.5px;font-weight:600;paint-order:stroke;stroke:var(--bg);stroke-width:4px;stroke-linejoin:round}
.chart .vgrid{stroke:var(--grid);stroke-width:1}
.chart .tlab,.chart .ann{font-size:12.5px;fill:var(--muted);paint-order:stroke;stroke:var(--bg);stroke-width:4px;stroke-linejoin:round}
.tw{overflow-x:auto;margin:1em 0}
table{border-collapse:collapse;font-size:.9rem;line-height:1.35;min-width:100%}
th,td{padding:6px 8px;border-bottom:1px solid var(--rule);text-align:right;vertical-align:top}
td{white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal}
th{font-weight:600}
.box{background:var(--box);border-radius:8px;padding:14px 18px;margin:1.6em 0;font-size:.92rem;line-height:1.5}
.box h2{margin-top:.2em;font-size:1.1rem}
.box ul{padding-left:1.1em;margin:.4em 0}
.box li{margin:.35em 0}
ul{padding-left:1.2em}
li{margin:.3em 0}
details{margin:2em 0;border-top:1px solid var(--rule);padding-top:1em}
summary{cursor:pointer;font-weight:600;font-size:1.15rem}
details p,details li{font-size:.95rem}
.small{font-size:.85rem;color:var(--muted)}
"""


def svg(name, cls=""):
    s = (SVG / f"{name}.svg").read_text(encoding="utf-8")
    return s.replace('class="chart"', f'class="chart {cls}"') if cls else s


def page(title, desc, body):
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><meta name="description" content="{desc}"><style>{CSS}</style></head>
<body><main>
{body}
</main></body></html>
"""


def build(name, title, desc, src):
    body = (HERE / src).read_text(encoding="utf-8")
    for key in ("france", "burkina", "bins", "retention_hist"):
        body = body.replace("{{" + key + "}}", svg(key))
    body = body.replace("{{ratio_hist}}", svg("ratio_hist", "hist"))
    (HERE / name).write_text(page(title, desc, body), encoding="utf-8")


if __name__ == "__main__":
    build("long.html", "FSRS vs SM-2 workload",
          "Why FSRS has a lower workload than SM-2: a replay of 3,433 Anki users' pre-FSRS histories.", "src/long.body.html")
    build("short.html", "FSRS vs SM-2 (short)",
          "Short version: why FSRS has a lower workload than SM-2.", "src/short.body.html")
    print("built")
