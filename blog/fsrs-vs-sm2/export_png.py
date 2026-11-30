"""Export every chart in svg/ to png/<name>.png (1600 px wide, light theme, white background) with a headless
Chromium browser (Microsoft Edge or Google Chrome).

Each chart gets a small wrapper page with the light-theme colours of the drafts (build_drafts.CSS) and, where the
draft shows one, the HTML legend and card heading that go with the chart. The browser renders it at 600 CSS px wide
and device scale factor 2.67 (1600 px); the white margin below the content is then cropped (needs Pillow; without it the PNG keeps
the full window height).

usage: python export_png.py [--browser PATH]
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_drafts import CSS  # noqa: E402

CANDIDATES = [
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]
EXTRA = """
:root{--bg:#ffffff}
body{background:#ffffff;font-size:18px}
main{max-width:none;padding:20px 24px 16px}
.chart{max-width:none}
.chart.card{max-width:none}
.legend{font-size:1rem}
.takeaway{font-size:1rem}
"""


def parts():
    body = (HERE / "src" / "long.body.html").read_text(encoding="utf-8")
    legends = re.findall(r'<div class="legend">.*?</div>', body)
    cards_legend = next(x for x in legends if "remembered at a review" in x)
    ratio_legend = next(x for x in legends if "same simulator" in x)
    svg = lambda n, cls="": (HERE / "svg" / f"{n}.svg").read_text(encoding="utf-8").replace(  # noqa: E731
        'class="chart', f'class="chart {cls}' if cls else 'class="chart', 1)
    out = {}
    for name in ("france", "burkina"):
        head = re.search(r'(<h3 class="cardhead">[^\n]*\n<p class="takeaway">[^\n]*</p>)\n\{\{' + name + r'\}\}', body).group(1)
        out[name] = f'<div class="cards">{cards_legend}{head}{svg(name)}</div>'
    out["ratio_hist"] = ratio_legend + svg("ratio_hist", "hist")
    out["retention_hist"] = svg("retention_hist")
    out["bins"] = svg("bins")
    return out


def page(inner):
    return (f'<!doctype html><html lang="en" data-theme="light"><head><meta charset="utf-8">'
            f'<style>{CSS}{EXTRA}</style></head><body><main>{inner}</main></body></html>')


def crop(png):
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return
    im = Image.open(png).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if bbox:
        im.crop((0, 0, im.width, min(im.height, bbox[3] + 40))).save(png, optimize=True)


def wait_for(png, timeout=60):
    t0, last = time.time(), -1
    while time.time() - t0 < timeout:
        size = png.stat().st_size if png.exists() else -1
        if size > 0 and size == last:
            return
        last = size
        time.sleep(1)
    sys.exit(f"no screenshot written: {png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--browser", default=None)
    a = ap.parse_args()
    browser = a.browser or next((c for c in CANDIDATES if Path(c).exists()), None) or shutil.which("msedge") or shutil.which("google-chrome")
    if not browser:
        sys.exit("no Edge/Chrome found; pass --browser PATH")
    (HERE / "png").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for name, inner in parts().items():
            wrap = Path(tmp) / f"{name}.html"
            wrap.write_text(page(inner), encoding="utf-8")
            out = HERE / "png" / f"{name}.png"
            out.unlink(missing_ok=True)
            subprocess.run([browser, "--headless", "--disable-gpu", "--hide-scrollbars", f"--force-device-scale-factor={1600 / 600:.4f}",
                            f"--user-data-dir={Path(tmp) / 'profile'}", "--window-size=600,1600",
                            f"--screenshot={out}", wrap.as_uri()], check=True, capture_output=True, timeout=120)
            wait_for(out)  # the Windows Edge launcher can return before the screenshot is written
            crop(out)
            print(name, out.stat().st_size)


if __name__ == "__main__":
    main()
