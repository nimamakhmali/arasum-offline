"""Cropped screenshots (dark and light) so each image stays legible. Needs a running server."""
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860"
OUT = Path("reports/screens")
OUT.mkdir(parents=True, exist_ok=True)


def one_theme(pg, theme, dump):
    pg.goto(URL)
    pg.evaluate("t => localStorage.setItem('arasum-theme', t)", theme)
    pg.reload()
    pg.wait_for_selector("#theme-toggle", timeout=20000)
    pg.wait_for_timeout(1500)
    pg.screenshot(path=str(OUT / ("v2_%s_1_top.png" % theme)))
    pg.click("#ex-1")
    pg.wait_for_function("() => { const b = document.querySelector('#run-btn'); return b && !b.disabled; }", timeout=20000)
    pg.wait_for_timeout(500)
    pg.locator("#input-card").screenshot(path=str(OUT / ("v2_%s_2a_input.png" % theme)))
    pg.locator("#ctl-card").screenshot(path=str(OUT / ("v2_%s_2b_controls.png" % theme)))
    if dump:
        html = pg.eval_on_selector("#ctl-card", "e => e.outerHTML")
        html = re.sub(r"<svg.*?</svg>", "<svg/>", html, flags=re.S)
        Path("reports/dom_ctl.html").write_text(html[:20000], encoding="utf-8")
        print("dom_ctl.html chars:", len(html))
    pg.click("#run-btn")
    pg.wait_for_selector("#result .cmp", timeout=120000)
    pg.wait_for_timeout(800)
    pg.locator("#out-card").screenshot(path=str(OUT / ("v2_%s_3_result.png" % theme)))
    pg.hover(".sx[data-link]")
    pg.wait_for_timeout(500)
    pg.locator(".cmp").screenshot(path=str(OUT / ("v2_%s_4_hover.png" % theme)))
    print("done", theme)


with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    ctx = b.new_context(viewport={"width": 1440, "height": 900})
    page = ctx.new_page()
    one_theme(page, "dark", True)
    one_theme(page, "light", False)
    b.close()
print(sorted(x.name for x in OUT.glob("v2_*.png")))
