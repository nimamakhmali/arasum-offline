"""Measured UI audit: Latin digits, overflow, spacing, fonts, ratio control behaviour, screenshots."""
import json
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860"
OUT = Path("reports/screens")
OUT.mkdir(parents=True, exist_ok=True)
NON_LATIN = re.compile("[\u0660-\u0669\u06f0-\u06f9\u066a-\u066c]")

CHROME_TEXT = """() => {
  const c = document.body.cloneNode(true);
  c.querySelectorAll('.src-scroll,.sum-body,textarea,script,style').forEach((e) => e.remove());
  return c.textContent;
}"""
GEOM = """() => {
  const card = document.querySelector('#ctl-card');
  const top0 = card.getBoundingClientRect().top;
  let prev = null;
  const rows = [];
  for (const el of card.children) {
    const r = el.getBoundingClientRect();
    if (r.height === 0) continue;
    rows.push([el.id || '', String(el.className).slice(0, 36), Math.round(r.top - top0), Math.round(r.height), prev === null ? 0 : Math.round(r.top - prev)]);
    prev = r.bottom;
  }
  return rows;
}"""
OVER = """(sel) => {
  const root = document.querySelector(sel);
  const bad = [];
  root.querySelectorAll('*').forEach((e) => {
    const cs = getComputedStyle(e);
    if (e.clientWidth > 0 && e.scrollWidth > e.clientWidth + 1 && cs.overflowX === 'visible') {
      bad.push(e.tagName.toLowerCase() + '.' + String(e.className).slice(0, 30) + ' ' + e.scrollWidth + '>' + e.clientWidth);
    }
  });
  return bad.slice(0, 12);
}"""
FONTS = """() => [...document.fonts].map((f) => f.family + ' ' + f.weight + ' ' + f.status)"""
RUN_READY = "() => { const b = document.querySelector('#run-btn'); return b && !b.disabled; }"


def indic(page):
    return sorted(set(NON_LATIN.findall(page.evaluate(CHROME_TEXT))))


report = {}
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    page = b.new_context(viewport={"width": 1440, "height": 900}).new_page()
    page.goto(URL, wait_until="load")
    page.wait_for_selector("#ratio-view .rv-n b", timeout=60000)
    page.wait_for_timeout(1500)
    report["ratio_view_initial"] = page.inner_text("#ratio-view .rv-n")
    report["indic_chars_initial"] = indic(page)
    report["ctl_children (id, class, top, height, gap_from_prev)"] = page.evaluate(GEOM)
    report["overflow_ctl_1440"] = page.evaluate(OVER, "#ctl-card")
    report["overflow_input_1440"] = page.evaluate(OVER, "#input-card")
    page.focus("#ratio input[type=range]")
    page.keyboard.press("ArrowRight")
    page.wait_for_timeout(600)
    report["ratio_after_ArrowRight (expect 21%)"] = page.inner_text("#ratio-view .rv-n")
    page.get_by_role("button", name=re.compile("مفصل")).click()
    page.wait_for_timeout(600)
    report["ratio_after_preset_detailed (expect 30%)"] = page.inner_text("#ratio-view .rv-n")
    page.get_by_role("button", name=re.compile("متعادل")).click()
    page.wait_for_timeout(600)
    report["ratio_after_preset_balanced (expect 20%)"] = page.inner_text("#ratio-view .rv-n")
    page.screenshot(path=str(OUT / "v3_dark_1_top.png"))
    page.click("#ex-1")
    page.wait_for_function(RUN_READY, timeout=20000)
    page.wait_for_timeout(500)
    page.locator("#ctl-card").screenshot(path=str(OUT / "v3_dark_2_controls.png"))
    page.click("#run-btn")
    page.wait_for_selector("#result .cmp", timeout=180000)
    page.wait_for_timeout(800)
    report["indic_chars_after_result"] = indic(page)
    report["stat_chips"] = [t.replace("\n", " | ") for t in page.locator(".chip").all_inner_texts()]
    page.locator("#out-card").screenshot(path=str(OUT / "v3_dark_3_result.png"))
    report["fonts"] = sorted(set(page.evaluate(FONTS)))
    page.click("#theme-toggle")
    page.wait_for_timeout(500)
    page.evaluate("window.scrollTo(0, 0)")
    page.screenshot(path=str(OUT / "v3_light_1_top.png"))
    page.locator("#ctl-card").screenshot(path=str(OUT / "v3_light_2_controls.png"))
    page.locator("#out-card").screenshot(path=str(OUT / "v3_light_3_result.png"))
    for w, h in ((1100, 800), (390, 844)):
        page.set_viewport_size({"width": w, "height": h})
        page.wait_for_timeout(500)
        report["overflow_ctl_%d" % w] = page.evaluate(OVER, "#ctl-card")
        page.locator("#ctl-card").screenshot(path=str(OUT / ("v3_light_ctl_%d.png" % w)))
    b.close()

Path("reports/ui_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
for k, v in report.items():
    print(k, "=>", v)
print(sorted(x.name for x in OUT.glob("v3_*.png")))
