from playwright.sync_api import sync_playwright

JS = """() => {
  const root = document.querySelector('#ratio');
  const out = [];
  const walk = (el, d) => {
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    let cls = typeof el.className === 'string' ? el.className : '';
    out.push([d, el.tagName.toLowerCase(), cls.slice(0, 50), Math.round(r.width), Math.round(r.height),
              cs.fontSize, cs.overflow, cs.direction, (el.childElementCount === 0 ? (el.value || el.textContent || '').trim().slice(0, 40) : '')]);
    for (const c of el.children) walk(c, d + 1);
  };
  walk(root, 0);
  return out;
}"""

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    for w, h in ((1440, 900), (1100, 800)):
        page = b.new_page(viewport={"width": w, "height": h})
        page.goto("http://127.0.0.1:7860/")
        page.wait_for_selector("#ratio")
        page.wait_for_timeout(1500)
        print("viewport", w, h)
        for row in page.evaluate(JS):
            print("  " * row[0] + " | ".join(str(x) for x in row[1:]))
        card = page.locator("#ctl-card").bounding_box()
        print("ctl-card box:", card)
        page.locator("#ctl-card").screenshot(path="reports/screens/ratio_before_%d.png" % w)
        page.close()
    b.close()
