from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:7860"
logs = []
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    pg = b.new_page(viewport={"width": 1366, "height": 900})
    pg.on("console", lambda m: logs.append("console " + m.type + ": " + m.text))
    pg.on("pageerror", lambda e: logs.append("pageerror: " + str(e)))
    pg.goto(URL)
    pg.wait_for_selector("#theme-toggle", timeout=20000)
    pg.wait_for_timeout(2000)
    ev = pg.evaluate
    print("typeof arasumCopy:", ev("typeof window.arasumCopy"))
    print("html contains arasumCopy:", ev("document.documentElement.innerHTML.includes('arasumCopy')"))
    print("script tags:", ev("document.scripts.length"))
    print("body class before:", repr(ev("document.body.className")))
    print("localStorage theme:", ev("localStorage.getItem('arasum-theme')"))
    pg.click("#theme-toggle")
    pg.wait_for_timeout(600)
    print("body class after click:", repr(ev("document.body.className")))
    print("toggle html:", ev("document.querySelector('#theme-toggle').outerHTML")[:300])
    print("ratio value:", ev("(document.querySelector('#ratio input[type=number]')||{}).value"))
    print("mbr checked:", ev("(document.querySelector('#mbr input')||{}).checked"))
    print("fmt checked:", ev("(document.querySelector('#fmt input:checked')||{}).value"))
    print("body font-size:", ev("getComputedStyle(document.body).fontSize"))
    print("body font-family:", ev("getComputedStyle(document.body).fontFamily")[:160])
    pg.screenshot(path="reports/screens/diag_desktop.png", full_page=True)
    b.close()
print("--- logs ---")
for l in logs[:30]:
    print(l)
