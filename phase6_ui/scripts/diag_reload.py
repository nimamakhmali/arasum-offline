from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:7860/"
N = 10

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page()
    for _ in range(N):
        try:
            page.goto(URL, wait_until="commit")
            page.wait_for_timeout(150)
            page.reload(wait_until="commit")
            page.wait_for_timeout(150)
        except Exception as exc:
            print("navigation interrupted:", type(exc).__name__)
    page.wait_for_timeout(2000)
    browser.close()
print("done", N, "goto+reload cycles")
