"""End-to-end UI check in a real browser (system Chrome through Playwright).

Verifies behaviour, structure and that NO request leaves localhost. Takes screenshots.
Usage: python scripts/ui_e2e.py --url http://127.0.0.1:7860
"""
import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:7860")
    ap.add_argument("--out", default="reports/screens")
    ap.add_argument("--example", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=180)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    local = {"127.0.0.1", "localhost", urlparse(a.url).hostname}
    all_urls, external, console_errors, checks = [], [], [], []

    def check(name, cond, extra=""):
        checks.append({"name": name, "pass": bool(cond), "extra": str(extra)})
        print(("PASS " if cond else "FAIL ") + name + ((" | " + str(extra)) if extra != "" else ""))

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        ctx.grant_permissions(["clipboard-read", "clipboard-write"], origin=a.url)

        def route(r):
            u = r.request.url
            if urlparse(u).hostname in local:
                r.continue_()
            else:
                external.append(u)
                r.abort()

        ctx.route("**/*", route)
        page = ctx.new_page()
        page.on("request", lambda r: all_urls.append(r.url))
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: console_errors.append("pageerror: %s" % e))

        page.goto(a.url, wait_until="load", timeout=60000)
        page.wait_for_selector("#run-btn", timeout=60000)
        page.wait_for_timeout(1500)
        check("header rendered (HTML not sanitised)", page.locator(".hdr").count() == 1)
        check("theme toggle present", page.locator("#theme-toggle").count() == 1)
        check("run button disabled while empty", page.locator("#run-btn").is_disabled())
        check("model pill says ready", "مدل آماده" in page.locator(".hdr").inner_text())
        fonts_ok = page.evaluate("async () => { await Promise.all([document.fonts.load('400 16px ArasumSans'), document.fonts.load('400 16px ArasumNaskh')]); const ok = (f) => [...document.fonts].some((x) => x.family.indexOf(f) >= 0 && x.status === 'loaded'); return ok('ArasumSans') && ok('ArasumNaskh'); }")
        check("bundled fonts loaded", fonts_ok)

        page.fill("#src-text textarea", "hello world " * 200)
        page.wait_for_timeout(800)
        check("non-Arabic text flagged", page.locator(".counter.bad").count() == 1 and page.locator("#run-btn").is_disabled())
        page.fill("#src-text textarea", "قال المتحدث إن الاجتماع ناقش خطة جديدة. " * 5)
        page.wait_for_timeout(800)
        check("short text flagged", page.locator(".counter.short").count() == 1 and page.locator("#run-btn").is_disabled())

        page.click("#ex-%d" % a.example)
        page.wait_for_selector(".counter.ok", timeout=15000)
        check("example fills text and enables run", not page.locator("#run-btn").is_disabled())
        page.screenshot(path=str(out / "01_input_dark.png"), full_page=True)

        page.click("#run-btn")
        page.wait_for_selector(".cmp", timeout=a.timeout * 1000)
        n_sx = page.locator(".sx[data-link]").count()
        n_src = page.locator(".src.linked").count()
        check("result rendered with linked sections", n_sx >= 1 and n_sx == n_src, "summary=%d source=%d" % (n_sx, n_src))
        check("stats chips shown", page.locator(".chip").count() == 6)
        page.wait_for_timeout(500)
        check("plain textbox filled", len(page.input_value("#plain textarea")) > 20)
        check("download button visible", page.locator("#dl-btn").is_visible())

        page.hover(".sx >> nth=0")
        page.wait_for_timeout(300)
        check("hover highlights summary and source", page.locator(".sx.is-active").count() >= 1
              and page.locator(".src.is-active").count() >= 1)
        page.click(".sx >> nth=0")
        page.mouse.move(5, 5)
        page.wait_for_timeout(300)
        check("click pins highlight", page.locator(".src.is-active").count() >= 1)
        page.screenshot(path=str(out / "02_result_dark.png"), full_page=True)

        page.click("#copy-btn")
        page.wait_for_timeout(500)
        clip = page.evaluate("navigator.clipboard.readText()")
        check("copy button puts summary on clipboard", clip.strip() == page.input_value("#plain textarea").strip())

        was_dark = page.evaluate("document.body.classList.contains('dark')")
        page.click("#theme-toggle")
        page.wait_for_timeout(300)
        check("theme toggle switches mode", page.evaluate("document.body.classList.contains('dark')") != was_dark)
        page.screenshot(path=str(out / "03_result_light.png"), full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(400)
        page.screenshot(path=str(out / "04_result_mobile.png"), full_page=True)
        page.set_viewport_size({"width": 1440, "height": 900})

        page.click("#clear-btn")
        page.wait_for_timeout(600)
        check("clear resets", page.input_value("#src-text textarea") == "" and page.locator("#result .empty").count() == 1)
        browser.close()

    hosts = sorted({urlparse(u).hostname or u.split(":")[0] for u in all_urls})
    check("NO external requests", not external, external[:5])
    check("no console errors", not console_errors, console_errors[:3])
    Path("reports/ui_requests.txt").write_text("hosts: %s\nexternal: %s\n\n%s\n" % (hosts, external, "\n".join(all_urls)),
                                               encoding="utf-8")
    Path("reports/ui_e2e.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1), encoding="utf-8")
    fails = [c for c in checks if not c["pass"]]
    print("\n%d/%d checks passed; hosts contacted: %s" % (len(checks) - len(fails), len(checks), hosts))
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
