(() => {
  if (window.__arasumUI) { return; }
  window.__arasumUI = true;

  const KEY = "arasum-theme";
  const stored = () => {
    try { return localStorage.getItem(KEY) || "dark"; } catch (_) { return "dark"; }
  };
  let want = stored();
  const enforce = () => {
    if (!document.body) { return; }
    const dark = document.body.classList.contains("dark");
    if (dark !== (want === "dark")) { document.body.classList.toggle("dark", want === "dark"); }
  };
  const initTheme = () => {
    enforce();
    new MutationObserver(enforce).observe(document.body, { attributes: true, attributeFilter: ["class"] });
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initTheme);
  } else {
    initTheme();
  }

  let pinned = null;
  let lastCmp = null;
  const sel = (i) => '[data-link="' + i + '"]';
  const sync = () => {
    const c = document.querySelector(".cmp");
    if (c !== lastCmp) { lastCmp = c; pinned = null; }
  };
  const paint = (hover) => {
    document.querySelectorAll(".is-active").forEach((el) => el.classList.remove("is-active"));
    [pinned, hover].forEach((i) => {
      if (i !== null && i !== undefined) {
        document.querySelectorAll(sel(i)).forEach((el) => el.classList.add("is-active"));
      }
    });
  };
  const linkOf = (e) => (e.target && e.target.closest ? e.target.closest("[data-link]") : null);
  const scrollSource = (i) => {
    const el = document.querySelector(".src" + sel(i));
    const box = el ? el.closest(".src-scroll") : null;
    if (!el || !box) { return; }
    const b = box.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    if (r.top < b.top || r.bottom > b.bottom) {
      box.scrollTo({ top: box.scrollTop + (r.top - b.top) - box.clientHeight / 3, behavior: "smooth" });
    }
  };

  document.addEventListener("mouseover", (e) => {
    const t = linkOf(e);
    if (!t) { return; }
    sync();
    const i = t.dataset.link;
    paint(i);
    if (t.classList.contains("sx")) { scrollSource(i); }
  });
  document.addEventListener("mouseout", (e) => {
    const t = linkOf(e);
    if (!t) { return; }
    if (e.relatedTarget && t.contains(e.relatedTarget)) { return; }
    sync();
    paint(null);
  });
  document.addEventListener("click", (e) => {
    const tg = e.target.closest ? e.target.closest("#theme-toggle") : null;
    if (tg) {
      want = document.body.classList.contains("dark") ? "light" : "dark";
      try { localStorage.setItem(KEY, want); } catch (_) { /* storage unavailable */ }
      enforce();
      return;
    }
    const t = linkOf(e);
    if (!t) { return; }
    sync();
    const i = t.dataset.link;
    pinned = pinned === i ? null : i;
    paint(i);
  });
  document.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && e.target.matches && e.target.matches(".sx[data-link]")) {
      e.preventDefault();
      e.target.click();
    }
  });

  window.arasumCopy = (text) => {
    const t = (text || "").trim();
    const toast = (m) => {
      const d = document.createElement("div");
      d.className = "toast";
      d.textContent = m;
      document.body.appendChild(d);
      setTimeout(() => d.remove(), 1800);
    };
    if (!t) { toast("چیزی برای کپی وجود ندارد"); return; }
    const fallback = () => {
      const ta = document.createElement("textarea");
      ta.value = t;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (_) { ok = false; }
      ta.remove();
      toast(ok ? "کپی شد" : "کپی ناموفق بود");
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(t).then(() => toast("کپی شد"), fallback);
    } else {
      fallback();
    }
  };
})();
