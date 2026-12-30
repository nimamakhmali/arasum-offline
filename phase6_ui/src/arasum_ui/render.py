"""HTML builders. Every piece of user or model text goes through esc()."""
from __future__ import annotations

import html

from .messages import fmt_num

NPAL = 6

BRAND_SVG = (
    '<svg class="logo" viewBox="0 0 48 48" width="46" height="46" aria-hidden="true">'
    '<defs><linearGradient id="arg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#2DD4BF"/><stop offset="1" stop-color="#F5C26B"/></linearGradient></defs>'
    '<rect x="2" y="2" width="44" height="44" rx="13" fill="url(#arg)" opacity=".16"/>'
    '<rect x="2.6" y="2.6" width="42.8" height="42.8" rx="12.4" fill="none" stroke="url(#arg)" stroke-width="1.4"/>'
    '<path d="M36 16H12M36 24H12M36 32H23" stroke="url(#arg)" stroke-width="3.4" stroke-linecap="round" fill="none"/>'
    '</svg>')
LOCK_SVG = (
    '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">'
    '<path d="M7 11V8a5 5 0 0110 0v3M5 11h14v9H5z" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linejoin="round" stroke-linecap="round"/></svg>')
THEME_SVG = (
    '<svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">'
    '<path d="M21 12.8A9 9 0 1111.2 3a7 7 0 009.8 9.8z" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linejoin="round"/></svg>')


def esc(s):
    return html.escape("" if s is None else str(s), quote=True)


def header_html(ready, info=None):
    ct = (info or {}).get("compute_type")
    sub = "AraBART · CTranslate2" + (" · %s" % esc(str(ct).upper()) if ct else "") + " · پردازش کاملاً محلی"
    if ready:
        pill = '<span class="pill ok"><i class="dot"></i>مدل آماده</span>'
    else:
        pill = '<span class="pill warn"><i class="dot"></i>مدل بارگذاری نشده</span>'
    return (
        '<header class="hdr"><div class="brand">%s<div><h1>خلاصه‌ساز آفلاین متن عربی</h1><p>%s</p></div></div>'
        '<div class="hdr-r">%s<span class="pill">%s بدون اتصال به اینترنت</span>'
        '<button id="theme-toggle" class="icon-btn" type="button" aria-label="تغییر پوسته" title="تیره / روشن">%s</button>'
        '</div></header>' % (BRAND_SVG, sub, pill, LOCK_SVG, THEME_SVG))


def footer_html(version, info=None):
    name = (info or {}).get("name")
    parts = ["arasum %s" % esc(version)]
    if name:
        parts.append("مدل: %s" % esc(name))
    parts.append("رابط: Gradio")
    parts.append("فونت: Noto (OFL)")
    return '<div class="ftr">%s</div>' % " · ".join(parts)


def card_title(text):
    return '<div class="ctitle"><i class="cdot"></i>%s</div>' % esc(text)


def counter_html(st, pct):
    n, mn, mx = st.words, st.min_words, st.max_words
    if st.state == "empty":
        msg = "متن عربی %s تا %s کلمه‌ای را وارد کنید یا یکی از نمونه‌ها را انتخاب کنید." % (
            fmt_num(mn), fmt_num(mx, group=True))
    elif st.state == "not_arabic":
        msg = "این متن عربی به نظر نمی‌رسد."
    elif st.state == "short":
        msg = "حداقل %s کلمه لازم است؛ %s کلمهٔ دیگر کم است." % (fmt_num(mn), fmt_num(mn - n))
    elif st.state == "long":
        msg = "بیش از حداکثر %s کلمه است؛ %s کلمه را کم کنید." % (fmt_num(mx, group=True), fmt_num(n - mx, group=True))
    else:
        msg = "آمادهٔ خلاصه‌سازی"
    cls = {"empty": "empty", "not_arabic": "bad", "short": "short", "long": "long", "ok": "ok"}[st.state]
    fill = min(100.0, 100.0 * n / mx) if mx else 0.0
    zone = 100.0 * mn / mx if mx else 0.0
    tgt = ""
    if st.state == "ok":
        tgt = '<span class="c-tgt">هدف ≈ %s کلمه</span>' % fmt_num(n * float(pct) / 100.0)
    return (
        '<div class="counter %s"><div class="c-top"><span class="c-n">%s <small>کلمه</small></span>'
        '<span class="c-msg">%s</span>%s</div>'
        '<div class="c-bar"><i class="c-zone" style="inset-inline-start:%.2f%%"></i>'
        '<i class="c-fill" style="width:%.2f%%"></i></div>'
        '<div class="c-scale"><b style="inset-inline-start:%.2f%%">%s</b><b style="inset-inline-end:0">%s</b></div></div>'
        % (cls, fmt_num(n, group=True), msg, tgt, zone, fill, zone, fmt_num(mn), fmt_num(mx, group=True)))


def ratio_html(pct):
    """Large read-out above the slider: Latin digits, always in sync with the slider value."""
    n = int(round(float(pct)))
    return (
        '<div class="rv"><div class="rv-l"><span class="rv-t">نسبت خلاصه‌سازی</span>'
        '<span class="rv-s">درصد از طول متن اصلی</span></div>'
        '<div class="rv-n"><b>' + str(n) + '</b><span>%</span></div></div>')


def empty_html():
    return (
        '<div class="empty"><div class="e-t">نتیجه اینجا نمایش داده می‌شود</div>'
        '<div class="steps"><span class="step"><b>1</b>متن عربی را وارد کنید</span>'
        '<span class="step"><b>2</b>نسبت خلاصه را تعیین کنید</span>'
        '<span class="step"><b>3</b>«خلاصه کن» را بزنید</span></div></div>')


def loading_html():
    return (
        '<div class="loading"><div class="l-t">در حال خلاصه‌سازی… ممکن است چند ثانیه طول بکشد؛ '
        'حالت کیفیت بالا چند برابر زمان‌برتر است.</div>'
        '<div class="skel"><i style="width:92%"></i><i style="width:78%"></i><i style="width:85%"></i>'
        '<i style="width:60%"></i></div></div>')


def error_html(title, body, code=""):
    c = '<div class="a-c">%s</div>' % esc(code) if code else ""
    return '<div class="alert" role="alert"><div class="a-t">%s</div><div class="a-b">%s</div>%s</div>' % (
        esc(title), esc(body), c)


def _chip(label, value, sub=""):
    s = '<span class="chip-s">%s</span>' % sub if sub else ""
    return '<div class="chip"><span class="chip-l">%s</span><b class="chip-v">%s</b>%s</div>' % (label, value, s)


def _c(no):
    return "c%d" % ((no - 1) % NPAL)


def result_html(view, fmt="paragraph"):
    r = view.result
    stats = "".join([
        _chip("کلمات متن", fmt_num(r.input_words, group=True)),
        _chip("کلمات خلاصه", fmt_num(r.summary_words)),
        _chip("نسبت واقعی", fmt_num(r.achieved_ratio * 100, 1) + "%", "درخواستی: %s%%" % fmt_num(r.requested_ratio * 100)),
        _chip("تعداد بخش‌ها", fmt_num(r.chunks)),
        _chip("زمان", fmt_num(r.elapsed_seconds, 2) + " s"),
        _chip("روش", "MBR" if r.mbr else "Beam"),
    ])
    linked = view.link_ok
    if linked:
        parts = []
        for c in view.chunks:
            if c.display_no is not None:
                parts.append('<div class="src linked %s" data-link="%d"><span class="no">%s</span><p>%s</p></div>' % (
                    _c(c.display_no), c.index, fmt_num(c.display_no), esc(c.text)))
            else:
                parts.append('<div class="src dim" title="این بخش در خلاصه نیامد (خروجی تکراری یا خالی)"><p>%s</p></div>'
                             % esc(c.text))
        src_body = "".join(parts)
    else:
        src_body = '<div class="src"><p>%s</p></div>' % esc(view.source_text)
    items = []
    for s in view.sections:
        no = fmt_num(s.display_no)
        if linked:
            attrs = 'class="sx %s" data-link="%d" tabindex="0"' % (_c(s.display_no), s.index)
        else:
            attrs = 'class="sx plain"'
        if fmt == "bullets":
            items.append('<li %s><span class="no">%s</span><span class="tx">%s</span></li>' % (attrs, no, esc(s.summary)))
        else:
            items.append('<span %s><span class="no">%s</span>%s</span>' % (attrs, no, esc(s.summary)))
    if fmt == "bullets":
        sum_body = '<ul class="sum-list">%s</ul>' % "".join(items)
    else:
        sum_body = '<p class="sum-par">%s</p>' % " ".join(items)
    if linked:
        hint = ("هر شمارهٔ رنگی در خلاصه به بخشی از متن اصلی وصل است؛ نشانگر را روی هر جمله ببرید یا کلیک کنید تا بخش مبدأ "
                "برجسته شود. این پیوند فقط می‌گوید جمله از کدام بخش تولید شده و درستی محتوا را تأیید نمی‌کند؛ "
                "جمله‌ها را با مبدأ مقایسه کنید.")
    else:
        hint = "پیوند جمله‌ها به بخش مبدأ در این نتیجه در دسترس نیست."
    return (
        '<div class="stats">%s</div><section class="cmp">'
        '<div class="panel"><div class="panel-h"><b>متن اصلی</b><span>%s کلمه</span></div>'
        '<div class="src-scroll">%s</div></div>'
        '<div class="panel"><div class="panel-h"><b>خلاصه</b><span>%s کلمه</span></div>'
        '<div class="sum-body">%s</div></div></section><p class="hint">%s</p>'
        % (stats, fmt_num(r.input_words, group=True), src_body, fmt_num(r.summary_words), sum_body, hint))
