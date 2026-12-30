"""Persian UI strings; numbers are formatted with Latin digits."""


def fmt_num(v, decimals=0, group=False):
    """Format a number with Latin digits (plain 1234 or grouped 1,234)."""
    if decimals:
        s = "%.*f" % (decimals, float(v))
    elif group:
        s = "{:,}".format(int(round(v)))
    else:
        s = "%d" % int(round(v))
    return s


def friendly_error(payload):
    """Map an arasum error payload to (title, body) in Persian."""
    err = payload.get("error", payload) if isinstance(payload, dict) else {}
    code = str(err.get("code", "ERROR"))
    msg = str(err.get("message", ""))
    d = err.get("details") or {}
    if code == "EMPTY_TEXT":
        return "متنی وارد نشده", "کادر متن خالی است. متن عربی را بچسبانید یا یکی از نمونه‌ها را انتخاب کنید."
    if code == "TEXT_TOO_SHORT":
        return "متن کوتاه است", "متن %s کلمه دارد؛ حداقل %s کلمه لازم است." % (
            fmt_num(d.get("words", 0)), fmt_num(d.get("min_words", 0)))
    if code == "TEXT_TOO_LONG":
        return "متن بلند است", "متن %s کلمه دارد؛ حداکثر %s کلمه مجاز است." % (
            fmt_num(d.get("words", 0), group=True), fmt_num(d.get("max_words", 0), group=True))
    if code == "INVALID_RATIO":
        return "نسبت نامعتبر", "نسبت خلاصه‌سازی باید بین %s%% و %s%% باشد." % (
            fmt_num(float(d.get("min_ratio", 0.1)) * 100), fmt_num(float(d.get("max_ratio", 0.3)) * 100))
    if code == "NOT_ARABIC":
        frac = d.get("arabic_letter_fraction")
        extra = " (سهم حروف عربی: %s%%)" % fmt_num(float(frac) * 100) if frac is not None else ""
        return "متن عربی نیست", "این متن به زبان عربی به نظر نمی‌رسد" + extra + "."
    if code == "SERVER_BUSY":
        return "مدل مشغول است", "درخواست دیگری در حال پردازش است. چند ثانیه بعد دوباره تلاش کنید."
    return "خطا (%s)" % code, msg or "خطای ناشناخته."
