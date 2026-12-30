"""Gradio front-end mounted on the arasum FastAPI app: one process, one model, one lock."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import gradio as gr
from fastapi.staticfiles import StaticFiles

from . import render
from .messages import fmt_num
from .service import UiService
from .theme import make_theme

log = logging.getLogger("arasum_ui")
ASSETS = Path(__file__).resolve().parent / "assets"
TITLE = "خلاصه‌ساز آفلاین متن عربی"


def load_examples():
    p = ASSETS / "examples.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def _const(v):
    return lambda: v


def build_blocks(service):
    lim = service.settings
    lo, hi, mid = (int(round(lim.min_ratio * 100)), int(round(lim.max_ratio * 100)),
                   int(round(lim.default_ratio * 100)))
    examples = load_examples()

    with gr.Blocks(title=TITLE, analytics_enabled=False, fill_width=True) as demo:
        header = gr.HTML(service.header_html(), elem_id="hdr-wrap", apply_default_css=False, padding=False, container=False)
        with gr.Row(elem_id="workspace", equal_height=False):
            with gr.Column(scale=7, elem_classes="card", elem_id="input-card"):
                gr.HTML(render.card_title("متن عربی"), apply_default_css=False, padding=False, container=False)
                text = gr.Textbox(
                    show_label=False, container=False, lines=15, max_lines=15, rtl=True, text_align="right",
                    placeholder="متن عربی خود را اینجا بچسبانید…", elem_id="src-text")
                counter = gr.HTML(render.counter_html(service.analyze(""), mid), elem_id="counter",
                                  apply_default_css=False, padding=False, container=False)
                ex_btns = []
                if examples:
                    with gr.Row(elem_id="examples"):
                        for i, e in enumerate(examples):
                            ex_btns.append(gr.Button("%s · %s کلمه" % (e["title"], fmt_num(e["words"])), size="sm",
                                                     elem_id="ex-%d" % i, elem_classes="ex-btn"))
            with gr.Column(scale=4, elem_classes="card", elem_id="ctl-card"):
                gr.HTML(render.card_title("تنظیمات"), apply_default_css=False, padding=False, container=False)
                ratio_view = gr.HTML(render.ratio_html(mid), elem_id="ratio-view", apply_default_css=False,
                                     padding=False, container=False)
                pct = gr.Slider(minimum=lo, maximum=hi, step=1, value=mid, elem_id="ratio",
                                label="نسبت خلاصه‌سازی")
                with gr.Row(elem_id="presets"):
                    p_lo = gr.Button("%s%% فشرده" % fmt_num(lo), size="sm", elem_classes="preset")
                    p_mid = gr.Button("%s%% متعادل" % fmt_num(mid), size="sm", elem_classes="preset")
                    p_hi = gr.Button("%s%% مفصل" % fmt_num(hi), size="sm", elem_classes="preset")
                fmt = gr.Radio(choices=[("فقرهٔ پیوسته", "paragraph"), ("فهرست نقطه‌ای", "bullets")],
                               value="paragraph", label="قالب خروجی", elem_id="fmt", rtl=True)
                mbr = gr.Checkbox(value=False, label="کیفیت بالا (MBR)", elem_id="mbr",
                                  info="برای هر بخش 16 نمونه تولید و بهترین انتخاب می‌شود؛ حدود 6 برابر کندتر از حالت عادی.")
                run = gr.Button("خلاصه کن", variant="primary", size="lg", elem_id="run-btn", interactive=False)
                clear = gr.Button("پاک‌سازی", elem_id="clear-btn")

        with gr.Column(elem_classes="card", elem_id="out-card"):
            gr.HTML(render.card_title("نتیجه: مقایسهٔ متن اصلی و خلاصه"), apply_default_css=False, padding=False,
                    container=False)
            result = gr.HTML(render.empty_html(), elem_id="result", apply_default_css=False, padding=False,
                             container=False)
            plain = gr.Textbox(label="متن خلاصه (برای کپی یا ویرایش)", lines=6, rtl=True, text_align="right",
                               interactive=True, elem_id="plain")
            with gr.Row(elem_id="out-actions"):
                copy = gr.Button("کپی خلاصه", elem_id="copy-btn")
                dl = gr.DownloadButton(label="دانلود (TXT)", visible=False, elem_id="dl-btn")
        gr.HTML(service.footer_html(), apply_default_css=False, padding=False, container=False)

        def live(text_v, pct_v):
            st = service.analyze(text_v)
            return (render.counter_html(st, pct_v or 0), render.ratio_html(pct_v or mid),
                    gr.Button(interactive=(st.state == "ok")))

        text.change(live, [text, pct], [counter, ratio_view, run], show_progress="hidden", queue=False, api_name=False)
        pct.change(live, [text, pct], [counter, ratio_view, run], show_progress="hidden", queue=False, api_name=False)
        for b, e in zip(ex_btns, examples):
            b.click(_const(e["text"]), None, text, queue=False, api_name=False)
        p_lo.click(_const(lo), None, pct, queue=False, api_name=False)
        p_mid.click(_const(mid), None, pct, queue=False, api_name=False)
        p_hi.click(_const(hi), None, pct, queue=False, api_name=False)

        def on_run(text_v, pct_v, fmt_v, mbr_v):
            yield render.loading_html(), "", gr.DownloadButton(visible=False), gr.Button(interactive=False)
            r = service.run_for_ui(text_v, pct_v, fmt_v, mbr_v)
            yield r.html, r.plain, gr.DownloadButton(value=r.file, visible=bool(r.file)), gr.Button(interactive=True)

        run.click(on_run, [text, pct, fmt, mbr], [result, plain, dl, run], concurrency_limit=1,
                  show_progress="hidden", api_name=False)
        clear.click(lambda: ("", render.empty_html(), "", gr.DownloadButton(visible=False)), None,
                    [text, result, plain, dl], queue=False, api_name=False)
        copy.click(fn=None, inputs=[plain], outputs=None, js="(t) => { window.arasumCopy(t); }", api_name=False)
        demo.load(lambda: service.header_html(), None, header, queue=False, api_name=False)
    return demo


def build_app(summarizer=None, settings=None, preload=True, ui=True):
    from arasum.api import create_app
    api = create_app(summarizer=summarizer, settings=settings, preload=preload)
    if not ui:
        return api
    service = UiService(api.state.summarizer)
    api.mount("/ui-assets", StaticFiles(directory=str(ASSETS)), name="ui-assets")
    blocks = build_blocks(service)
    css = (ASSETS / "style.css").read_text(encoding="utf-8")
    head = '<script src="/ui-assets/app.js?v=%d" defer></script>' % int((ASSETS / "app.js").stat().st_mtime)
    return gr.mount_gradio_app(api, blocks, path="/", theme=make_theme(), css=css, head=head, ssr_mode=False,
                               show_error=True)
