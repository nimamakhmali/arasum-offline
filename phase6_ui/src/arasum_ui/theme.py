"""Gradio theme with system/bundled fonts only (no GoogleFont => no request to fonts.googleapis.com)."""


def make_theme():
    import gradio as gr
    return gr.themes.Base(
        primary_hue=gr.themes.colors.teal,
        secondary_hue=gr.themes.colors.amber,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_lg,
        font=["ArasumSans", "Noto Sans Arabic", "DejaVu Sans", "sans-serif"],
        font_mono=["ui-monospace", "DejaVu Sans Mono", "monospace"],
    )
