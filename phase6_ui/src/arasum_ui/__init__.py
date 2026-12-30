"""arasum-ui: offline web interface (Gradio) for the arasum Arabic summarizer."""
import os

# Must run before gradio / huggingface libraries are imported anywhere.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

__version__ = "1.0.0"
