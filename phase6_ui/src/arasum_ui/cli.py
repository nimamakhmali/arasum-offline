"""Command line: arasum-ui [--host --port --threads --model-dir --no-ui]"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser(prog="arasum-ui", description="Offline Arabic summarizer: web UI + REST API")
    p.add_argument("--host", default=os.environ.get("ARASUM_UI_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("ARASUM_UI_PORT", "7860")))
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--model-dir", default=None)
    p.add_argument("--no-ui", action="store_true", help="serve only the REST API")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    import uvicorn
    from arasum import Settings
    from .app import build_app
    settings = Settings.from_env(threads=a.threads, model_dir=Path(a.model_dir).expanduser() if a.model_dir else None)
    app = build_app(settings=settings, ui=not a.no_ui)
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
