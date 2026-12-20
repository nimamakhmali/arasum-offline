"""Command line: arasum summarize | serve | info"""
import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .config import Settings
from .errors import SummarizerError


def _settings(a):
    ov = {"threads": getattr(a, "threads", None)}
    md = getattr(a, "model_dir", None)
    if md:
        ov["model_dir"] = Path(md).expanduser()
    return Settings.from_env(**ov)


def _cmd_summarize(a):
    from .summarizer import Summarizer
    if a.file:
        text = Path(a.file).read_text(encoding="utf-8")
    elif a.text:
        text = a.text
    else:
        text = sys.stdin.read()
    try:
        r = Summarizer(_settings(a)).summarize(text, ratio=a.ratio, mbr=a.mbr, fmt=a.format, details=a.details)
    except SummarizerError as e:
        print("ERROR [%s]: %s" % (e.code, e.message), file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(r.summary)
        print("\n[words %d -> %d | requested %.2f | achieved %.3f | chunks %d | %.2fs]"
              % (r.input_words, r.summary_words, r.requested_ratio, r.achieved_ratio, r.chunks,
                 r.elapsed_seconds), file=sys.stderr)
    return 0


def _cmd_serve(a):
    try:
        import uvicorn
        from .api import create_app
    except ImportError:
        print("fastapi/uvicorn are not installed. Run: pip install 'arasum[api]'", file=sys.stderr)
        return 1
    uvicorn.run(create_app(settings=_settings(a)), host=a.host, port=a.port, log_level="info")
    return 0


def _cmd_info(a):
    s = _settings(a)
    ok = (s.model_dir / "ct2_model" / "model.bin").exists()
    print(json.dumps({"version": __version__, "model_dir": str(s.model_dir), "model_found": ok,
                      "threads": s.threads, "min_words": s.min_words, "max_words": s.max_words,
                      "ratio_range": [s.min_ratio, s.max_ratio]}, indent=2))
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="arasum", description="Offline Arabic summarizer")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("summarize", help="summarise a text (stdin, --file or --text)")
    s.add_argument("--file")
    s.add_argument("--text")
    s.add_argument("--ratio", type=float, default=None, help="0.10-0.30 (default 0.20)")
    s.add_argument("--mbr", action="store_true", help="high-quality mode (slower)")
    s.add_argument("--format", choices=["paragraph", "bullets"], default="paragraph")
    s.add_argument("--details", action="store_true")
    s.add_argument("--json", action="store_true")
    s.add_argument("--threads", type=int)
    s.add_argument("--model-dir")
    s.set_defaults(fn=_cmd_summarize)

    v = sub.add_parser("serve", help="run the local REST API")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8000)
    v.add_argument("--threads", type=int)
    v.add_argument("--model-dir")
    v.set_defaults(fn=_cmd_serve)

    i = sub.add_parser("info", help="show configuration and whether the model is found")
    i.add_argument("--threads", type=int)
    i.add_argument("--model-dir")
    i.set_defaults(fn=_cmd_info)

    a = p.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
