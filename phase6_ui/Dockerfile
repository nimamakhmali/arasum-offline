FROM python:3.12-slim AS builder

LABEL stage=arasum-builder
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY wheels /wheels
COPY constraints.txt /constraints.txt
RUN pip install --no-index --find-links /wheels \
        --prefix=/install \
        -c /constraints.txt \
        "/wheels/arasum-1.0.0-py3-none-any.whl[api]" \
        gradio==6.17.3


FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY --from=builder /install /usr/local

WORKDIR /app
COPY arasum_ui /app/arasum_ui

RUN useradd --system --uid 10001 --create-home app

ENV PYTHONPATH=/app \
    HOME=/home/app \
    ARASUM_UI_HOST=0.0.0.0 \
    ARASUM_UI_PORT=7860 \
    ARASUM_MODEL_DIR=/model \
    GRADIO_ANALYTICS_ENABLED=False \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

USER app
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/health', timeout=4).status == 200 else 1)"

CMD ["python", "-m", "arasum_ui"]


FROM base AS bundled
COPY --chown=app:app model /model


FROM base AS runtime
