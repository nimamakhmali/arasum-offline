# arasum - offline Arabic summarisation (local REST API + Python library)

Phase 5 of the BitForge project "offline Arabic text summarisation module".
It wraps the final fine-tuned AraBART model (CTranslate2 INT8, 147 MB) behind

- an installable Python package (`arasum`),
- a local REST API (FastAPI, Swagger UI at `/docs`),
- a small CLI (`arasum summarize | serve | info`).

Everything runs locally. No network access is needed at run time and the model
weights are never modified.

**Target hardware (team decision):** Intel Core i5-1235U, 16 GB RAM, Ubuntu, CPU only.
The original proposal names an i7-12700H; nothing was measured on that CPU.

## Install

Python 3.12 was used for all tests. The package contains code only; the model is
a separate directory (not on GitHub).

~~~bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api,dev]" -c requirements-tested.txt     # development
# or, from a built wheel:
pip install "/path/to/arasum-1.0.1-py3-none-any.whl[api]" -c requirements-tested.txt
~~~

`requirements-tested.txt` pins the versions the tests ran with (ctranslate2 4.9.2,
transformers 4.44.2, tokenizers 0.19.1, numpy 1.26.4). PyTorch is **not** required:
a clean venv built from the wheel imported and ran without `torch`.

### Model location

The model directory must contain `ct2_model/`, `tokenizer/` and `mbr_config.json`
(the layout of the Phase 4 package `arabic_summarizer_ct2_int8`). It is searched in
this order: `ARASUM_MODEL_DIR`, then `phase5_api/model` next to the source tree,
then `~/.arasum/model`. Check with `arasum info` (`model_found: true`).

The second location only makes sense when running from the source tree or an
editable install. If you installed the wheel, set `ARASUM_MODEL_DIR` or put the
model in `~/.arasum/model`. The `~/.arasum/model` fallback has not been tested.

## Quick start

CLI:

~~~bash
arasum summarize --file article.txt --ratio 0.2
arasum summarize --file article.txt --ratio 0.3 --format bullets --json
arasum serve --host 127.0.0.1 --port 8000
~~~

REST:

~~~bash
curl -s http://127.0.0.1:8000/v1/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "<300-3000 Arabic words>", "ratio": 0.2}'
~~~

Python:

~~~python
from arasum.summarizer import Summarizer

s = Summarizer()                      # loads the model once
r = s.summarize(text, ratio=0.2)      # 300-3000 words, ratio 0.10-0.30
print(r.summary, r.achieved_ratio)
~~~

Run the server with **one worker** (each worker would load its own copy of the model).
Interactive docs: `http://127.0.0.1:8000/docs`, schema: `/openapi.json`.

## REST API

| method | path | purpose |
|---|---|---|
| GET | `/health` | liveness; 503 if the model is not loaded |
| GET | `/v1/info` | limits, defaults, model information |
| POST | `/v1/summarize` | summarise a text |

Request body of `POST /v1/summarize`:

| field | type | default | meaning |
|---|---|---|---|
| `text` | string | required | Arabic text, 300-3000 words |
| `ratio` | float | 0.20 | summary length as a fraction of the input, 0.10-0.30 |
| `mbr` | bool | false | slower sampling + MBR selection (see limitations) |
| `format` | `"paragraph"` or `"bullets"` | `"paragraph"` | bullets use `•` |
| `details` | bool | false | also return the per-chunk summaries (`sections`) |

Response fields: `summary`, `input_words`, `summary_words`, `requested_ratio`,
`achieved_ratio`, `chunks`, `mbr`, `elapsed_seconds`, `model`, and `sections`
(only with `details=true`).

### Errors

All errors share one payload: `{"error": {"code": "...", "message": "...", "details": {...}}}`.

| HTTP | code | cause |
|---|---|---|
| 422 | `EMPTY_TEXT` | empty or whitespace-only text |
| 422 | `TEXT_TOO_SHORT` | fewer than 300 words |
| 422 | `TEXT_TOO_LONG` | more than 3000 words |
| 422 | `INVALID_RATIO` | ratio outside 0.10-0.30 |
| 422 | `NOT_ARABIC` | less than half of the letters are Arabic script |
| 422 | `INVALID_REQUEST` | malformed JSON, missing field, wrong type, unknown `format` |
| 401 | `UNAUTHORIZED` | API key required and missing/wrong |
| 413 | `PAYLOAD_TOO_LARGE` | body larger than 5,000,000 bytes |
| 503 | `MODEL_UNAVAILABLE` | model files not found / not loadable |
| 503 | `SERVER_BUSY` | waited longer than the queue timeout (has `Retry-After: 5`) |
| 500 | `GENERATION_FAILED`, `INTERNAL_ERROR` | unexpected failure |

`INVALID_FORMAT` exists in the library (`arasum.errors`) but over HTTP an unknown
`format` is rejected earlier by schema validation as `INVALID_REQUEST`.
Over HTTP, 404 and 405 are the framework defaults.

### Authentication (optional)

If `ARASUM_API_KEY` is set, `/v1/summarize` and `/v1/info` require the header
`X-API-Key`. `/health` and `/docs` stay open (checked in `scripts/live_http_test.py`).
The "Authorize" button of Swagger UI was not tested.

## Configuration (environment variables)

| variable | default | meaning |
|---|---|---|
| `ARASUM_MODEL_DIR` | see above | model directory |
| `ARASUM_THREADS` | min(8, CPU count) | CTranslate2 intra-op threads |
| `ARASUM_BATCH_SIZE` | 16 | chunks per CTranslate2 batch |
| `ARASUM_MIN_WORDS` / `ARASUM_MAX_WORDS` | 300 / 3000 | accepted input length |
| `ARASUM_MIN_RATIO` / `ARASUM_MAX_RATIO` / `ARASUM_DEFAULT_RATIO` | 0.10 / 0.30 / 0.20 | ratio limits and default |
| `ARASUM_MAX_CHUNK_WORDS` | 450 | upper bound of a chunk |
| `ARASUM_QUEUE_TIMEOUT` | 120 | seconds a request waits for the model lock |
| `ARASUM_MAX_BODY_BYTES` | 5000000 | request size limit |
| `ARASUM_API_KEY` | unset | enables `X-API-Key` authentication |
| `ARASUM_WORDS_PER_SUMMARY` | 18 | only used when the length curve is disabled; **not used by the default path** |

`threads=8` was chosen on the target laptop (see Performance). On another machine
re-tune with `scripts/bench_interleaved.py`.

## How the summary length is controlled

The model was fine-tuned on XL-Sum, whose references are 1-2 sentences. Its output
is about 14-19 words whatever the input length, so `min_length` / `max_length`
cannot produce a 10-30 % summary of a 3000-word text. Instead:

1. the cleaned text (control characters removed, whitespace collapsed; no letter
   normalisation) is split into sentences;
2. it is partitioned into `k` contiguous chunks of near-equal size (cut at sentence
   boundaries, never larger than 450 words);
3. each chunk is summarised by the model (one batch) and the results are joined in
   the original order.

`k` is chosen with a length curve measured by `scripts/calibrate.py` (chunk size
-> mean output words, 30 XL-Sum test articles, beam 8; `reports/calibration_default.txt`).
Model output shrinks for small chunks (30 words -> 14.0 words, 90 words -> 18.5),
so a constant "18 words per chunk" under-shoots at ratio 0.3.

The result is therefore a sequence of chunk summaries, not a single abstractive
summary of the whole document.

## Measured results

All numbers: this laptop (i5-1235U), `threads=8`, batch 16, beam decoding, model
already loaded. Times are the `summarize()` call only (no HTTP). Median of 3 runs.
Texts of 1000-3000 words are concatenations of unrelated articles, so they are valid
for time and length only, not for quality.
The CPU was thermally throttling (kernel `package_throttle_count` rose by about
52,000 during this run).

| words | ratio 0.1 | ratio 0.2 | ratio 0.3 |
|---|---|---|---|
| 300 | 0.82 s | 1.14 s | 1.70 s |
| 1000 | 1.82 s | 3.30 s | 4.17 s |
| 2000 | 4.25 s | 7.46 s | 8.64 s |
| 3000 | 7.62 s | 10.38 s | **14.81 s** (max of 3 runs 15.63 s) |

The 15 s target of the proposal is met in 11 of 12 cells and is borderline for
3000 words at ratio 0.3. (`reports/bench_final.txt`)

Achieved ratio (`reports/validate_curve.txt`): 20 held-out XL-Sum test articles of
310-743 words (not used for calibration), end to end.

| requested | mean achieved | mean abs. relative error | within +-20 % |
|---|---|---|---|
| 0.1 | 0.098 | 15.7 % | 75 % |
| 0.2 | 0.198 | 6.9 % | 100 % |
| 0.3 | 0.304 | 9.2 % | 85 % |

For 2000-3000 words the achieved ratios were 0.095-0.099 (0.1), 0.188-0.192 (0.2)
and 0.276-0.283 (0.3) (single texts).

Other checks:

- the engine reproduces the Phase 4 CT2 beam outputs exactly on 10/10 test inputs;
- unit tests: `python -m pytest -q -m "not integration"` (35 passed);
  integration tests (need the model): `python -m pytest -q -m integration` (2 passed);
- live HTTP test against a real server, including all error codes, concurrency and
  API key: `python scripts/live_http_test.py` (28/28 checks passed,
  `reports/live_http_test.txt`);
- single-pass model quality (Phase 4, XL-Sum test, n=200, beam): ROUGE-1 0.3160,
  ROUGE-2 0.1619, ROUGE-L 0.2833 (FP32 baseline 0.3184 / 0.1647 / 0.2839).
  The 10-30 % chunked summaries have **no** ROUGE number: XL-Sum references are far
  shorter than the summaries produced here.

## Known limitations

- **Quality of the 10-30 % summaries is not evaluated.** Faithfulness (no invented
  facts) and repetition were not measured automatically. Sample pairs for manual
  review are generated by `scripts/review_samples.py`. XL-Sum models are known
  to sometimes produce unsupported statements.
- **Ratio accuracy is approximate**, especially for short inputs and ratio 0.1
  (the number of chunks is an integer and the output length of each chunk varies by
  about ±4–5 words). A 300-word text at ratio 0.3 gave 0.38.
- **3000 words at ratio 0.3 is borderline** for the 15 s target on the target laptop.
- **`mbr=true` is much slower** than beam decoding and should stay optional
  (sampling 16 candidates per chunk). See `reports/PHASE5_REPORT.md` for numbers.
- **One request at a time.** The model is guarded by a single lock; concurrent
  requests queue and wait up to `ARASUM_QUEUE_TIMEOUT` seconds, then get `SERVER_BUSY`.
- **Timings depend on the machine and its temperature.** Repeated runs of the same
  configuration varied by up to ~2.5x on the laptop (thermal throttling).
- Only the target laptop was measured. Memory of the running service was not
  measured separately (the benchmark process peaked at 792 MB RSS, including
  benchmark data).

## Layout

~~~text
phase5_api/
  src/arasum/      errors, config, text, chunking, mbr, engine, summarizer, schemas, api, cli
  tests/           unit tests, API tests (TestClient), integration tests (need the model)
  scripts/         calibrate, validate_ratio, bench, bench_interleaved, live_http_test, review_samples
  reports/         raw outputs of every measurement quoted above
  model/           (not in git) ct2_model/, tokenizer/, mbr_config.json
  pyproject.toml, requirements-tested.txt
~~~
