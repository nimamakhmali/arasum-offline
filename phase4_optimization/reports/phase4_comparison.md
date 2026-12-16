# BitForge: Phase 4 optimization report (auto-generated)

CPU: 12th Gen Intel(R) Core(TM) i5-1235U | threads used: 2 (CPUs [0, 2]) | governor: performance | AC: False
Versions: {'torch': '2.4.1+cpu', 'transformers': '4.44.2', 'onnxruntime': '1.19.2', 'optimum': '1.22.0', 'ctranslate2': '4.9.2'} | python 3.12.3
Model SHA-256 match: True
Samples: beam N=200, MBR N=40 (random XL-Sum Arabic test samples, seed 42); long text 1000 words = 1234 tokens, max source 1024, truncated=True

**Baseline = the original FP32 model on this CPU (not the GPU numbers of phase 3).** ROUGE = the project's own implementation (`summarizer.py`, normalized word tokens, F1). Quality gate: lower 95% bootstrap bound of the paired delta (R1 and RL) >= -0.010. The MBR quality comparison uses few samples and is informational.

## Resources

| variant            |   disk_MB |   load_s |   RSS_after_load_MB |   peak_RSS_MB |   peak_vs_base |
|:-------------------|----------:|---------:|--------------------:|--------------:|---------------:|
| torch_fp32         |       557 |    0.862 |                 325 |          1900 |          1     |
| ct2_int8           |       147 |    0.33  |                 523 |          1266 |          0.666 |
| ort_fp32           |       865 |    4.603 |                2259 |          3298 |          1.736 |
| ort_fp32_split     |      1374 |    3.528 |                2806 |          4074 |          2.144 |
| ort_int8           |       698 |    3.886 |                1404 |          2903 |          1.528 |
| ort_int8_pc        |       700 |    3.772 |                1408 |          2855 |          1.503 |
| ort_int8_pc_nolm   |       929 |    2.72  |                1867 |          3186 |          1.677 |
| torch_dynint8      |       298 |    4.159 |                1166 |          2111 |          1.111 |
| torch_dynint8_nolm |       260 |    3.372 |                1124 |          2007 |          1.056 |

## Latency

| variant            |   beam_mean_s |   beam_p95_s |   beam_max_s |   mbr_mean_s |   mbr_p95_s |   mbr_select_ms |   long_beam_s |   long_mbr_s |   speedup_beam |   speedup_mbr |
|:-------------------|--------------:|-------------:|-------------:|-------------:|------------:|----------------:|--------------:|-------------:|---------------:|--------------:|
| torch_fp32         |         3.499 |        5.598 |        7.131 |        8.325 |      12.31  |           9.36  |         6.179 |       13.648 |          1     |         1     |
| ct2_int8           |         0.814 |        1.472 |        1.658 |        4.411 |       6.64  |          11.825 |         1.764 |        7.649 |          4.299 |         1.887 |
| ort_fp32           |         5.499 |        9.897 |       13.954 |       14.181 |      21.645 |          13.57  |        11.37  |       19.484 |          0.636 |         0.587 |
| ort_fp32_split     |         5.705 |        9.543 |       12.801 |       16.39  |      30.371 |          14.224 |        12.067 |       26.382 |          0.613 |         0.508 |
| ort_int8           |         3.754 |        6.828 |       10.585 |       12.909 |      19.293 |          14.723 |         7.013 |       17.668 |          0.932 |         0.645 |
| ort_int8_pc        |         4.021 |        7.403 |       12.916 |       12.805 |      19.062 |          14.494 |         6.479 |       18.453 |          0.87  |         0.65  |
| ort_int8_pc_nolm   |         3.103 |        5.769 |        8.188 |       12.268 |      17.205 |          16.25  |         6.149 |       15.587 |          1.128 |         0.679 |
| torch_dynint8      |         1.933 |        3.712 |        4.634 |        5.81  |       9.392 |           9.025 |         3.761 |        9.391 |          1.81  |         1.433 |
| torch_dynint8_nolm |         2.757 |        4.773 |        5.74  |        7.283 |      11.027 |           8.671 |         5.149 |       11.118 |          1.269 |         1.143 |

## Quality

| variant            |   beam_n |   beam_R1 |   beam_R2 |   beam_RL |   mbr_n |   mbr_R1 |   mbr_R2 |   mbr_RL | beam_dR1[CI95]            | beam_dRL[CI95]            | beam_gate   |   beam_exact_same | mbr_dR1[CI95]             | mbr_dRL[CI95]             | mbr_gate                      |   mbr_exact_same |
|:-------------------|---------:|----------:|----------:|----------:|--------:|---------:|---------:|---------:|:--------------------------|:--------------------------|:------------|------------------:|:--------------------------|:--------------------------|:------------------------------|-----------------:|
| torch_fp32         |      200 |    0.3184 |    0.1647 |    0.2839 |      40 |   0.3154 |   0.1516 |   0.2779 | nan                       | nan                       | nan         |           nan     | nan                       | nan                       | nan                           |          nan     |
| ct2_int8           |      200 |    0.316  |    0.1619 |    0.2833 |      40 |   0.3129 |   0.1498 |   0.2828 | -0.0024 [-0.0091,+0.0042] | -0.0006 [-0.0062,+0.0055] | PASS        |             0.54  | -0.0024 [-0.0296,+0.0249] | +0.0048 [-0.0197,+0.0302] | FAIL (small n: informational) |            0.025 |
| ort_fp32           |      200 |    0.3184 |    0.1647 |    0.2839 |      40 |   0.3154 |   0.1516 |   0.2779 | +0.0000 [+0.0000,+0.0000] | +0.0000 [+0.0000,+0.0000] | PASS        |             1     | +0.0000 [+0.0000,+0.0000] | +0.0000 [+0.0000,+0.0000] | PASS (small n: informational) |            1     |
| ort_fp32_split     |      200 |    0.3184 |    0.1647 |    0.2839 |      40 |   0.3154 |   0.1516 |   0.2779 | +0.0000 [+0.0000,+0.0000] | +0.0000 [+0.0000,+0.0000] | PASS        |             1     | +0.0000 [+0.0000,+0.0000] | +0.0000 [+0.0000,+0.0000] | PASS (small n: informational) |            1     |
| ort_int8           |      200 |    0.3277 |    0.1665 |    0.2917 |      40 |   0.3293 |   0.1643 |   0.2985 | +0.0094 [-0.0020,+0.0194] | +0.0078 [-0.0023,+0.0173] | PASS        |             0.255 | +0.0140 [-0.0066,+0.0362] | +0.0206 [+0.0004,+0.0424] | PASS (small n: informational) |            0.1   |
| ort_int8_pc        |      200 |    0.3145 |    0.1593 |    0.2776 |      40 |   0.3174 |   0.1603 |   0.2835 | -0.0038 [-0.0109,+0.0039] | -0.0063 [-0.0130,+0.0009] | FAIL        |             0.45  | +0.0021 [-0.0152,+0.0181] | +0.0056 [-0.0133,+0.0216] | FAIL (small n: informational) |            0.325 |
| ort_int8_pc_nolm   |      200 |    0.3184 |    0.1651 |    0.2843 |      40 |   0.3155 |   0.1558 |   0.2851 | +0.0001 [-0.0068,+0.0075] | +0.0004 [-0.0064,+0.0068] | PASS        |             0.495 | +0.0002 [-0.0158,+0.0157] | +0.0071 [-0.0120,+0.0238] | FAIL (small n: informational) |            0.325 |
| torch_dynint8      |      200 |    0.3228 |    0.1637 |    0.2887 |      40 |   0.2985 |   0.144  |   0.2646 | +0.0044 [-0.0077,+0.0151] | +0.0048 [-0.0062,+0.0145] | PASS        |             0.2   | -0.0168 [-0.0439,+0.0091] | -0.0133 [-0.0348,+0.0086] | FAIL (small n: informational) |            0.05  |
| torch_dynint8_nolm |      200 |    0.3204 |    0.1596 |    0.2823 |      40 |   0.3005 |   0.1371 |   0.2741 | +0.0020 [-0.0088,+0.0121] | -0.0016 [-0.0123,+0.0075] | FAIL        |             0.215 | -0.0149 [-0.0424,+0.0132] | -0.0038 [-0.0274,+0.0205] | FAIL (small n: informational) |            0.025 |

## Target check (<15s)

| variant            | long_beam<15s   | long_mbr<15s   | mbr_p95<15s   | baseline<60s   |
|:-------------------|:----------------|:---------------|:--------------|:---------------|
| torch_fp32         | True            | True           | True          | True           |
| ct2_int8           | True            | True           | True          | True           |
| ort_fp32           | True            | False          | False         | True           |
| ort_fp32_split     | True            | False          | False         | True           |
| ort_int8           | True            | False          | False         | True           |
| ort_int8_pc        | True            | False          | False         | True           |
| ort_int8_pc_nolm   | True            | False          | False         | True           |
| torch_dynint8      | True            | True           | True          | True           |
| torch_dynint8_nolm | True            | True           | True          | True           |

Drift check: torch_fp32 re-run / first run beam latency = 0.74x (WARNING: >10% drift; timings may be unreliable (thermal throttling or background load))

Recommended: ct2_int8 (fastest ~1000-word MBR latency among variants that pass the beam quality gate and are faster than the baseline).

## Caveats
- Measured on the author's laptop CPU (the stated target hardware), not on a different machine.
- Results are one run on a laptop; the drift check above indicates timing stability.
- Quantization noise changes sampling paths, so MBR outputs differ at the text level even when quality is equal.
- Hallucination/faithfulness and out-of-domain quality were not evaluated.


GGUF/llama.cpp probe: see results/gguf_probe.txt
