# BERTScore (Phase 4)

- model: `xlm-roberta-large`, bert_score 0.3.12, CPU, no idf, default layer
- baseline: unrelated in-domain pairs (n_base=1000, seed=0), same method as phase-3 cell 12I
- reference source: phase4_data.json/by_id/ref
- delta = ct2_int8 - torch_fp32; paired bootstrap 95% CI (10000 resamples)

| mode | n | metric | torch_fp32 | ct2_int8 | delta [95% CI] | same output |
|---|---|---|---|---|---|---|
| beam | 200 | raw F1 | 0.9059 | 0.9055 | -0.0004 [-0.0014, +0.0006] | 54% |
| beam | 200 | rescaled F1 | 0.3443 | 0.3390 | -0.0053 [-0.0123, +0.0018] | 54% |
| mbr | 40 | raw F1 | 0.9053 | 0.9069 | +0.0016 [-0.0021, +0.0053] | 2% |
| mbr | 40 | rescaled F1 | 0.3371 | 0.3421 | +0.0050 [-0.0210, +0.0311] | 2% |

Notes:
- MBR uses random sampling and torch/CT2 samplers are not identical, so MBR deltas on n=40 are noisy.
- Phase-3 value (0.9038, GPU, different settings) is context only, not a row of this table.
