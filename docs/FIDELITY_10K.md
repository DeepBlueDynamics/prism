# 10K multimodal fidelity stress test

## Result

The complete 10,000-vector campaign ran in 164.072 seconds on the development
host (1,077.819 user CPU seconds, 68.765 system CPU seconds). It evaluated 8,000
training and 2,000 held-out vectors (actual balanced rounding: 7,990/2,010), 18
PCA/MRL representations, two quantizers, and six noise levels.

The evaluator used 200,000 deterministic vector pairs per geometry condition and
exact blocked top-k retrieval against all training candidates. Peak score-matrix
memory is bounded by the 256-query block size rather than growing as 10K².

## Corpus provenance

This is a scalability and perturbation-robustness corpus, not 10,000 independent
Gemini API calls. It deterministically expands 150 real 768D Gemini Embedding 2
text/image/audio vectors, balances every label/modality group, and adds normalized
Gaussian jitter with σ=0.01. Reproduce it with:

```bash
python scripts/prepare_fidelity_10k.py \
  data/multimodal-cifar10/fixtures.json \
  data/processed/cifar10-embeddings.npz \
  data/processed/fidelity-10k

gvd fidelity-evaluate \
  data/processed/fidelity-10k/fixtures.json \
  data/processed/fidelity-10k/embeddings.npz \
  data/processed/fidelity-10k/report.json
```

Generated data and the raw report are ignored because they are reproducible.

## Compression

Full 768D float32 label accuracy was 1.000 with a Wilson 95% interval of
[0.9981, 1.0000].

| Method | Dims | Label accuracy | Recall@1 | Recall@10 | Pairwise Spearman |
|---|---:|---:|---:|---:|---:|
| PCA | 8 | 0.7070 | 0.0308 | 0.2058 | 0.9082 |
| PCA | 32 | 0.9632 | 0.0428 | 0.2591 | 0.9253 |
| PCA | 64 | 0.9836 | 0.0587 | 0.2968 | 0.9275 |
| PCA | 128 | 1.0000 | 0.0886 | 0.3567 | 0.9288 |
| PCA | 384 | 1.0000 | 0.3269 | 0.5940 | 0.9298 |
| PCA | 768 | 1.0000 | 0.7532 | 0.8709 | 0.9306 |
| MRL prefix | 8 | 0.5587 | 0.0169 | 0.1239 | 0.4251 |
| MRL prefix | 32 | 0.8731 | 0.0403 | 0.2576 | 0.6542 |
| MRL prefix | 64 | 0.9438 | 0.0622 | 0.2915 | 0.6930 |
| MRL prefix | 128 | 0.9811 | 0.0925 | 0.3509 | 0.9490 |
| MRL prefix | 384 | 1.0000 | 0.2607 | 0.5293 | 0.9741 |
| MRL prefix | 768 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

PCA at 768 dimensions is not an identity transform for cosine search because it
centers the data before projection. The residual gate also became pathological at
intermediate/high PCA dimensions (75.5% test outliers at 256D and 99.4% at 512D),
confirming that residual thresholds can be unstable under even a controlled
train/test perturbation shift.

## Quantization

| Representation | Payload bytes/vector | Label accuracy | Recall@1 | Recall@10 | Pairwise Spearman |
|---|---:|---:|---:|---:|---:|
| float32 | 3,072 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| float16 | 1,536 | 1.0000 | 0.9955 | 0.9988 | 1.0000 |
| per-vector int8 | 768 + scale | 1.0000 | 0.8632 | 0.9254 | 0.9999 |

Float16 is the strongest default compression candidate. Int8 preserves global
geometry and semantic classification but changes exact neighbors inside the very
tight synthetic clusters; its scale metadata is not included in the payload
number.

## Noise boundary

Label accuracy remained 1.000 through σ=0.01 even while recall@1 fell to 0.2930.
At σ=0.025 label accuracy was 0.9950; at σ=0.05 it fell to 0.7259, and at σ=0.1
to 0.2756. This demonstrates why classification accuracy alone is not an adequate
fidelity measure for retrieval indexes.

## Conclusion

High-level semantic organization is substantially more robust than exact local
neighborhood identity. For this corpus, 128D PCA can retain the label boundary,
but it cannot substitute for the full vector when exact retrieval order matters.
Float16 offers the best measured storage/fidelity tradeoff. The next evidentiary
step is a 10K corpus of independently embedded items, followed by task relevance
metrics rather than synthetic-neighbor identity alone.
