# Real 10K drafter corpus

This corpus contains 10,000 unique, non-augmented passages from three public-domain
works:

| Source | Passages |
|---|---:|
| Alexandre Dumas, *The Count of Monte Cristo* | 6,191 |
| Michael Faraday, *Experimental Researches in Electricity, Volume III* | 3,243 |
| William James Sidis, *The Animate and the Inanimate* | 566 |

The resulting split contains 8,348 training, 676 validation, and 976 test items.
Splits are assigned by whole Dumas/Sidis chapter or ten-page Faraday scan block,
not by individual passage, preventing adjacent-source leakage.

Faraday provenance: the 613-page, image-only public-domain scan is Wellcome
Collection item `b21495737`. Text comes from its Internet Archive DjVu OCR XML,
retaining scan-page grouping. The raw scan and OCR derivatives are ignored local
data rather than repository artifacts.

## Reproduction

```bash
python scripts/prepare_real_10k_corpus.py data/processed/real-10k-corpus.jsonl

# Export a fresh credential outside the repository first.
export GOOGLE_API_KEY=...
python scripts/embed_real_corpus.py \
  data/processed/real-10k-corpus.jsonl \
  data/processed/real-10k-embeddings

python scripts/prepare_training_index.py \
  data/processed/real-10k-corpus.jsonl \
  data/processed/real-10k-embeddings/embeddings.npz \
  data/processed/real-10k-training-index

gvd train-vector-drafter \
  data/processed/real-10k-training-index \
  data/processed/real-10k-drafter \
  --model-name HuggingFaceTB/SmolLM2-360M-Instruct
```

Embedding is checkpointed after every batch and resumes only when corpus IDs and
dimensions match. No credential is written to disk. The previously pasted key
should be considered exposed and rotated rather than committed or reused.

## Current state

- Source acquisition: complete.
- Faraday OCR extraction: complete.
- Unique 10K corpus and source-group split: complete.
- Gemini embeddings: complete (10,000 independently embedded 768D vectors).
- Train-only PCA artifact: complete (10,000 128D coordinates; training rank 768).
- Projection training: complete on an RTX 3060 with SmolLM2-360M-Instruct.

## First trained checkpoint

One frozen-LM projection epoch used 8,348 training passages and 676 validation
passages with batch size 1, gradient accumulation 8, eight prefix tokens, and a
128-token target limit. Runtime was 1,034.9 seconds. Train loss was 3.2797 and
held-out validation loss was 3.2564.

Greedy generation on 30 source-stratified test passages produced 11.56% mean
target-word recall versus 4.75% for an identically initialized random projection,
a 2.44× lift. On the first 12 held-out Dumas passages alone, recall was 17.67%
versus 5.76% (3.07×).

The qualitative boundary matters: trained prefixes generated Dumas-like scene
prose, Faraday-like magnetism/coil language, and Sidis-like thermodynamics
language. They did not reconstruct exact held-out passages. This is evidence of
coarse semantic/style inversion, not lossless vector-to-text recovery.

Reproduce the held-out control:

```bash
python scripts/sample_vector_drafter.py \
  data/processed/real-10k-training-index \
  data/processed/real-10k-drafter/alignment_projection_best.pt \
  data/processed/real-10k-drafter/heldout-stratified.json \
  --limit 30 --max-new-tokens 48

python scripts/sample_vector_drafter.py \
  data/processed/real-10k-training-index \
  data/processed/real-10k-drafter/alignment_projection_best.pt \
  data/processed/real-10k-drafter/random-stratified.json \
  --limit 30 --max-new-tokens 48 --random-projection
```
