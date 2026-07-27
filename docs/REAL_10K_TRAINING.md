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
- Gemini embeddings: waiting for a credential in the active process environment.
- Projection training: follows embedding and index artifact creation.
