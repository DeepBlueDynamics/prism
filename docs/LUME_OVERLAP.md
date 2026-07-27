# Prism and Lume: overlap and integration boundary

## Executive view

Prism and Lume are complementary layers of the same search architecture.
Lume is a production-oriented Rust retrieval and agent runtime; Prism is an
experimental multimodal geometry, compression, outlier, and semantic-decoding
harness. The cleanest path is to port Prism's validated numerical primitives
into Lume rather than create a second Rust search engine.

## Direct overlap

| Capability | Lume | Prism | Recommended owner |
|---|---|---|---|
| Lexical retrieval | Rust BM25/FST with coordination and spelling | Dependency-free Python BM25 | Lume |
| Dense retrieval | 768D GTR-T5 via Shivvr | 768D Gemini Embedding 2, multimodal | Shared provider trait in Lume |
| Graph retrieval | Entity co-occurrence SKG with significance scoring | Vector kNN communities and centroids | Keep both graph types; fuse scores |
| Vector inversion | GTR-T5 `/invert`, then Markov steering | Multimodal semantic labels plus experimental LM prefix | Common inversion interface |
| PCA | 3D visualization projection | Retrieval compression, residual gating, MRL comparison | Port Prism evaluator/core to Rust |
| Generation | Markov, local/cloud synthesis, agent loop | Extractive fallback and learned adapters | Lume runtime, Prism evaluation gates |
| Evaluation | Hit@k, MRR, nDCG on Q&A | Cross-modal, LOMO, fidelity, compression, controls | Combine into one benchmark command |
| Serving | CLI, MCP, streaming visualization | Python CLI/research artifacts | Lume |

## High-value integration

1. Add a `SemanticEncoder` trait to Lume with GTR-T5 and Gemini implementations.
2. Persist modality, original dimension, output dimension, normalization, model,
   and task-prefix metadata beside every vector cache.
3. Add Prism's MRL/PCA fidelity suite to `lume eval` before changing storage.
4. Use native MRL truncation or int8 storage for the primary index. Use PCA only
   when trained on a representative modality-balanced sample.
5. Retain Lume's SKG significance graph for entity associations and add Prism's
   kNN community graph for unlabeled multimodal structure.
6. Expose Lume's `/invert` and Prism's label drafter behind one typed inversion
   result containing output text, confidence, source modality, and verifier state.

## Evidence-driven constraints

- Prism's 150-fixture test achieved 86.7% cross-modal top-1 retrieval and 80%
  leave-one-modality-out label decoding, versus about 10% chance.
- A PCA basis trained without a modality classified 100% of that unseen modality
  as residual outliers. Lume must not fit an outlier gate on text and apply it
  blindly to images or audio.
- In the balanced fidelity split, float16 preserved every tested neighbor and
  prediction; per-vector symmetric int8 preserved 100% top-1 neighbors, 98.75%
  top-10 neighbors, and every prediction. Quantization is currently the safer
  first storage optimization.
- PCA can preserve or improve small-sample label accuracy at 32-64 dimensions,
  but its nearest-neighbor identity and residual threshold are less stable.

## What should not be merged

- Do not replace Lume's mature BM25/FST path with Prism's Python baseline.
- Do not treat vector inversion as lossless reconstruction.
- Do not use Lume's 3D visualization PCA basis as the retrieval/index basis.
- Do not claim Rust speedups for hosted Gemini calls; network/model latency will
  dominate regardless of client language.
