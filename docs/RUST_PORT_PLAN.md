# Prism → Rust/Lume Port Plan

Status: implementation proposal. Speedups below are engineering hypotheses, not measured Rust results.

## Decision

Port Prism's latency-sensitive indexing and inference path into Lume, while retaining the Python package as the reference implementation and experiment/training harness. Do not rewrite the hosted Gemini embedding call: put it behind a shared provider interface and persist the resulting vectors in a format both implementations can read.

This split combines Prism's multimodal geometry and fidelity evaluation with Lume's existing Rust BM25/FST search, semantic mesh, inversion, agent, and MCP runtime.

## Scope and ownership

| Capability | Python reference | Rust destination | Strategy |
|---|---|---|---|
| Gemini text/image/audio embedding | `crossmodal.py` | `embedding/gemini.rs` provider | Keep HTTP boundary; share request/response fixtures |
| PCA fit/transform and residual gate | `compression.py` | `geometry/pca.rs` | Port with deterministic sign/order conventions |
| Exact cosine kNN graph | `graph.py` | `graph/knn.rs` | Parallelize; add optional approximate backend later |
| Community assignment/centroids | `graph.py` | `graph/community.rs` | Match reference output before changing algorithms |
| BM25 outlier index | `outliers.py` | Lume FST/BM25 | Reuse Lume rather than create a second engine |
| Label drafter/ridge decoder | `label_drafter.py` | `drafter/linear.rs` | Port inference first; training can remain Python initially |
| Fidelity evaluation | `fidelity.py` | `benches/fidelity.rs` plus shared JSON schema | Make cross-language parity a release gate |
| Manifest/index persistence | `index.py` | `storage/prism.rs` | Versioned schema; start JSON-compatible, then add binary/mmap |
| Draft verification | `speculative.py` | Lume generation/runtime boundary | Keep provider-agnostic; do not claim true speculative decoding without token-level target access |

The canonical boundary should be a Lume `SemanticEncoder` trait returning a normalized vector plus model, dimension, task type, modality, and normalization metadata. PCA artifacts must include mean, components, explained variance, threshold, training-corpus fingerprint, and format version.

## Proposed crate layout

```text
lume/
  crates/prism-core/
    src/embedding/{mod.rs,gemini.rs}
    src/geometry/{pca.rs,quantize.rs,similarity.rs}
    src/graph/{knn.rs,community.rs}
    src/drafter/linear.rs
    src/storage.rs
  benches/{latency.rs,fidelity.rs}
```

Candidate dependencies: `serde`, `reqwest`, `tokio`, `ndarray` or `faer`, `rayon`, `petgraph`, `half`, and `criterion`. Select the linear-algebra backend only after comparing the same BLAS/thread configuration used by NumPy. Lume's existing power-iteration PCA is useful for visualization, but a fidelity-sensitive top-64/128 projection needs an eigensolver with convergence checks and deterministic component ordering.

## Delivery plan

### Milestone 0 — Freeze the contract (2–3 engineer-days)

- Publish shared fixture manifests and golden outputs for full, PCA, MRL, float16, int8, and noise conditions.
- Version index metadata and define numerical tolerances.
- Record Python baselines with pinned hardware, thread counts, warmup, and dataset hash.

Exit gate: Rust can deserialize every reference fixture and Python can read every Rust-produced manifest.

### Milestone 1 — Numerical core (4–6 engineer-days)

- Implement normalization, cosine similarity, PCA transform/reconstruction error, float16, and per-vector int8.
- Initially load PCA artifacts fit by Python; add Rust fitting only after transform parity.
- Port the label-drafter inference matrix.

Exit gate: cosine error ≤1e-5 for float32, matched outlier decisions except documented threshold ties, and identical label predictions on the fidelity fixture.

### Milestone 2 — Retrieval and graph (5–8 engineer-days)

- Connect Prism outliers to Lume BM25/FST.
- Implement exact blocked cosine kNN with Rayon and deterministic tie-breaking.
- Port community centroids/assignments; retain both Lume's significance-weighted entity graph and Prism's geometric neighborhood graph.

Exit gate: neighbor recall against the Python exact reference is 1.0 at k=10 and community/centroid drift stays within the agreed tolerance.

### Milestone 3 — Runtime integration (4–7 engineer-days)

- Implement the encoder trait and Gemini provider.
- Add versioned persistence, atomic writes, and optional mmap/binary vector slabs.
- Expose retrieval and inversion through Lume's CLI/MCP boundary.

Exit gate: the same query fixture returns equivalent candidates, scores, routing decision, and draft label in both runtimes.

### Milestone 4 — Fidelity and performance campaign (3–5 engineer-days)

- Run 150, 390, 10k, and 100k-item datasets where available.
- Cover PCA/MRL dimensions 8–768, float16/int8, noise, and every modality/label stratum.
- Publish accuracy, Wilson interval, pairwise correlation/distortion, recall@k, p50/p95 latency, throughput, peak RSS, and bytes/vector.

Exit gate: no accuracy regression outside the predeclared tolerance; every speedup claim links to reproducible benchmark output.

### Milestone 5 — Cutover and hardening (3–5 engineer-days)

- Shadow both engines, compare responses, then make Rust the opt-in local runtime.
- Add corruption/version checks and fallback to the Python reference.
- Make Rust default only after one release with parity telemetry.

Total estimate: 21–34 engineer-days for a production-quality inference/indexing port. A narrower prototype that reads Python-fit artifacts and serves local retrieval is approximately 8–12 engineer-days.

## Expected performance

These ranges are deliberately conservative. The lower bound matters: dense NumPy operations already execute in compiled BLAS, and network-bound Gemini requests will not become meaningfully faster because the caller is Rust.

| Path | Expected Rust/Python speedup | Reason and caveat |
|---|---:|---|
| Hosted Gemini embedding | 1.0–1.1× | Network/model latency dominates |
| PCA transform, single query | 1–4× | Less allocation/call overhead; arithmetic is already native in NumPy |
| PCA transform, large batch | 0.8–2× | Mostly a BLAS comparison; Rust can lose with a weaker backend |
| PCA fit/eigendecomposition | 0.7–2× exact; 1–5× approximate | Same-BLAS exact fit has little language advantage; truncated methods trade accuracy |
| Exact cosine scan | 0.8–3× vs vectorized NumPy; 3–15× vs Python loops | Depends on layout, SIMD, batching, and corpus size |
| Exact kNN graph build | 3–20× | Current orchestration/graph construction has substantial Python overhead and parallelism potential |
| BM25 outlier query | 5–30× | Lume already has a Rust FST/BM25 path; corpus-size parity must be tested |
| Community/centroid orchestration | 2–10× | Typed contiguous storage and Rayon reduce object/allocation overhead |
| JSON/NPZ index load/save | 1.5–6× | serde/binary slabs help; mmap changes cold-start behavior but requires a format migration |
| End-to-end local retrieval, precomputed query vector | 2–10× | Expected to benefit from BM25, graph, and allocation improvements |
| End-to-end query including hosted embedding | 1.0–1.3× | Provider latency caps the visible gain |

The current fidelity run suggests a higher-confidence storage win than any latency estimate: float16 halves vector storage with effectively unchanged accuracy/neighbor behavior on the fixture, and per-vector int8 reduces the vector payload by roughly 4× with unchanged drafter accuracy and 0.9875 recall@10. The int8 figure excludes scale metadata and must be rechecked on larger corpora.

## Benchmark protocol

- Use identical corpus, train/test split, persisted query vectors, and algorithm semantics.
- Pin CPU governor, core affinity, BLAS backend/thread count, and Rust build flags; report hardware and commit SHAs.
- Separate cold load, warm query, batch throughput, and hosted-provider timing.
- Run warmups followed by enough iterations for stable p50/p95; Criterion for microbenchmarks and an end-to-end harness for pipelines.
- Compare resident memory and serialized bytes, not just wall time.
- Preserve deterministic tie-breaking so speed changes cannot hide retrieval changes.
- Publish raw JSON/CSV results. Replace the expected ranges above with measured values only after reproduction in CI or on a named benchmark host.

## Main risks

1. PCA component signs, ordering, float tolerances, and percentile ties can create apparent cross-language drift.
2. Switching numerical algorithms for speed can silently alter neighborhoods and communities.
3. A binary/mmap index improves startup but introduces compatibility and migration work.
4. Gemini model revisions or task-type mismatches can dominate observed quality changes.
5. Lume's SKG and Prism's kNN graph represent different relations; collapsing them would discard useful structure.

## Recommended first move

Ship the shared artifact reader plus PCA-transform/quantization parity before porting PCA training. It exercises the cross-language contract, gives Lume immediate access to Prism indexes, and isolates the largest unknowns without tying success to a speculative speedup claim.
