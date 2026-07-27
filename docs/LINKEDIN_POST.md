# LinkedIn post draft

In March, Google quietly released the preview of **Gemini Embedding 2** (and made
it generally available in April). It is a hosted multimodal embedding model that
maps text, images, audio, video, and PDFs into the same vector space.

That unlocks a particularly interesting part of search: **cross-modal vector
inversion**.

If an image of an orange and the word “orange” occupy nearby regions of one
semantic space, can we compress that space, organize it as a graph, and draft
language directly from the resulting coordinates?

That is what we are exploring with **Prism**.

The pipeline:

1. Embed multiple modalities into one 768-dimensional Gemini space.
2. Test PCA and native Matryoshka truncation instead of assuming smaller vectors
   preserve meaning.
3. Route high-residual items into a sparse BM25 outlier index.
4. Build semantic neighborhoods and community centroids.
5. Train a lightweight drafter to invert those coordinates into labels or text.
6. Measure what survives: geometry, nearest neighbors, semantic decoding,
   quantization, modality holdouts, and noise.

The result I find most useful is practical rather than magical. We just completed
a 10,000-vector fidelity stress test. Float16 halved vector storage while retaining
99.88% recall@10. Per-vector int8 cut the vector payload by roughly 4× while
retaining label accuracy and 92.54% recall@10.

More surprisingly, a 128-dimensional PCA representation retained 100% label
accuracy but only 35.67% recall@10. High-level semantic organization survived;
exact local neighborhoods did not. That is why a compression benchmark needs to
measure geometry and retrieval, not classification alone.

The 10K corpus is an explicitly labeled perturbation expansion of 150 independently
embedded text/image/audio items, not 10,000 Gemini API calls. It tests scale and
robustness; the next step is 10,000 independently embedded source items. We are
also planning to port the local retrieval path into Lume's Rust runtime. Python
remains the reference so every optimization has to prove semantic parity—not
merely benchmark faster.

This is not lossless reconstruction, and it is not yet a general vector-to-text
model. It is an evidence-driven attempt to learn exactly how much semantic
structure survives compression—and whether that structure can become a useful,
fast first draft.

Code: https://github.com/DeepBlueDynamics/prism

Gemini Embedding 2: https://developers.googleblog.com/building-with-gemini-embedding-2/

#MultimodalAI #Search #Embeddings #VectorSearch #Rust #MachineLearning
