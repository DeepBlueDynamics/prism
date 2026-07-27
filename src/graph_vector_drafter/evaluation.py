from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .pipeline import GraphVectorDrafter

try:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def calculate_purity(y_true: list[Any], y_pred: list[Any]) -> float:
    if not y_true:
        return 0.0
    clusters: dict[Any, list[Any]] = {}
    for true_lbl, pred_lbl in zip(y_true, y_pred):
        if pred_lbl not in clusters:
            clusters[pred_lbl] = []
        clusters[pred_lbl].append(true_lbl)
    correct = sum(Counter(lbls).most_common(1)[0][1] for lbls in clusters.values())
    return float(correct / len(y_true))


def manual_entropy(labels: Sequence[Any]) -> float:
    if not labels:
        return 0.0
    n = len(labels)
    counts = Counter(labels)
    probs = [c / n for c in counts.values()]
    return -sum(p * np.log2(p) for p in probs)


def manual_mutual_info(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    if not y_true:
        return 0.0
    n = len(y_true)
    joint_counts = Counter(zip(y_true, y_pred))
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)

    mi = 0.0
    for (val_true, val_pred), joint_cnt in joint_counts.items():
        p_xy = joint_cnt / n
        p_x = true_counts[val_true] / n
        p_y = pred_counts[val_pred] / n
        mi += p_xy * np.log2(p_xy / (p_x * p_y))
    return mi


def calculate_nmi(y_true: list[Any], y_pred: list[Any]) -> float:
    if not y_true:
        return 0.0
    if HAS_SKLEARN:
        return float(normalized_mutual_info_score(y_true, y_pred))

    h_true = manual_entropy(y_true)
    h_pred = manual_entropy(y_pred)
    if h_true + h_pred == 0.0:
        return 1.0
    mi = manual_mutual_info(y_true, y_pred)
    return float(2 * mi / (h_true + h_pred))


def calculate_ari(y_true: list[Any], y_pred: list[Any]) -> float:
    if not y_true:
        return 0.0
    if HAS_SKLEARN:
        return float(adjusted_rand_score(y_true, y_pred))

    n = len(y_true)
    if n < 2:
        return 1.0

    classes = sorted(list(set(y_true)))
    clusters = sorted(list(set(y_pred)))

    contingency = np.zeros((len(classes), len(clusters)), dtype=np.int64)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    cluster_to_idx = {c: i for i, c in enumerate(clusters)}

    for t, p in zip(y_true, y_pred):
        contingency[class_to_idx[t], cluster_to_idx[p]] += 1

    sum_comb_c = sum(int(val * (val - 1) / 2) for val in contingency.sum(axis=1))
    sum_comb_k = sum(int(val * (val - 1) / 2) for val in contingency.sum(axis=0))
    sum_comb_nij = sum(int(val * (val - 1) / 2) for val in contingency.flatten())

    expected_comb = (sum_comb_c * sum_comb_k) / (n * (n - 1) / 2)
    max_comb = (sum_comb_c + sum_comb_k) / 2

    denominator = max_comb - expected_comb
    if denominator == 0.0:
        return 1.0 if sum_comb_nij == expected_comb else 0.0

    return float((sum_comb_nij - expected_comb) / denominator)


def evaluate_retrieval(
    hits: Sequence[str], relevant: Sequence[str], k_values: list[int]
) -> dict[str, float]:
    metrics = {}
    if not relevant:
        return {}

    for k in k_values:
        retrieved_at_k = hits[:k]
        hits_found = sum(1 for doc_id in retrieved_at_k if doc_id in relevant)
        metrics[f"recall_at_{k}"] = float(hits_found / len(relevant))

    mrr = 0.0
    for idx, doc_id in enumerate(hits):
        if doc_id in relevant:
            mrr = 1.0 / (idx + 1)
            break
    metrics["mrr"] = mrr

    k_ndcg = 5
    dcg = 0.0
    for idx, doc_id in enumerate(hits[:k_ndcg]):
        if doc_id in relevant:
            dcg += 1.0 / np.log2(idx + 2)

    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(k_ndcg, len(relevant))))
    metrics[f"ndcg_at_{k_ndcg}"] = float(dcg / idcg) if idcg > 0.0 else 0.0

    return metrics


def run_evaluation(index_path: str | Path, queries_path: str | Path) -> dict[str, Any]:
    pipeline = GraphVectorDrafter.load(index_path)

    labeled_queries = []
    with Path(queries_path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                labeled_queries.append(json.loads(line))

    k_values = [1, 3, 5]
    pipeline_query_metrics: dict[str, list[float]] = {
        f"recall_at_{k}": [] for k in k_values
    }
    pipeline_query_metrics["mrr"] = []
    pipeline_query_metrics["ndcg_at_5"] = []

    for lq in labeled_queries:
        query_text = lq["query"]
        relevant_ids = lq["relevant_doc_ids"]
        result = pipeline.query(query_text)
        hit_ids = [hit.document.id for hit in result.hits]
        metrics = evaluate_retrieval(hit_ids, relevant_ids, k_values)
        for key, val in metrics.items():
            pipeline_query_metrics[key].append(val)

    avg_pipeline_query_metrics = {
        key: float(np.mean(vals)) if vals else 0.0
        for key, vals in pipeline_query_metrics.items()
    }

    y_true_topic = []
    y_pred_community = []
    for i, doc in enumerate(pipeline.graph.documents):
        topic = doc.metadata.get("topic")
        if topic is not None:
            y_true_topic.append(topic)
            y_pred_community.append(pipeline.graph.labels[i])

    community_metrics = {}
    if y_true_topic:
        community_metrics["num_documents_evaluated"] = len(y_true_topic)
        community_metrics["purity"] = calculate_purity(y_true_topic, y_pred_community)
        community_metrics["normalized_mutual_information"] = calculate_nmi(y_true_topic, y_pred_community)
        community_metrics["adjusted_rand_index"] = calculate_ari(y_true_topic, y_pred_community)
    else:
        community_metrics["num_documents_evaluated"] = 0
        community_metrics["purity"] = None
        community_metrics["normalized_mutual_information"] = None
        community_metrics["adjusted_rand_index"] = None

    stability_seeds = [42, 100, 200, 300, 400]
    original_seed = pipeline.graph.seed
    original_labels = pipeline.graph.labels

    label_runs = []
    for s in stability_seeds:
        pipeline.graph.seed = s
        label_runs.append(pipeline.graph._label_propagation())

    pipeline.graph.seed = original_seed
    pipeline.graph.labels = original_labels

    stability_ari_scores = []
    for (idx_a, labels_a), (idx_b, labels_b) in itertools.combinations(enumerate(label_runs), 2):
        ari = calculate_ari(list(labels_a), list(labels_b))
        stability_ari_scores.append(ari)

    mean_stability_ari = float(np.mean(stability_ari_scores)) if stability_ari_scores else 1.0

    raw_vectors = pipeline.embedder.embed_documents([
        (str(doc.metadata.get("title")) if doc.metadata.get("title") is not None else None, doc.text)
        for doc in pipeline.documents
    ])
    raw_norms = np.linalg.norm(raw_vectors, axis=1, keepdims=True)
    raw_normalized = raw_vectors / np.maximum(raw_norms, 1e-12)

    pca_coordinates = pipeline.coordinates
    pca_norms = np.linalg.norm(pca_coordinates, axis=1, keepdims=True)
    pca_normalized = pca_coordinates / np.maximum(pca_norms, 1e-12)

    overlap_jaccards = []
    raw_query_metrics: dict[str, list[float]] = {
        f"recall_at_{k}": [] for k in k_values
    }
    raw_query_metrics["mrr"] = []
    raw_query_metrics["ndcg_at_5"] = []

    pca_query_metrics: dict[str, list[float]] = {
        f"recall_at_{k}": [] for k in k_values
    }
    pca_query_metrics["mrr"] = []
    pca_query_metrics["ndcg_at_5"] = []

    for lq in labeled_queries:
        query_text = lq["query"]
        relevant_ids = lq["relevant_doc_ids"]

        query_vector = pipeline.embedder.embed_query(query_text)
        q_raw = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)

        raw_scores = raw_normalized @ q_raw
        raw_top_k_indices = np.argsort(-raw_scores)[:5]
        raw_top_k_ids = [pipeline.documents[idx].id for idx in raw_top_k_indices]

        raw_metrics = evaluate_retrieval(raw_top_k_ids, relevant_ids, k_values)
        for key, val in raw_metrics.items():
            raw_query_metrics[key].append(val)

        query_coord = pipeline.pca.transform(query_vector[None, :])[0]
        q_pca = query_coord / max(float(np.linalg.norm(query_coord)), 1e-12)
        pca_scores = pca_normalized @ q_pca
        pca_top_k_indices = np.argsort(-pca_scores)[:5]
        pca_top_k_ids = [pipeline.documents[idx].id for idx in pca_top_k_indices]

        pca_metrics = evaluate_retrieval(pca_top_k_ids, relevant_ids, k_values)
        for key, val in pca_metrics.items():
            pca_query_metrics[key].append(val)

        raw_set = set(raw_top_k_ids)
        pca_set = set(pca_top_k_ids)
        jaccard = len(raw_set & pca_set) / len(raw_set | pca_set) if (raw_set | pca_set) else 0.0
        overlap_jaccards.append(jaccard)

    avg_overlap_jaccard = float(np.mean(overlap_jaccards)) if overlap_jaccards else 0.0
    avg_raw_query_metrics = {
        key: float(np.mean(vals)) if vals else 0.0
        for key, vals in raw_query_metrics.items()
    }
    avg_pca_query_metrics = {
        key: float(np.mean(vals)) if vals else 0.0
        for key, vals in pca_query_metrics.items()
    }

    y_true_outlier = []
    y_pred_outlier = []
    for doc in pipeline.documents:
        is_outlier_meta = doc.metadata.get("is_outlier")
        if is_outlier_meta is not None:
            is_outlier_true = (
                is_outlier_meta in [True, "True", "true", 1, "1"]
            )
            y_true_outlier.append(is_outlier_true)
            y_pred_outlier.append(doc.id in pipeline.outlier_ids)

    outlier_metrics = {}
    if y_true_outlier:
        tp = sum(t and p for t, p in zip(y_true_outlier, y_pred_outlier))
        fp = sum(not t and p for t, p in zip(y_true_outlier, y_pred_outlier))
        fn = sum(t and not p for t, p in zip(y_true_outlier, y_pred_outlier))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        outlier_metrics["num_documents_evaluated"] = len(y_true_outlier)
        outlier_metrics["precision"] = precision
        outlier_metrics["recall"] = recall
        outlier_metrics["f1_score"] = f1
    else:
        outlier_metrics["num_documents_evaluated"] = 0
        outlier_metrics["precision"] = None
        outlier_metrics["recall"] = None
        outlier_metrics["f1_score"] = None

    return {
        "query_evaluation": {
            "num_queries": len(labeled_queries),
            "metrics": avg_pipeline_query_metrics,
        },
        "community_evaluation": community_metrics,
        "clustering_stability": {
            "seeds_evaluated": stability_seeds,
            "mean_pairwise_adjusted_rand_index": mean_stability_ari,
        },
        "pca_ablation": {
            "top_k_overlap_jaccard_at_5": avg_overlap_jaccard,
            "raw_space_metrics": avg_raw_query_metrics,
            "pca_space_metrics": avg_pca_query_metrics,
        },
        "outlier_evaluation": outlier_metrics,
    }
