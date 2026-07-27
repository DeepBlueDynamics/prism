from __future__ import annotations

import json
import os
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any

from .pipeline import GraphVectorDrafter


def generate_on_policy_corpus(
    index_path: str | Path,
    queries_path: str | Path,
    output_path: str | Path,
    model: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    timeout: float = 180.0,
    max_evidence_chars: int = 24_000,
    max_tokens: int = 1_024,
    resume: bool = False,
    prefer_labeled_evidence: bool = True,
) -> int:
    # Resolve parameters from arguments or env vars
    model = model or os.getenv("GVD_TARGET_MODEL", "target-model")
    api_base = api_base or os.getenv("GVD_TARGET_API_BASE", "http://localhost:22343/v1")
    api_key = api_key or os.getenv("GVD_TARGET_API_KEY", "")

    # Strip trailing slash from base if present
    api_base = api_base.rstrip("/")
    endpoint = f"{api_base}/chat/completions"

    # Load labeled queries
    queries = []
    with Path(queries_path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))

    document_lookup: dict[str, dict[str, Any]] = {}
    if prefer_labeled_evidence:
        manifest_path = Path(index_path) / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        document_lookup = {str(item["id"]): item for item in manifest["documents"]}
    needs_retrieval = any(
        not (prefer_labeled_evidence and q.get("relevant_doc_ids")) for q in queries
    )
    pipeline = GraphVectorDrafter.load(index_path) if needs_retrieval else None

    output_file = Path(output_path)
    # Ensure parent dir exists
    output_file.parent.mkdir(parents=True, exist_ok=True)

    completed: set[str] = set()
    if resume and output_file.exists():
        for line in output_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                completed.add(str(json.loads(line)["source_id"]))
    count = 0
    with output_file.open("a" if resume else "w", encoding="utf-8") as out:
        for idx, q in enumerate(queries):
            query_text = q["query"]
            source_id = q.get("source_id", f"query-{idx}")
            if str(source_id) in completed:
                continue

            # Construct context and prompt
            evidence_texts = []
            evidence_ids = []
            remaining_chars = max_evidence_chars
            if prefer_labeled_evidence and q.get("relevant_doc_ids"):
                evidence = [
                    (doc_id, document_lookup[str(doc_id)]["text"])
                    for doc_id in q["relevant_doc_ids"]
                    if str(doc_id) in document_lookup
                ]
            else:
                if pipeline is None:
                    raise RuntimeError("retrieval pipeline was not initialized")
                result = pipeline.query(query_text)
                evidence = [(hit.document.id, hit.document.text) for hit in result.hits]
            for evidence_id, evidence_text in evidence:
                if remaining_chars <= 0:
                    break
                rendered = f"[{evidence_id}] {evidence_text}"
                evidence_texts.append(rendered[:remaining_chars])
                evidence_ids.append(evidence_id)
                remaining_chars -= len(rendered)

            context = "\n".join(evidence_texts)
            prompt = f"Context:\n{context}\n\nQuestion: {query_text}\nAnswer:"

            # Call OpenAI-compatible target endpoint
            payload = {
                "model": model,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.0,
                "max_tokens": max_tokens,
            }

            headers = {
                "Content-Type": "application/json",
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST"
            )

            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))

                # Validate response shape
                if "choices" not in resp_data or not resp_data["choices"]:
                    raise ValueError(f"OpenAI completion response missing 'choices': {resp_data}")
                choice = resp_data["choices"][0]
                if "message" not in choice or "content" not in choice["message"]:
                    raise ValueError(f"OpenAI completion response missing message content: {resp_data}")

                target_text = choice["message"]["content"]
                if not isinstance(target_text, str) or not target_text.strip():
                    raise ValueError(
                        "Target returned empty message content; increase --max-tokens "
                        "so reasoning does not consume the entire completion budget."
                    )

                # Write record JSONL
                record = {
                    "source_id": source_id,
                    "prompt": prompt,
                    "target_text": target_text,
                    "target_model": model,
                    "evidence_ids": evidence_ids
                }
                out.write(json.dumps(record) + "\n")
                out.flush()
                count += 1

            except urllib.error.URLError as e:
                # Provide a descriptive error with target URL (do not log api key)
                raise RuntimeError(
                    f"Failed to connect to target model API at {endpoint}. Error: {e}"
                ) from e

    return count
