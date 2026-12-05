"""Local descriptive evidence for a saved clustering run, not eligibility decisions."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from .clustering_service import parse_embedding

MAX_EVIDENCE_BYTES = 12_000
_WORD = re.compile(r"[^\W\d_][\w-]{1,}", re.UNICODE)
_STOP = ENGLISH_STOP_WORDS.union(
    {"study", "studies", "results", "method", "methods", "analyses", "analysis", "using", "used",
     "background", "objectives", "conclusions", "findings", "effect", "effects", "data"}
)


def _text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return " ".join(value.split())


def _identifier(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, np.integer, np.floating)) and pd.notna(value):
        return str(value)
    return ""


def _features(text: str) -> set[str]:
    features: set[str] = set()
    for segment in re.split(r"[.!?;\n]+", text.lower()):
        words = _WORD.findall(segment)
        features.update(w for w in words if w not in _STOP)
        features.update(f"{w} {v}" for w, v in zip(words, words[1:]) if w not in _STOP and v not in _STOP)
    return features


def _frequency(docs: list[str], vocabulary: set[str] | None = None) -> Counter[str]:
    counts: Counter[str] = Counter()
    for doc in docs:
        words = _features(doc)
        counts.update(words if vocabulary is None else words & vocabulary)
    return counts


def _terms(inside: Counter[str], background: Counter[str], size: int, rest: int, limit: int) -> list[str]:
    minimum = 2 if size >= 4 else 1
    ranked = []
    for word, count in inside.items():
        if count < minimum or len(word) > 56:
            continue
        contrast = (
            math.log((count + 0.5) / (size + 1) / ((background[word] + 0.5) / (rest + 1)))
            if rest else 0
        )
        if contrast < 0:
            continue
        # Support tempers rare singletons; adjacent-word phrases win comparable ranks.
        score = math.log1p(count) * (1 + contrast) * (1.15 if " " in word else 1)
        ranked.append((score, word))
    best: list[str] = []
    for _, word in sorted(ranked, key=lambda x: (-x[0], x[1])):
        if any(word in phrase.split() or phrase in word.split() for phrase in best):
            continue
        best.append(word)
        if len(best) == limit:
            break
    return best


def build_cluster_labels(frame: pd.DataFrame) -> dict[int, list[str]]:
    """Compute labels for every saved cluster without parsing a single embedding."""
    required = {"Cluster", "Title", "Abstract"}
    if not required.issubset(frame.columns):
        raise ValueError("Saved run is missing cluster, title, or abstract")
    overall: Counter[str] = Counter()
    counts: dict[int, Counter[str]] = {}
    sizes: Counter[int] = Counter()
    for cid, title, abstract in frame[["Cluster", "Title", "Abstract"]].itertuples(index=False, name=None):
        try:
            cluster = int(cid)
        except (TypeError, ValueError, OverflowError):
            continue
        doc = _features(_text(title) + "\n" + _text(abstract))
        sizes[cluster] += 1
        counts.setdefault(cluster, Counter()).update(doc)
        overall.update(doc)
    total = sum(sizes.values())
    return {c: _terms(counts[c], Counter({word: overall[word] - freq for word, freq in counts[c].items()}),
                      sizes[c], total - sizes[c], 8) for c in sorted(counts)}


def _excerpt(abstract: str, terms: list[str]) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", abstract)
    strongest = max(sentences, key=lambda s: sum(term in s.lower() for term in terms))
    return strongest[:225]


def _vectors(rows: pd.DataFrame) -> tuple[list[int], list[int], np.ndarray]:
    candidates: dict[int, np.ndarray] = {}
    for idx, value in enumerate(rows.get("Embedding", [None] * len(rows))):
        try:
            vector = parse_embedding(value)
        except (TypeError, ValueError, OverflowError, RecursionError):
            vector = None
        if vector is None or vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            continue
        # Scale first to avoid over/underflow when normalising a malformed magnitude.
        scale = np.abs(vector).max()
        if scale > 0:
            vector = vector / scale
            candidates[idx] = vector / np.linalg.norm(vector)
    if not candidates:
        return [], list(range(len(rows))), np.empty((0, 0))
    shape_counts = Counter(vector.size for vector in candidates.values())
    dimension = min(shape_counts, key=lambda x: (-shape_counts[x], x))
    valid = [i for i, vec in candidates.items() if vec.size == dimension]
    invalid = sorted(set(range(len(rows))) - set(valid))
    return valid, invalid, np.vstack([candidates[i] for i in valid])


def _subgroups(matrix: np.ndarray) -> list[np.ndarray]:
    size = len(matrix)
    if not size:
        return []
    unsplit = [np.arange(size)]
    if size < 12 or np.allclose(matrix, matrix[0]):
        return unsplit
    best_score = 0.22
    result = unsplit
    # Limit expensive validation, not model membership or local term counts.
    sample = np.sort(np.random.default_rng(42).choice(size, min(size, 384), replace=False))
    # Probe diversity without using a sample that might erase the rare mode:
    # the candidate fits run over all valid embeddings.
    seen_vectors = set()
    for row in matrix:
        seen_vectors.add(row.tobytes())
        if len(seen_vectors) == 4:
            break
    distinct = len(seen_vectors)
    with threadpool_limits(limits=1):
        for k in range(2, min(4, size // 6, distinct) + 1):
            labels = KMeans(n_clusters=k, n_init=3, random_state=42).fit_predict(matrix)
            counts = np.bincount(labels, minlength=k)
            if counts.min() < 2:
                continue
            # Include up to two members of each assigned subgroup even if the
            # fixed uniform sample misses a small subgroup entirely.
            evaluation = np.union1d(sample, np.concatenate([np.flatnonzero(labels == i)[:2] for i in range(k)]))
            score = silhouette_score(matrix[evaluation], labels[evaluation], metric="cosine")
            if score > best_score:
                best_score = score + 0.04  # Prefer the simpler description when scores are close.
                result = [np.flatnonzero(labels == i) for i in range(k)]
    return sorted(result, key=lambda x: (-len(x), int(x[0])))


def _examples(indices: list[int], matrix: np.ndarray | None) -> list[int]:
    if not indices:
        return []
    if matrix is None:
        return [indices[i] for i in sorted({0, (len(indices) - 1) // 2, len(indices) - 1})]
    distances = np.sum((matrix - matrix.mean(axis=0)) ** 2, axis=1)
    order = np.argsort(distances, kind="stable")
    # One central paper, the most distant paper, and a mid-distance paper.
    return [indices[i] for i in dict.fromkeys((order[0], order[-1], order[len(order) // 2]))]


def _byte_count(pack: dict[str, Any]) -> int:
    return len(json.dumps(pack, ensure_ascii=True).encode("ascii"))


def build_cluster_evidence(frame: pd.DataFrame, cluster: int) -> dict[str, Any]:
    """Describe every member locally; put only bounded examples in the evidence pack."""
    required = {"Cluster", "Title", "Abstract", "RecordID"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Saved run is missing required columns: {', '.join(sorted(required - set(frame.columns)))}")
    mask = pd.to_numeric(frame["Cluster"], errors="coerce").eq(cluster).fillna(False)
    rows = frame.loc[mask].reset_index(drop=True)
    size = len(rows)
    if not size:
        raise ValueError("Cluster not found in saved run")
    docs = [_text(title) + "\n" + _text(abstract) for title, abstract in zip(rows.Title, rows.Abstract)]
    all_counts = _frequency(docs)
    rest = frame.loc[~mask, ["Title", "Abstract"]]
    background = _frequency([_text(t) + "\n" + _text(a) for t, a in rest.itertuples(index=False, name=None)], set(all_counts))
    terms = _terms(all_counts, background, size, len(rest), 8)
    valid, invalid, matrix = _vectors(rows)
    partitions = [([valid[i] for i in chunk], matrix[chunk], False) for chunk in _subgroups(matrix)]
    if invalid:
        partitions.append((invalid, None, True))
    fingerprint = hashlib.sha256(b"cluster-evidence-v1\0")
    for cid, identifier, title, abstract in frame[["Cluster", "RecordID", "Title", "Abstract"]].itertuples(index=False, name=None):
        identity = (str(cid), _identifier(identifier), _text(title), _text(abstract))
        fingerprint.update(json.dumps(identity, ensure_ascii=True).encode("ascii"))
    fingerprint.update(json.dumps(valid).encode("ascii"))
    fingerprint.update(matrix.astype("<f8", copy=False).tobytes())
    groups = []
    for j, (indices, vectors, missing) in enumerate(partitions, start=1):
        counts = _frequency([docs[i] for i in indices])
        group_terms = _terms(counts, all_counts - counts, len(indices), size - len(indices), 5)
        if not group_terms:
            group_terms = _terms(counts, background, len(indices), len(rest), 5)
        examples = []
        for i in _examples(indices, vectors):
            row = rows.iloc[i]
            identifier = _identifier(row.RecordID) or _identifier(row.get("PointID")) or f"row-{i + 1}"
            examples.append({"record_id": identifier, "title": _text(row.Title)[:160], "excerpt": _excerpt(_text(row.Abstract), group_terms)})
        groups.append({"id": f"theme-{j}", "label": "No usable embedding" if missing else f"Theme {j}",
                       "size": len(indices), "terms": group_terms, "examples": examples})
    n_examples = sum(len(group["examples"]) for group in groups)
    pack: dict[str, Any] = {
        "cluster": int(cluster), "size": size, "terms": terms, "groups": groups,
        "source_fingerprint": fingerprint.hexdigest(),
        "coverage": {"represented_records": size, "valid_embeddings": len(valid), "missing_embeddings": len(invalid),
                     "examples": n_examples, "unrepresented_records": size - n_examples},
        "limits": {"max_bytes": MAX_EVIDENCE_BYTES},
    }
    # JSON escapes may expand non-ASCII text. Trim optional text uniformly before
    # sacrificing any example, and never truncate identifiers or change counts.
    for title_length, excerpt_length in ((160, 125), (115, 65), (60, 0), (0, 0)):
        if _byte_count(pack) <= MAX_EVIDENCE_BYTES:
            break
        for group in groups:
            for example in group["examples"]:
                example["title"] = example["title"][:title_length]
                example["excerpt"] = example["excerpt"][:excerpt_length]
    if _byte_count(pack) > MAX_EVIDENCE_BYTES:
        # Keep every group's count and, wherever possible, at least one example.
        # An anomalously large identifier is not safe to shorten into an invalid citation.
        for group in groups:
            group["examples"] = [e for e in group["examples"] if len(e["record_id"]) <= 256][:1]
        retained = sum(len(group["examples"]) for group in groups)
        pack["coverage"].update(examples=retained, unrepresented_records=size - retained)
    if _byte_count(pack) > MAX_EVIDENCE_BYTES:
        raise ValueError("Cannot fit saved cluster evidence within the configured context budget")
    return pack
