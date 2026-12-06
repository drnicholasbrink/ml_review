"""Contrastive document-phrase evidence, independent of clustering decisions."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Keep punctuation and numbers as boundaries, rather than stitching remaining words together.
_TOKENS = re.compile(r"[^\W_]+(?:(?:['-]|\.(?=\d))[^\W_]+)*|[^\s]", re.UNICODE)
_WORD = re.compile(r"[^\W\d_][^\W_]*(?:(?:['-]|\.(?=\d))[^\W_]+)*\Z", re.UNICODE)
_STOP = (ENGLISH_STOP_WORDS - {"fire", "system", "bill"}) | {
    "abstract", "advocate", "analyses", "analysis", "article", "associated", "background", "conclusion", "conclusions",
    "data", "discussion", "effect", "effects", "estimates", "findings", "however",
    "introduction", "method", "methods", "objectives", "outcomes", "paper", "reported",
    "results", "review", "significant", "study", "studies", "using", "used",
}
_CONNECTORS = {"of", "in", "from", "for", "with", "under"}
_UNFINISHED = {"adverse", "current", "extreme", "future", "historical", "potential", "rapid"}
_BYTE_LIMIT = 58


def _clean(value: object) -> str:
    return re.sub(r"<[^>]{1,80}>", " ", value) if isinstance(value, str) else ""


def _terms_in_text(value: str) -> set[str]:
    text = unicodedata.normalize("NFKC", value).casefold()
    text = text.translate(str.maketrans({"‑": "-", "’": "'", "\n": " ; ", "\r": " ; "}))
    tokens = _TOKENS.findall(text)
    content = [bool(len(token) >= 3 and _WORD.fullmatch(token) and token not in _STOP) for token in tokens]
    complete = [
        allowed and token not in _UNFINISHED and not token.endswith(("-related", "-based", "-specific"))
        for token, allowed in zip(tokens, content)
    ]
    candidates: set[str] = set()
    for i, allowed in enumerate(content):
        if not allowed:
            continue
        if complete[i]:
            candidates.add(tokens[i])
        if i + 1 < len(tokens) and complete[i + 1]:
            candidates.add(" ".join(tokens[i : i + 2]))
        if i + 2 < len(tokens) and complete[i + 2] and (content[i + 1] or tokens[i + 1] in _CONNECTORS):
            candidates.add(" ".join(tokens[i : i + 3]))
    return {term for term in candidates if len(term.encode("utf-8")) <= _BYTE_LIMIT}


def _canonical_phrase(term: str) -> tuple[str, ...]:
    words = term.replace("-", " ").split()
    return tuple(
        word[:-3] + "y" if len(word) > 5 and word.endswith("ies")
        else word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is"))
        else word
        for word in words
    )


def _overlaps(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    small, large = sorted((left, right), key=len)
    if len(left) == len(right) == 1:
        a, b = sorted((left[0], right[0]), key=len)
        if len(a) >= 5 and b.startswith(a) and b[len(a):] in {"al", "an", "ian"}:
            return True
    return any(large[i : i + len(small)] == small for i in range(len(large) - len(small) + 1)) or (
        len(set(left) & set(right)) / len(set(left) | set(right)) >= 0.75
    )


def _rank(inside: Counter, all_terms: Counter, titles: Counter, echoed: Counter, size: int, rest: int) -> list[dict[str, Any]]:
    minimum = min(5, max(2 if size >= 3 else 1, math.ceil(size * .015)))
    scored = []
    for text, count in inside.items():
        if count < minimum:
            continue
        background = all_terms[text] - count
        inside_rate = count / size
        outside_rate = background / rest if rest else None
        if outside_rate is not None and inside_rate <= outside_rate:
            continue
        # Smoothed log contrast controls singleton blow-up; document support and title presence ground it.
        contrast = math.log2((count + .5) / (size + 1) / ((background + .5) / (rest + 1))) if rest else 0.0
        word_count = len(text.split())
        phrase_bonus = (1.0, 1.28, 1.4)[word_count - 1]
        score = math.sqrt(count) * (1 + min(4.0, max(contrast, 0.0))) * phrase_bonus
        score *= 1 + .6 * titles[text] / count + .5 * echoed[text] / count
        scored.append((score, count, word_count, text, background))
    terms: list[dict[str, Any]] = []
    canonical = []
    for _score, count, _length, text, background in sorted(scored, key=lambda x: (-x[0], -x[1], -x[2], x[3])):
        key = _canonical_phrase(text)
        if any(_overlaps(key, prior) for prior in canonical):
            continue
        canonical.append(key)
        terms.append({"text": text, "record_count": count, "background_count": background, "examples": []})
        if len(terms) >= 8:
            break
    return terms


def build_cluster_theme_evidence(frame: pd.DataFrame) -> dict[int, dict[str, Any]]:
    """Rank local 1–3 word phrases against other clusters in the same visible scope."""
    columns = ["Cluster", "Title", "Abstract"]
    if not set(columns).issubset(frame):
        raise ValueError("Saved run is missing cluster, title, or abstract")
    has_point_ids = "PointID" in frame
    if has_point_ids:
        columns.append("PointID")
    overall: Counter = Counter()
    counts: dict[int, Counter] = defaultdict(Counter)
    titles: dict[int, Counter] = defaultdict(Counter)
    echoed: dict[int, Counter] = defaultdict(Counter)
    documents: dict[int, list[tuple[str, str, str]]] = defaultdict(list)
    for row in frame[columns].itertuples(index=False, name=None):
        try:
            cluster = int(row[0])
        except (TypeError, ValueError, OverflowError):
            continue
        title, abstract = _clean(row[1]), _clean(row[2])
        point_id = str(row[3]) if has_point_ids and pd.notna(row[3]) else ""
        title_terms = _terms_in_text(title)
        abstract_terms = _terms_in_text(abstract)
        terms = title_terms | abstract_terms
        documents[cluster].append((title, abstract, point_id))
        counts[cluster].update(terms)
        overall.update(terms)
        titles[cluster].update(title_terms)
        echoed[cluster].update(title_terms & abstract_terms)
    total = sum(map(len, documents.values()))
    result = {}
    for cluster, docs in sorted(documents.items()):
        size = len(docs)
        terms = _rank(counts[cluster], overall, titles[cluster], echoed[cluster], size, total - size)
        pending = {term["text"]: term for term in terms}
        if has_point_ids and pending:
            # Evidence examples are exact phrase matches; only one per phrase is needed for inspection.
            for title, abstract, point_id in sorted(docs, key=lambda doc: (doc[2], doc[0])):
                if not point_id:
                    continue
                present = _terms_in_text(title) | _terms_in_text(abstract)
                for match in present & pending.keys():
                    pending.pop(match)["examples"].append({"point_id": point_id, "title": title[:145]})
                if not pending:
                    break
        result[cluster] = {
            "record_count": size,
            "background_count": total - size,
            "abstract_count": sum(bool(abstract.strip()) for _, abstract, _ in docs),
            "phrases": terms,
        }
    return result
