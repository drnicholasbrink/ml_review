import json

import numpy as np
import pandas as pd
import pytest

from ml_review_app.services.cluster_evidence_service import (
    MAX_EVIDENCE_BYTES,
    build_cluster_evidence,
    build_cluster_labels,
)


def _record(number, cluster, topic, embedding, abstract=None):
    return {
        "RecordID": str(number),
        "Cluster": cluster,
        "Title": topic,
        "Abstract": abstract if abstract is not None else f"{topic} and climate outcomes",
        "Embedding": embedding,
        "TSNE_1": 0,
        "TSNE_2": 0,
    }


def test_distinctive_terms_use_frozen_memberships_and_all_titles():
    frame = pd.DataFrame(
        [_record(i, 4, "dengue burden", [1, 0]) for i in range(8)]
        + [_record(i + 8, 5, "wildfire smoke", [0, 1]) for i in range(7)]
    )
    before = frame.copy(deep=True)
    labels = build_cluster_labels(frame)
    pack = build_cluster_evidence(frame, 4)
    assert pack["terms"] == labels[4]
    assert "dengue burden" in pack["terms"]
    assert "wildfire smoke" in labels[5]
    assert pack["groups"][0]["size"] == pack["size"] == 8
    assert pack["coverage"]["examples"] == 3
    assert pack["coverage"]["unrepresented_records"] == 5
    pd.testing.assert_frame_equal(frame, before)


def test_minority_and_invalid_vectors_are_represented_even_on_coincident_plot():
    frame = pd.DataFrame(
        [_record(i, 2, "ambient temperature", [1, 0]) for i in range(700)]
        + [_record(i, 2, "historical flood", [0, 1]) for i in range(700, 702)]
        + [_record(702, 2, "air pollution", [0, 0])]
        + [_record(703, 2, "missing model", "not a vector")]
        + [_record(704, 2, "three components", [1, 0, 0])]
        + [_record(705, 2, "nonfinite component", [np.nan, 0])]
    )
    pack = build_cluster_evidence(frame, 2)
    assert [g["size"] for g in pack["groups"]] == [700, 2, 4]
    rare = pack["groups"][1]
    assert "historical flood" in rare["terms"]
    assert "flood historical" not in rare["terms"]
    assert {x["record_id"] for x in rare["examples"]} == {"700", "701"}
    assert pack["groups"][2]["label"] == "No usable embedding"
    assert pack["coverage"]["represented_records"] == 706
    assert pack["coverage"]["valid_embeddings"] == 702
    assert pack["coverage"]["missing_embeddings"] == 4
    assert build_cluster_evidence(frame, 2) == pack


def test_unicode_excerpts_cannot_expand_model_pack_beyond_limit():
    frame = pd.DataFrame(
        [_record(i, 0, "🌍" * 250, [1, 0] if i < 20 else [0, 1], "🧪" * 1000) for i in range(38)]
        + [_record(i, 0, "🚀" * 250, None, "🤖" * 1000) for i in range(38, 45)]
    )
    pack = build_cluster_evidence(frame, 0)
    assert len(json.dumps(pack, ensure_ascii=True).encode("ascii")) <= MAX_EVIDENCE_BYTES
    assert sum(g["size"] for g in pack["groups"]) == 45
    assert all(g["examples"] for g in pack["groups"])
    assert pack["coverage"]["examples"] == sum(len(g["examples"]) for g in pack["groups"])


def test_fingerprint_changes_with_full_text_input_even_beyond_snippet():
    frame = pd.DataFrame([_record(0, 1, "heat", [1, 0], "flood " * 800)])
    first = build_cluster_evidence(frame, 1)
    frame.loc[0, "Abstract"] += " distinct-tail"
    second = build_cluster_evidence(frame, 1)
    assert first["source_fingerprint"] != second["source_fingerprint"]


def test_missing_cluster_has_clear_error():
    frame = pd.DataFrame([_record(1, 5, "air pollution", None)])
    with pytest.raises(ValueError, match="Cluster not found"):
        build_cluster_evidence(frame, 4)
