from __future__ import annotations

import pandas as pd

from ml_review_app.services.cluster_theme_service import _terms_in_text, build_cluster_theme_evidence


def test_terms_arent_stitched_across_abstract_headings_punctuation_or_numbers():
    features = _terms_in_text("Birth weight, stillbirth; PM2.5 exposure. Results: forest fire\nnoise 12 pollution. Burden of heatwave-related mortality.")
    assert {"birth weight", "stillbirth", "pm2.5 exposure", "forest fire", "noise", "pollution"} <= features
    assert not ({"weight stillbirth", "exposure results", "fire noise", "noise pollution", "burden of heatwave-related"} & features)


def test_ranked_phrases_have_document_counts_valid_examples_and_reproducible_rank():
    points = pd.DataFrame([
        {"Cluster":0, "PointID":"z", "Title":"Wildfire smoke mortality", "Abstract":"Wildfire smoke mortality. Wildfire smoke mortality."},
        {"Cluster":0, "PointID":"a", "Title":"Wildfire smoke mortality", "Abstract":"Wildfire smoke mortality. Climate research."},
        {"Cluster":0, "PointID":"b", "Title":"Wildfire smoke harms", "Abstract":None},
        {"Cluster":1, "PointID":"c", "Title":"Housing energy", "Abstract":"Wildfire smoke affects housing. Climate research."},
        {"Cluster":1, "PointID":"d", "Title":"Building electrification", "Abstract":"Heat pump policy."},
    ])
    output = build_cluster_theme_evidence(points)
    assert output == build_cluster_theme_evidence(points.sample(frac=1, random_state=1))
    heat = output[0]
    assert heat["record_count"] == 3 and heat["abstract_count"] == 2 and heat["background_count"] == 2
    assert heat["phrases"][0]["text"] in {"wildfire smoke", "wildfire smoke mortality"}
    assert any(phrase["record_count"] >= 2 for phrase in heat["phrases"])
    assert all(phrase["record_count"] <= 3 for phrase in heat["phrases"])
    assert all(phrase["examples"][0]["point_id"] in {"a", "b", "z"} for phrase in heat["phrases"])
    # Nested alternatives aren't repeated in an already concise list.
    selected = {term["text"] for term in heat["phrases"]}
    assert not ({"wildfire smoke", "wildfire smoke mortality"} <= selected)
    assert "climate research" not in selected  # More prevalent in the sibling cluster.


def test_small_scopes_can_show_support_without_claiming_background_contrast():
    points = pd.DataFrame([{"Cluster":17,"PointID":"tiny","Title":"Heatwave mortality events","Abstract":""}])
    group = build_cluster_theme_evidence(points)[17]
    assert group["background_count"] == 0 and group["record_count"] == 1
    assert group["abstract_count"] == 0
    assert group["phrases"][0]["record_count"] == 1
    assert build_cluster_theme_evidence(points.iloc[0:0]) == {}
