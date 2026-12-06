from __future__ import annotations

import pandas as pd

from ml_review_app.services.cluster_theme_service import _representatives, _terms_in_text, build_cluster_theme_evidence


def test_terms_arent_stitched_across_abstract_headings_punctuation_or_numbers():
    features = _terms_in_text("Birth weight, stillbirth; PM2.5 exposure. Results: forest fire\nnoise 12 pollution. Burden of heatwave-related mortality. Systematic scoping review of low birth weight.")
    assert {"birth weight", "stillbirth", "pm2.5 exposure", "forest fire", "noise", "pollution", "low birth weight"} <= features
    assert not ({"weight stillbirth", "exposure results", "fire noise", "noise pollution", "burden of heatwave-related", "systematic", "scoping", "low birth"} & features)


def test_ranked_phrases_have_document_counts_valid_representatives_and_reproducible_rank():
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
    rep = heat["representative_by_limit"][3]
    assert rep["point_id"] in {"a", "b", "z"}
    assert 0 < rep["matched_themes"] <= rep["visible_themes"]
    assert not any("examples" in phrase for phrase in heat["phrases"])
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



def test_representative_changes_with_display_limit_and_uses_stable_ties():
    terms = [{"text": term} for term in ("wildfire", "mortality", "ozone", "temperature", "pollen", "asthma")]
    records = [
        ("Wildfire mortality", "ozone", "lead"),
        ("Ozone temperature pollen asthma", "", "broad"),
        ("Ozone temperature pollen asthma", "", "z-tie"),
        ("Wildfire mortality ozone temperature pollen asthma", "", ""),
    ]
    displays = _representatives(records, terms)
    assert displays == _representatives(list(reversed(records)), terms)
    assert displays[3]["point_id"] == "lead"
    assert displays[6]["point_id"] == "broad"
    assert displays[12] == displays[6]
    assert displays[6]["matched_themes"] == 4 and displays[6]["visible_themes"] == 6
    assert _representatives([("Other", "", "p1")], terms)[3] is None
