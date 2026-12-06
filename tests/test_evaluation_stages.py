import pandas as pd

from ml_review_app.services.evaluation_service import build_staged_evaluation
from ml_review_app.services.full_text_service import apply_full_text_reviews
from ml_review_app.services.screening_service import apply_human_reviews


def test_staged_counts_separate_abstract_gate_full_text_and_pending():
    screened = pd.DataFrame({
        "RecordID": [f"fixture-{i}" for i in range(886)],
        "ai_decision": ["include"] * 62 + ["uncertain"] * 139 + ["exclude"] * 685,
        "ai_confidence": ["high"] * 62 + ["low"] * 139 + ["high"] * 685,
    })
    keys = apply_human_reviews(screened)["record_key"].tolist()
    abstract = apply_human_reviews(screened, pd.DataFrame({
        "record_key": [keys[201]], "human_decision": ["include"],
    }))
    reviews = pd.DataFrame({
        "record_key": keys[:202],
        "full_text_decision": ["include"] * 27 + ["uncertain"] * 50 + ["exclude"] * 125,
    })
    staged = apply_full_text_reviews(abstract, reviews)
    summary = build_staged_evaluation(screened, staged, has_full_text_results=True)
    assert summary["total"] == 886
    assert summary["full_text_total"] == 202
    assert summary["not_advanced"] == 684
    assert summary["charts"]["funnel"]["values"] == [886, 202, 202, 27]
    assert summary["charts"]["sankey"]["values"] == [27, 50, 809]
    assert summary["abstract_counts"] == {"include": 63, "uncertain": 139, "exclude": 684}
    assert summary["full_text_counts"] == {"include": 27, "uncertain": 50, "exclude": 125}
    assert summary["final_counts"] == {"include": 27, "uncertain": 50, "exclude": 809}
    assert summary["full_text_pending"] == 0
    assert summary["abstract_pending"] == 139


def test_missing_full_text_decision_is_not_counted_as_a_full_text_outcome():
    screened = pd.DataFrame({
        "RecordID": ["one", "two", "three"],
        "ai_decision": ["include", "uncertain", "exclude"],
        "ai_confidence": ["high", "low", "low"],
    })
    abstract = apply_human_reviews(screened)
    pending = build_staged_evaluation(screened, abstract)
    assert pending["final_counts"] == {"include": 1, "uncertain": 1, "exclude": 1}
    assert pending["full_text_counts"] == {"include": 0, "uncertain": 0, "exclude": 0}
    assert pending["without_full_text_decision"] == 2
    assert pending["charts"]["funnel"]["values"] == [3, 2, 0, 0]
    assert pending["abstract_pending"] == 2
    assert pending["full_text_pending"] == 2

    staged = apply_full_text_reviews(abstract, ai_results_df=pd.DataFrame({
        "record_key": [abstract.iloc[0]["record_key"]], "full_text_ai_decision": ["exclude"],
    }))
    # pandas CSV readers and prior snapshots may present status as strings.
    staged["requires_full_text_review"] = staged["requires_full_text_review"].astype(str)
    current = build_staged_evaluation(screened, staged, has_full_text_results=True)
    assert current["without_full_text_decision"] == 1
    assert current["full_text_counts"] == {"include": 0, "uncertain": 0, "exclude": 1}
    assert current["full_text_pending"] == 2  # AI outcome is not review completion.


def test_latest_map_uses_reviewed_decision_without_inheriting_ai_confidence():
    screened = pd.DataFrame({
        "RecordID": ["one", "two"],
        "Title": ["Included by reviewer", "Not on map"],
        "ai_decision": ["exclude", "include"],
        "ai_confidence": ["high", "low"],
        "TSNE_1": [1.0, None],
        "TSNE_2": [2.0, None],
    })
    key = apply_human_reviews(screened).loc[0, "record_key"]
    reviewed = apply_human_reviews(screened, pd.DataFrame({
        "record_key": [key], "human_decision": ["include"],
    }))
    charts = build_staged_evaluation(screened, reviewed)["charts"]
    assert charts["tsne_points"] == [{
        "x": 1.0, "y": 2.0, "title": "Included by reviewer",
        "decision": "include", "confidence": "", "record_id": "one",
    }]
    assert charts["decision_counts"]["include"] == 2
