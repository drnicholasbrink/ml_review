"""Trace the saved branch, not eligibility or alternate branch membership."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ml_review_app.services.clustering_service import save_clustering_state
from ml_review_app.services.clustering_trace_service import trace_cluster_records
from ml_review_app.services.project_service import save_manifest


def _save(path: Path, entries: list[tuple[str, str, str, int]]) -> None:
    pd.DataFrame(entries, columns=["RecordID", "DOI", "Title", "Cluster"]).to_csv(path, index=False)


@pytest.fixture
def review(tmp_path):
    retained = ("0007", "10.1234/heat-alpha", "Cohort: Heat-related mortality in Brazil", 4)
    dropped = ("08", "10.1234/heat-beta", "Heat-related mortality—Brazil", 10)
    lost = ("09", "10.1234/heat-gamma", "Heat and pneumonia", 4)
    not_selected = ("0A", "", "Cold and rainfall", 4)
    missed_before_clustering = ("0B", "", "Article with no usable embedding", -1)
    child_retained = (*retained[:3], 0)
    child_not_selected = (*not_selected[:3], 1)

    _save(tmp_path / "root.csv", [retained, dropped, lost, not_selected])
    _save(tmp_path / "child.csv", [child_retained, child_not_selected])
    _save(tmp_path / "other.csv", [dropped])
    _save(tmp_path / "corpus.csv", [retained, dropped, lost, not_selected, missed_before_clustering])
    _save(tmp_path / "selected.csv", [child_retained])
    save_manifest(tmp_path, {
        "files": {"selected_records": "selected.csv", "deduplicated_records": "corpus.csv"},
        "selection_clustering_run": "run_child",
    })
    save_clustering_state(tmp_path, {
        "active_run_id": "run_child",
        "runs": [
            {"run_id": "run_root", "output_file": "root.csv"},
            {"run_id": "run_child", "parent_run_id": "run_root", "selected_parent_clusters": [4], "output_file": "child.csv"},
            {"run_id": "run_other", "parent_run_id": "run_root", "selected_parent_clusters": [10], "output_file": "other.csv"},
        ],
    })
    return tmp_path


def test_doi_trace_uses_active_ancestry_and_exact_dropped_transition(review):
    before = {p: p.read_bytes() for p in review.iterdir()}
    result = trace_cluster_records(review, "https://doi.org/10.1234/HEAT-BETA")
    assert result["active_run_id"] == "run_child"
    assert result["matches"] == [{
        "record_id": "08",
        "doi": "10.1234/heat-beta",
        "title": "Heat-related mortality—Brazil",
        "status": "dropped_at_parent_selection",
        "steps": [{
            "run_id": "run_root",
            "cluster": 10,
            "status": "dropped_at_parent_selection",
            "next_run_id": "run_child",
            "selected_parent_clusters": [4],
        }],
        "selected_for_screening": None,
    }]
    assert {p: p.read_bytes() for p in review.iterdir()} == before


def test_retention_and_screening_scope_are_distinct(review):
    target = trace_cluster_records(review, "0007")["matches"][0]
    assert target["status"] == "selected_for_screening"
    assert target["selected_for_screening"] is True
    assert [i["status"] for i in target["steps"]] == ["retained_by_child", "active"]
    other = trace_cluster_records(review, "0a")["matches"][0]
    assert other["status"] == "not_selected_for_screening"
    assert other["selected_for_screening"] is False


def test_absent_despite_selected_cluster_is_not_inferred_drop(review):
    target = trace_cluster_records(review, "Heat and pneumonia")["matches"][0]
    assert target["status"] == "absent_from_active_run"
    assert target["steps"][0]["status"] == "missing_from_child"
    assert target["selected_for_screening"] is None


def test_no_valid_file_reference_is_not_an_exclusion(review):
    save_manifest(review, {"files": {"selected_records": "selected.csv"}, "selection_clustering_run": "run_other"})
    record = trace_cluster_records(review, "0007")["matches"][0]
    assert record["status"] == "no_screening_selection"
    assert record["selected_for_screening"] is None
    (review / "child.csv").unlink()
    trace = trace_cluster_records(review, "08")["matches"][0]
    assert trace["status"] == "absent_from_active_run"
    assert trace["steps"][0]["status"] == "selection_unknown"


def test_title_normalization_result_limit_and_corpus_only_record(review):
    hit = trace_cluster_records(review, "Heat related mortality", limit=1)
    assert len(hit["matches"]) == 1 and hit["truncated"]
    assert trace_cluster_records(review, "Heat related mortality - Brazil")["matches"][0]["record_id"] == "08"
    assert trace_cluster_records(review, "no usable embedding")["matches"][0]["status"] == "not_in_clustering"
    assert trace_cluster_records(review, "irrelevant title")["matches"] == []
    with pytest.raises(ValueError, match="record ID"):
        trace_cluster_records(review, "  ")


def test_ambiguous_record_ids_are_not_traced_as_another_paper(review):
    with (review / "root.csv").open("a") as f:
        f.write('08,10.1234/other,Another article using a duplicate ID,4\n')
    hit = trace_cluster_records(review, "10.1234/other")["matches"][0]
    assert hit["status"] == "identity_ambiguous"
    assert hit["steps"] == []
    assert hit["selected_for_screening"] is None
