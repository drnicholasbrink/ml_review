from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ml_review_app import create_app
from ml_review_app.config import TestConfig
from ml_review_app.services import cluster_summary_service
from ml_review_app.services.clustering_service import save_clustering_state
from ml_review_app.services.project_service import create_project, save_manifest


def _run(run_id, rows, *, parent=None, retained=None):
    return {
        "run_id": run_id, "parent_run_id": parent, "depth": 1 if parent else 0,
        "selected_parent_clusters": retained, "row_count": rows, "n_clusters": 1 if parent else 2,
        "output_file": f"visualizations/{run_id}.csv", "elbow_scores": [], "method": "t-SNE / K-means",
        "perplexity": None, "random_state": 42, "sklearn_version": "test",
    }


def _workspace(tmp_path: Path):
    runtime = tmp_path / "runtime"
    config = type("AuditConfig", (TestConfig,), {"RUNTIME_DIR": runtime, "WTF_CSRF_ENABLED": True})
    app = create_app(config)
    project = create_project(runtime, "Audit test")
    project_id = project["project_id"]
    path = runtime / "projects" / project_id
    (path / "visualizations").mkdir(exist_ok=True)
    records = pd.DataFrame({
        "PointID": ["p1", "p2", "p3", "p4"], "RecordID": ["1", "2", "3", "4"],
        "Title": ["Urban heat mortality", "Wildfire <smoke> mortality", "Urban heat adaptation", "Forest smoke exposure"],
        "Abstract": ["temperature heat urban", "wildfire smoke plume", "temperature heat urban", "wildfire smoke plume"],
        "Embedding": ["[1, 0]", "[0, 1]", "[1, 0]", "[0, 1]"],
        "Cluster": [0, 1, 0, 1], "TSNE_1": [0.1, 0.2, 0.3, 0.4], "TSNE_2": [0.4, 0.3, 0.2, 0.1],
        "DOI": ["", "10.1234/smoke", "", ""],
    })
    root, child = _run("run_001", 4), _run("run_002", 2, parent="run_001", retained=[0])
    records.to_csv(path / root["output_file"], index=False)
    kept = records.loc[records.Cluster == 0]
    kept.to_csv(path / child["output_file"], index=False)
    kept.to_csv(path / "selected_records.csv", index=False)
    project["selection_clustering_run"] = child["run_id"]
    project["files"]["selected_records"] = "selected_records.csv"
    save_manifest(path, project)
    save_clustering_state(path, {"active_run_id": "run_002", "runs": [root, child], "draft": None})
    return app.test_client(), f"/projects/{project_id}/clustering", path


def _snapshot(path: Path):
    return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_audit_links_and_trace_do_not_mutate_project_or_call_model(tmp_path, monkeypatch):
    client, uri, path = _workspace(tmp_path)
    before = _snapshot(path)

    def unexpected(*_args, **_kwargs):
        raise AssertionError("Opening clustering evidence must never call OpenAI")

    monkeypatch.setattr(cluster_summary_service, "OpenAI", unexpected)
    page = client.get(uri)
    assert page.status_code == 200
    assert b"Cluster themes" in page.data
    assert b'id="cluster-theme-select" aria-controls="cluster-theme-details"' in page.data
    assert b'<option value="0">Cluster 0' in page.data
    assert "Cluster 0 · 2 records" in page.get_data(as_text=True)
    assert b'id="cluster-theme-announcement" class="visually-hidden" role="status"' in page.data
    assert b"plotly_hover" in page.data and b"plotly_click" in page.data
    assert b"Representative paper" in page.data
    assert b"Word cloud" in page.data
    assert b"Show themes on the map" in page.data
    assert b"About these themes" in page.data
    assert b'id="cluster-map-labels" type="checkbox" aria-controls="cluster-map-label-layer"' in page.data
    assert b'id="cluster-theme-limit"' in page.data
    assert b'id="cluster-map-points" type="button" aria-pressed="true"' in page.data
    assert b'id="cluster-map-cloud" type="button" aria-pressed="false"' in page.data
    assert b'id="cluster-map-cloud-limit"' in page.data
    assert b'aria-label="Themes positioned by t-SNE cluster" hidden' in page.data
    assert b"Example papers" not in page.data
    assert b"Find paper trail" in page.data
    labels = client.get(f"{uri}/labels/run_001")
    assert labels.status_code == 200
    assert labels.json["run_id"] == "run_001"
    assert any("smoke" in term for term in labels.json["labels"]["1"])
    smoke = labels.json["themes"]["1"]
    assert smoke["record_count"] == smoke["background_count"] == smoke["abstract_count"] == 2
    assert any(term["record_count"] == 2 and term["background_count"] == 0 for term in smoke["phrases"])
    assert smoke["representative_by_limit"]["3"]["point_id"] in {"p2", "p4"}

    trail = client.get(f"{uri}/trace", query_string={"q": "10.1234/smoke"})
    assert trail.status_code == 200
    assert b"Cluster did not advance" in trail.data
    assert b"run_001" in trail.data and b"run_002" in trail.data
    assert b"/audit/run_001/1" in trail.data
    assert b"Wildfire &lt;smoke&gt; mortality" in trail.data

    evidence = client.get(f"{uri}/audit/run_001/1")
    assert evidence.status_code == 200
    assert b"2 records in this saved K-means cluster" in evidence.data
    assert b"wildfire smoke" in evidence.data
    assert b"may incur a charge" in evidence.data
    assert client.get(f"{uri}/audit/run_002/1").status_code == 404
    assert client.get(f"{uri}/audit/..%2Fsecret/1").status_code == 404
    assert _snapshot(path) == before


def test_summary_is_csrf_protected_opt_in_and_cached(tmp_path, monkeypatch):
    client, uri, path = _workspace(tmp_path)
    before = _snapshot(path)
    url = f"{uri}/audit/run_001/1"
    calls = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            assert kwargs["api_key"] == "test-local-key"
            self.responses = self

        def parse(self, **kwargs):
            calls.append(kwargs)
            sent = json.loads(kwargs["input"])
            assert sent["size"] == 2 and "embeddings" not in sent
            assert len(kwargs["input"].encode()) <= cluster_summary_service.INPUT_MAX_BYTES
            data = kwargs["text_format"](
                summary="Local smoke <example>", limitations="Excerpts only.",
                themes=[{
                    "group_id": group["id"], "description": "Smoke exposure",
                    "record_ids": [group["examples"][0]["record_id"]],
                } for group in sent["groups"] if group["examples"]],
            )
            return SimpleNamespace(status="completed", output_parsed=data)

    monkeypatch.setattr(cluster_summary_service, "OpenAI", FakeOpenAI)
    monkeypatch.setenv("OPENAI_API_KEY", "test-local-key")
    initial = client.get(url)
    assert initial.status_code == 200
    csrf = re.search(rb'name="csrf_token" value="([^"]+)"', initial.data).group(1).decode()
    assert client.post(url).status_code == 400
    assert not calls
    result = client.post(url, data={"csrf_token": csrf}, follow_redirects=True)
    assert result.status_code == 200
    assert b"Local smoke &lt;example&gt;" in result.data
    assert b"Excerpts only." in result.data
    assert len(calls) == 1
    monkeypatch.delenv("OPENAI_API_KEY")
    assert b"Saved AI summary" in client.get(url).data
    assert client.post(url, data={"csrf_token": csrf}).status_code == 200
    assert len(calls) == 1
    after = _snapshot(path)
    assert all(after[relative] == data for relative, data in before.items())
    sidecars = set(after) - set(before)
    assert all(p.parts[:2] == ("visualizations", "cluster_summaries") for p in sidecars)
    assert sum(p.suffix == ".json" for p in sidecars) == 1


def test_screening_outcome_scopes_map_themes_and_search_without_changes(tmp_path):
    client, uri, path = _workspace(tmp_path)
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["full_text_screening_results"] = "full_text_screening_results.csv"
    manifest["files"]["ai_screening_full_results"] = "ai_screening_full_results.csv"
    save_manifest(path, manifest)
    pd.DataFrame([
        {"PointID":"p1", "RecordID":"1", "final_decision":"include"},
        {"PointID":"old-p3", "RecordID":"3", "final_decision":"uncertain"},
        # This manually added screening record is not in the saved projection.
        {"PointID":"new-p", "RecordID":"new", "final_decision":"include"},
    ]).to_csv(path / "full_text_screening_results.csv", index=False)
    pd.DataFrame([
        {"PointID":"p1", "RecordID":"1", "ai_decision":"exclude"},
    ]).to_csv(path / "ai_screening_full_results.csv", index=False)
    before = _snapshot(path)

    view = client.get(f"{uri}?outcome=include")
    assert view.status_code == 200
    assert b"Showing 1 of 2 plotted records. Staged screening outcomes." in view.data
    assert b'<option value="include" selected>Included only</option>' in view.data
    assert b'"Title": "Urban heat mortality"' in view.data
    assert b'"Title": "Urban heat adaptation"' not in view.data
    assert b"Continue to screening" not in view.data
    labels = client.get(f"{uri}/labels/run_002?outcome=include")
    assert labels.status_code == 200 and labels.json["outcome"] == "include"
    assert labels.json["labels"].keys() == {"0"}
    only_cluster = labels.json["themes"]["0"]
    assert only_cluster["record_count"] == 1 and only_cluster["background_count"] == 0
    assert only_cluster["representative_by_limit"]["12"]["point_id"] == "p1"
    query = client.get(f"{uri}/search", query_string={"outcome":"include", "keywords":"urban"})
    assert query.status_code == 200 and query.json["keyword_matched_point_ids"] == ["p1"]
    assert query.json["clusters"][0]["size"] == 1
    maybe = client.get(f"{uri}/search", query_string={"outcome":"uncertain", "keywords":"urban"})
    assert maybe.json["keyword_matched_point_ids"] == ["p3"]  # unique RecordID fallback
    assert b"No plotted records match this outcome." in client.get(f"{uri}?outcome=exclude").data
    assert client.get(f"{uri}/labels/run_002?outcome=exclude").json["labels"] == {}
    assert client.get(f"{uri}/search?outcome=excluded_typo").status_code == 400
    audit = client.get(f"{uri}/audit/run_002/0?outcome=include")
    assert b"2 records in this saved K-means cluster" in audit.data
    assert b"audit covers the whole cluster" in audit.data
    assert b"?outcome=include#cluster-map" in audit.data
    assert _snapshot(path) == before


def test_outcome_link_rejects_ambiguous_or_conflicting_identities(tmp_path):
    from ml_review_app.services.clustering_outcome_service import read_outcomes

    points = pd.DataFrame({
        "PointID": ["a", "b", "c", "d", "e", "f"],
        "RecordID": ["01", "duplicate", "duplicate", "conflict", "existing", ""],
    })
    pd.DataFrame([
        {"PointID":"a", "RecordID":"01", "ai_decision":"include"},
        {"PointID":"x", "RecordID":"duplicate", "ai_decision":"include"},
        {"PointID":"d", "RecordID":"existing", "ai_decision":"include"},
        {"PointID":"f", "RecordID":"", "ai_decision":""},
    ]).to_csv(tmp_path / "ai.csv", index=False)
    outcomes, basis = read_outcomes(tmp_path, {"files":{"ai_screening_full_results":"ai.csv"}}, points)
    assert basis == "AI title/abstract outcomes"
    assert outcomes.tolist() == ["include", "unscreened", "unscreened", "unscreened", "include", "unscreened"]
