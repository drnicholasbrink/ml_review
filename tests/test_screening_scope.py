from pathlib import Path

import pytest

from ml_review_app import create_app
from ml_review_app.config import TestConfig
from ml_review_app.services.project_service import load_manifest, save_manifest


def make_app(tmp_path: Path):
    config = type("ScreeningScopeTestConfig", (TestConfig,), {"RUNTIME_DIR": tmp_path / "runtime"})
    return create_app(config)


def create_project(client):
    response = client.post("/projects", data={"name": "Scope preview review"})
    assert response.status_code == 302
    return response.headers["Location"].split("/")[2]


@pytest.mark.parametrize(
    ("source_keys", "label", "row_count"),
    [
        (["deduplicated_records", "labeled_clusters", "selected_records"], "Explicit cluster selection", "1 record"),
        (["deduplicated_records", "labeled_clusters"], "Active clustering output", "2 records"),
        (["deduplicated_records"], "All deduplicated records", "3 records"),
        ([], "No screening source available.", None),
    ],
)
def test_screening_shows_actual_effective_source_before_run(tmp_path, source_keys, label, row_count):
    app = make_app(tmp_path)
    client = app.test_client()
    project_id = create_project(client)
    project = tmp_path / "runtime" / "projects" / project_id
    manifest = load_manifest(project)
    for i, key in enumerate(("selected_records", "labeled_clusters", "deduplicated_records"), start=1):
        if key in source_keys:
            manifest["files"][key] = f"{key}.csv"
            # Multiline abstracts and blank physical lines are not extra records.
            (project / f"{key}.csv").write_text('RecordID,Abstract\n' + ''.join(f'{n},"line 1\nline 2"\n\n' for n in range(i)))
    manifest["cluster_rows"] = 99  # Stale metadata must not be shown as the input count.
    save_manifest(project, manifest)
    response = client.get(f"/projects/{project_id}/screening")
    assert response.status_code == 200
    scope = response.text.split("Records in scope:</strong>", 1)[1].split("</p>", 1)[0]
    assert label in scope
    if row_count is not None:
        assert row_count in scope


def test_screening_scope_does_not_fall_back_when_registered_selection_is_missing(tmp_path):
    app = make_app(tmp_path)
    client = app.test_client()
    project_id = create_project(client)
    project = tmp_path / "runtime" / "projects" / project_id
    manifest = load_manifest(project)
    manifest["files"].update(selected_records="missing.csv", deduplicated_records="deduplicated.csv")
    (project / "deduplicated.csv").write_text("RecordID,Title\nA,Example\n")
    save_manifest(project, manifest)
    response = client.get(f"/projects/{project_id}/screening")
    assert response.status_code == 200
    assert "Explicit cluster selection" in response.text
    assert "record count unavailable" in response.text
    assert "All deduplicated records" not in response.text


def test_screening_scope_refreshes_when_source_file_is_replaced(tmp_path):
    app = make_app(tmp_path)
    client = app.test_client()
    project_id = create_project(client)
    project = tmp_path / "runtime" / "projects" / project_id
    manifest = load_manifest(project)
    manifest["files"]["selected_records"] = "selected.csv"
    save_manifest(project, manifest)
    path = project / "selected.csv"
    path.write_text("RecordID,Title\nA,Example\n")
    url = f"/projects/{project_id}/screening"
    assert "1 record" in client.get(url).text
    new = project / "replacement.csv"
    new.write_text("RecordID,Title\nA,Example\nB,Another\n")
    new.replace(path)
    assert "2 records" in client.get(url).text
