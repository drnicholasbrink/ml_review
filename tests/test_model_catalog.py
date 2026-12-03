from io import BytesIO

import httpx
import pytest
from openai import OpenAI

from ml_review_app import create_app
from ml_review_app.config import TestConfig
from ml_review_app.services import model_catalog_service as catalog
from ml_review_app.services.project_service import load_manifest, save_manifest


def fake_listing(monkeypatch, models, *, error=False):
    calls = []

    def handler(request):
        calls.append(request)
        assert request.method == "GET" and request.url.path == "/v1/models"
        if error:
            return httpx.Response(503, json={"error": {"message": "dummy secure diagnostic"}})
        return httpx.Response(200, json={
            "object": "list",
            "data": [
                {"id": model, "created": 0, "owned_by": "fake", "object": "model", **extra}
                for model, extra in models
            ],
        })

    def client(**kwargs):
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    monkeypatch.setattr(catalog, "OpenAI", client)
    return calls


def test_catalog_intersects_account_with_documented_compatible_aliases(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    calls = fake_listing(monkeypatch, [
        ("gpt-6.2-sol", {}), ("gpt-5.6-luna", {}),
        ("gpt-6-luna", {"shutdown_date": "2000-01-01"}),
        ("gpt-6-not-verified", {}), ("gpt-6", {}), ("gpt-6-realtime", {}),
        ("gpt-6.2-sol-2026-01-01", {}), ("text-embedding-3-small", {}),
        ("gpt-6.2-astra-healthcare", {}),
    ])
    expected = catalog.ModelCatalog(("gpt-5.6-luna", "gpt-6.2-sol"), "account")
    assert catalog.account_catalog("mock-key-1") == expected
    assert catalog.account_catalog("mock-key-1") == expected
    assert len(calls) == 1
    assert catalog.account_catalog("mock-key-2") == expected
    assert len(calls) == 2
    monkeypatch.setenv("OPENAI_PROJECT_ID", "second-project")
    assert catalog.account_catalog("mock-key-2") == expected
    assert len(calls) == 3
    assert all(isinstance(key, bytes) and len(key) == 32 for key in catalog._CACHE)
    assert "mock-key" not in repr(catalog._CACHE)


def test_unconfigured_list_failure_and_proxy_fail_soft_without_fake_availability(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    calls = fake_listing(monkeypatch, [], error=True)
    assert catalog.account_catalog("").source == "not_configured"
    assert catalog.account_catalog("mock-key") == catalog.ModelCatalog(catalog.LEGACY_MODELS, "unavailable")
    assert len(calls) == 1
    assert catalog.account_catalog("mock-key").source == "unavailable"
    assert len(calls) == 1
    with pytest.raises(ValueError, match="not available"):
        catalog.require_review_model("gpt-6.2-sol", "mock-key", "configured environment", "screening")
    catalog.require_review_model("gpt-5.6-luna", "mock-key", "configured environment", "screening")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://non-openai.invalid/v1")
    assert catalog.account_catalog("mock-key").source == "unavailable"
    assert len(calls) == 1


def test_manual_key_only_allows_existing_fallback_without_listing(monkeypatch):
    calls = fake_listing(monkeypatch, [])
    catalog.require_review_model("gpt-5.6-luna", "form-only-key", "entered for this request", "screening")
    with pytest.raises(ValueError, match="configured OpenAI key"):
        catalog.require_review_model("gpt-6.2-sol", "form-only-key", "entered for this request", "screening")
    with pytest.raises(ValueError, match="supported"):
        catalog.require_review_model("<img src=x>", "form-only-key", "entered for this request", "screening")
    assert not calls


@pytest.fixture
def review(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-configured-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    config = type("CatalogFixtureConfig", (TestConfig,), {"RUNTIME_DIR": tmp_path / "runtime"})
    app = create_app(config)
    client = app.test_client()
    result = client.post("/projects", data={"name": "Discovery fixture"})
    project_id = result.headers["Location"].split("/")[2]
    path = app.config["RUNTIME_DIR"] / "projects" / project_id
    (path / "inclusion_criteria.txt").write_text("Include synthetic trials")
    (path / "deduplicated_records.csv").write_text("RecordID,Title,Abstract\n1,Trial,Abstract\n")
    m = load_manifest(path)
    m["files"]["deduplicated_records"] = "deduplicated_records.csv"
    save_manifest(path, m)
    return client, project_id, path


def test_screening_route_shows_account_options_preserves_saved_default_and_does_not_write(review, monkeypatch):
    client, pid, path = review
    calls = fake_listing(monkeypatch, [("gpt-6.2-sol", {}), ("gpt-5.6-luna", {})])
    recent = path.parent.parent / "some_unrelated_live_checkpoint.json"
    recent.write_bytes(b'{"state":"running","count":123}')
    manifest_bytes = (path / "manifest.json").read_bytes()
    response = client.get(f"/projects/{pid}/screening")
    assert response.status_code == 200
    assert b'value="gpt-6.2-sol"' in response.data
    assert b'value="gpt-5.6-luna" selected' in response.data
    assert b'fake-configured-key' not in response.data
    assert len(calls) == 1
    assert recent.read_bytes() == b'{"state":"running","count":123}'
    assert (path / "manifest.json").read_bytes() == manifest_bytes
    m = load_manifest(path)
    m["screening_model"] = "gpt-6.1-terra"
    save_manifest(path, m)
    response = client.get(f"/projects/{pid}/screening")
    assert b'Saved model <code>gpt-6.1-terra</code>' in response.data
    assert b'value="" disabled selected' in response.data
    assert b'value="gpt-5.6-luna" selected' not in response.data
    assert len(calls) == 1


def test_screening_post_rejects_unlisted_stale_or_malicious_models_before_job_submission(review, monkeypatch):
    client, pid, path = review
    calls = fake_listing(monkeypatch, [("gpt-6.2-sol", {}), ("gpt-5.6-luna", {})])
    manifest_bytes = (path / "manifest.json").read_bytes()
    for model in ("gpt-6.1-terra", "text-embedding-3-small", "gpt-6-realtime", "<img src=x>", "gpt-5.6-sol"):
        response = client.post(f"/projects/{pid}/screening", data={"action": "screen", "model": model})
        assert response.status_code == 400
        assert b"<img src=x>" not in response.data
    response = client.post(f"/projects/{pid}/screening", data={
        "action": "screen", "model": "gpt-6.2-sol", "openai_api_key": "manual-secret",
    })
    assert response.status_code == 400 and b"manual-secret" not in response.data
    assert len(calls) == 1
    assert not (path / "tasks").exists()
    assert (path / "manifest.json").read_bytes() == manifest_bytes


def test_screening_accepts_account_model_and_preserves_selection_for_resume(review, monkeypatch):
    client, pid, path = review
    calls = fake_listing(monkeypatch, [("gpt-6.2-sol", {}), ("gpt-5.6-luna", {})])
    from ml_review_app.blueprints import screening
    import pandas as pd
    observed = []

    def fake_screen_csv(_p, _criteria, output_path, *, model, resume, **_kwargs):
        observed.append((model, resume))
        frame = pd.DataFrame({
            "RecordID": ["1"], "Title": ["Trial"], "Abstract": ["Abstract"],
            "ai_decision": ["include"], "ai_confidence": ["high"], "ai_input_truncated": [False],
        })
        frame.to_csv(output_path, index=False)
        return frame

    monkeypatch.setattr(screening, "screen_csv", fake_screen_csv)
    response = client.post(f"/projects/{pid}/screening", data={
        "action": "screen", "model": "gpt-6.2-sol", "resume": "on",
    })
    assert response.status_code == 302
    assert observed == [("gpt-6.2-sol", True)]
    assert load_manifest(path)["screening_model"] == "gpt-6.2-sol"
    response = client.get(f"/projects/{pid}/screening")
    assert b'value="gpt-6.2-sol" selected' in response.data
    assert len(calls) == 1


def test_fulltext_and_extraction_routes_use_same_catalog_and_model_validation(review, monkeypatch):
    from ml_review_app.services.screening_service import screening_record_key
    import pandas as pd

    client, pid, path = review
    calls = fake_listing(monkeypatch, [("gpt-6.2-sol", {}), ("gpt-5.6-luna", {})])
    screened = pd.DataFrame({
        "RecordID": ["1"], "Title": ["Trial"], "Abstract": ["Abstract"],
        "ai_decision": ["include"], "ai_confidence": ["high"], "ai_input_truncated": [False],
    })
    screened.to_csv(path / "ai_screening_full_results.csv", index=False)
    m = load_manifest(path)
    m["files"]["ai_screening_full_results"] = "ai_screening_full_results.csv"
    save_manifest(path, m)
    key = screening_record_key(screened.iloc[0], 0)
    uploaded = client.post(
        f"/projects/{pid}/full-text/{key}/upload",
        data={
            "return_to": "screening", "record": key,
            "full_text_pdf": (BytesIO(b"%PDF-1.4\nsynthetic trial\n%%EOF"), "trial.pdf"),
        },
        content_type="multipart/form-data",
    )
    assert uploaded.status_code == 302
    fulltext = f"/projects/{pid}/screening"
    extraction = f"/projects/{pid}/extraction"
    assert b'value="gpt-6.2-sol"' in client.get(fulltext + "?stage=full_text").data
    assert b'value="gpt-6.2-sol"' in client.get(extraction).data

    assert client.post(fulltext, data={
        "action": "full_text_ai_screen", "stage": "full_text", "model": "gpt-6.1-terra",
    }, follow_redirects=True).data.count(b"not available in this catalog") == 1
    assert client.post(extraction, data={"model": "gpt-6.1-terra"}).status_code == 400
    assert not (path / "tasks").exists()

    observed = []
    from ml_review_app.blueprints import screening, extraction as extraction_bp

    def fake_fulltext(source, _criteria, output, *, model, resume, **_kwargs):
        observed.append(("full text", model, resume))
        frame = pd.read_csv(source)
        frame["full_text_ai_decision"] = "include"
        frame["full_text_ai_confidence"] = "high"
        frame["full_text_ai_model"] = model
        frame.to_csv(output, index=False)
        return frame, 1

    def fake_extract(_source, _criteria, output, *, model, resume, **_kwargs):
        observed.append(("extraction", model, resume))
        frame = screened.copy()
        frame["extraction_confidence"] = "high"
        frame["data_completeness"] = "partial"
        frame.to_csv(output, index=False)
        return frame, 1

    monkeypatch.setattr(screening, "screen_full_text_csv", fake_fulltext)
    monkeypatch.setattr(extraction_bp, "extract_csv", fake_extract)
    monkeypatch.setattr(extraction_bp, "write_extraction_exports", lambda *_: {})
    assert client.post(fulltext, data={
        "action": "full_text_ai_screen", "stage": "full_text", "model": "gpt-6.2-sol", "resume": "on",
    }).status_code == 302
    assert client.post(extraction, data={"model": "gpt-6.2-sol", "resume": "on"}).status_code == 302
    assert observed == [("full text", "gpt-6.2-sol", True), ("extraction", "gpt-6.2-sol", True)]
    assert len(calls) == 1
