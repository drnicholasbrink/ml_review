"""Regression coverage for the native Setup -> PubMed count/fetch workflow."""

import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from requests import Response
from requests.adapters import HTTPAdapter

from ml_review_app import create_app
from ml_review_app.config import TestConfig
from ml_review_app.services import pubmed_service


def long_query(repetitions: int) -> str:
    terms = '("heat stress"[tiab] OR chaleur[tiab] OR β[tiab] OR "A&B + C%"[tiab])'
    return "(" + " OR\n".join([terms] * repetitions) + ')\nNOT ("protocol"[tiab])'


def fixture_response(request, status, *, payload=None, text=None):
    response = Response()
    response.status_code = status
    response.url = request.url
    response.request = request
    response._content = (json.dumps(payload) if text is None else text).encode()
    if payload is not None:
        response.headers["Content-Type"] = "application/json"
    return response


@pytest.fixture
def review(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("PUBMED_API_KEY", raising=False)
    cfg = type("PubmedTransportTest", (TestConfig,), {"RUNTIME_DIR": tmp_path / "runtime"})
    app = create_app(cfg)
    client = app.test_client()
    created = client.post("/projects", data={"name": "PubMed transport fixture"})
    assert created.status_code == 302
    setup = created.headers["Location"]
    project_id = setup.split("/")[2]
    return client, setup, f"/projects/{project_id}/pubmed", cfg.RUNTIME_DIR / "projects" / project_id


def test_count_preserves_long_saved_boolean_and_date_filters_in_body(review, monkeypatch):
    client, setup, pubmed, directory = review
    query = long_query(165)
    assert 10_000 < len(query) < 50_000
    setup_view = client.get(setup)
    saved = client.post(setup, data={"search_strategy": query, "inclusion_criteria": "Include synthetic trials."})
    assert saved.status_code == 302
    assert saved.headers["Location"].endswith(pubmed)
    assert b'maxlength="50000"' in setup_view.data
    assert (directory / "search_strategy.txt").read_text() == query

    calls = []
    monkeypatch.setenv("NCBI_EMAIL", "fixture@example.invalid")

    def send(self, request, **kwargs):
        calls.append(request)
        url = urlsplit(request.url)
        assert (url.scheme, url.hostname, url.path, url.query) == (
            "https", "eutils.ncbi.nlm.nih.gov", "/entrez/eutils/esearch.fcgi", "",
        )
        assert request.method == "POST"
        assert request.headers["Content-Type"] == "application/x-www-form-urlencoded"
        assert kwargs["timeout"] == 60
        assert parse_qs(request.body) == {
            "tool": ["ml_review"], "email": ["fixture@example.invalid"], "db": ["pubmed"],
            "term": [query], "rettype": ["count"], "retmode": ["json"], "api_key": ["fixture-key"],
            "datetype": ["pdat"], "mindate": ["2000/01/01"], "maxdate": ["2002/12/31"],
        }
        assert self.max_retries.allowed_methods == frozenset({"POST"})
        assert self.max_retries.is_retry("POST", 429, True)
        return fixture_response(request, 200, payload={"esearchresult": {"count": "12345"}})

    monkeypatch.setattr(HTTPAdapter, "send", send)
    counted = client.post(pubmed, data={
        "action": "count", "retmax": "50", "pubmed_api_key": "fixture-key",
        "mindate": "2000/01/01", "maxdate": "2002/12/31",
    })
    assert counted.status_code == 200
    assert b"Count: 12345" in counted.data
    assert b"fixture-key" not in counted.data
    assert len(calls) == 1


def test_shorter_fetch_still_posts_intact_esearch_then_retrieves_fixture_records(review, monkeypatch):
    client, setup, pubmed, directory = review
    query = long_query(31)
    assert client.post(setup, data={"search_strategy": query, "inclusion_criteria": "Include trials."}).status_code == 302
    calls = []

    def send(self, request, **kwargs):
        url = urlsplit(request.url)
        assert url.hostname == "eutils.ncbi.nlm.nih.gov"
        calls.append(request.method)
        if url.path.endswith("/esearch.fcgi"):
            assert request.method == "POST" and not url.query
            assert parse_qs(request.body) == {
                "tool": ["ml_review"], "db": ["pubmed"], "term": [query], "retmode": ["json"], "retmax": ["20"],
            }
            return fixture_response(request, 200, payload={"esearchresult": {"idlist": ["99"]}})
        assert url.path.endswith("/efetch.fcgi")
        assert request.method == "GET"
        assert parse_qs(url.query)["id"] == ["99"]
        return fixture_response(
            request, 200,
            text="<PubmedArticleSet><PubmedArticle><PMID>99</PMID><ArticleTitle>Mock title</ArticleTitle></PubmedArticle></PubmedArticleSet>",
        )

    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    monkeypatch.setattr(HTTPAdapter, "send", send)
    task = client.post(pubmed, data={"action": "fetch", "retmax": "20"})
    assert task.status_code == 302
    assert b"Completed successfully" in client.get(task.headers["Location"]).data
    assert calls == ["POST", "GET"]
    assert "99,99,Mock title" in (directory / "pubmed_results_complete.csv").read_text()


@pytest.mark.parametrize(
    ("status", "payload", "message"),
    [(413, None, b"request as too large"), (414, None, b"request as too large"),
     (200, {"esearchresult": {"ERROR": "DO-NOT-SHOW-UPSTREAM"}}, b"rejected the search request")],
)
def test_pubmed_rejections_are_not_reported_as_connectivity_or_zero(review, monkeypatch, status, payload, message):
    client, setup, pubmed, _ = review
    assert client.post(setup, data={"search_strategy": long_query(31), "inclusion_criteria": "Include trials."}).status_code == 302
    monkeypatch.setattr(
        HTTPAdapter, "send",
        lambda _self, request, **_kw: fixture_response(request, status, payload=payload),
    )
    result = client.post(pubmed, data={"action": "count", "pubmed_api_key": "fixture-key"})
    assert result.status_code == 422
    assert message in result.data
    assert b"DO-NOT-SHOW-UPSTREAM" not in result.data
    assert b"fixture-key" not in result.data
    assert b"Count: 0" not in result.data


@pytest.mark.parametrize("ids", [None, "not-a-list", [0], ["error"]])
def test_malformed_ids_are_not_mistaken_for_no_hits(monkeypatch, ids):
    monkeypatch.setattr(
        HTTPAdapter, "send",
        lambda _self, request, **_kw: fixture_response(request, 200, payload={"esearchresult": {"idlist": ids}}),
    )
    with pytest.raises(pubmed_service.PubMedResponseError, match="unexpected list"):
        pubmed_service.search_pubmed_ids("test")


def test_empty_ids_is_a_valid_esearch_result(monkeypatch):
    monkeypatch.setattr(
        HTTPAdapter, "send",
        lambda _self, request, **_kw: fixture_response(request, 200, payload={"esearchresult": {"idlist": []}}),
    )
    assert pubmed_service.search_pubmed_ids("test") == []


def test_retrieval_cap_is_independent_of_setup_query_length(review):
    client, setup, pubmed, _ = review
    assert client.post(setup, data={"search_strategy": long_query(165), "inclusion_criteria": "Include trials."}).status_code == 302
    result = client.post(pubmed, data={"action": "fetch", "retmax": "10001"})
    assert result.status_code == 400
    assert b"Maximum records must be between 1 and 10000" in result.data
