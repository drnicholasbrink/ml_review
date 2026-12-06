from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ml_review_app.services.cluster_summary_service import (
    Description,
    get_cached_cluster_summary,
    summarize_cluster_evidence,
)


def evidence():
    return {
        "cluster": 2, "size": 105, "terms": ["heat mortality", "drought"],
        "groups": [
            {"id": "1", "size": 100, "examples": [{"record_id": "r1", "title": "Heat", "excerpt": "Heat deaths"}]},
            {"id": "2", "size": 5, "examples": [{"record_id": "r2", "title": "Drought", "excerpt": "Drought evidence"}]},
        ],
        "coverage": {"examples": 2}, "source_fingerprint": "a",
    }


def fake_api(*, bad_reference=False, skip_group=False):
    themes = [{"group_id": "1", "description": "Heat", "record_ids": ["r1"]}]
    if not skip_group:
        themes.append({"group_id": "2", "description": "Drought", "record_ids": ["r1" if bad_reference else "r2"]})
    parsed = Description(summary="Two themes", themes=themes, limitations="Two examples")
    client = Mock()
    client.responses.parse.return_value = SimpleNamespace(status="completed", output_parsed=parsed)
    return client


def test_summary_opt_in_cache_and_fingerprint(tmp_path):
    client = fake_api()
    e = evidence()
    assert get_cached_cluster_summary(tmp_path, "run_001", e) is None
    assert not list(tmp_path.iterdir())
    first = summarize_cluster_evidence(tmp_path, "run_001", e, client=client)
    assert not first["cached"]
    reused = summarize_cluster_evidence(tmp_path, "run_001", e)
    assert reused["cached"] and reused["themes"] == first["themes"]
    assert client.responses.parse.call_count == 1
    assert client.responses.parse.call_args.kwargs["store"] is False
    assert "source_fingerprint" not in client.responses.parse.call_args.kwargs["input"]
    assert get_cached_cluster_summary(tmp_path, "run_002", e) is None
    e["source_fingerprint"] = "b"
    assert get_cached_cluster_summary(tmp_path, "run_001", e) is None
    assert not (tmp_path / "manifest.json").exists()


@pytest.mark.parametrize("case", ["foreign_reference", "missing_minority"])
def test_invalid_output_is_not_cached(tmp_path, case):
    client = fake_api(bad_reference=case == "foreign_reference", skip_group=case == "missing_minority")
    with pytest.raises(ValueError, match="unsupported paper|skipped a group"):
        summarize_cluster_evidence(tmp_path, "run_001", evidence(), client=client)
    assert not list(tmp_path.rglob("*.json"))


def test_rejects_long_input_before_call(tmp_path):
    e = evidence()
    e["groups"][0]["examples"][0]["excerpt"] = "é" * 9000
    client = fake_api()
    with pytest.raises(ValueError, match="input budget"):
        summarize_cluster_evidence(tmp_path, "run_001", e, client=client)
    client.responses.parse.assert_not_called()
