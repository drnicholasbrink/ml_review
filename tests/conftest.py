"""Catalog discovery never uses a live connection in tests."""

import pytest
from openai import OpenAIError

from ml_review_app.services import model_catalog_service


@pytest.fixture(autouse=True)
def offline_model_catalog(monkeypatch):
    def offline(*args, **kwargs):
        raise OpenAIError("Live model discovery is disabled in tests")

    monkeypatch.setattr(model_catalog_service, "OpenAI", offline)
    model_catalog_service._CACHE.clear()
    yield
    model_catalog_service._CACHE.clear()
