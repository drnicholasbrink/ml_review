"""Account model discovery for the app's structured Responses workflows."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, datetime, timezone

from openai import OpenAI, OpenAIError

from .credential_service import resolve_api_key

# models.list reports account visibility, not support for Responses, Structured
# Outputs, image/PDF input or the low reasoning effort used by these workflows.
# Maintain this allowlist against the official model pages before adding an ID.
# Exact aliases deliberately omit specialist variants and unverified snapshots.
LEGACY_MODELS = ("gpt-5.6-luna", "gpt-5.6-terra", "gpt-5.6-sol")
DOCUMENTED_MODELS = LEGACY_MODELS + (
    "gpt-6-luna", "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6-astra",
    "gpt-6.2-sol", "gpt-6.2-astra",
)
_OPENAI_BASE = "https://api.openai.com/v1"
_CACHE_KEY = secrets.token_bytes(32)
_CACHE_LOCK = threading.Lock()
_CACHE_LIMIT = 16
_CATALOG_TTL = 120
_FAILURE_TTL = 15


@dataclass(frozen=True)
class ModelCatalog:
    models: tuple[str, ...]
    source: str

    @property
    def manual_only(self) -> tuple[str, ...]:
        """Known fallback options not available to the configured account."""
        return tuple(model for model in LEGACY_MODELS if model not in self.models)


_CACHE: OrderedDict[bytes, tuple[float, ModelCatalog]] = OrderedDict()


def configured_catalog() -> ModelCatalog:
    """Discover only with the configured credential, never a request-form key."""

    try:
        api_key, _ = resolve_api_key(None, "OPENAI_API_KEY", required=False)
    except (ImportError, OSError, ValueError):
        return ModelCatalog(LEGACY_MODELS, "unavailable")
    return account_catalog(api_key)


def _retired(model: object) -> bool:
    raw = getattr(model, "shutdown_date", None)
    if not isinstance(raw, str):
        return False
    now = datetime.now(timezone.utc)
    try:
        if len(raw) == 10:
            return date.fromisoformat(raw) <= now.date()
        point = datetime.fromisoformat(raw)
        return (point if point.tzinfo else point.replace(tzinfo=timezone.utc)) <= now
    except ValueError:
        return False


def account_catalog(api_key: str) -> ModelCatalog:
    if not api_key:
        return ModelCatalog(LEGACY_MODELS, "not_configured")
    if os.environ.get("OPENAI_BASE_URL", _OPENAI_BASE).rstrip("/") != _OPENAI_BASE:
        # Do not inspect credentials or claim catalog compatibility on a proxy.
        return ModelCatalog(LEGACY_MODELS, "unavailable")
    organization = os.environ.get("OPENAI_ORG_ID", "")
    project = os.environ.get("OPENAI_PROJECT_ID", "")
    fingerprint = hmac.new(
        _CACHE_KEY, "\0".join((api_key, organization, project, os.environ.get("OPENAI_CUSTOM_HEADERS", ""))).encode(),
        hashlib.sha256,
    ).digest()
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _CACHE.get(fingerprint)
        if entry and entry[0] > now:
            _CACHE.move_to_end(fingerprint)
            return entry[1]

    try:
        with OpenAI(
            api_key=api_key, base_url=_OPENAI_BASE, organization=organization or None,
            project=project or None, timeout=4.0, max_retries=0,
        ) as client:
            listing = client.models.list()
        eligible = {
            model.id for model in listing.data
            if model.id in DOCUMENTED_MODELS and not _retired(model)
        }
        catalog = ModelCatalog(tuple(model for model in DOCUMENTED_MODELS if model in eligible), "account")
        ttl = _CATALOG_TTL
    except (OpenAIError, OSError, TypeError, ValueError, AttributeError):
        # Never surface or log SDK errors which may contain request metadata.
        catalog = ModelCatalog(LEGACY_MODELS, "unavailable")
        ttl = _FAILURE_TTL

    with _CACHE_LOCK:
        _CACHE[fingerprint] = (time.monotonic() + ttl, catalog)
        _CACHE.move_to_end(fingerprint)
        while len(_CACHE) > _CACHE_LIMIT:
            _CACHE.popitem(last=False)
    return catalog


def require_review_model(model: str, api_key: str, key_source: str, label: str) -> None:
    """Enforce the same allowlist at job submission, not just in the picker."""

    if model not in DOCUMENTED_MODELS:
        raise ValueError(f"Choose a supported OpenAI {label} model")
    if key_source == "entered for this request":
        if model not in LEGACY_MODELS:
            raise ValueError("Use the configured OpenAI key for account-listed models, or choose a fallback model")
        return
    if model not in account_catalog(api_key).models:
        raise ValueError(f"The chosen OpenAI {label} model is not available in this catalog; refresh and choose again")
