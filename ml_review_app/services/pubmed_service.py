"""PubMed E-utilities helpers extracted for Flask use."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import Callable

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
CANONICAL_COLUMNS = ["RecordID", "PMID", "Title", "Abstract", "Authors", "Date", "Journal", "DOI"]


class PubMedResponseError(RuntimeError):
    """Raised when E-utilities responds successfully with an unusable payload."""


class PubMedSearchRejected(PubMedResponseError):
    """A sanitized ESearch rejection, distinct from an empty result or network failure."""


def _session(*, allowed_methods: frozenset[str] = frozenset({"GET"})) -> requests.Session:
    """Build a retrying E-utilities session for transient failures and rate limits."""

    retry = Retry(
        total=4,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=allowed_methods,
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _base_params() -> dict[str, str]:
    params = {"tool": "ml_review"}
    if os.environ.get("NCBI_EMAIL", "").strip():
        params["email"] = os.environ["NCBI_EMAIL"].strip()
    return params


def _esearch(params: Mapping[str, str | int]) -> dict:
    """Send intact ESearch form data, not a potentially oversized URL.

    NCBI recommends POST for long ESearch terms. Our count and ID requests do
    not use the History server, so only these read-only POSTs are retried.
    """
    # https://www.ncbi.nlm.nih.gov/books/NBK25499/#chapter4.ESearch
    with _session(allowed_methods=frozenset({"POST"})) as session:
        response = session.post(f"{BASE_URL}/esearch.fcgi", data=params, timeout=60, allow_redirects=False)
        if 300 <= response.status_code < 400:
            raise PubMedResponseError("PubMed returned an unexpected redirect")
        if response.status_code in (413, 414):
            raise PubMedSearchRejected(
                "PubMed rejected the request as too large. If the same query runs outside ML Review, "
                "export and import its citations as CSV rather than deleting search terms to fit."
            )
        if response.status_code in (400, 422):
            raise PubMedSearchRejected("PubMed rejected the search request. Check the saved query and API key.")
        response.raise_for_status()
        try:
            payload = response.json()
        except (TypeError, ValueError):
            # Do not retain an exception chain that can contain a remote echo
            # of the submitted query or credential.
            raise PubMedResponseError("PubMed returned an unexpected search response") from None
    if not isinstance(payload, dict):
        raise PubMedResponseError("PubMed returned an unexpected search response")
    result = payload.get("esearchresult")
    if payload.get("error") or payload.get("ERROR") or (
        isinstance(result, dict) and (result.get("error") or result.get("ERROR"))
    ):
        raise PubMedSearchRejected("PubMed rejected the search request. Check the saved query and API key.")
    if not isinstance(result, dict):
        raise PubMedResponseError("PubMed returned an unexpected search response")
    return result


def count_pubmed(query: str, api_key: str = "", mindate: str | None = None, maxdate: str | None = None) -> int:
    """Return PubMed result count for a query and optional publication date range."""

    params = {**_base_params(), "db": "pubmed", "term": query, "rettype": "count", "retmode": "json"}
    if api_key:
        params["api_key"] = api_key
    if mindate and maxdate:
        params.update({"datetype": "pdat", "mindate": mindate, "maxdate": maxdate})
    value = _esearch(params).get("count")
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 20:
        return int(value)
    raise PubMedResponseError("PubMed returned an unexpected count response")


def search_pubmed_ids(query: str, api_key: str = "", retmax: int = 500, mindate: str | None = None, maxdate: str | None = None) -> list[str]:
    """Return PubMed IDs for a query."""

    params = {**_base_params(), "db": "pubmed", "term": query, "retmode": "json", "retmax": retmax}
    if api_key:
        params["api_key"] = api_key
    if mindate and maxdate:
        params.update({"datetype": "pdat", "mindate": mindate, "maxdate": maxdate})
    ids = _esearch(params).get("idlist")
    if not isinstance(ids, list) or not all(
        (type(item) is int and item > 0)
        or (isinstance(item, str) and item.isascii() and item.isdecimal() and item.strip("0"))
        for item in ids
    ):
        raise PubMedResponseError("PubMed returned an unexpected list of identifiers")
    return [str(item) for item in ids]


def fetch_pubmed_xml(pmids: list[str], api_key: str = "") -> str:
    """Fetch PubMed XML for a list of PMIDs."""

    if not pmids:
        return "<PubmedArticleSet />"
    params = {**_base_params(), "db": "pubmed", "id": ",".join(pmids), "retmode": "xml"}
    if api_key:
        params["api_key"] = api_key
    response = _session().get(f"{BASE_URL}/efetch.fcgi", params=params, timeout=120)
    response.raise_for_status()
    return response.text


def parse_pubmed_xml(xml_text: str) -> pd.DataFrame:
    """Parse PubMed XML into canonical review columns."""

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise PubMedResponseError("PubMed returned malformed record XML") from exc
    records = []
    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext(".//PMID") or ""
        title = "".join(article.find(".//ArticleTitle").itertext()).strip() if article.find(".//ArticleTitle") is not None else ""
        abstract_parts = ["".join(node.itertext()).strip() for node in article.findall(".//AbstractText")]
        journal = article.findtext(".//Journal/Title") or ""
        year = article.findtext(".//PubDate/Year") or article.findtext(".//PubDate/MedlineDate") or ""
        authors = []
        for author in article.findall(".//Author"):
            last = author.findtext("LastName") or ""
            fore = author.findtext("ForeName") or ""
            collective = author.findtext("CollectiveName") or ""
            name = collective or " ".join(part for part in [fore, last] if part)
            if name:
                authors.append(name)
        doi = ""
        for article_id in article.findall(".//ArticleId"):
            if article_id.attrib.get("IdType") == "doi":
                doi = article_id.text or ""
                break
        records.append({"RecordID": pmid, "PMID": pmid, "Title": title, "Abstract": " ".join(abstract_parts), "Authors": "; ".join(authors), "Date": year, "Journal": journal, "DOI": doi})
    return pd.DataFrame(records, columns=CANONICAL_COLUMNS)


def fetch_pubmed_records(
    query: str,
    output_csv: Path,
    api_key: str = "",
    retmax: int = 500,
    mindate: str | None = None,
    maxdate: str | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> pd.DataFrame:
    """Search and fetch PubMed records into a CSV."""

    pmids = search_pubmed_ids(query, api_key=api_key, retmax=retmax, mindate=mindate, maxdate=maxdate)
    if progress_callback:
        progress_callback(0, len(pmids), f"Found {len(pmids)} PubMed records")
    frames = []
    for start in range(0, len(pmids), 200):
        xml_text = fetch_pubmed_xml(pmids[start : start + 200], api_key=api_key)
        frames.append(parse_pubmed_xml(xml_text))
        progress = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=CANONICAL_COLUMNS)
        progress.to_csv(output_csv, index=False)
        if progress_callback:
            progress_callback(len(progress), len(pmids), f"Fetched {len(progress)} of {len(pmids)} records")
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=CANONICAL_COLUMNS)
    result.to_csv(output_csv, index=False)
    if progress_callback:
        progress_callback(len(result), len(pmids), "PubMed CSV saved")
    return result
