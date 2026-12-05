"""Read-only record provenance through one saved clustering branch."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

from .clustering_service import load_clustering_state
from .project_service import load_manifest

_COLUMNS = {"RecordID", "DOI", "Title", "Cluster"}
_QUERY_LIMIT = 350


def _artifact(project: Path, relative: Any) -> Path | None:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        return None
    path = (project / relative).resolve()
    if not path.is_relative_to(project.resolve()) or not path.is_file():
        return None
    return path


def _records(project: Path, relative: Any) -> dict[str, list[dict[str, str]]] | None:
    path = _artifact(project, relative)
    if path is None:
        return None
    # Do not materialize the large embedding/abstract columns.
    frame = pd.read_csv(path, usecols=lambda col: col in _COLUMNS, dtype=str, keep_default_na=False)
    if "RecordID" not in frame:
        return None
    result = {}
    for row in frame.to_dict(orient="records"):
        record_id = row["RecordID"]
        if record_id:
            result.setdefault(record_id, []).append(row)
    return result


def _text(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


def _doi(value: str) -> str:
    value = value.strip().casefold()
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value)


def _rank(row: dict[str, str], identifier: str, doi: str, terms: str) -> int | None:
    if row["RecordID"].casefold() == identifier:
        return 0
    if row.get("DOI") and _doi(row["DOI"]) == doi:
        return 1
    title = _text(row.get("Title", ""))
    if terms and title == terms:
        return 2
    if len(terms) >= 3 and f" {terms} " in f" {title} ":
        return 3
    return None


def _lineage(state: dict[str, Any]) -> list[dict[str, Any]]:
    by_id = {run["run_id"]: run for run in state["runs"]}
    next_id = state.get("active_run_id")
    ancestry, seen = [], set()
    while next_id:
        run = by_id.get(next_id)
        if run is None or next_id in seen:
            raise ValueError("Saved clustering ancestry is incomplete or cyclic")
        ancestry.append(run)
        seen.add(next_id)
        next_id = run.get("parent_run_id")
    return ancestry[::-1]


def _cluster(row: dict[str, str]) -> int | None:
    raw = row.get("Cluster", "")
    try:
        return int(raw)
    except ValueError:
        return None


def _parent_choices(run: dict[str, Any] | None) -> list[int] | None:
    values = run.get("selected_parent_clusters") if run is not None else None
    if isinstance(values, list) and all(type(value) is int for value in values):
        return values
    return None


def trace_cluster_records(project_path: Path, query: str, *, limit: int = 12) -> dict[str, Any]:
    """Find a citation and explain where it went, without mutating saved runs.

    A drop is documented only if a child is missing the record and its saved
    parent-cluster selection explicitly omits that record's parent cluster.
    This is not an eligibility or human screening decision.
    """
    query = query.strip()
    if not query or len(query) > _QUERY_LIMIT:
        raise ValueError(f"Enter a record ID, DOI or title up to {_QUERY_LIMIT} characters")
    if not 1 <= limit <= 50:
        raise ValueError("Trace result limit must be between 1 and 50")

    state = load_clustering_state(project_path)
    ancestry = _lineage(state)
    active_run_id = state.get("active_run_id")
    manifest = load_manifest(project_path)
    files = manifest.get("files", {})
    # Prefer each record's oldest branch metadata. Also search the deduped
    # source so 'not in clustering' is distinct from 'not found'.
    sources = [run.get("output_file") for run in ancestry]
    corpus_source = files.get("deduplicated_records") or files.get("normalized_records")
    if corpus_source:
        sources.append(corpus_source)
    if not sources and files.get("embeddings"):
        sources.append(files["embeddings"])
    snapshots = {src: _records(project_path, src) for src in dict.fromkeys(sources)}

    candidates: dict[str, tuple[int, dict[str, str]]] = {}
    ambiguous: set[str] = set()
    identifier, doi, terms = query.casefold(), _doi(query), _text(query)
    for snapshot in snapshots.values():
        if snapshot is None:
            continue
        for record_id, rows in snapshot.items():
            if len(rows) > 1:
                ambiguous.add(record_id)
            for row in rows:
                if (rank := _rank(row, identifier, doi, terms)) is not None:
                    prior = candidates.get(record_id)
                    if prior is None or rank < prior[0]:
                        candidates[record_id] = rank, row

    selection = None
    if active_run_id and manifest.get("selection_clustering_run") == active_run_id:
        selection = _records(project_path, files.get("selected_records"))

    matches = []
    for _, row in sorted(candidates.values(), key=lambda pair: (pair[0], pair[1]["RecordID"]))[:limit]:
        record_id = row["RecordID"]
        if record_id in ambiguous or (selection is not None and len(selection.get(record_id, [])) > 1):
            matches.append({
                "record_id": record_id, "doi": row.get("DOI", ""), "title": row.get("Title", ""),
                "status": "identity_ambiguous", "steps": [], "selected_for_screening": None,
            })
            continue
        steps = []
        present_at_active = None
        documented_drop = False
        for index, run in enumerate(ancestry):
            run_records = snapshots[run.get("output_file")]
            this_rows = run_records.get(record_id) if run_records is not None else None
            final = index == len(ancestry) - 1
            if final and run_records is not None:
                present_at_active = this_rows is not None
            if this_rows is None:
                continue

            cluster = _cluster(this_rows[0])
            child = None if final else ancestry[index + 1]
            chosen = _parent_choices(child)
            child_records = None if final else snapshots[child.get("output_file")]
            if final:
                status = "active"
            elif child_records is None:
                status = "selection_unknown"
            elif record_id in child_records:
                status = "retained_by_child"
            elif chosen and cluster is not None and cluster not in chosen:
                status = "dropped_at_parent_selection"
                documented_drop = True
            else:
                status = "missing_from_child"
            steps.append({
                "run_id": run["run_id"],
                "cluster": cluster,
                "status": status,
                "next_run_id": child["run_id"] if child else None,
                "selected_parent_clusters": chosen,
            })

        selected = None
        if present_at_active is True:
            if selection is not None:
                selected = record_id in selection
                status = "selected_for_screening" if selected else "not_selected_for_screening"
            else:
                status = "no_screening_selection"
        elif present_at_active is False and documented_drop:
            status = "dropped_at_parent_selection"
        elif steps:
            status = "absent_from_active_run"
        else:
            status = "not_in_clustering"

        matches.append({
            "record_id": record_id,
            "doi": row.get("DOI", ""),
            "title": row.get("Title", ""),
            "status": status,
            "steps": steps,
            "selected_for_screening": selected,
        })

    return {
        "query": query,
        "active_run_id": active_run_id,
        "matches": matches,
        "truncated": len(candidates) > limit,
    }
