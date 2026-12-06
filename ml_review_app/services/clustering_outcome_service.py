"""Link saved review outcomes to a display-only clustering view."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OUTCOME_OPTIONS = {
    "all": "All records",
    "include": "Included only",
    "uncertain": "Maybe",
    "exclude": "Excluded",
    "unscreened": "No linked outcome",
}
_DECISIONS = {"include", "uncertain", "exclude"}
_SOURCES = (
    ("full_text_screening_results", "final_decision", "Staged screening outcomes"),
    ("human_screening_reviewed_results", "final_decision", "Reviewed title/abstract outcomes"),
    ("ai_screening_full_results", "ai_decision", "AI title/abstract outcomes"),
)
_IDS = ("PointID", "RecordID")


def _id_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series("", index=frame.index, dtype=object)
    return frame[column].fillna("").astype(str).str.strip()


def _unique_identity_matches(plot: pd.DataFrame, results: pd.DataFrame, column: str) -> pd.Series:
    """Map only one-to-one exact nonblank identities to a screening row."""
    left = _id_series(plot, column)
    right = _id_series(results, column)
    unique = right.ne("") & ~right.duplicated(keep=False)
    right_rows = pd.Series(results.index[unique], index=right[unique], dtype="Int64")
    return left.where(left.ne("") & ~left.duplicated(keep=False)).map(right_rows).astype("Int64")


def read_outcomes(
    project_path: Path, manifest: dict, points: pd.DataFrame,
) -> tuple[pd.Series, str]:
    source_label = "No screening results available"
    empty = pd.Series("unscreened", index=points.index, dtype=object)
    files = manifest.get("files", {})
    for name, column, label in _SOURCES:
        filename = files.get(name)
        if not isinstance(filename, str) or not filename or Path(filename).is_absolute():
            continue
        path = (project_path / filename).resolve()
        if not path.is_relative_to(project_path.resolve()) or not path.is_file():
            continue
        try:
            results = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=lambda c: c in (*_IDS, column))
        except (OSError, ValueError):
            continue
        if column not in results or not set(_IDS).intersection(results.columns, points.columns):
            continue
        source_label = label
        point_match = _unique_identity_matches(points, results, "PointID")
        record_match = _unique_identity_matches(points, results, "RecordID")
        plot_record = _id_series(points, "RecordID")
        point_record = point_match.map(_id_series(results, "RecordID")).fillna("")
        conflict = point_match.notna() & plot_record.ne("") & point_record.ne("") & plot_record.ne(point_record)
        matched = point_match.combine_first(record_match).mask(conflict)
        # The matched stage is authoritative; a blank result is not an earlier-stage inclusion.
        decision = matched.map(results[column].str.strip().str.lower())
        return decision.where(decision.isin(_DECISIONS), "unscreened"), source_label
    return empty, source_label
