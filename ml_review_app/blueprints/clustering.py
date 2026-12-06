"""Reproducible clustering exploration routes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from flask import Blueprint, abort, current_app, flash, jsonify, redirect, render_template, request, url_for
from openai import OpenAIError

from ..services.cluster_evidence_service import build_cluster_evidence
from ..services.cluster_theme_service import build_cluster_theme_evidence
from ..services.cluster_summary_service import (
    DEFAULT_MODEL,
    INPUT_MAX_BYTES,
    OUTPUT_MAX_TOKENS,
    get_cached_cluster_summary,
    summarize_cluster_evidence,
)
from ..services.clustering_outcome_service import OUTCOME_OPTIONS, read_outcomes
from ..services.clustering_trace_service import trace_cluster_records
from ..services.credential_service import credential_available, resolve_api_key
from ..services.clustering_service import (
    activate_run,
    analyze_clustering_source,
    analyze_subclustering,
    build_cluster_search,
    finalize_clustering_draft,
    get_run,
    load_clustering_state,
)
from ..services.project_service import invalidate_outputs, load_manifest, project_dir, save_manifest
from ..services.validation_service import parse_bounded_int, validate_text

bp = Blueprint("clustering", __name__, url_prefix="/projects/<project_id>/clustering")


def _parse_perplexity(raw_value: str | None) -> float | None:
    if raw_value is None or not raw_value.strip():
        return None
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError("Perplexity must be a number") from exc
    if not 0 < value <= 1000:
        raise ValueError("Perplexity must be greater than 0 and no more than 1,000")
    return value


def _activate_in_manifest(path, manifest, run, *, invalidate: bool) -> None:
    if invalidate:
        invalidate_outputs(manifest, "clustering")
    manifest.setdefault("files", {})["labeled_clusters"] = run["output_file"]
    manifest["files"]["clustering_state"] = "clustering_state.json"
    manifest["active_clustering_run"] = run["run_id"]
    manifest["elbow_scores"] = run["elbow_scores"]
    manifest["cluster_rows"] = run["row_count"]
    manifest["cluster_count"] = run["n_clusters"]
    save_manifest(path, manifest)


_PLOT_COLUMNS = ["PointID", "TSNE_1", "TSNE_2", "Cluster", "Title", "RecordID"]
_SEARCH_COLUMNS = {*_PLOT_COLUMNS, "Abstract", "PMID", "DOI"}


def _requested_outcome():
    outcome = request.args.get("outcome", "all")
    if outcome not in OUTCOME_OPTIONS:
        raise ValueError("Choose a valid screening outcome")
    return outcome


def _plot_frame(output):
    frame = pd.read_csv(output, usecols=lambda c: c in _SEARCH_COLUMNS, dtype={"RecordID": str, "PointID": str, "PMID": str})
    # Restrict the view denominator to records that can actually be plotted.
    for axis in ("TSNE_1", "TSNE_2"):
        frame[axis] = pd.to_numeric(frame[axis], errors="coerce")
    return frame.loc[np.isfinite(frame["TSNE_1"]) & np.isfinite(frame["TSNE_2"]) & frame["PointID"].notna() & frame["Cluster"].notna()]


def _scoped_frame(path, manifest, output, outcome):
    all_points = _plot_frame(output).copy()
    all_points["Outcome"], label = read_outcomes(path, manifest, all_points)
    frame = all_points if outcome == "all" else all_points.loc[all_points["Outcome"].eq(outcome)]
    return all_points, frame, label


def _axis_extent(values):
    low, high = float(values.min()), float(values.max())
    padding = (high - low) * 0.05 if high > low else 1.0
    return [low - padding, high + padding]


def _view_data(path, manifest, outcome):
    state = load_clustering_state(path)
    active_run = get_run(state)
    rows = None
    stats = {
        "total": 0, "shown": 0, "color_min": 0, "color_max": 1,
        "x_range": None, "y_range": None, "source": "No screening results available",
    }
    cluster_summaries = []
    if active_run and (path / active_run["output_file"]).is_file():
        all_points, scope, label = _scoped_frame(path, manifest, path / active_run["output_file"], outcome)
        rows = scope[[*_PLOT_COLUMNS, "Outcome"]].fillna("").to_dict(orient="records")
        if not all_points.empty:
            smallest, largest = int(all_points["Cluster"].min()), int(all_points["Cluster"].max())
            stats.update(
                total=len(all_points), shown=len(scope), color_min=smallest, color_max=max(largest, smallest + 1),
                x_range=_axis_extent(all_points["TSNE_1"]), y_range=_axis_extent(all_points["TSNE_2"]),
                source=label,
            )
        cluster_summaries = [
            {"cluster": int(cluster), "size": int(size)}
            for cluster, size in scope.groupby("Cluster", sort=True).size().items()
        ]
    return state, active_run, state.get("draft"), rows, cluster_summaries, stats


@bp.route("", methods=["GET", "POST"])
def clustering(project_id: str):
    path = project_dir(current_app.config["RUNTIME_DIR"], project_id)
    manifest = load_manifest(path)
    error = None
    if request.method == "POST":
        try:
            random_state = parse_bounded_int(
                request.form.get("random_state"),
                "Random seed",
                minimum=0,
                maximum=2_147_483_647,
                default=current_app.config["DEFAULT_TSNE_RANDOM_STATE"],
            )
            perplexity = _parse_perplexity(request.form.get("perplexity"))
            embeddings_name = manifest.get("files", {}).get("embeddings")
            embeddings_path = path / embeddings_name if embeddings_name else None
            if not embeddings_path or not embeddings_path.exists():
                raise ValueError("Generate embeddings before running clustering")
            _df, _draft, _state = analyze_clustering_source(
                path,
                embeddings_path,
                random_state=random_state,
                perplexity=perplexity,
            )
        except ValueError as exc:
            error = str(exc)
    try:
        outcome = _requested_outcome()
    except ValueError as exc:
        outcome, error = "all", str(exc)
    state, active_run, draft, rows, cluster_summaries, map_stats = _view_data(path, manifest, outcome)
    status_code = 400 if error else 200
    return render_template(
        "clustering.html",
        manifest=manifest,
        state=state,
        active_run=active_run,
        draft=draft,
        scores=active_run["elbow_scores"] if active_run else None,
        rows=rows,
        cluster_summaries=cluster_summaries, outcome=outcome, outcome_options=OUTCOME_OPTIONS, map_stats=map_stats,
        error=error,
    ), status_code


@bp.get("/search")
def search(project_id: str):
    path = project_dir(current_app.config["RUNTIME_DIR"], project_id)
    active = get_run(load_clustering_state(path))
    if active is None:
        return jsonify({"error": "Run clustering before searching the cluster explorer"}), 404
    output_path = path / active["output_file"]
    if not output_path.exists():
        return jsonify({"error": "The active clustering run could not be found"}), 404
    try:
        outcome = _requested_outcome()
        _all_points, selected, _label = _scoped_frame(path, load_manifest(path), output_path, outcome)
        result = build_cluster_search(
            selected,
            run_id=active["run_id"],
            raw_keywords=request.args.get("keywords"),
            match_mode=request.args.get("mode", "any"),
            study_query=request.args.get("study"),
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({**result, "outcome": outcome} if "outcome" in request.args else result)


def _saved_run(project_id: str, run_id: str):
    path = project_dir(current_app.config["RUNTIME_DIR"], project_id)
    run = get_run(load_clustering_state(path), run_id)
    if run is None:
        abort(404)
    output = (path / run["output_file"]).resolve()
    if not output.is_relative_to(path.resolve()) or not output.is_file():
        abort(404)
    return path, run, output


@bp.get("/labels/<run_id>")
def cluster_labels(project_id: str, run_id: str):
    """Compute local title/abstract labels for an explicit immutable run."""
    path, _run, output = _saved_run(project_id, run_id)
    try:
        outcome = _requested_outcome()
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    _all_points, selected, _label = _scoped_frame(path, load_manifest(path), output, outcome)
    themes = build_cluster_theme_evidence(selected)
    labels = {cluster: [term["text"] for term in item["phrases"]] for cluster, item in themes.items()}
    return jsonify({"run_id": run_id, "outcome": outcome, "labels": labels, "themes": themes})


@bp.get("/trace")
def paper_trace(project_id: str):
    path = project_dir(current_app.config["RUNTIME_DIR"], project_id)
    query = request.args.get("q", "").strip()
    result = None
    error = None
    if query:
        try:
            result = trace_cluster_records(path, query)
        except ValueError as exc:
            error = str(exc)
    return render_template(
        "clustering_audit.html", audit_view="trace", project_id=project_id,
        query=query, trace_result=result, error=error,
    ), 400 if error else 200


@bp.route("/audit/<run_id>/<int:cluster>", methods=["GET", "POST"])
def cluster_audit(project_id: str, run_id: str, cluster: int):
    path, run, output = _saved_run(project_id, run_id)
    columns = {"Cluster", "RecordID", "Title", "Abstract", "Embedding"}
    frame = pd.read_csv(output, usecols=lambda c: c in columns, dtype={"RecordID": str})
    if cluster not in set(frame["Cluster"].dropna()):
        abort(404)
    evidence = build_cluster_evidence(frame, cluster)
    model = DEFAULT_MODEL
    summary = None
    error = None
    status = 200
    summary_blocked = False
    try:
        summary = get_cached_cluster_summary(path, run_id, evidence, model=model)
    except ValueError:
        error = "This evidence pack exceeds the model summary budget. The local evidence remains available."
        summary_blocked = True
        status = 422 if request.method == "POST" else 200
    if request.method == "POST" and summary is None and not summary_blocked:
        try:
            submitted = validate_text(
                request.form.get("openai_api_key"), "OpenAI API key",
                current_app.config["MAX_API_KEY_LENGTH"],
            )
            api_key, _key_source = resolve_api_key(submitted, "OPENAI_API_KEY", required=True)
        except ValueError as exc:
            error, status = str(exc), 400
        else:
            try:
                summarize_cluster_evidence(path, run_id, evidence, model=model, api_key=api_key)
                return redirect(url_for(
                    "clustering.cluster_audit", project_id=project_id, run_id=run_id, cluster=cluster,
                    outcome=request.args.get("outcome") if request.args.get("outcome") in OUTCOME_OPTIONS else "all",
                ), code=303)
            except (OpenAIError, OSError, ValueError):
                # Provider errors and invalid model output must not expose credentials or excerpts.
                error, status = "The model summary could not be saved. Local evidence is still available.", 502
    return render_template(
        "clustering_audit.html", audit_view="evidence", project_id=project_id,
        run=run, evidence=evidence, summary=summary, error=error, model=model,
        return_outcome=request.args.get("outcome") if request.args.get("outcome") in OUTCOME_OPTIONS else "all",
        summary_blocked=summary_blocked, input_max_bytes=INPUT_MAX_BYTES, output_max_tokens=OUTPUT_MAX_TOKENS,
        fallback_key=credential_available("OPENAI_API_KEY") if summary is None and not summary_blocked else False,
    ), status


@bp.post("/finalize")
def finalize(project_id: str):
    path = project_dir(current_app.config["RUNTIME_DIR"], project_id)
    manifest = load_manifest(path)
    try:
        n_clusters = parse_bounded_int(
            request.form.get("n_clusters"),
            "Cluster count",
            minimum=1,
            maximum=current_app.config["MAX_CLUSTER_COUNT"],
            default=3,
        )
        df, run, _state = finalize_clustering_draft(path, n_clusters=n_clusters)
        _activate_in_manifest(path, manifest, run, invalidate=True)
        manifest["cluster_rows"] = len(df)
        save_manifest(path, manifest)
        branch_type = "root run" if run["parent_run_id"] is None else f"branch from {run['parent_run_id']}"
        flash(f"Created {run['run_id']} as a {branch_type} with {run['n_clusters']} clusters.")
    except ValueError as exc:
        flash(str(exc))
    return redirect(url_for("clustering.clustering", project_id=project_id))


@bp.post("/subcluster")
def subcluster(project_id: str):
    path = project_dir(current_app.config["RUNTIME_DIR"], project_id)
    try:
        state = load_clustering_state(path)
        active = get_run(state)
        if active is None:
            raise ValueError("Run clustering before creating subclusters")
        selected = [int(value) for value in request.form.getlist("clusters")]
        random_state = parse_bounded_int(
            request.form.get("random_state"),
            "Random seed",
            minimum=0,
            maximum=2_147_483_647,
            default=current_app.config["DEFAULT_TSNE_RANDOM_STATE"],
        )
        df, draft, _state = analyze_subclustering(
            path,
            parent_run_id=active["run_id"],
            selected_clusters=selected,
            random_state=random_state,
            perplexity=_parse_perplexity(request.form.get("perplexity")),
        )
        flash(f"WCSS analysis is ready for a new branch from {draft['parent_run_id']} across {len(df)} records. Choose the cluster count next.")
    except ValueError as exc:
        flash(str(exc))
    return redirect(url_for("clustering.clustering", project_id=project_id))


@bp.post("/back")
def step_back(project_id: str):
    path = project_dir(current_app.config["RUNTIME_DIR"], project_id)
    manifest = load_manifest(path)
    state = load_clustering_state(path)
    active = get_run(state)
    if not active or not active.get("parent_run_id"):
        flash("The active run has no parent to step back to.")
        return redirect(url_for("clustering.clustering", project_id=project_id))
    run, _state = activate_run(path, active["parent_run_id"])
    _activate_in_manifest(path, manifest, run, invalidate=True)
    return redirect(url_for("clustering.clustering", project_id=project_id))


@bp.post("/activate/<run_id>")
def activate(project_id: str, run_id: str):
    path = project_dir(current_app.config["RUNTIME_DIR"], project_id)
    manifest = load_manifest(path)
    try:
        run, _state = activate_run(path, run_id)
        _activate_in_manifest(path, manifest, run, invalidate=True)
    except ValueError as exc:
        flash(str(exc))
    return redirect(url_for("clustering.clustering", project_id=project_id))


@bp.get("/points/<point_id>")
def point_details(project_id: str, point_id: str):
    path = project_dir(current_app.config["RUNTIME_DIR"], project_id)
    active = get_run(load_clustering_state(path))
    if active is None:
        return jsonify({"error": "No active clustering run"}), 404
    df = pd.read_csv(path / active["output_file"])
    matches = df[df["PointID"].astype(str) == point_id]
    if matches.empty:
        return jsonify({"error": "Point not found in the active run"}), 404
    row = matches.iloc[0]
    fields = ["PointID", "RecordID", "PMID", "Title", "Abstract", "Authors", "Date", "Journal", "DOI", "Cluster"]
    details = {}
    for key in fields:
        if key not in df.columns:
            continue
        value = row.get(key)
        if pd.isna(value):
            details[key] = None
        else:
            details[key] = value.item() if hasattr(value, "item") else value
    return jsonify(details)


@bp.post("/select")
def select_clusters(project_id: str):
    path = project_dir(current_app.config["RUNTIME_DIR"], project_id)
    manifest = load_manifest(path)
    active = get_run(load_clustering_state(path))
    if active is None or not (path / active["output_file"]).exists():
        flash("Run clustering before selecting clusters.")
        return redirect(url_for("clustering.clustering", project_id=project_id))
    raw_selected = request.form.getlist("clusters")
    if not raw_selected:
        flash("Select at least one cluster to continue to screening.")
        return redirect(url_for("clustering.clustering", project_id=project_id))
    df = pd.read_csv(path / active["output_file"])
    try:
        selected = {int(value) for value in raw_selected}
    except ValueError:
        flash("One or more selected clusters were invalid.")
        return redirect(url_for("clustering.clustering", project_id=project_id))
    available = {int(value) for value in df["Cluster"].unique()}
    if not selected <= available:
        flash("One or more selected clusters no longer exist.")
        return redirect(url_for("clustering.clustering", project_id=project_id))
    selected_df = df[df["Cluster"].isin(selected)].copy()
    selected_df.to_csv(path / "selected_records.csv", index=False)
    invalidate_outputs(manifest, "selection")
    manifest.setdefault("files", {})["selected_records"] = "selected_records.csv"
    manifest["selected_clusters"] = sorted(selected)
    manifest["selected_rows"] = len(selected_df)
    manifest["selection_clustering_run"] = active["run_id"]
    save_manifest(path, manifest)
    return redirect(url_for("screening.screening", project_id=project_id))
