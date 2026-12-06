"""Structured extraction routes for included studies."""

from __future__ import annotations

import json
import re
from urllib.parse import quote

import pandas as pd
from flask import Blueprint, current_app, redirect, render_template, request, url_for

from ..services.credential_service import credential_available, resolve_api_key
from ..services.extraction_service import extract_csv, extraction_candidates, extraction_preflight, write_extraction_exports
from ..services.full_text_service import full_text_path
from ..services.project_service import load_manifest, project_dir, save_manifest
from ..services.validation_service import parse_bounded_int, validate_text

bp = Blueprint("extraction", __name__, url_prefix="/projects/<project_id>/extraction")


def _identifier(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return text[:-2] if re.fullmatch(r"\d+\.0", text) else text


def _source_urls(row: dict) -> tuple[str, str]:
    pmid = _identifier(row.get("PMID"))
    pubmed_url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if re.fullmatch(r"\d+", pmid) else ""
    doi = _identifier(row.get("DOI"))
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE).strip()
    return pubmed_url, f"https://doi.org/{quote(doi, safe='/')}" if doi else ""


def _attach_record_context(rows: list[dict], project_path, manifest: dict) -> list[dict]:
    documents = manifest.get("full_text_documents", {})
    for row in rows:
        row["PMID"] = _identifier(row.get("PMID"))
        row["RecordID"] = _identifier(row.get("RecordID"))
        row["pubmed_url"], row["doi_url"] = _source_urls(row)
        record_key = str(row.get("record_key") or row.get("extraction_record_key") or "")
        row["record_key"] = record_key
        metadata = documents.get(record_key)
        managed_pdf = full_text_path(project_path, manifest, record_key) if re.fullmatch(r"[a-f0-9]{24}", record_key) else None
        row["full_text"] = metadata if metadata and managed_pdf else None
    return rows


def _candidate_rows(frame: pd.DataFrame, project_path, manifest: dict) -> list[dict]:
    columns = [
        "record_key", "RecordID", "PMID", "DOI", "Title", "Abstract", "Authors", "Journal", "Date", "Year",
        "final_decision", "final_decision_source", "abstract_final_decision", "full_text_decision",
    ]
    candidates = frame[[column for column in columns if column in frame.columns]].head(250).copy()
    return _attach_record_context(candidates.fillna("").to_dict(orient="records"), project_path, manifest)


def _preview_rows(frame: pd.DataFrame, project_path, manifest: dict) -> list[dict]:
    columns = [
        "record_key", "extraction_record_key", "RecordID", "PMID", "DOI", "Title", "country", "study_design",
        "sample_size", "extraction_confidence", "data_completeness", "key_finding_summary", "effect_estimates",
        "notes", "text_source", "full_text_filename",
    ]
    preview = frame[[column for column in columns if column in frame.columns]].head(250).copy()
    if "effect_estimates" in preview:
        def list_length(value):
            try:
                parsed = json.loads(value or "[]")
                return len(parsed) if isinstance(parsed, list) else 0
            except (json.JSONDecodeError, TypeError):
                return 0
        preview["effect_estimate_count"] = preview["effect_estimates"].fillna("[]").map(list_length)
    return _attach_record_context(preview.fillna("").to_dict(orient="records"), project_path, manifest)


def _pdf_sources(candidates: pd.DataFrame, project_path, manifest: dict) -> dict:
    return {
        key: source
        for key in candidates["record_key"].astype(str)
        if re.fullmatch(r"[a-f0-9]{24}", key)
        and (source := full_text_path(project_path, manifest, key)) is not None
    }


@bp.route("", methods=["GET", "POST"])
def extraction(project_id: str):
    path = project_dir(current_app.config["RUNTIME_DIR"], project_id)
    manifest = load_manifest(path)
    files = manifest.get("files", {})
    screening_name = (
        files.get("full_text_screening_results")
        or files.get("human_screening_reviewed_results")
        or files.get("ai_screening_full_results")
    )
    if files.get("full_text_screening_results"):
        decision_source_label = "Final staged screening decisions"
    elif files.get("human_screening_reviewed_results"):
        decision_source_label = "Human-reviewed abstract decisions"
    else:
        decision_source_label = "AI screening decisions"
    screening_path = path / screening_name if screening_name else None
    source_ready = bool(screening_path and screening_path.is_file())
    criteria_path = path / "inclusion_criteria.txt"
    criteria = criteria_path.read_text().strip() if criteria_path.is_file() else ""
    fallback_available = credential_available("OPENAI_API_KEY")
    error = None
    rows = None
    candidate_count = 0
    candidate_rows = []
    full_text_count = 0
    output_path = path / "ai_extraction_full_results.csv"
    preview_model = manifest.get("extraction_model") or "gpt-5.6-luna"
    preflight = None
    preflight_error = None
    include_uncertain = bool(manifest.get("extraction_include_uncertain", False))

    if source_ready:
        try:
            candidate_frame = extraction_candidates(pd.read_csv(screening_path), include_uncertain=include_uncertain)
            candidate_count = len(candidate_frame)
            candidate_rows = _candidate_rows(candidate_frame, path, manifest)
            full_text_files = _pdf_sources(candidate_frame, path, manifest)
            full_text_count = len(full_text_files)
            if output_path.is_file():
                _, verified, preflight = extraction_preflight(
                    candidate_frame, criteria, output_path, model=preview_model,
                    full_text_files=full_text_files,
                )
                rows = _preview_rows(verified, path, manifest) if not verified.empty else []
            else:
                preflight = dict(reusable=0, new=candidate_count, changed=0, removed=0, remaining=candidate_count)
        except (OSError, ValueError) as exc:
            preflight_error = str(exc)

    if request.method == "POST":
        try:
            if not source_ready:
                raise ValueError("Run screening before extracting study data")
            criteria = validate_text(
                criteria,
                "Inclusion/exclusion criteria",
                current_app.config["MAX_INCLUSION_CRITERIA_LENGTH"],
                required=True,
            )
            submitted_key = validate_text(
                request.form.get("openai_api_key"),
                "OpenAI API key",
                current_app.config["MAX_API_KEY_LENGTH"],
            )
            api_key, key_source = resolve_api_key(submitted_key, "OPENAI_API_KEY", required=True)
            model = validate_text(request.form.get("model"), "Extraction model", 100, required=True)
            allowed_models = {"gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna"}
            if model not in allowed_models:
                raise ValueError("Choose a supported OpenAI extraction model")
            scope = request.form.get("scope", "test")
            if scope not in {"test", "full"}:
                raise ValueError("Choose a test or full extraction run")
            test_limit = parse_bounded_int(
                request.form.get("test_limit"),
                "Test records",
                minimum=1,
                maximum=25,
                default=5,
            )
            include_uncertain = request.form.get("include_uncertain") == "on"
            limit = test_limit if scope == "test" else None
            resume = request.form.get("resume") == "on"

            def run_extraction(progress):
                run_manifest = load_manifest(path)
                input_revision = run_manifest.get("extraction_input_revision")
                run_manifest["extraction_stale"] = True
                # Persist selected settings so even a failed or interrupted run resumes as selected.
                run_manifest["extraction_model"] = model
                run_manifest["extraction_include_uncertain"] = include_uncertain
                run_manifest["extraction_last_scope"] = scope
                save_manifest(path, run_manifest)
                run_candidates = extraction_candidates(pd.read_csv(screening_path), include_uncertain=include_uncertain)
                full_text_files = _pdf_sources(run_candidates, path, run_manifest)
                result, total_candidates = extract_csv(
                    screening_path,
                    criteria,
                    output_path,
                    api_key=api_key,
                    model=model,
                    include_uncertain=include_uncertain,
                    limit=limit,
                    resume=resume,
                    full_text_files=full_text_files,
                    progress_callback=progress,
                )
                derived = write_extraction_exports(result, path)
                updated_manifest = load_manifest(path)
                updated_manifest.setdefault("files", {})["ai_extraction_full_results"] = output_path.name
                updated_manifest["files"].update(derived)
                updated_manifest["extraction_rows"] = len(result)
                updated_manifest["extraction_candidate_rows"] = total_candidates
                updated_manifest["extraction_confidence_counts"] = result["extraction_confidence"].value_counts().to_dict()
                updated_manifest["extraction_completeness_counts"] = result["data_completeness"].value_counts().to_dict()
                if len(result) == total_candidates and updated_manifest.get("extraction_input_revision") == input_revision:
                    updated_manifest.pop("extraction_stale", None)
                updated_manifest["openai_key_source"] = key_source
                save_manifest(path, updated_manifest)

            task = current_app.extensions["task_manager"].submit(
                path,
                kind="extraction",
                title="Run structured extraction",
                target=run_extraction,
                result_url=url_for("extraction.extraction", project_id=project_id),
                failure_message="OpenAI extraction failed. Check the key, account access, and article content, then resume the task.",
            )
            return redirect(url_for("extraction.extraction", project_id=project_id, task=task["task_id"]))
        except (ValueError, json.JSONDecodeError) as exc:
            error = str(exc)

    return render_template(
        "extraction.html",
        manifest=manifest,
        criteria=criteria,
        source_ready=source_ready,
        fallback_available=fallback_available,
        candidate_count=candidate_count,
        candidate_rows=candidate_rows,
        full_text_count=full_text_count,
        include_uncertain=include_uncertain,
        decision_source_label=decision_source_label,
        rows=rows,
        preflight=preflight,
        preflight_error=preflight_error,
        preview_model=preview_model,
        exports_current=bool(
            files.get("ai_extraction_full_results") and not manifest.get("extraction_stale")
            and preflight and not preflight["remaining"] and not preflight["removed"]
        ),
        error=error,
    ), 400 if error else 200
