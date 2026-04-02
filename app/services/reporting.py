from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from app.models import AnalysisResult, ECGRecording
from app.services.signal_processing import process_lead


REPORT_SCHEMA_VERSION = "2026.04-audit-v1"


def build_report(recording: ECGRecording, analysis: AnalysisResult) -> dict:
    metadata = {
        key: value
        for key, value in recording.metadata.items()
        if not isinstance(value, (list, tuple, dict))
    }
    measurements = analysis.measurements
    threshold_assessments = measurements.get("threshold_assessments", {})
    measurement_profiles = measurements.get("measurement_profiles", {})
    lead_analyses = measurements.get("lead_analyses", [])

    return {
        "input": {
            "source": recording.source,
            "lead_names": recording.lead_names,
            "sample_rate_hz": recording.sample_rate_hz,
            "duration_seconds": analysis.measurements.get("duration_seconds"),
            "metadata": metadata,
        },
        "decision": {
            "triage_level": analysis.triage_level,
            "confidence_score": analysis.confidence_score,
            "review_required": analysis.review_required,
            "quality_gate": analysis.metadata.get("quality_gate"),
            "signal_quality_label": analysis.metadata.get("quality_label"),
            "signal_quality_score": analysis.signal_quality_score,
            "summary": analysis.summary,
        },
        "measurements": measurements,
        "analysis": {
            "analysis_lead": analysis.lead_name,
            "rhythm_regularity": analysis.rhythm_regularity,
            "findings": analysis.findings,
            "recommendations": analysis.recommendations,
            "limitations": analysis.limitations,
        },
        "workflow": {
            "stages": _workflow_stages(recording, analysis),
            "analysis_lead_index": analysis.analysis_lead_index,
            "detected_beats": analysis.metadata.get("detected_beats"),
        },
        "audit": {
            "schema_version": REPORT_SCHEMA_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "threshold_profile": measurements.get("threshold_profile", {}),
            "measurement_review": measurements.get("measurement_review", {}),
            "sample_rate_origin": analysis.metadata.get("sample_rate_origin"),
            "noise_profile": analysis.metadata.get("noise_profile"),
            "selected_measurement_leads": {
                key: profile.get("selected_lead")
                for key, profile in measurement_profiles.items()
                if profile
            },
            "flagged_thresholds": [
                {
                    "key": key,
                    "label": assessment.get("label"),
                    "status": assessment.get("status"),
                    "summary": assessment.get("summary"),
                    "selected_lead": assessment.get("selected_lead"),
                }
                for key, assessment in threshold_assessments.items()
                if assessment and assessment.get("status") not in {"normal", "unavailable"}
            ],
            "low_alignment_leads": [
                {
                    "lead_name": str(lead.get("lead_name", "")),
                    "alignment_score": lead.get("alignment_score"),
                    "signal_quality_score": lead.get("signal_quality_score"),
                }
                for lead in lead_analyses
                if float(lead.get("alignment_score", 1.0)) < 0.6
            ],
            "review_triggers": _build_review_triggers(recording, analysis),
        },
    }


def build_waveform_payload(analysis: AnalysisResult, sample_rate_hz: float, max_points: int = 2400) -> dict:
    return _build_single_waveform_payload(
        lead_name=analysis.lead_name,
        sample_rate_hz=sample_rate_hz,
        duration_seconds=analysis.measurements.get("duration_seconds"),
        raw_signal=analysis.raw_signal,
        processed_signal=analysis.processed_signal,
        r_peaks=analysis.r_peaks.tolist(),
        calipers=analysis.measurements.get("calipers", {}),
        max_points=max_points,
    )


def build_all_waveform_payloads(recording: ECGRecording, analysis: AnalysisResult, max_points: int = 2400) -> list[dict]:
    lead_analyses = analysis.measurements.get("lead_analyses", [])
    summaries_by_name = {str(item.get("lead_name")): item for item in lead_analyses}
    payloads: list[dict] = []
    noise_profile = str(recording.metadata.get("noise_profile", "standard"))

    for idx, lead_name in enumerate(recording.lead_names[: recording.signal.shape[0]]):
        raw_signal = np.asarray(recording.signal[idx], dtype=float)
        processed = process_lead(raw_signal, recording.sample_rate_hz, noise_profile=noise_profile)
        lead_summary = summaries_by_name.get(str(lead_name), {})
        payloads.append(
            _build_single_waveform_payload(
                lead_name=str(lead_name),
                sample_rate_hz=recording.sample_rate_hz,
                duration_seconds=analysis.measurements.get("duration_seconds"),
                raw_signal=raw_signal,
                processed_signal=processed.processed_signal,
                r_peaks=processed.r_peaks.tolist(),
                calipers=lead_summary.get("calipers", {}),
                max_points=max_points,
            )
        )

    return payloads


def _build_single_waveform_payload(
    lead_name: str,
    sample_rate_hz: float,
    duration_seconds: float | None,
    raw_signal: np.ndarray,
    processed_signal: np.ndarray,
    r_peaks: list[int],
    calipers: dict,
    max_points: int,
) -> dict:
    raw_samples, raw_values = _downsample_signal(raw_signal, max_points=max_points)
    processed_samples, processed_values = _downsample_signal(processed_signal, max_points=max_points)
    return {
        "lead_name": lead_name,
        "sample_rate_hz": sample_rate_hz,
        "duration_seconds": duration_seconds,
        "signals": {
            "raw": {
                "samples": raw_samples,
                "values": raw_values,
            },
            "processed": {
                "samples": processed_samples,
                "values": processed_values,
            },
        },
        "r_peaks": [int(sample) for sample in r_peaks],
        "calipers": calipers,
    }


def _workflow_stages(recording: ECGRecording, analysis: AnalysisResult) -> list[dict]:
    stages = [
        {
            "name": "Input ingestion",
            "status": "complete",
            "detail": (
                f"{recording.source} input loaded at {recording.sample_rate_hz} Hz "
                f"({recording.metadata.get('sample_rate_origin', 'provided')})."
            ),
        },
    ]

    if recording.source == "image":
        crop_note = ""
        if recording.metadata.get("manual_crop_applied"):
            crop_note = " Manual strip crop was applied before tracing."
        strip_note = ""
        if recording.metadata.get("selected_strip_count"):
            strip_note = f" Auto-selected {recording.metadata.get('selected_strip_count')} strip(s)."
        lead_parse_note = ""
        if recording.metadata.get("parsed_lead_count"):
            lead_parse_note = f" Parsed {recording.metadata.get('parsed_lead_count')} lead waveform(s) from the scan."
        layout_note = ""
        layout_label = recording.metadata.get("layout_label")
        if layout_label and recording.metadata.get("layout_mode") != "auto":
            layout_note = f" Layout hint: {layout_label}."
        calibration_note = ""
        if recording.metadata.get("calibration_detected"):
            calibration_note = (
                " Leading calibration pulse detected and preserved as calibration metadata; "
                "excluded from the digitized ECG waveform."
            )
        stages.append(
            {
                "name": "Scan digitization",
                "status": "complete" if float(recording.metadata.get("trace_valid_ratio", 0.0)) >= 0.25 else "warning",
                "detail": (
                    "Background corrected before waveform tracing. "
                    f"Trace coverage ratio: {recording.metadata.get('trace_valid_ratio', 'n/a')}.{strip_note}{lead_parse_note}{layout_note}{crop_note}{calibration_note}"
                ),
            }
        )

    stages.append(
        {
            "name": "Signal quality gate",
            "status": analysis.metadata.get("quality_gate", "review"),
            "detail": (
                f"Quality score {analysis.signal_quality_score} ({analysis.metadata.get('quality_label')}). "
                f"Noise handling: {recording.metadata.get('noise_profile', 'standard')}."
            ),
        }
    )
    stages.append(
        {
            "name": "Rhythm analysis",
            "status": "complete",
            "detail": (
                f"Parsed {analysis.metadata.get('lead_count_analyzed', 1)} lead(s); "
                f"used {analysis.lead_name} as the dominant analysis lead with {analysis.metadata.get('detected_beats')} detected beats."
            ),
        }
    )
    stages.append(
        {
            "name": "Workflow decision",
            "status": "review" if analysis.review_required else "pass",
            "detail": analysis.triage_level,
        }
    )
    stages.append(
        {
            "name": "Audit snapshot",
            "status": "complete",
            "detail": (
                f"Threshold profile {analysis.measurements.get('threshold_profile', {}).get('name', 'unknown')} "
                f"with {analysis.measurements.get('measurement_review', {}).get('review_required_count', 0)} measurement(s) still flagged for review."
            ),
        }
    )
    return stages


def _build_review_triggers(recording: ECGRecording, analysis: AnalysisResult) -> list[str]:
    triggers: list[str] = []
    if analysis.review_required:
        triggers.append("Top-level workflow decision requested human review.")
    if str(analysis.metadata.get("sample_rate_origin")) == "assumed":
        triggers.append("Sampling rate was assumed rather than provided.")
    if float(analysis.signal_quality_score) < 0.75:
        triggers.append("Signal quality did not reach the high-confidence band.")

    measurement_review = analysis.measurements.get("measurement_review", {})
    unreliable_count = int(measurement_review.get("unreliable_count", 0))
    if unreliable_count:
        triggers.append(f"{unreliable_count} structured measurement(s) were marked unreliable.")

    threshold_assessments = analysis.measurements.get("threshold_assessments", {})
    flagged_count = sum(
        1
        for assessment in threshold_assessments.values()
        if assessment and assessment.get("status") not in {"normal", "unavailable"}
    )
    if flagged_count:
        triggers.append(f"{flagged_count} calibrated threshold review item(s) were flagged as borderline or abnormal.")

    if recording.source == "image":
        low_alignment = sum(
            1
            for lead in analysis.measurements.get("lead_analyses", [])
            if float(lead.get("alignment_score", 1.0)) < 0.6
        )
        if low_alignment:
            triggers.append(f"{low_alignment} scanned lead(s) showed weak cross-lead timing alignment.")

    if not triggers:
        triggers.append("No additional review trigger was raised beyond the baseline audit trail.")
    return triggers


def _downsample_signal(signal: np.ndarray, max_points: int) -> tuple[list[int], list[float]]:
    if signal.size == 0:
        return [], []

    if signal.size <= max_points:
        indices = np.arange(signal.size, dtype=int)
    else:
        indices = np.linspace(0, signal.size - 1, max_points)
        indices = np.unique(np.round(indices).astype(int))

    values = signal[indices]
    return indices.astype(int).tolist(), np.round(values.astype(float), 5).tolist()
