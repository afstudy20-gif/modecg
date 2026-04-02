from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.services.analysis import analyze_recording
from app.services.csv_ingest import load_csv_recording
from app.services.image_digitizer import digitize_scanned_ecg
from app.services.plotting import render_digitization_plot, render_lead_confidence_plot, render_signal_plot
from app.services.reporting import build_all_waveform_payloads, build_report, build_waveform_payload


APP_ROOT = Path(__file__).resolve().parent

app = FastAPI(title="ECG Studio", version="0.1.0")


@app.get("/", response_class=FileResponse)
def index() -> FileResponse:
    return FileResponse(APP_ROOT / "static" / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/analyze/csv")
async def analyze_csv(
    file: UploadFile = File(...),
    sample_rate_hz: float | None = Form(None),
    noise_profile: str = Form("standard"),
) -> dict:
    try:
        csv_bytes = await file.read()
        recording = load_csv_recording(csv_bytes, sample_rate_hz=sample_rate_hz)
        recording.metadata["noise_profile"] = noise_profile
        analysis = analyze_recording(recording)
        report = build_report(recording, analysis)
        plots = {
            "raw_signal": render_signal_plot(
                analysis.raw_signal,
                recording.sample_rate_hz,
                title=f"Raw signal ({analysis.lead_name})",
            ),
            "processed_signal": render_signal_plot(
                analysis.processed_signal,
                recording.sample_rate_hz,
                r_peaks=analysis.r_peaks,
                title=f"Processed signal ({analysis.lead_name})",
            ),
            "lead_confidence_map": render_lead_confidence_plot(recording),
        }
        waveform = build_waveform_payload(analysis, recording.sample_rate_hz)
        lead_waveforms = build_all_waveform_payloads(recording, analysis)
        return {"report": report, "plots": plots, "waveform": waveform, "lead_waveforms": lead_waveforms}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/analyze/image")
async def analyze_image(
    file: UploadFile = File(...),
    duration_seconds: float = Form(10.0),
    sample_rate_hz: float = Form(500.0),
    noise_profile: str = Form("standard"),
    layout_mode: str = Form("auto"),
    crop_left_norm: float | None = Form(None),
    crop_top_norm: float | None = Form(None),
    crop_right_norm: float | None = Form(None),
    crop_bottom_norm: float | None = Form(None),
    row_bands_norm: str | None = Form(None),
) -> dict:
    try:
        image_bytes = await file.read()
        crop_bounds = None
        parsed_row_bands = None
        if None not in (crop_left_norm, crop_top_norm, crop_right_norm, crop_bottom_norm):
            crop_bounds = (float(crop_left_norm), float(crop_top_norm), float(crop_right_norm), float(crop_bottom_norm))
        if row_bands_norm:
            payload = json.loads(row_bands_norm)
            if isinstance(payload, list):
                parsed_row_bands = [
                    (float(item["top"]), float(item["bottom"]))
                    for item in payload
                    if isinstance(item, dict) and "top" in item and "bottom" in item
                ]
        digitized = digitize_scanned_ecg(
            image_bytes,
            duration_seconds=duration_seconds,
            sample_rate_hz=sample_rate_hz,
            crop_bounds=crop_bounds,
            layout_mode=layout_mode,
            row_bands_norm=parsed_row_bands,
        )
        digitized.recording.metadata["noise_profile"] = noise_profile
        analysis = analyze_recording(digitized.recording)
        report = build_report(digitized.recording, analysis)
        plots = {
            "digitization": render_digitization_plot(
                digitized.grayscale,
                digitized.corrected_grayscale,
                digitized.mask,
                digitized.trace_y,
                digitized.selected_bounds,
                digitized.trace_segments,
                digitized.calibration_segments,
                digitized.selected_regions,
            ),
            "processed_signal": render_signal_plot(
                analysis.processed_signal,
                digitized.recording.sample_rate_hz,
                r_peaks=analysis.r_peaks,
                title="Digitized ECG signal",
            ),
            "lead_confidence_map": render_lead_confidence_plot(digitized.recording),
        }
        waveform = build_waveform_payload(analysis, digitized.recording.sample_rate_hz)
        lead_waveforms = build_all_waveform_payloads(digitized.recording, analysis)
        return {"report": report, "plots": plots, "waveform": waveform, "lead_waveforms": lead_waveforms}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
