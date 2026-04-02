from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

from app.models import ECGRecording
from app.services.analysis import analyze_recording
from app.services.csv_ingest import load_csv_recording
from app.services.image_digitizer import (
    _interpolate_trace,
    _normalize_trace_waveform_aligned,
    _refine_cell_horizontal_bounds,
    _refine_single_column_strip_bounds,
    _split_leading_calibration_trace,
    _split_leading_calibration_pulse,
    _suppress_edge_artifacts,
    _trim_leading_calibration_pulse,
    digitize_scanned_ecg,
)
from app.services.plotting import render_lead_confidence_plot
from app.services.reporting import build_all_waveform_payloads, build_report, build_waveform_payload
from app.services.signal_processing import process_lead


def _synthetic_ecg(sample_rate_hz: int = 500, duration_seconds: int = 10, bpm: int = 60) -> np.ndarray:
    length = sample_rate_hz * duration_seconds
    x = np.zeros(length, dtype=float)
    beat_spacing = int(round((60.0 / bpm) * sample_rate_hz))
    beat_positions = np.arange(sample_rate_hz, length - sample_rate_hz, beat_spacing)
    pulse_width = max(2, int(0.015 * sample_rate_hz))
    pulse = np.exp(-0.5 * ((np.arange(-4 * pulse_width, 4 * pulse_width + 1) / pulse_width) ** 2))

    for pos in beat_positions:
        start = max(0, pos - pulse.size // 2)
        stop = min(length, start + pulse.size)
        pulse_slice = pulse[: stop - start]
        x[start:stop] += pulse_slice

    baseline = 0.05 * np.sin(np.linspace(0, 6 * np.pi, length))
    return x + baseline


def _synthetic_ecg_with_s_wave(sample_rate_hz: int = 500, duration_seconds: int = 8, bpm: int = 60) -> np.ndarray:
    length = sample_rate_hz * duration_seconds
    x = np.zeros(length, dtype=float)
    beat_spacing = int(round((60.0 / bpm) * sample_rate_hz))
    beat_positions = np.arange(sample_rate_hz, length - sample_rate_hz, beat_spacing)

    for pos in beat_positions:
        samples = np.arange(length) - pos
        x += 0.22 * np.exp(-0.5 * ((samples + 110.0) / 18.0) ** 2)
        x += 1.25 * np.exp(-0.5 * (samples / 4.0) ** 2)
        x += -0.82 * np.exp(-0.5 * ((samples - 10.0) / 5.5) ** 2)
        x += 0.38 * np.exp(-0.5 * ((samples - 95.0) / 16.0) ** 2)

    baseline = 0.02 * np.sin(np.linspace(0, 4 * np.pi, length))
    return x + baseline


def test_analyze_synthetic_signal_estimates_rate() -> None:
    signal = _synthetic_ecg(bpm=60)
    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=500.0,
        source="csv",
    )
    analysis = analyze_recording(recording)

    assert analysis.heart_rate_bpm is not None
    assert 50.0 <= analysis.heart_rate_bpm <= 70.0
    assert analysis.metadata["detected_beats"] >= 6


def test_analysis_exposes_extended_wave_measurements_and_calipers() -> None:
    signal = _synthetic_ecg_with_s_wave()
    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=500.0,
        source="csv",
    )
    analysis = analyze_recording(recording)

    calipers = analysis.measurements["calipers"]
    profiles = analysis.measurements["measurement_profiles"]
    assert calipers["p_wave"] is not None
    assert calipers["p_peak_time"] is not None
    assert calipers["pr_interval"] is not None
    assert calipers["pr_segment"] is not None
    assert calipers["j_point"] is not None
    assert calipers["qt_interval"] is not None
    assert calipers["jt_interval"] is not None
    assert calipers["t_peak_time"] is not None
    assert calipers["tpeak_tend"] is not None

    assert analysis.measurements["p_duration_ms"] is not None
    assert analysis.measurements["p_peak_time_ms"] is not None
    assert analysis.measurements["pr_interval_ms"] is not None
    assert analysis.measurements["pr_segment_ms"] is not None
    assert analysis.measurements["j_point_ms"] is not None
    assert analysis.measurements["qt_interval_ms"] is not None
    assert analysis.measurements["jt_interval_ms"] is not None
    assert analysis.measurements["t_peak_time_ms"] is not None
    assert analysis.measurements["tpeak_tend_ms"] is not None
    assert analysis.measurements["t_wave_ms"] is not None
    assert calipers["pr_interval"]["j_point_sample"] is not None
    assert calipers["j_point"]["j_point_sample"] is not None
    assert calipers["tpeak_tend"]["t_peak_sample"] is not None
    assert calipers["tpeak_tend"]["t_offset_sample"] is not None
    assert profiles["pr_interval"]["measurement_status"] in {"reliable", "unreliable"}
    assert profiles["qt_interval"]["selected_lead"] == "II"
    assert "reliability_reasons" in profiles["pr_interval"]
    assert "confidence_components" in profiles["pr_interval"]
    assert analysis.measurements["threshold_profile"]["name"] == "heuristic_calibrated_v1"
    assert analysis.measurements["threshold_assessments"]["pr_interval"]["selected_lead"] == profiles["pr_interval"]["selected_lead"]


def test_global_measurement_selection_exposes_lead_reasoning_and_thresholds() -> None:
    signal = _synthetic_ecg_with_s_wave()
    recording = ECGRecording(
        lead_names=["V5", "II", "V1"],
        signal=np.vstack([signal, signal, signal]),
        sample_rate_hz=500.0,
        source="csv",
    )

    analysis = analyze_recording(recording)
    profiles = analysis.measurements["measurement_profiles"]
    threshold_assessments = analysis.measurements["threshold_assessments"]

    assert profiles["pr_interval"]["selected_lead"] == "II"
    assert profiles["tpeak_tend"]["selected_lead"] == "V5"
    assert "preference" in profiles["pr_interval"]["lead_selection_reason"].lower()
    assert len(profiles["pr_interval"]["selection_candidates"]) >= 2
    assert threshold_assessments["qrs_width"]["status"] in {
        "normal",
        "high_borderline",
        "high_abnormal",
        "unavailable",
    }
    assert analysis.measurements["measurement_review"]["available_count"] >= 1


def test_p_peak_time_uses_full_p_wave_window() -> None:
    signal = _synthetic_ecg_with_s_wave()
    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=500.0,
        source="csv",
    )
    analysis = analyze_recording(recording)

    p_peak_time_ms = analysis.measurements["p_peak_time_ms"]
    p_duration_ms = analysis.measurements["p_duration_ms"]
    profile = analysis.measurements["measurement_profiles"]["p_peak_time"]

    assert p_peak_time_ms is not None
    assert p_duration_ms is not None
    assert 40.0 <= p_peak_time_ms <= 100.0
    assert p_peak_time_ms < p_duration_ms
    assert profile["measurement_status"] == "reliable"


def test_p_peak_time_avoids_qrs_leakage_from_broad_pre_upstroke() -> None:
    fs = 500
    length = fs * 8
    signal = np.zeros(length, dtype=float)

    for pos in np.arange(fs, length - fs, fs):
        samples = np.arange(length) - pos
        signal += 0.10 * np.exp(-0.5 * ((samples + 110.0) / 16.0) ** 2)
        signal += 1.40 * np.exp(-0.5 * ((samples + 18.0) / 16.0) ** 2)
        signal += 1.80 * np.exp(-0.5 * (samples / 6.5) ** 2)
        signal += -0.55 * np.exp(-0.5 * ((samples - 12.0) / 6.0) ** 2)
        signal += 0.30 * np.exp(-0.5 * ((samples - 105.0) / 22.0) ** 2)

    signal += 0.01 * np.sin(np.linspace(0, 6 * np.pi, length))

    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=float(fs),
        source="csv",
    )
    analysis = analyze_recording(recording)

    p_peak_time_ms = analysis.measurements["p_peak_time_ms"]
    caliper = analysis.measurements["calipers"]["p_peak_time"]

    assert p_peak_time_ms is not None
    assert 35.0 <= p_peak_time_ms <= 120.0
    assert caliper is not None
    assert caliper["qrs_onset_sample"] - caliper["p_peak_sample"] >= int(0.04 * fs)


def test_t_end_avoids_late_flat_tail_extension() -> None:
    fs = 500
    length = fs * 8
    signal = np.zeros(length, dtype=float)

    for pos in np.arange(fs, length - fs, fs):
        samples = np.arange(length) - pos
        signal += 0.15 * np.exp(-0.5 * ((samples + 110.0) / 18.0) ** 2)
        signal += 1.20 * np.exp(-0.5 * (samples / 4.0) ** 2)
        signal += -0.50 * np.exp(-0.5 * ((samples - 10.0) / 6.0) ** 2)
        signal += 0.35 * np.exp(-0.5 * ((samples - 95.0) / 22.0) ** 2)
        signal += np.where(samples > 95, 0.10 * np.exp(-(samples - 95) / 45.0), 0.0)

    signal += 0.01 * np.sin(np.linspace(0, 4 * np.pi, length))

    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=float(fs),
        source="csv",
    )
    analysis = analyze_recording(recording)

    qt_caliper = analysis.measurements["calipers"]["qt_interval"]
    tpeak_tend_ms = analysis.measurements["tpeak_tend_ms"]

    assert qt_caliper is not None
    assert qt_caliper["t_offset_sample"] is not None
    assert qt_caliper["t_peak_sample"] is not None
    t_tail_samples = qt_caliper["t_offset_sample"] - qt_caliper["t_peak_sample"]
    assert int(0.05 * fs) <= t_tail_samples <= int(0.12 * fs)
    assert tpeak_tend_ms is not None
    assert 50.0 <= tpeak_tend_ms <= 120.0


def test_tpeak_tend_does_not_collapse_on_broad_t_wave() -> None:
    fs = 500
    length = fs * 8
    signal = np.zeros(length, dtype=float)

    for pos in np.arange(fs, length - fs, fs):
        samples = np.arange(length) - pos
        signal += 0.12 * np.exp(-0.5 * ((samples + 110.0) / 18.0) ** 2)
        signal += 1.15 * np.exp(-0.5 * (samples / 4.0) ** 2)
        signal += -0.42 * np.exp(-0.5 * ((samples - 9.0) / 6.0) ** 2)
        signal += 0.26 * np.exp(-0.5 * ((samples - 100.0) / 28.0) ** 2)

    signal += 0.01 * np.sin(np.linspace(0, 4 * np.pi, length))

    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=float(fs),
        source="csv",
    )
    analysis = analyze_recording(recording)

    qt_caliper = analysis.measurements["calipers"]["qt_interval"]
    tpeak_tend_ms = analysis.measurements["tpeak_tend_ms"]

    assert qt_caliper is not None
    assert qt_caliper["t_offset_sample"] is not None
    assert qt_caliper["t_peak_sample"] is not None
    assert qt_caliper["t_offset_sample"] - qt_caliper["t_peak_sample"] >= int(0.08 * fs)
    assert tpeak_tend_ms is not None
    assert tpeak_tend_ms >= 80.0


def test_csv_ingest_infers_time_column() -> None:
    signal = _synthetic_ecg(sample_rate_hz=250, duration_seconds=4, bpm=75)
    time = np.arange(signal.size) / 250.0
    csv_text = "time,lead_ii\n" + "\n".join(f"{t:.4f},{v:.6f}" for t, v in zip(time, signal))

    recording = load_csv_recording(csv_text.encode("utf-8"))
    assert recording.lead_names == ["lead_ii"]
    assert 240.0 <= recording.sample_rate_hz <= 260.0


def test_csv_ingest_preserves_single_column_header_and_marks_assumed_rate() -> None:
    signal = _synthetic_ecg(sample_rate_hz=250, duration_seconds=4, bpm=75)
    csv_text = "lead_ii\n" + "\n".join(f"{v:.6f}" for v in signal)

    recording = load_csv_recording(csv_text.encode("utf-8"))
    assert recording.lead_names == ["lead_ii"]
    assert recording.metadata["sample_rate_origin"] == "assumed"
    assert recording.metadata["sample_rate_assumed"] is True


def test_image_digitizer_returns_signal() -> None:
    width, height = 360, 120
    image = Image.new("RGB", (width, height), (242, 238, 238))
    draw = ImageDraw.Draw(image)

    for x in range(0, width, 24):
        draw.line([(x, 0), (x, height)], fill=(230, 190, 198), width=1)
    for y in range(0, height, 24):
        draw.line([(0, y), (width, y)], fill=(230, 190, 198), width=1)

    for y in range(height):
        shade = int(234 - (28 * y / max(1, height - 1)))
        draw.line([(0, y), (width, y)], fill=(shade, shade, shade), width=1)

    points = []
    for x in range(width):
        y = 60 + int(18 * np.sin(x / 20.0))
        points.append((x, y))
    draw.line(points, fill=(18, 18, 18), width=2)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    result = digitize_scanned_ecg(buffer.getvalue(), duration_seconds=3.0, sample_rate_hz=200.0)
    assert result.recording.signal.shape == (1, 600)
    assert result.recording.metadata["trace_valid_ratio"] > 0.25
    assert result.recording.metadata["background_correction_applied"] is True
    assert np.mean(np.abs(result.corrected_grayscale - result.grayscale)) > 0.01


def test_image_digitizer_ignores_leading_calibration_pulse() -> None:
    width, height = 360, 120
    image = Image.new("RGB", (width, height), (244, 240, 238))
    draw = ImageDraw.Draw(image)

    for x in range(0, width, 24):
        draw.line([(x, 0), (x, height)], fill=(232, 196, 204), width=1)
    for y in range(0, height, 24):
        draw.line([(0, y), (width, y)], fill=(232, 196, 204), width=1)

    baseline_y = 74
    cal_left = 10
    cal_top = 26
    cal_right = 28
    draw.line(
        [
            (cal_left, baseline_y),
            (cal_left, cal_top),
            (cal_right, cal_top),
            (cal_right, baseline_y),
            (cal_right + 6, baseline_y),
        ],
        fill=(16, 16, 16),
        width=2,
    )

    points = []
    for x in range(58, width):
        y = baseline_y + int(5 * np.sin((x - 58) / 16.0))
        if 250 <= x <= 258:
            y -= 22
        points.append((x, y))
    draw.line(points, fill=(16, 16, 16), width=2)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    result = digitize_scanned_ecg(buffer.getvalue(), duration_seconds=4.0, sample_rate_hz=250.0)
    signal = result.recording.signal[0]

    assert np.max(np.abs(signal[:48])) < 0.65
    assert np.max(np.abs(signal[120:])) > 0.45
    assert result.recording.metadata["calibration_detected"] is True
    assert result.recording.metadata["calibration_segment_count"] >= 1
    assert len(result.calibration_segments) >= 1
    assert np.isfinite(result.calibration_segments[0]).any()


def test_image_digitizer_selects_multiple_strips_from_multiband_scan() -> None:
    width, height = 420, 240
    image = Image.new("RGB", (width, height), (244, 240, 238))
    draw = ImageDraw.Draw(image)

    for x in range(0, width, 24):
        draw.line([(x, 0), (x, height)], fill=(232, 196, 204), width=1)
    for y in range(0, height, 24):
        draw.line([(0, y), (width, y)], fill=(232, 196, 204), width=1)

    baselines = [55, 125, 195]
    for row_idx, baseline in enumerate(baselines):
        points = []
        for x in range(width):
            y = baseline + int((12 + row_idx * 2) * np.sin((x / (18.0 + row_idx * 2.0)) + row_idx))
            points.append((x, y))
        draw.line(points, fill=(16, 16, 16), width=2)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    result = digitize_scanned_ecg(buffer.getvalue(), duration_seconds=10.0, sample_rate_hz=250.0)
    assert result.recording.signal.shape[0] >= 3
    assert len(result.selected_regions) >= 3
    top, bottom, left, right = result.selected_regions[0]
    assert bottom - top < height * 0.35
    assert right - left > width * 0.5
    assert result.recording.metadata["trace_valid_ratio"] > 0.3
    assert result.recording.metadata["selected_strip_count"] >= 3


def test_image_digitizer_splits_3x4_layout_into_twelve_leads() -> None:
    width, height = 480, 240
    image = Image.new("RGB", (width, height), (244, 240, 238))
    draw = ImageDraw.Draw(image)

    for x in range(0, width, 24):
        draw.line([(x, 0), (x, height)], fill=(232, 196, 204), width=1)
    for y in range(0, height, 24):
        draw.line([(0, y), (width, y)], fill=(232, 196, 204), width=1)

    rows = [42, 112, 182]
    cols = 4
    cell_width = width // cols
    for row_idx, baseline in enumerate(rows):
        for col_idx in range(cols):
            left = col_idx * cell_width + 6
            right = min(width - 6, (col_idx + 1) * cell_width - 6)
            points = []
            for x in range(left, right):
                rel = x - left
                y = baseline + int(2.5 * np.sin(rel / (8.0 + col_idx)))
                qrs_center = int((right - left) * 0.42)
                if abs(rel - qrs_center) <= 2:
                    y -= 20 - row_idx
                elif abs(rel - (qrs_center + 6)) <= 2:
                    y += 8 + col_idx
                points.append((x, y))
            draw.line(points, fill=(16, 16, 16), width=2)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    result = digitize_scanned_ecg(
        buffer.getvalue(),
        duration_seconds=10.0,
        sample_rate_hz=250.0,
        layout_mode="3x4",
    )

    assert result.recording.signal.shape[0] == 12
    assert result.recording.lead_names[:4] == ["I", "aVR", "V1", "V4"]
    assert result.recording.lead_names[-1] == "V6"
    assert result.recording.metadata["parsed_lead_count"] == 12


def test_image_digitizer_twelve_lead_mode_infers_grid_and_returns_twelve_leads() -> None:
    width, height = 420, 720
    image = Image.new("RGB", (width, height), (244, 240, 238))
    draw = ImageDraw.Draw(image)

    for x in range(0, width, 24):
        draw.line([(x, 0), (x, height)], fill=(232, 196, 204), width=1)
    for y in range(0, height, 24):
        draw.line([(0, y), (width, y)], fill=(232, 196, 204), width=1)

    baselines = [30 + (row_idx * 56) for row_idx in range(12)]
    for row_idx, baseline in enumerate(baselines):
        left = 10
        right = width - 12
        points = []
        for x in range(left, right):
            rel = x - left
            y = baseline + int(1.6 * np.sin(rel / (10.5 + (row_idx * 0.12))))
            qrs_center = int((right - left) * (0.42 + (0.015 * (row_idx % 3))))
            if abs(rel - qrs_center) <= 2:
                y -= 17
            elif abs(rel - (qrs_center + 5)) <= 2:
                y += 6
            points.append((x, y))
        draw.line(points, fill=(16, 16, 16), width=2)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    result = digitize_scanned_ecg(
        buffer.getvalue(),
        duration_seconds=10.0,
        sample_rate_hz=250.0,
        layout_mode="12lead",
    )

    assert result.recording.signal.shape[0] == 12
    assert result.recording.lead_names[0] == "I"
    assert result.recording.lead_names[-1] == "V6"


def test_image_digitizer_accepts_manual_row_guides_for_twelve_lead_mode() -> None:
    width, height = 420, 720
    image = Image.new("RGB", (width, height), (244, 240, 238))
    draw = ImageDraw.Draw(image)

    for x in range(0, width, 24):
        draw.line([(x, 0), (x, height)], fill=(232, 196, 204), width=1)
    for y in range(0, height, 24):
        draw.line([(0, y), (width, y)], fill=(232, 196, 204), width=1)

    baselines = [30 + (row_idx * 56) for row_idx in range(12)]
    for row_idx, baseline in enumerate(baselines):
        left = 10
        right = width - 12
        points = []
        for x in range(left, right):
            rel = x - left
            y = baseline + int(1.4 * np.sin(rel / (11.0 + (row_idx * 0.12))))
            qrs_center = int((right - left) * 0.43)
            if abs(rel - qrs_center) <= 2:
                y -= 16
            elif abs(rel - (qrs_center + 5)) <= 2:
                y += 6
            points.append((x, y))
        draw.line(points, fill=(16, 16, 16), width=2)

    row_bands = []
    for row_idx in range(12):
        top = max(0.0, ((row_idx * 56) + 12) / height)
        bottom = min(1.0, (((row_idx + 1) * 56) + 8) / height)
        row_bands.append((top, bottom))

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    result = digitize_scanned_ecg(
        buffer.getvalue(),
        duration_seconds=10.0,
        sample_rate_hz=250.0,
        layout_mode="12lead",
        row_bands_norm=row_bands,
    )

    assert result.recording.signal.shape[0] == 12
    assert result.recording.metadata["manual_row_guides_applied"] is True


def test_normalize_trace_waveform_aligned_preserves_absolute_peak_timing() -> None:
    trace_a = np.array([18.0, 18.0, 6.0, 18.0, 18.0], dtype=float)
    trace_b = np.array([18.0, 18.0, 18.0, 6.0, 18.0], dtype=float)

    aligned_a = _normalize_trace_waveform_aligned(
        trace_a,
        region_left=100,
        region_right=105,
        timeline_left=98,
        timeline_right=110,
    )
    aligned_b = _normalize_trace_waveform_aligned(
        trace_b,
        region_left=99,
        region_right=104,
        timeline_left=98,
        timeline_right=110,
    )

    assert int(np.argmax(aligned_a)) == int(np.argmax(aligned_b))


def test_refine_cell_horizontal_bounds_trims_label_and_trailing_edge_noise() -> None:
    ink = np.zeros((24, 120), dtype=float)
    ink[:, 0:6] = 0.72
    ink[:, 18:92] = 0.88
    ink[:, 108:120] = 0.76

    left, right = _refine_cell_horizontal_bounds(ink, top=0, bottom=24, left=0, right=120)

    assert left >= 12
    assert right <= 104


def test_refine_single_column_strip_bounds_trims_lead_label_and_info_block() -> None:
    ink = np.zeros((28, 220), dtype=float)
    ink[:, 0:18] = 0.76
    ink[12:16, 28:182] = 0.9
    ink[:, 194:220] = 0.82

    left, right = _refine_single_column_strip_bounds(ink, top=0, bottom=28, left=0, right=220)

    assert left >= 18
    assert right <= 194
    assert right - left >= 120


def test_image_digitizer_respects_layout_mode_strip_limit() -> None:
    width, height = 420, 320
    image = Image.new("RGB", (width, height), (244, 240, 238))
    draw = ImageDraw.Draw(image)

    for x in range(0, width, 24):
        draw.line([(x, 0), (x, height)], fill=(232, 196, 204), width=1)
    for y in range(0, height, 24):
        draw.line([(0, y), (width, y)], fill=(232, 196, 204), width=1)

    baselines = [35, 95, 155, 215, 275]
    for row_idx, baseline in enumerate(baselines):
        points = []
        for x in range(width):
            y = baseline + int((10 + row_idx) * np.sin((x / (17.0 + row_idx)) + row_idx))
            points.append((x, y))
        draw.line(points, fill=(16, 16, 16), width=2)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    result = digitize_scanned_ecg(
        buffer.getvalue(),
        duration_seconds=10.0,
        sample_rate_hz=250.0,
        layout_mode="3+1",
    )

    assert result.recording.metadata["layout_mode"] == "3x4+1r"
    assert result.recording.metadata["layout_expected_strip_count"] == 4
    assert 1 <= result.recording.metadata["selected_strip_count"] <= 4


def test_noise_profile_strong_reduces_high_frequency_energy() -> None:
    signal = _synthetic_ecg(sample_rate_hz=500, duration_seconds=6, bpm=72)
    noisy = signal + 0.12 * np.sin(np.linspace(0, 240 * np.pi, signal.size))

    light = process_lead(noisy, 500.0, noise_profile="light")
    strong = process_lead(noisy, 500.0, noise_profile="strong")

    light_hf = float(np.std(np.diff(light.processed_signal)))
    strong_hf = float(np.std(np.diff(strong.processed_signal)))
    assert strong_hf < light_hf


def test_interpolate_trace_does_not_extrapolate_into_blank_edges() -> None:
    trace = np.array([np.nan, np.nan, 12.0, 14.0, 13.0, np.nan, np.nan], dtype=float)
    interpolated = _interpolate_trace(trace)

    assert np.isnan(interpolated[0])
    assert np.isnan(interpolated[1])
    assert np.isnan(interpolated[-1])
    assert np.isnan(interpolated[-2])
    assert np.isfinite(interpolated[2:5]).all()


def test_trim_leading_calibration_pulse_removes_rectangular_start_trace() -> None:
    trace = np.array(
        [42, 18, 18, 18, 42, 42, 42, 41, 41, 41, 40, 40, 40, 39, 40, 41, 39, 38, 37, 36, 35, 35, 35, 35, 36, 36, 36, 37, 37, 37],
        dtype=float,
    )
    trimmed = _trim_leading_calibration_pulse(trace, region_height=56)

    assert np.isnan(trimmed[:5]).all()
    assert np.isfinite(trimmed[16:]).all()


def test_split_leading_calibration_pulse_preserves_calibration_segment_metadata() -> None:
    trace = np.array(
        [42, 18, 18, 18, 42, 42, 42, 41, 41, 41, 40, 40, 40, 39, 40, 41, 39, 38, 37, 36, 35, 35, 35, 35, 36, 36, 36, 37, 37, 37],
        dtype=float,
    )
    trimmed, calibration, info = _split_leading_calibration_pulse(trace, region_height=56)

    assert info is not None
    assert info["width_px"] > 0
    assert info["height_px"] > 0
    assert np.isnan(trimmed[:5]).all()
    assert np.isfinite(calibration[:5]).any()
    assert np.isnan(calibration[20:]).all()


def test_split_leading_calibration_trace_extracts_disconnected_calibration_run() -> None:
    trace = np.array(
        [np.nan, np.nan, 50, 50, 28, 27, 27, 27, 27, 27, np.nan, np.nan, 74, 74, np.nan, np.nan, 74, 74, 75, 75, 75, 74, 74, 74, 74],
        dtype=float,
    )
    trimmed, calibration, info = _split_leading_calibration_trace(trace, region_height=56)

    assert info is not None
    assert info["width_px"] >= 10
    assert np.isnan(trimmed[2:16]).all()
    assert np.isfinite(calibration[2:10]).any()


def test_edge_artifact_suppression_flattens_large_leading_spike() -> None:
    signal = np.zeros(500, dtype=float)
    signal[:8] = -2.5
    signal[8:14] = 2.8
    signal[80:120] = 0.22
    signal[240:248] = 1.0
    signal[248:256] = -0.6

    cleaned = _suppress_edge_artifacts(signal, 500.0)

    assert np.max(np.abs(cleaned[:18])) < 0.5
    assert np.max(np.abs(cleaned[230:265])) > 0.5


def test_edge_artifact_suppression_catches_delayed_leading_spike() -> None:
    signal = np.zeros(500, dtype=float)
    signal[24:31] = -2.4
    signal[31:38] = 2.9
    signal[120:150] = 0.18
    signal[240:248] = 1.0
    signal[248:256] = -0.55

    cleaned = _suppress_edge_artifacts(signal, 500.0)

    assert np.max(np.abs(cleaned[:48])) < 0.5
    assert np.max(np.abs(cleaned[230:265])) > 0.5


def test_image_digitizer_respects_manual_crop_bounds() -> None:
    width, height = 420, 240
    image = Image.new("RGB", (width, height), (244, 240, 238))
    draw = ImageDraw.Draw(image)

    baselines = [55, 125, 195]
    for row_idx, baseline in enumerate(baselines):
        points = []
        for x in range(width):
            y = baseline + int((10 + row_idx * 2) * np.sin((x / (17.0 + row_idx)) + row_idx))
            points.append((x, y))
        draw.line(points, fill=(16, 16, 16), width=2)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    result = digitize_scanned_ecg(
        buffer.getvalue(),
        duration_seconds=10.0,
        sample_rate_hz=250.0,
        crop_bounds=(0.0, 0.32, 1.0, 0.68),
    )
    top, bottom, _, _ = result.selected_bounds

    assert result.recording.metadata["manual_crop_applied"] is True
    assert top >= int(height * 0.30)
    assert bottom <= int(height * 0.72)


def test_report_exposes_product_decision_fields() -> None:
    signal = _synthetic_ecg(bpm=60)
    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=500.0,
        source="csv",
        metadata={"sample_rate_origin": "provided"},
    )

    analysis = analyze_recording(recording)
    report = build_report(recording, analysis)

    assert set(report) == {"input", "decision", "measurements", "analysis", "workflow", "audit"}
    assert "triage_level" in report["decision"]
    assert "confidence_score" in report["decision"]
    assert "recommendations" in report["analysis"]
    assert isinstance(report["workflow"]["stages"], list)
    assert report["audit"]["schema_version"] == "2026.04-audit-v1"
    assert report["audit"]["threshold_profile"]["name"] == "heuristic_calibrated_v1"
    assert isinstance(report["audit"]["review_triggers"], list)
    assert isinstance(report["audit"]["selected_measurement_leads"], dict)
    assert any(stage["name"] == "Audit snapshot" for stage in report["workflow"]["stages"])


def test_analysis_exposes_default_calipers_and_waveform_payload() -> None:
    signal = _synthetic_ecg(sample_rate_hz=500, duration_seconds=8, bpm=60)
    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=500.0,
        source="csv",
        metadata={"sample_rate_origin": "provided"},
    )

    analysis = analyze_recording(recording)
    calipers = analysis.measurements["calipers"]

    assert calipers["rr_interval"] is not None
    assert calipers["rr_interval"]["start_sample"] < calipers["rr_interval"]["end_sample"]
    assert calipers["qrs_width"] is not None
    assert calipers["qrs_width"]["start_sample"] < calipers["qrs_width"]["end_sample"]
    assert 70.0 <= calipers["qrs_width"]["duration_ms"] <= 120.0

    waveform = build_waveform_payload(analysis, recording.sample_rate_hz)
    assert waveform["lead_name"] == "II"
    assert "raw" in waveform["signals"]
    assert "processed" in waveform["signals"]
    assert waveform["calipers"]["rr_interval"]["label"] == "RR Interval"


def test_qrs_caliper_exposes_s_wave_peak_for_representative_beat() -> None:
    signal = _synthetic_ecg_with_s_wave(sample_rate_hz=500, duration_seconds=8, bpm=60)
    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=500.0,
        source="csv",
        metadata={"sample_rate_origin": "provided"},
    )

    analysis = analyze_recording(recording)
    qrs = analysis.measurements["calipers"]["qrs_width"]
    assert qrs is not None
    assert qrs["s_peak_sample"] is not None
    assert qrs["s_peak_sample"] > qrs["peak_sample"]
    assert qrs["s_peak_sample"] <= qrs["end_sample"]
    assert qrs["s_peak_amplitude"] < 0

    waveform = build_waveform_payload(analysis, recording.sample_rate_hz)
    assert waveform["calipers"]["qrs_width"]["s_peak_sample"] == qrs["s_peak_sample"]


def test_qrs_caliper_exposes_p_wave_peak_for_representative_beat() -> None:
    signal = _synthetic_ecg_with_s_wave(sample_rate_hz=500, duration_seconds=8, bpm=60)
    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=500.0,
        source="csv",
        metadata={"sample_rate_origin": "provided"},
    )

    analysis = analyze_recording(recording)
    qrs = analysis.measurements["calipers"]["qrs_width"]
    assert qrs is not None
    assert qrs["p_peak_sample"] is not None
    assert qrs["p_peak_sample"] < qrs["peak_sample"]
    assert qrs["p_peak_amplitude"] > 0
    assert qrs["p_wave_height"] is not None
    assert qrs["p_wave_height"] > 0
    assert analysis.measurements["p_wave_height"] == qrs["p_wave_height"]

    waveform = build_waveform_payload(analysis, recording.sample_rate_hz)
    assert waveform["calipers"]["qrs_width"]["p_peak_sample"] == qrs["p_peak_sample"]
    assert waveform["calipers"]["qrs_width"]["p_wave_height"] == qrs["p_wave_height"]


def test_qrs_caliper_exposes_t_wave_peak_for_representative_beat() -> None:
    signal = _synthetic_ecg_with_s_wave(sample_rate_hz=500, duration_seconds=8, bpm=60)
    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=500.0,
        source="csv",
        metadata={"sample_rate_origin": "provided"},
    )

    analysis = analyze_recording(recording)
    qrs = analysis.measurements["calipers"]["qrs_width"]
    assert qrs is not None
    assert qrs["t_peak_sample"] is not None
    assert qrs["t_peak_sample"] > qrs["s_peak_sample"]
    assert qrs["t_peak_amplitude"] > 0

    waveform = build_waveform_payload(analysis, recording.sample_rate_hz)
    assert waveform["calipers"]["qrs_width"]["t_peak_sample"] == qrs["t_peak_sample"]


def test_analysis_computes_interval_measurements_from_wave_markers() -> None:
    signal = _synthetic_ecg_with_s_wave(sample_rate_hz=500, duration_seconds=8, bpm=60)
    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=500.0,
        source="csv",
        metadata={"sample_rate_origin": "provided"},
    )

    analysis = analyze_recording(recording)
    measurements = analysis.measurements
    qrs = measurements["calipers"]["qrs_width"]

    assert qrs is not None
    assert qrs["p_onset_sample"] is not None
    assert qrs["p_offset_sample"] is not None
    assert qrs["t_offset_sample"] is not None
    assert qrs["p_onset_sample"] < qrs["p_peak_sample"] < qrs["p_offset_sample"] < qrs["peak_sample"]
    assert qrs["t_peak_sample"] < qrs["t_offset_sample"]

    assert measurements["p_duration_ms"] is not None
    assert measurements["pr_interval_ms"] is not None
    assert measurements["qt_interval_ms"] is not None
    assert measurements["qtc_ms"] is not None
    assert 40.0 <= measurements["p_duration_ms"] <= 180.0
    assert 80.0 <= measurements["pr_interval_ms"] <= 260.0
    assert measurements["qt_interval_ms"] > measurements["qrs_width_ms"]
    assert measurements["qtc_ms"] >= measurements["qt_interval_ms"]


def test_qrs_caliper_avoids_large_edge_artifact_and_prefers_representative_beat() -> None:
    signal = _synthetic_ecg(sample_rate_hz=500, duration_seconds=8, bpm=60)
    signal[:18] -= 6.0
    signal[18:36] += 4.0

    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=500.0,
        source="csv",
        metadata={"sample_rate_origin": "provided"},
    )

    analysis = analyze_recording(recording)
    qrs = analysis.measurements["calipers"]["qrs_width"]

    assert qrs is not None
    assert qrs["peak_sample"] > 400


def test_narrow_qrs_gets_small_terminal_tail_allowance() -> None:
    fs = 500
    length = fs * 8
    signal = np.zeros(length, dtype=float)
    for pos in range(fs, length - fs, fs):
        samples = np.arange(length) - pos
        signal += 1.10 * np.exp(-0.5 * (samples / 3.0) ** 2)
        signal += -0.25 * np.exp(-0.5 * ((samples - 9.0) / 4.0) ** 2)
    recording = ECGRecording(
        lead_names=["II"],
        signal=signal[np.newaxis, :],
        sample_rate_hz=float(fs),
        source="csv",
        metadata={"sample_rate_origin": "provided"},
    )

    analysis = analyze_recording(recording)
    qrs = analysis.measurements["calipers"]["qrs_width"]

    assert qrs is not None
    assert qrs["duration_ms"] >= 76.0
    assert qrs["end_sample"] - qrs["peak_sample"] >= 16


def test_lead_confidence_plot_renders_for_multilead_recording() -> None:
    lead_i = _synthetic_ecg(sample_rate_hz=500, duration_seconds=6, bpm=60)
    lead_ii = 0.75 * _synthetic_ecg(sample_rate_hz=500, duration_seconds=6, bpm=72)
    lead_iii = 0.55 * _synthetic_ecg(sample_rate_hz=500, duration_seconds=6, bpm=90)
    recording = ECGRecording(
        lead_names=["I", "II", "III"],
        signal=np.vstack([lead_i, lead_ii, lead_iii]),
        sample_rate_hz=500.0,
        source="csv",
        metadata={"sample_rate_origin": "provided"},
    )

    plot_uri = render_lead_confidence_plot(recording)

    assert plot_uri.startswith("data:image/png;base64,")


def test_analysis_exposes_per_lead_summaries_for_all_signals() -> None:
    lead_i = _synthetic_ecg(sample_rate_hz=500, duration_seconds=6, bpm=60)
    lead_ii = 0.85 * _synthetic_ecg_with_s_wave(sample_rate_hz=500, duration_seconds=6, bpm=72)
    lead_iii = 0.55 * _synthetic_ecg(sample_rate_hz=500, duration_seconds=6, bpm=90)
    recording = ECGRecording(
        lead_names=["I", "II", "III"],
        signal=np.vstack([lead_i, lead_ii, lead_iii]),
        sample_rate_hz=500.0,
        source="csv",
        metadata={"sample_rate_origin": "provided"},
    )

    analysis = analyze_recording(recording)
    lead_analyses = analysis.measurements["lead_analyses"]

    assert len(lead_analyses) == 3
    assert [lead["lead_name"] for lead in lead_analyses] == ["I", "II", "III"]
    assert all("detected_beats" in lead for lead in lead_analyses)
    assert all("confidence_score" in lead for lead in lead_analyses)
    assert all("calipers" in lead for lead in lead_analyses)
    assert analysis.metadata["lead_count_analyzed"] == 3


def test_build_all_waveform_payloads_returns_each_lead_signal() -> None:
    lead_i = _synthetic_ecg(sample_rate_hz=500, duration_seconds=6, bpm=60)
    lead_ii = 0.85 * _synthetic_ecg_with_s_wave(sample_rate_hz=500, duration_seconds=6, bpm=72)
    lead_iii = 0.55 * _synthetic_ecg(sample_rate_hz=500, duration_seconds=6, bpm=90)
    recording = ECGRecording(
        lead_names=["I", "II", "III"],
        signal=np.vstack([lead_i, lead_ii, lead_iii]),
        sample_rate_hz=500.0,
        source="csv",
        metadata={"sample_rate_origin": "provided"},
    )

    analysis = analyze_recording(recording)
    lead_waveforms = build_all_waveform_payloads(recording, analysis)

    assert len(lead_waveforms) == 3
    assert [lead["lead_name"] for lead in lead_waveforms] == ["I", "II", "III"]
    assert all("raw" in lead["signals"] for lead in lead_waveforms)
    assert all("processed" in lead["signals"] for lead in lead_waveforms)
