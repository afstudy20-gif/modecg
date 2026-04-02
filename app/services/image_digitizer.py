from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy import ndimage, signal

from app.models import DigitizedImageResult, ECGRecording
from app.services.signal_processing import process_lead


LAYOUT_MODE_CATALOG: dict[str, dict[str, object]] = {
    "auto": {"label": "Auto detect", "strip_count": None, "aliases": ["AUTO"]},
    "3x4": {"label": "3x4", "strip_count": 3, "aliases": ["3X4"]},
    "3x4+1r": {"label": "3x4 + 1R", "strip_count": 4, "aliases": ["3X4+1R", "3+1"]},
    "3x4+3r": {"label": "3x4 + 3R", "strip_count": 6, "aliases": ["3X4+3R", "3+3"]},
    "3x4+st": {"label": "3x4 + ST", "strip_count": 3, "aliases": ["3X4ST", "3X4+ST", "3X4 ST"]},
    "3x4+1r+st": {"label": "3x4 + 1R + ST", "strip_count": 4, "aliases": ["3X4+1RST", "3X4 1R ST", "3X4+1R ST"]},
    "6x2": {"label": "6x2", "strip_count": 6, "aliases": ["6X2", "6", "6+6"]},
    "6x2+1r": {"label": "6x2 + 1R", "strip_count": 7, "aliases": ["6X2+1R", "6+1R"]},
    "12lead": {
        "label": "12 derivations",
        "strip_count": 12,
        "aliases": ["12", "12LEAD", "12LEADS", "12DERIVATIONS", "12DERIVATION", "12CH", "12CHANNEL"],
    },
    "4x3": {"label": "4x3", "strip_count": 3, "aliases": ["4X3"]},
    "4x3+1r": {"label": "4x3 + 1R", "strip_count": 4, "aliases": ["4X3+1R", "4X3+1"]},
    "4x3+2r": {"label": "4x3 + 2R", "strip_count": 5, "aliases": ["4X3+2R", "4X3+2RHYTHMS"]},
    "4x2": {"label": "4x2", "strip_count": 4, "aliases": ["4X2", "ECG4X2"]},
    "5x2": {"label": "5x2", "strip_count": 5, "aliases": ["5X2", "5 BY 2S", "5BY2S"]},
    "5x2+1r": {"label": "5x2 + 1R", "strip_count": 6, "aliases": ["5X2+1R", "5 BY 2S + 1 RHYTHM LD", "5BY2S+1R"]},
    "5x2+3r": {"label": "5x2 + 3R", "strip_count": 8, "aliases": ["5X2+3R", "5 BY 2S + 3 RHYTHM LDS", "5BY2S+3R"]},
    "5x10": {"label": "5x10", "strip_count": 5, "aliases": ["5X10", "5 BY 10S", "5BY10S"]},
    "3x5": {"label": "3x5", "strip_count": 3, "aliases": ["3X5"]},
    "3x5+1r": {"label": "3x5 + 1R", "strip_count": 4, "aliases": ["3X5+1R", "3X5 1R"]},
    "3x5+3r": {"label": "3x5 + 3R", "strip_count": 6, "aliases": ["3X5+3R", "3X5 3R"]},
    "4x4": {"label": "4x4", "strip_count": 4, "aliases": ["4X4"]},
    "4x4+1r": {"label": "4x4 + 1R", "strip_count": 5, "aliases": ["4X4+1R", "4X4 1R"]},
    "6x3": {"label": "6x3", "strip_count": 6, "aliases": ["6X3"]},
    "6x3+1r": {"label": "6x3 + 1R", "strip_count": 7, "aliases": ["6X3+1R", "6X3 1R"]},
    "3x5+1x3+1r": {"label": "3x5 + 1x3 + 1R", "strip_count": 4, "aliases": ["3X5+1X3+1R", "3X5 + 1X3 1R"]},
    "3x4+2x3+1r": {"label": "3x4 + 2x3 + 1R", "strip_count": 6, "aliases": ["3X4+2X3+1R", "3X4 + 2X3 1R"]},
    "3x4+3x2": {"label": "3x4 + 3x2", "strip_count": 6, "aliases": ["3X4+3X2", "3X4 + 3X2"]},
    "3ch": {"label": "3-channel", "strip_count": 3, "aliases": ["3 CH", "3CH"]},
    "3ch+rhythm": {"label": "3-channel + rhythm", "strip_count": 4, "aliases": ["3 CH + RHYTHM", "3CH+RHYTHM", "3 CH + RHYTHM LEAD"]},
    "3ch+rhythm+average": {
        "label": "3-channel + rhythm + average",
        "strip_count": 4,
        "aliases": ["3 CH RHYTHM + AVERAGE", "3CH+RHYTHM+AVERAGE", "3 CH + RHYTHM + AVERAGE"],
    },
    "6ch": {"label": "6-channel", "strip_count": 6, "aliases": ["6 CH", "6CH"]},
    "1r": {"label": "1 rhythm lead", "strip_count": 1, "aliases": ["1 R", "1 RHYTHM", "1R"]},
    "3r": {"label": "3 rhythm leads", "strip_count": 3, "aliases": ["3 R", "3 RHYTHM", "3R"]},
    "8r": {"label": "8 rhythm leads", "strip_count": 8, "aliases": ["8 R", "8 RHYTHM", "8R"]},
    "12r": {"label": "12 rhythm leads", "strip_count": 12, "aliases": ["12 R", "12 RHYTHM", "12R", "12 RHYTHM LEADS"]},
    "ii-v1-v5": {"label": "II-V1-V5", "strip_count": 3, "aliases": ["II-V1-V5"]},
    "swedish1": {"label": "Swedish Format 1", "strip_count": 4, "aliases": ["SWEDISH FORMAT 1", "SWEDISH1"]},
    "swedish2": {"label": "Swedish Format 2", "strip_count": 4, "aliases": ["SWEDISH FORMAT 2", "SWEDISH2"]},
}

STANDARD_12_LEAD_LAYOUTS: dict[str, dict[str, object]] = {
    "12lead": {
        "lead_rows": 12,
        "lead_cols": 1,
        "rhythm_rows": 0,
        "lead_names": [
            ["I"],
            ["II"],
            ["III"],
            ["aVR"],
            ["aVL"],
            ["aVF"],
            ["V1"],
            ["V2"],
            ["V3"],
            ["V4"],
            ["V5"],
            ["V6"],
        ],
    },
    "3x4": {
        "lead_rows": 3,
        "lead_cols": 4,
        "rhythm_rows": 0,
        "lead_names": [
            ["I", "aVR", "V1", "V4"],
            ["II", "aVL", "V2", "V5"],
            ["III", "aVF", "V3", "V6"],
        ],
    },
    "3x4+1r": {
        "lead_rows": 3,
        "lead_cols": 4,
        "rhythm_rows": 1,
        "lead_names": [
            ["I", "aVR", "V1", "V4"],
            ["II", "aVL", "V2", "V5"],
            ["III", "aVF", "V3", "V6"],
        ],
        "rhythm_names": ["Rhythm 1"],
    },
    "3x4+3r": {
        "lead_rows": 3,
        "lead_cols": 4,
        "rhythm_rows": 3,
        "lead_names": [
            ["I", "aVR", "V1", "V4"],
            ["II", "aVL", "V2", "V5"],
            ["III", "aVF", "V3", "V6"],
        ],
        "rhythm_names": ["Rhythm 1", "Rhythm 2", "Rhythm 3"],
    },
    "4x3": {
        "lead_rows": 4,
        "lead_cols": 3,
        "rhythm_rows": 0,
        "lead_names": [
            ["I", "II", "III"],
            ["aVR", "aVL", "aVF"],
            ["V1", "V2", "V3"],
            ["V4", "V5", "V6"],
        ],
    },
    "4x3+1r": {
        "lead_rows": 4,
        "lead_cols": 3,
        "rhythm_rows": 1,
        "lead_names": [
            ["I", "II", "III"],
            ["aVR", "aVL", "aVF"],
            ["V1", "V2", "V3"],
            ["V4", "V5", "V6"],
        ],
        "rhythm_names": ["Rhythm 1"],
    },
    "6x2": {
        "lead_rows": 6,
        "lead_cols": 2,
        "rhythm_rows": 0,
        "lead_names": [
            ["I", "aVR"],
            ["II", "aVL"],
            ["III", "aVF"],
            ["V1", "V4"],
            ["V2", "V5"],
            ["V3", "V6"],
        ],
    },
    "6x2+1r": {
        "lead_rows": 6,
        "lead_cols": 2,
        "rhythm_rows": 1,
        "lead_names": [
            ["I", "aVR"],
            ["II", "aVL"],
            ["III", "aVF"],
            ["V1", "V4"],
            ["V2", "V5"],
            ["V3", "V6"],
        ],
        "rhythm_names": ["Rhythm 1"],
    },
}


def digitize_scanned_ecg(
    image_bytes: bytes,
    duration_seconds: float = 10.0,
    sample_rate_hz: float = 500.0,
    crop_bounds: tuple[float, float, float, float] | None = None,
    layout_mode: str | None = None,
    row_bands_norm: list[tuple[float, float]] | None = None,
) -> DigitizedImageResult:
    if duration_seconds <= 0 or sample_rate_hz <= 0:
        raise ValueError("Duration and sample rate must be positive.")

    image = Image.open(io.BytesIO(image_bytes)).convert("L")
    normalized_layout_mode = _normalize_layout_mode(layout_mode)
    expected_strip_count = _layout_expected_strip_count(normalized_layout_mode)
    layout_label = _layout_label(normalized_layout_mode)
    grayscale = np.asarray(image, dtype=float) / 255.0
    corrected_grayscale = _correct_background(grayscale)
    image_height, image_width = corrected_grayscale.shape
    crop_top, crop_bottom, crop_left, crop_right = _resolve_crop_bounds((image_height, image_width), crop_bounds)
    crop_corrected = corrected_grayscale[crop_top:crop_bottom, crop_left:crop_right]
    ink = _build_ink_map(crop_corrected)
    candidate_regions: list[dict] = []
    manual_row_bands_local = _resolve_manual_row_bands(
        row_bands_norm,
        crop_top=crop_top,
        crop_bottom=crop_bottom,
        image_height=image_height,
    )

    for top, bottom, left, right in _find_candidate_regions(ink):
        region = _trace_region_candidate(
            ink=ink,
            top=top,
            bottom=bottom,
            left=left,
            right=right,
            crop_top=crop_top,
            crop_left=crop_left,
            image_height=image_height,
            image_width=image_width,
            min_trace_span_ratio=0.35,
        )
        if region is not None:
            candidate_regions.append(region)

    selected_regions = _select_layout_regions(
        candidate_regions=candidate_regions,
        ink=ink,
        crop_top=crop_top,
        crop_left=crop_left,
        image_height=image_height,
        image_width=image_width,
        layout_mode=normalized_layout_mode,
        manual_row_bands=manual_row_bands_local,
    )
    if not selected_regions:
        raise ValueError("Could not trace a usable waveform from the scanned ECG.")

    selected_regions = sorted(selected_regions, key=lambda item: (item["bounds"][0], item["bounds"][2]))
    primary_bounds = selected_regions[0]["bounds"]
    primary_ratio = max(region["valid_ratio"] for region in selected_regions)
    selected_strip_count = _count_vertical_bands([region["bounds"] for region in selected_regions])
    crop_width = max(1, crop_right - crop_left)
    effective_duration_seconds = max(duration_seconds * (crop_width / max(image_width, 1)), 1.5)
    target_samples = max(int(round(effective_duration_seconds * sample_rate_hz)), 32)

    full_mask = np.zeros_like(corrected_grayscale, dtype=bool)
    aggregate_trace = np.full(image_width, np.nan, dtype=float)
    trace_segments: list[np.ndarray] = []
    calibration_segments: list[np.ndarray] = []
    digitized_signals: list[np.ndarray] = []
    lead_names: list[str] = []
    calibration_infos: list[dict[str, float | int]] = []

    sync_timeline = _resolve_shared_timeline_bounds(selected_regions, normalized_layout_mode)

    for idx, region in enumerate(selected_regions, start=1):
        top, bottom, left, right = region["bounds"]
        trace_y_local = _keep_primary_trace_run(_interpolate_trace(region["trace_local"]))
        if sync_timeline is not None:
            normalized = _normalize_trace_waveform_aligned(
                trace_y_local,
                region_left=int(left),
                region_right=int(right),
                timeline_left=int(sync_timeline[0]),
                timeline_right=int(sync_timeline[1]),
            )
        else:
            normalized = _normalize_trace_waveform(trace_y_local)
        digitized = _resample_trace_waveform(normalized, target_samples, float(sample_rate_hz))
        digitized_signals.append(digitized)
        lead_names.append(str(region.get("lead_name") or f"scanned_strip_{idx}"))

        full_mask[top:bottom, left:right] |= region["mask_local"]
        trace_full = np.full(image_width, np.nan, dtype=float)
        trace_idx = np.flatnonzero(np.isfinite(trace_y_local))
        trace_full[left + trace_idx] = trace_y_local[trace_idx] + top
        trace_segments.append(trace_full)

        calibration_full = np.full(image_width, np.nan, dtype=float)
        calibration_local = np.asarray(region.get("calibration_local"), dtype=float)
        region_top, region_left = region["region_offset"]
        calibration_idx = np.flatnonzero(np.isfinite(calibration_local))
        if calibration_idx.size:
            calibration_full[region_left + calibration_idx] = calibration_local[calibration_idx] + region_top
            calibration_segments.append(calibration_full)
            calibration_info = dict(region.get("calibration_info") or {})
            calibration_info.update(
                {
                    "strip_index": idx,
                    "top_px": int(region_top + np.nanmin(calibration_local[calibration_idx])),
                    "bottom_px": int(region_top + np.nanmax(calibration_local[calibration_idx])),
                    "left_px": int(region_left + calibration_idx[0]),
                    "right_px": int(region_left + calibration_idx[-1] + 1),
                }
            )
            calibration_infos.append(calibration_info)
        if idx == 1:
            aggregate_trace = trace_full

    primary_calibration = calibration_infos[0] if calibration_infos else {}
    recording = ECGRecording(
        lead_names=lead_names,
        signal=np.vstack(digitized_signals),
        sample_rate_hz=float(sample_rate_hz),
        source="image",
        metadata={
            "duration_seconds": float(duration_seconds),
            "effective_duration_seconds": round(float(effective_duration_seconds), 3),
            "original_width_px": int(grayscale.shape[1]),
            "original_height_px": int(grayscale.shape[0]),
            "trace_valid_ratio": round(primary_ratio, 4),
            "background_correction_applied": True,
            "manual_crop_applied": crop_bounds is not None,
            "manual_crop_top_px": int(crop_top),
            "manual_crop_bottom_px": int(crop_bottom),
            "manual_crop_left_px": int(crop_left),
            "manual_crop_right_px": int(crop_right),
            "selected_strip_count": int(selected_strip_count),
            "parsed_lead_count": int(len(digitized_signals)),
            "layout_mode": normalized_layout_mode,
            "layout_label": layout_label,
            "layout_expected_strip_count": int(expected_strip_count) if expected_strip_count is not None else "auto",
            "selected_top_px": int(primary_bounds[0]),
            "selected_bottom_px": int(primary_bounds[1]),
            "selected_left_px": int(primary_bounds[2]),
            "selected_right_px": int(primary_bounds[3]),
            "calibration_detected": bool(calibration_infos),
            "calibration_segment_count": int(len(calibration_infos)),
            "primary_calibration_strip_index": int(primary_calibration.get("strip_index", 0)),
            "primary_calibration_width_px": int(primary_calibration.get("width_px", 0)),
            "primary_calibration_height_px": int(primary_calibration.get("height_px", 0)),
            "manual_row_guides_applied": bool(manual_row_bands_local),
            "beat_sync_applied": bool(sync_timeline is not None),
        },
    )
    return DigitizedImageResult(
        recording=recording,
        grayscale=grayscale,
        corrected_grayscale=corrected_grayscale,
        mask=full_mask,
        trace_y=aggregate_trace,
        selected_bounds=primary_bounds,
        trace_segments=trace_segments,
        calibration_segments=calibration_segments,
        selected_regions=[region["bounds"] for region in selected_regions],
    )


def _correct_background(grayscale: np.ndarray) -> np.ndarray:
    x = np.asarray(grayscale, dtype=float)
    if float(np.mean(x)) < 0.45:
        x = 1.0 - x

    x = ndimage.gaussian_filter(x, sigma=0.8)
    background_sigma = max(12.0, min(x.shape) / 10.0)
    background = ndimage.gaussian_filter(x, sigma=background_sigma)
    flattened = x / np.clip(background, 1e-3, None)

    low, high = np.percentile(flattened, [2.0, 99.5])
    if high <= low:
        normalized = np.clip(flattened, 0.0, 1.0)
    else:
        normalized = np.clip((flattened - low) / (high - low), 0.0, 1.0)

    return normalized


def _resolve_crop_bounds(
    shape: tuple[int, int],
    crop_bounds: tuple[float, float, float, float] | None,
) -> tuple[int, int, int, int]:
    height, width = shape
    if crop_bounds is None:
        return 0, height, 0, width

    left, top, right, bottom = crop_bounds
    left = float(np.clip(left, 0.0, 1.0))
    top = float(np.clip(top, 0.0, 1.0))
    right = float(np.clip(right, 0.0, 1.0))
    bottom = float(np.clip(bottom, 0.0, 1.0))
    if right <= left or bottom <= top:
        return 0, height, 0, width

    px_left = int(np.floor(left * width))
    px_top = int(np.floor(top * height))
    px_right = int(np.ceil(right * width))
    px_bottom = int(np.ceil(bottom * height))

    px_left = int(np.clip(px_left, 0, width - 2))
    px_top = int(np.clip(px_top, 0, height - 2))
    px_right = int(np.clip(px_right, px_left + 2, width))
    px_bottom = int(np.clip(px_bottom, px_top + 2, height))
    return px_top, px_bottom, px_left, px_right


def _build_ink_map(corrected_grayscale: np.ndarray) -> np.ndarray:
    ink = 1.0 - corrected_grayscale
    ink = ndimage.gaussian_filter(ink, sigma=0.9)
    horizontal_grid = ndimage.grey_opening(ink, size=(1, 21))
    vertical_grid = ndimage.grey_opening(ink, size=(17, 1))
    suppressed = ink - (0.35 * np.maximum(horizontal_grid, vertical_grid))
    return np.clip(suppressed, 0.0, 1.0)


def _find_candidate_regions(ink: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = ink.shape
    row_activity = ndimage.gaussian_filter1d(np.mean(ink, axis=1), sigma=max(1.0, height / 140.0))
    row_threshold = float(np.percentile(row_activity, 58))
    row_mask = row_activity >= row_threshold

    regions: list[tuple[int, int, int, int]] = []
    row_margin = max(4, int(round(height * 0.018)))
    min_band_height = max(18, int(round(height * 0.08)))
    min_segment_width = max(40, int(round(width * 0.16)))

    for start, stop in _mask_runs(row_mask, min_length=min_band_height):
        top = max(0, start - row_margin)
        bottom = min(height, stop + row_margin)
        band = ink[top:bottom, :]
        if band.size == 0:
            continue

        col_activity = ndimage.gaussian_filter1d(np.mean(band, axis=0), sigma=max(1.0, width / 180.0))
        col_threshold = float(np.percentile(col_activity, 54))
        col_mask = col_activity >= col_threshold
        segments = _mask_runs(col_mask, min_length=min_segment_width)
        if not segments:
            segments = [(0, width)]

        for left, right in segments:
            left = max(0, left - 4)
            right = min(width, right + 4)
            if right - left >= min_segment_width:
                regions.append((top, bottom, left, right))

    if not regions:
        regions.append((0, height, 0, width))
    return regions


def _mask_runs(mask: np.ndarray, min_length: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start = None
    for idx, active in enumerate(mask.astype(bool)):
        if active and start is None:
            start = idx
        elif not active and start is not None:
            if idx - start >= min_length:
                runs.append((start, idx))
            start = None
    if start is not None and len(mask) - start >= min_length:
        runs.append((start, len(mask)))
    return runs


def _trace_region_candidate(
    ink: np.ndarray,
    top: int,
    bottom: int,
    left: int,
    right: int,
    crop_top: int,
    crop_left: int,
    image_height: int,
    image_width: int,
    min_trace_span_ratio: float = 0.35,
) -> dict | None:
    try:
        region_ink = ink[top:bottom, left:right]
        if region_ink.size == 0:
            return None

        region_best = _trace_best_region(region_ink)
        if region_best is None:
            return None

        mask_local, trace_local, valid_ratio = region_best
        trace_local, calibration_local, calibration_info = _split_leading_calibration_trace(trace_local, region_ink.shape[0])
        trace_local = _keep_primary_trace_run(_interpolate_trace(trace_local))
        trace_local, calibration_fallback, calibration_fallback_info = _split_leading_calibration_pulse(trace_local, region_ink.shape[0])
        if calibration_fallback_info is not None:
            calibration_idx = np.flatnonzero(np.isfinite(calibration_fallback))
            if calibration_idx.size:
                calibration_local[calibration_idx] = calibration_fallback[calibration_idx]
            calibration_info = calibration_fallback_info if calibration_info is None else calibration_info
        trace_start, trace_end = _trace_bounds(trace_local)
        if trace_start is None or trace_end is None:
            return None

        trace_span_width = trace_end - trace_start + 1
        region_width = max(1, right - left)
        trace_span_ratio = trace_span_width / region_width
        if trace_span_ratio < min_trace_span_ratio:
            return None

        continuity = _trace_continuity(trace_local, region_ink.shape[0])
        width_ratio = (right - left) / max(image_width, 1)
        height_ratio = (bottom - top) / max(image_height, 1)
        amplitude_span = _trace_span_ratio(trace_local, region_ink.shape[0])
        waveform_likeness = _trace_waveform_likeness(trace_local, region_ink.shape[0])
        score = (
            (2.0 * valid_ratio)
            + (0.95 * continuity)
            + (0.55 * width_ratio)
            + (0.55 * trace_span_ratio)
            + (0.35 * amplitude_span)
            + (0.55 * waveform_likeness)
            - (0.2 * height_ratio)
        )

        return {
            "score": float(score),
            "valid_ratio": float(valid_ratio),
            "mask_local": mask_local[:, trace_start : trace_end + 1],
            "trace_local": trace_local[trace_start : trace_end + 1],
            "calibration_local": calibration_local,
            "calibration_info": calibration_info,
            "region_offset": (crop_top + top, crop_left + left),
            "seed_bounds_local": (top, bottom, left, right),
            "window_bounds": (crop_top + top, crop_top + bottom, crop_left + left, crop_left + right),
            "bounds": (crop_top + top, crop_top + bottom, crop_left + left + trace_start, crop_left + left + trace_end + 1),
        }
    except ValueError:
        return None


def _select_layout_regions(
    candidate_regions: list[dict],
    ink: np.ndarray,
    crop_top: int,
    crop_left: int,
    image_height: int,
    image_width: int,
    layout_mode: str,
    manual_row_bands: list[tuple[int, int]] | None = None,
) -> list[dict]:
    layout_spec = _resolve_layout_spec(layout_mode, candidate_regions)
    if not layout_spec:
        return _select_diverse_regions(candidate_regions, layout_mode=layout_mode)
    single_column_layout = int(layout_spec.get("lead_cols", 1)) == 1
    active_top, active_bottom, active_left, active_right = _estimate_active_grid_bounds(
        [] if single_column_layout else candidate_regions,
        ink,
    )
    lead_row_count = int(layout_spec["lead_rows"])
    total_rows = lead_row_count + int(layout_spec.get("rhythm_rows", 0))
    row_boundaries = np.linspace(active_top, active_bottom, max(total_rows, 1) + 1)
    lead_names = list(layout_spec.get("lead_names", []))
    selected: list[dict] = []
    row_regions: list[dict | None] = []

    def band_bounds(band_idx: int) -> tuple[int, int]:
        if manual_row_bands and band_idx < len(manual_row_bands):
            band_top, band_bottom = manual_row_bands[band_idx]
            band_top = int(np.clip(band_top, 0, ink.shape[0] - 1))
            band_bottom = int(np.clip(max(band_top + 12, band_bottom), band_top + 12, ink.shape[0]))
            return band_top, band_bottom
        band_top = int(round(row_boundaries[band_idx]))
        band_bottom = int(round(row_boundaries[band_idx + 1]))
        if single_column_layout:
            band_height = max(1, band_bottom - band_top)
            band_pad = max(1, int(round(band_height * 0.03)))
            band_top = max(0, band_top - band_pad)
            band_bottom = min(ink.shape[0], band_bottom + band_pad)
        if band_bottom - band_top < 12:
            band_bottom = min(ink.shape[0], band_top + 12)
        return band_top, band_bottom

    if single_column_layout:
        return _select_stacked_single_column_regions(
            layout_spec=layout_spec,
            ink=ink,
            crop_top=crop_top,
            crop_left=crop_left,
            image_height=image_height,
            image_width=image_width,
            active_left=active_left,
            active_right=active_right,
            band_bounds=band_bounds,
        )

    for row_idx in range(lead_row_count):
        row_top, row_bottom = band_bounds(row_idx)
        row_regions.append(
            _trace_region_candidate(
                ink=ink,
                top=row_top,
                bottom=row_bottom,
                left=active_left,
                right=active_right,
                crop_top=crop_top,
                crop_left=crop_left,
                image_height=image_height,
                image_width=image_width,
                min_trace_span_ratio=0.16,
            )
        )

    for row_idx in range(lead_row_count):
        top, bottom = band_bounds(row_idx)
        col_count = int(layout_spec["lead_cols"])
        total_width = max(1, active_right - active_left)
        for col_idx in range(col_count):
            cell_left = int(round(active_left + (col_idx * total_width) / col_count))
            cell_right = int(round(active_left + ((col_idx + 1) * total_width) / col_count))
            if cell_right - cell_left < 12:
                continue
            cell_pad = max(1, int(round((cell_right - cell_left) * 0.03)))
            edge_trim = max(0, int(round((cell_right - cell_left) * 0.06)))
            if col_idx == 0:
                cell_left += edge_trim
            if col_idx == col_count - 1:
                cell_right -= edge_trim
            cell_left_padded = max(0, cell_left + cell_pad)
            cell_right_padded = min(ink.shape[1], max(cell_left_padded + 8, cell_right - cell_pad))
            fallback_left_padded = cell_left_padded
            fallback_right_padded = cell_right_padded
            if single_column_layout:
                cell_left_padded, cell_right_padded = _refine_single_column_strip_bounds(
                    ink=ink,
                    top=top,
                    bottom=bottom,
                    left=cell_left_padded,
                    right=cell_right_padded,
                )
            else:
                cell_left_padded, cell_right_padded = _refine_cell_horizontal_bounds(
                    ink=ink,
                    top=top,
                    bottom=bottom,
                    left=cell_left_padded,
                    right=cell_right_padded,
                )
            clipped_region = _clip_region_to_cell(
                row_region=row_regions[row_idx],
                cell_left=cell_left_padded,
                cell_right=cell_right_padded,
                crop_left=crop_left,
            )
            direct_region = _trace_region_candidate(
                ink=ink,
                top=top,
                bottom=bottom,
                left=cell_left_padded,
                right=cell_right_padded,
                crop_top=crop_top,
                crop_left=crop_left,
                image_height=image_height,
                image_width=image_width,
                min_trace_span_ratio=0.06,
            )
            region = _prefer_region_candidate(clipped_region, direct_region)
            if region is None and single_column_layout:
                fallback_region = _trace_region_candidate(
                    ink=ink,
                    top=top,
                    bottom=bottom,
                    left=fallback_left_padded,
                    right=fallback_right_padded,
                    crop_top=crop_top,
                    crop_left=crop_left,
                    image_height=image_height,
                    image_width=image_width,
                    min_trace_span_ratio=0.035,
                )
                region = _prefer_region_candidate(fallback_region, region)
            if region is None:
                continue
            if row_idx < len(lead_names) and col_idx < len(lead_names[row_idx]):
                region["lead_name"] = str(lead_names[row_idx][col_idx])
            selected.append(region)

    rhythm_names = list(layout_spec.get("rhythm_names", []))
    for row_idx in range(int(layout_spec.get("rhythm_rows", 0))):
        band_idx = lead_row_count + row_idx
        top, bottom = band_bounds(band_idx)
        region = _trace_region_candidate(
            ink=ink,
            top=top,
            bottom=bottom,
            left=active_left,
            right=active_right,
            crop_top=crop_top,
            crop_left=crop_left,
            image_height=image_height,
            image_width=image_width,
            min_trace_span_ratio=0.2,
        )
        if region is None:
            continue
        region["lead_name"] = rhythm_names[row_idx] if row_idx < len(rhythm_names) else f"Rhythm {row_idx + 1}"
        selected.append(region)

    if not selected:
        return _select_diverse_regions(candidate_regions, layout_mode=layout_mode)
    return selected


def _select_stacked_single_column_regions(
    layout_spec: dict[str, object],
    ink: np.ndarray,
    crop_top: int,
    crop_left: int,
    image_height: int,
    image_width: int,
    active_left: int,
    active_right: int,
    band_bounds,
) -> list[dict]:
    selected: list[dict] = []
    lead_names = list(layout_spec.get("lead_names", []))
    total_width = max(1, active_right - active_left)
    edge_trim = max(2, int(round(total_width * 0.02)))
    base_left = max(0, active_left + edge_trim)
    base_right = min(ink.shape[1], max(base_left + 8, active_right - edge_trim))
    lead_row_count = int(layout_spec["lead_rows"])

    for row_idx in range(lead_row_count):
        top, bottom = band_bounds(row_idx)
        row_height = max(12, bottom - top)
        candidate_windows: list[tuple[int, int, float]] = []
        for trim_ratio, span_ratio in ((0.18, 0.05), (0.12, 0.045), (0.06, 0.04), (0.0, 0.03)):
            trim = int(round(row_height * trim_ratio))
            window_top = max(0, top + trim)
            window_bottom = min(ink.shape[0], bottom - trim)
            if window_bottom - window_top < 12:
                window_top = top
                window_bottom = bottom
            candidate_windows.append((window_top, window_bottom, span_ratio))

        region = None
        for window_top, window_bottom, span_ratio in candidate_windows:
            refined_left, refined_right = _refine_single_column_strip_bounds(
                ink=ink,
                top=window_top,
                bottom=window_bottom,
                left=base_left,
                right=base_right,
            )
            strict_region = _trace_region_candidate(
                ink=ink,
                top=window_top,
                bottom=window_bottom,
                left=refined_left,
                right=refined_right,
                crop_top=crop_top,
                crop_left=crop_left,
                image_height=image_height,
                image_width=image_width,
                min_trace_span_ratio=span_ratio,
            )
            relaxed_region = _trace_region_candidate(
                ink=ink,
                top=window_top,
                bottom=window_bottom,
                left=base_left,
                right=base_right,
                crop_top=crop_top,
                crop_left=crop_left,
                image_height=image_height,
                image_width=image_width,
                min_trace_span_ratio=max(0.03, span_ratio - 0.01),
            )
            region = _prefer_region_candidate(region, _prefer_region_candidate(strict_region, relaxed_region))
        if region is None:
            continue
        if row_idx < len(lead_names) and lead_names[row_idx]:
            region["lead_name"] = str(lead_names[row_idx][0])
        selected.append(region)

    return selected


def _resolve_manual_row_bands(
    row_bands_norm: list[tuple[float, float]] | None,
    crop_top: int,
    crop_bottom: int,
    image_height: int,
) -> list[tuple[int, int]] | None:
    if not row_bands_norm:
        return None

    crop_height = max(1, crop_bottom - crop_top)
    local_bands: list[tuple[int, int]] = []
    for top_norm, bottom_norm in row_bands_norm:
        top_px = int(round(float(np.clip(top_norm, 0.0, 1.0)) * image_height)) - crop_top
        bottom_px = int(round(float(np.clip(bottom_norm, 0.0, 1.0)) * image_height)) - crop_top
        top_px = int(np.clip(top_px, 0, crop_height - 1))
        bottom_px = int(np.clip(max(top_px + 12, bottom_px), top_px + 12, crop_height))
        local_bands.append((top_px, bottom_px))

    if len(local_bands) < 2:
        return None
    return local_bands


def _resolve_shared_timeline_bounds(selected_regions: list[dict], layout_mode: str) -> tuple[int, int] | None:
    if layout_mode != "12lead" or len(selected_regions) < 4:
        return None

    lefts = []
    rights = []
    for region in selected_regions:
        window_bounds = region.get("window_bounds") or region.get("bounds")
        if not window_bounds:
            continue
        lefts.append(int(window_bounds[2]))
        rights.append(int(window_bounds[3]))

    if len(lefts) < 4 or len(rights) < 4:
        return None

    shared_left = max(lefts)
    shared_right = min(rights)
    if shared_right - shared_left < 48:
        shared_left = int(np.median(lefts))
        shared_right = int(np.median(rights))
    if shared_right - shared_left < 48:
        return None
    return shared_left, shared_right


def _group_candidate_rows(candidate_regions: list[dict]) -> list[dict]:
    groups: list[dict] = []
    ordered = sorted(candidate_regions, key=lambda item: (item["seed_bounds_local"][0], item["seed_bounds_local"][2]))
    for candidate in ordered:
        seed_bounds = candidate["seed_bounds_local"]
        matched_group = None
        for group in groups:
            if _vertical_overlap_ratio(seed_bounds, group["bounds_local"]) > 0.45:
                matched_group = group
                break
        if matched_group is None:
            groups.append(
                {
                    "bounds_local": seed_bounds,
                    "score": float(candidate["score"]),
                    "regions": [candidate],
                }
            )
            continue

        top = min(matched_group["bounds_local"][0], seed_bounds[0])
        bottom = max(matched_group["bounds_local"][1], seed_bounds[1])
        left = min(matched_group["bounds_local"][2], seed_bounds[2])
        right = max(matched_group["bounds_local"][3], seed_bounds[3])
        matched_group["bounds_local"] = (top, bottom, left, right)
        matched_group["score"] += float(candidate["score"])
        matched_group["regions"].append(candidate)
    return groups


def _resolve_layout_spec(layout_mode: str, candidate_regions: list[dict]) -> dict[str, object] | None:
    return STANDARD_12_LEAD_LAYOUTS.get(layout_mode)


def _estimate_active_grid_bounds(candidate_regions: list[dict], ink: np.ndarray) -> tuple[int, int, int, int]:
    height, width = ink.shape
    row_activity = ndimage.gaussian_filter1d(np.mean(ink, axis=1), sigma=max(1.0, height / 150.0))
    col_activity = ndimage.gaussian_filter1d(np.mean(ink, axis=0), sigma=max(1.0, width / 180.0))
    row_idx = np.flatnonzero(row_activity >= float(np.percentile(row_activity, 45)))
    col_idx = np.flatnonzero(col_activity >= float(np.percentile(col_activity, 42)))
    if row_idx.size == 0 or col_idx.size == 0:
        top, bottom, left, right = 0, height, 0, width
    else:
        top = max(0, int(row_idx[0]) - 4)
        bottom = min(height, int(row_idx[-1]) + 5)
        left = max(0, int(col_idx[0]) - 4)
        right = min(width, int(col_idx[-1]) + 5)

    if candidate_regions:
        tops = [int(region["seed_bounds_local"][0]) for region in candidate_regions]
        bottoms = [int(region["seed_bounds_local"][1]) for region in candidate_regions]
        lefts = [int(region["seed_bounds_local"][2]) for region in candidate_regions]
        rights = [int(region["seed_bounds_local"][3]) for region in candidate_regions]
        top = min(top, min(tops))
        bottom = max(bottom, max(bottoms))
        left = min(left, min(lefts))
        right = max(right, max(rights))
    return top, bottom, left, right


def _clip_region_to_cell(
    row_region: dict | None,
    cell_left: int,
    cell_right: int,
    crop_left: int,
) -> dict | None:
    if row_region is None:
        return None

    row_top, row_bottom, row_left_abs, row_right_abs = row_region["bounds"]
    overlap_left_abs = max(int(crop_left + cell_left), int(row_left_abs))
    overlap_right_abs = min(int(crop_left + cell_right), int(row_right_abs))
    if overlap_right_abs - overlap_left_abs < 8:
        return None

    start_idx = overlap_left_abs - int(row_left_abs)
    end_idx = overlap_right_abs - int(row_left_abs)
    trace_slice = np.asarray(row_region["trace_local"][start_idx:end_idx], dtype=float)
    if trace_slice.size < 3:
        return None

    trace_start, trace_end = _trace_bounds(trace_slice)
    if trace_start is None or trace_end is None:
        return None

    trace_slice = trace_slice[trace_start : trace_end + 1]
    if np.isfinite(trace_slice).sum() < 3:
        return None

    trace_span_ratio = (trace_end - trace_start + 1) / max(1, cell_right - cell_left)
    if trace_span_ratio < 0.04:
        return None

    mask_slice = np.asarray(row_region["mask_local"][:, start_idx:end_idx], dtype=bool)
    mask_slice = mask_slice[:, trace_start : trace_end + 1]
    valid_ratio = float(np.mean(np.isfinite(trace_slice)))
    return {
        "score": float(row_region["score"]) * 0.94,
        "valid_ratio": valid_ratio,
        "mask_local": mask_slice,
        "trace_local": trace_slice,
        "calibration_local": np.full(trace_slice.size, np.nan, dtype=float),
        "calibration_info": None,
        "region_offset": (int(row_top), int(overlap_left_abs + trace_start)),
        "seed_bounds_local": row_region.get("seed_bounds_local", (0, 0, 0, 0)),
        "bounds": (int(row_top), int(row_bottom), int(overlap_left_abs + trace_start), int(overlap_left_abs + trace_end + 1)),
    }


def _prefer_region_candidate(primary: dict | None, secondary: dict | None) -> dict | None:
    if primary is None:
        return secondary
    if secondary is None:
        return primary

    primary_quality = float(primary.get("score", 0.0)) + (0.8 * float(primary.get("valid_ratio", 0.0)))
    secondary_quality = float(secondary.get("score", 0.0)) + (0.8 * float(secondary.get("valid_ratio", 0.0)))
    primary_span = _candidate_vertical_span(primary)
    secondary_span = _candidate_vertical_span(secondary)

    if secondary_quality > (primary_quality * 1.02) or secondary_span < (primary_span * 0.82):
        return secondary
    return primary


def _refine_cell_horizontal_bounds(
    ink: np.ndarray,
    top: int,
    bottom: int,
    left: int,
    right: int,
) -> tuple[int, int]:
    if right - left < 24:
        return left, right

    region = ink[top:bottom, left:right]
    if region.size == 0:
        return left, right

    col_activity = ndimage.gaussian_filter1d(np.mean(region, axis=0), sigma=max(1.0, region.shape[1] / 60.0))
    threshold = float(np.percentile(col_activity, 58))
    runs = _mask_runs(col_activity >= threshold, min_length=max(6, int(round(region.shape[1] * 0.10))))
    if not runs:
        return left, right

    run_start, run_end = max(runs, key=lambda item: item[1] - item[0])
    margin = max(2, int(round((run_end - run_start) * 0.08)))
    refined_left = left + max(0, run_start - margin)
    refined_right = left + min(region.shape[1], run_end + margin)
    if refined_right - refined_left < 16:
        return left, right
    return refined_left, refined_right


def _refine_single_column_strip_bounds(
    ink: np.ndarray,
    top: int,
    bottom: int,
    left: int,
    right: int,
) -> tuple[int, int]:
    width = right - left
    if width < 36:
        return left, right

    # Stacked single-column printouts often include a lead label on the left
    # and a dense info block near the right edge. Trim those before tracing.
    left_guard = max(10, int(round(width * 0.10)))
    right_guard = max(12, int(round(width * 0.12)))
    guarded_left = min(right - 16, left + left_guard)
    guarded_right = max(guarded_left + 16, right - right_guard)

    region = ink[top:bottom, guarded_left:guarded_right]
    if region.size == 0:
        return guarded_left, guarded_right

    col_activity = ndimage.gaussian_filter1d(np.mean(region, axis=0), sigma=max(1.0, region.shape[1] / 90.0))
    threshold = float(np.percentile(col_activity, 50))
    min_run = max(16, int(round(region.shape[1] * 0.22)))
    runs = _mask_runs(col_activity >= threshold, min_length=min_run)
    if not runs:
        return guarded_left, guarded_right

    center = region.shape[1] / 2.0

    def run_score(run: tuple[int, int]) -> float:
        run_center = (run[0] + run[1]) / 2.0
        run_width = run[1] - run[0]
        center_penalty = abs(run_center - center) / max(center, 1.0)
        return float(run_width) - (0.22 * center_penalty * region.shape[1])

    run_start, run_end = max(runs, key=run_score)
    margin = max(4, int(round((run_end - run_start) * 0.05)))
    refined_left = guarded_left + max(0, run_start - margin)
    refined_right = guarded_left + min(region.shape[1], run_end + margin)
    if refined_right - refined_left < max(32, int(round(width * 0.45))):
        return guarded_left, guarded_right
    return refined_left, refined_right


def _candidate_vertical_span(region: dict) -> float:
    trace = np.asarray(region.get("trace_local"), dtype=float)
    finite = trace[np.isfinite(trace)]
    if finite.size < 2:
        return float("inf")
    return float(np.percentile(finite, 95) - np.percentile(finite, 5))


def _select_diverse_regions(candidate_regions: list[dict], layout_mode: str = "auto", max_regions: int = 8) -> list[dict]:
    if not candidate_regions:
        return []

    target_regions = _layout_expected_strip_count(layout_mode) or max_regions
    kept: list[dict] = []
    ordered = sorted(candidate_regions, key=lambda item: item["score"], reverse=True)
    for candidate in ordered:
        if candidate["valid_ratio"] < 0.22:
            continue
        if any(_vertical_overlap_ratio(candidate["bounds"], existing["bounds"]) > 0.55 for existing in kept):
            continue
        kept.append(candidate)
        if len(kept) >= target_regions:
            break

    if not kept and ordered:
        kept.append(ordered[0])
    return kept


def _normalize_layout_mode(layout_mode: str | None) -> str:
    if layout_mode is None:
        return "auto"

    normalized = str(layout_mode).strip().upper().replace(" ", "")
    for canonical, spec in LAYOUT_MODE_CATALOG.items():
        aliases = [str(alias).strip().upper().replace(" ", "") for alias in spec.get("aliases", [])]
        aliases.append(canonical.upper().replace(" ", ""))
        if normalized in aliases:
            return canonical
    return "auto"


def _layout_expected_strip_count(layout_mode: str | None) -> int | None:
    normalized = _normalize_layout_mode(layout_mode)
    spec = LAYOUT_MODE_CATALOG.get(normalized, {})
    strip_count = spec.get("strip_count")
    return int(strip_count) if isinstance(strip_count, int) else None


def _layout_label(layout_mode: str | None) -> str:
    normalized = _normalize_layout_mode(layout_mode)
    spec = LAYOUT_MODE_CATALOG.get(normalized, {})
    return str(spec.get("label", "Auto detect"))


def _vertical_overlap_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    a_top, a_bottom, _, _ = a
    b_top, b_bottom, _, _ = b
    overlap = max(0, min(a_bottom, b_bottom) - max(a_top, b_top))
    smallest_height = max(1, min(a_bottom - a_top, b_bottom - b_top))
    return overlap / smallest_height


def _count_vertical_bands(bounds_list: list[tuple[int, int, int, int]]) -> int:
    groups: list[tuple[int, int, int, int]] = []
    for bounds in sorted(bounds_list, key=lambda item: (item[0], item[2])):
        matched_idx = None
        for idx, existing in enumerate(groups):
            if _vertical_overlap_ratio(bounds, existing) > 0.45:
                matched_idx = idx
                break
        if matched_idx is None:
            groups.append(bounds)
            continue
        top = min(groups[matched_idx][0], bounds[0])
        bottom = max(groups[matched_idx][1], bounds[1])
        left = min(groups[matched_idx][2], bounds[2])
        right = max(groups[matched_idx][3], bounds[3])
        groups[matched_idx] = (top, bottom, left, right)
    return len(groups)


def _trace_best_region(region_ink: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    best_mask = None
    best_trace = None
    best_ratio = -1.0
    best_score = -1.0

    for quantile in (0.992, 0.985, 0.975, 0.965, 0.95, 0.93, 0.90):
        threshold = float(np.quantile(region_ink, quantile))
        mask = region_ink >= threshold
        mask = ndimage.binary_opening(mask, structure=np.ones((2, 2)))
        mask = ndimage.binary_closing(mask, structure=np.ones((3, 2)))

        trace_y = _trace_waveform(mask)
        valid_ratio = float(np.mean(np.isfinite(trace_y)))
        continuity = _trace_continuity(trace_y, region_ink.shape[0])
        span_ratio = _trace_span_ratio(trace_y, region_ink.shape[0])
        thinness = _trace_thinness(mask)
        waveform_likeness = _trace_waveform_likeness(trace_y, region_ink.shape[0])
        score = (2.1 * valid_ratio) + (0.9 * continuity) + (0.45 * span_ratio) + (0.55 * thinness) + (0.8 * waveform_likeness)

        if score > best_score:
            best_score = score
            best_ratio = valid_ratio
            best_mask = mask
            best_trace = trace_y

    if best_trace is None:
        return None
    return best_mask, best_trace, best_ratio


def _trace_waveform(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    trace_y = np.full(width, np.nan, dtype=float)
    previous_y = np.nan
    gap_streak = 0
    max_jump = max(6.0, height * 0.22)
    for x in range(width):
        ys = np.flatnonzero(mask[:, x])
        if ys.size:
            if np.isfinite(previous_y):
                nearest = ys[np.argmin(np.abs(ys - previous_y))]
                if abs(float(nearest) - previous_y) <= max_jump:
                    trace_y[x] = float(nearest)
                else:
                    gap_streak += 1
                    if gap_streak >= 2:
                        previous_y = np.nan
                    continue
            else:
                trace_y[x] = float(np.median(ys))
            previous_y = trace_y[x]
            gap_streak = 0
        else:
            gap_streak += 1
            if gap_streak >= 3:
                previous_y = np.nan
    return trace_y


def _trace_waveform_likeness(trace_y: np.ndarray, region_height: int) -> float:
    finite = np.asarray(trace_y[np.isfinite(trace_y)], dtype=float)
    if finite.size < 12:
        return 0.0

    diff = np.diff(finite)
    if diff.size == 0:
        return 0.0

    norm = np.abs(diff) / max(float(region_height), 1.0)
    flat_mask = norm <= 0.0025
    jump_mask = norm >= 0.16
    dynamic_mask = (norm >= 0.006) & (norm <= 0.10)

    flat_ratio = float(np.mean(flat_mask))
    jump_ratio = float(np.mean(jump_mask))
    dynamic_ratio = float(np.mean(dynamic_mask))

    longest_flat_run = 0
    current_run = 0
    for is_flat in flat_mask:
        if is_flat:
            current_run += 1
            longest_flat_run = max(longest_flat_run, current_run)
        else:
            current_run = 0
    flat_run_ratio = longest_flat_run / max(int(diff.size), 1)

    score = (
        (0.60 * dynamic_ratio)
        + (0.22 * (1.0 - flat_ratio))
        + (0.18 * (1.0 - jump_ratio))
        - (0.28 * flat_run_ratio)
    )
    return float(np.clip(score, 0.0, 1.0))


def _interpolate_trace(trace_y: np.ndarray, max_gap: int = 8) -> np.ndarray:
    valid = np.isfinite(trace_y)
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size < 2:
        raise ValueError("Not enough waveform points were detected in the image.")

    interpolated = np.full(trace_y.size, np.nan, dtype=float)
    interpolated[valid_idx] = trace_y[valid_idx]

    for left_idx, right_idx in zip(valid_idx[:-1], valid_idx[1:]):
        gap = int(right_idx - left_idx - 1)
        if gap <= 0:
            continue
        if gap > max_gap:
            continue

        x_segment = np.arange(left_idx, right_idx + 1)
        y_segment = np.interp(
            x_segment,
            np.array([left_idx, right_idx], dtype=float),
            np.array([trace_y[left_idx], trace_y[right_idx]], dtype=float),
        )
        interpolated[left_idx : right_idx + 1] = y_segment

    return interpolated


def _dense_trace(trace_y: np.ndarray) -> np.ndarray:
    finite = trace_y[np.isfinite(trace_y)]
    if finite.size < 2:
        raise ValueError("Not enough waveform points were detected in the image.")
    return finite


def _normalize_trace_waveform(trace_y: np.ndarray) -> np.ndarray:
    trace_dense = _dense_trace(trace_y)
    if trace_dense.size >= 5:
        trace_dense = ndimage.median_filter(trace_dense, size=3, mode="nearest")
    centered = np.median(trace_dense) - trace_dense
    if centered.size >= 8:
        centered = signal.detrend(centered, type="linear")
    centered = ndimage.gaussian_filter1d(centered, sigma=1.15)
    scale = float(np.percentile(np.abs(centered), 97)) if centered.size else 0.0
    if not np.isfinite(scale) or scale <= 1e-6:
        scale = 1.0
    normalized = centered / scale
    return np.clip(normalized, -3.2, 3.2)


def _normalize_trace_waveform_aligned(
    trace_y: np.ndarray,
    region_left: int,
    region_right: int,
    timeline_left: int,
    timeline_right: int,
) -> np.ndarray:
    timeline_width = max(2, int(timeline_right - timeline_left))
    aligned = np.full(timeline_width, np.nan, dtype=float)

    start = int(region_left - timeline_left)
    source_start = 0
    if start < 0:
        source_start = -start
        start = 0

    available = max(0, trace_y.size - source_start)
    if available <= 0:
        return _normalize_trace_waveform(trace_y)

    end = min(timeline_width, start + available)
    copy_length = max(0, end - start)
    if copy_length <= 0:
        return _normalize_trace_waveform(trace_y)

    aligned[start:end] = trace_y[source_start : source_start + copy_length]
    return _normalize_trace_waveform_preserve_timing(aligned)


def _normalize_trace_waveform_preserve_timing(trace_y: np.ndarray) -> np.ndarray:
    valid_idx = np.flatnonzero(np.isfinite(trace_y))
    if valid_idx.size < 2:
        raise ValueError("Not enough waveform points were detected in the image.")

    valid_values = np.asarray(trace_y[valid_idx], dtype=float)
    baseline = float(np.median(valid_values))
    filled = np.full(trace_y.size, baseline, dtype=float)
    filled[valid_idx[0] : valid_idx[-1] + 1] = np.interp(
        np.arange(valid_idx[0], valid_idx[-1] + 1),
        valid_idx,
        valid_values,
    )

    if filled.size >= 5:
        filled = ndimage.median_filter(filled, size=3, mode="nearest")
    centered = baseline - filled
    if valid_idx.size >= 8:
        centered[valid_idx[0] : valid_idx[-1] + 1] = signal.detrend(centered[valid_idx[0] : valid_idx[-1] + 1], type="linear")
    centered = ndimage.gaussian_filter1d(centered, sigma=1.05)
    scale = float(np.percentile(np.abs(centered), 97)) if centered.size else 0.0
    if not np.isfinite(scale) or scale <= 1e-6:
        scale = 1.0
    normalized = centered / scale
    return np.clip(normalized, -3.2, 3.2)


def _resample_trace_waveform(normalized_trace: np.ndarray, target_samples: int, sample_rate_hz: float) -> np.ndarray:
    digitized = signal.resample(np.asarray(normalized_trace, dtype=float), target_samples).astype(float, copy=False)
    smooth_window = max(5, int(round(0.018 * sample_rate_hz)))
    if smooth_window % 2 == 0:
        smooth_window += 1
    if digitized.size >= smooth_window:
        digitized = signal.savgol_filter(digitized, window_length=smooth_window, polyorder=2, mode="interp")
    digitized = _suppress_edge_artifacts(digitized, float(sample_rate_hz))
    digitized = digitized - float(np.median(digitized))
    final_scale = float(np.percentile(np.abs(digitized), 95)) if digitized.size else 0.0
    if np.isfinite(final_scale) and final_scale > 1e-6:
        digitized = digitized / final_scale
    return np.clip(digitized, -3.0, 3.0)


def _trim_leading_calibration_pulse(trace_y: np.ndarray, region_height: int) -> np.ndarray:
    trimmed, _, _ = _split_leading_calibration_pulse(trace_y, region_height)
    return trimmed


def _split_leading_calibration_trace(
    trace_y: np.ndarray,
    region_height: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int] | None]:
    trimmed = np.asarray(trace_y, dtype=float).copy()
    calibration = np.full_like(trimmed, np.nan)
    runs = _finite_runs(trimmed)
    if len(runs) < 2:
        return trimmed, calibration, None

    first_start, first_end = runs[0]
    prefix_limit = max(16, int(round(trimmed.size * 0.10)))
    if first_start > prefix_limit:
        return trimmed, calibration, None

    first_width = first_end - first_start + 1
    first_values = trimmed[first_start : first_end + 1]
    first_span = float(np.nanmax(first_values) - np.nanmin(first_values))
    significant_runs = [run for run in runs[1:] if (run[1] - run[0] + 1) >= max(8, int(round(trimmed.size * 0.08)))]
    if not significant_runs:
        return trimmed, calibration, None

    next_start, _ = significant_runs[0]
    rest_values = trimmed[next_start:]
    rest_finite = rest_values[np.isfinite(rest_values)]
    rest_span = float(np.percentile(rest_finite, 95) - np.percentile(rest_finite, 5)) if rest_finite.size >= 6 else 0.0
    min_span = max(region_height * 0.18, rest_span * 0.7, 7.0)
    if first_width < 6 or first_width > max(28, int(round(trimmed.size * 0.16))) or first_span < min_span:
        return trimmed, calibration, None

    calibration[first_start:next_start] = trimmed[first_start:next_start]
    trimmed[first_start:next_start] = np.nan
    info = {
        "start_idx": int(first_start),
        "end_idx": int(next_start),
        "width_px": int(next_start - first_start),
        "height_px": int(round(first_span)),
        "baseline_row": float(np.nanmedian(rest_finite[: max(6, min(rest_finite.size, 24))])) if rest_finite.size else 0.0,
    }
    return trimmed, calibration, info


def _split_leading_calibration_pulse(
    trace_y: np.ndarray,
    region_height: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int] | None]:
    trimmed = np.asarray(trace_y, dtype=float).copy()
    calibration = np.full_like(trimmed, np.nan)
    valid_idx = np.flatnonzero(np.isfinite(trimmed))
    if valid_idx.size < 24:
        return trimmed, calibration, None

    start = int(valid_idx[0])
    stop = int(valid_idx[-1]) + 1
    working = trimmed[start:stop].copy()
    if working.size < 24:
        return trimmed, calibration, None

    prefix_limit = min(max(14, int(round(working.size * 0.18))), max(14, working.size // 3))
    prefix = working[:prefix_limit]
    rest = working[prefix_limit:]
    prefix_finite = prefix[np.isfinite(prefix)]
    rest_finite = rest[np.isfinite(rest)]
    if prefix_finite.size < 8 or rest_finite.size < 12:
        return trimmed, calibration, None

    span_prefix = float(np.max(prefix_finite) - np.min(prefix_finite))
    span_rest = float(np.percentile(rest_finite, 95) - np.percentile(rest_finite, 5)) if rest_finite.size >= 4 else 0.0
    if span_prefix < max(region_height * 0.42, span_rest * 1.9, 8.0):
        return trimmed, calibration, None

    baseline = float(np.median(rest_finite[: max(8, min(rest_finite.size, 28))]))
    tolerance = max(2.5, region_height * 0.06, span_rest * 0.28)
    min_run = max(5, int(round(working.size * 0.02)))
    deviation = np.where(np.isfinite(prefix), np.abs(prefix - baseline), -np.inf)
    major_idx = int(np.argmax(deviation))
    if not np.isfinite(deviation[major_idx]):
        return trimmed, calibration, None

    stable_start = None
    scan_stop = min(working.size - min_run + 1, prefix_limit + max(8, int(round(working.size * 0.10))))
    for idx in range(major_idx, max(major_idx + 1, scan_stop)):
        segment = working[idx : idx + min_run]
        if segment.size < min_run or not np.isfinite(segment).all():
            continue
        if float(np.max(np.abs(segment - baseline))) <= tolerance:
            stable_start = idx
            break

    if stable_start is None or stable_start <= 0:
        return trimmed, calibration, None

    calibration[start : start + stable_start] = trimmed[start : start + stable_start]
    trimmed[start : start + stable_start] = np.nan
    info = {
        "start_idx": int(start),
        "end_idx": int(start + stable_start),
        "width_px": int(stable_start),
        "height_px": int(round(span_prefix)),
        "baseline_row": float(baseline),
    }
    return trimmed, calibration, info


def _finite_runs(trace_y: np.ndarray) -> list[tuple[int, int]]:
    finite = np.flatnonzero(np.isfinite(trace_y))
    if finite.size == 0:
        return []

    runs: list[tuple[int, int]] = []
    start = int(finite[0])
    prev = int(finite[0])
    for idx in finite[1:]:
        current = int(idx)
        if current == prev + 1:
            prev = current
            continue
        runs.append((start, prev))
        start = current
        prev = current
    runs.append((start, prev))
    return runs


def _suppress_edge_artifacts(signal_1d: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    x = np.asarray(signal_1d, dtype=float).copy()
    if x.size < 16:
        return x

    edge_window = min(x.size // 3, max(12, int(round(0.28 * sample_rate_hz))))
    if edge_window < 6:
        return x

    center_start = min(max(edge_window, int(round(x.size * 0.2))), max(x.size - 4, 0))
    center_stop = max(center_start + 4, x.size - edge_window)
    center_slice = x[center_start:center_stop]
    if center_slice.size < 4:
        center_slice = x[edge_window:-edge_window] if x.size > edge_window * 2 else x

    amplitude_reference = float(np.percentile(np.abs(center_slice), 90)) if center_slice.size else 0.0
    slope_reference = float(np.percentile(np.abs(np.diff(center_slice)), 90)) if center_slice.size >= 3 else 0.0
    amplitude_threshold = max(0.7, amplitude_reference * 2.8)
    slope_threshold = max(0.18, slope_reference * 3.0)
    max_gap = max(1, int(round(0.015 * sample_rate_hz)))
    start_tolerance = max(max_gap * 5, int(round(0.08 * sample_rate_hz)))

    leading_end = _find_edge_artifact_limit(
        x[:edge_window],
        amplitude_threshold,
        slope_threshold,
        max_gap,
        start_tolerance=start_tolerance,
        reverse=False,
    )
    if leading_end is not None:
        baseline_stop = min(x.size, leading_end + max(4, int(round(0.08 * sample_rate_hz))))
        baseline_start = min(x.size, leading_end + 1)
        if baseline_stop > baseline_start:
            baseline = float(np.median(x[baseline_start:baseline_stop]))
            x[: leading_end + 1] = baseline

    trailing_start_local = _find_edge_artifact_limit(
        x[-edge_window:],
        amplitude_threshold,
        slope_threshold,
        max_gap,
        start_tolerance=start_tolerance,
        reverse=True,
    )
    if trailing_start_local is not None:
        trailing_start = max(0, x.size - edge_window + trailing_start_local)
        baseline_start = max(0, trailing_start - max(4, int(round(0.08 * sample_rate_hz))))
        if trailing_start > baseline_start:
            baseline = float(np.median(x[baseline_start:trailing_start]))
            x[trailing_start:] = baseline

    return x


def _find_edge_artifact_limit(
    segment: np.ndarray,
    amplitude_threshold: float,
    slope_threshold: float,
    max_gap: int,
    start_tolerance: int,
    reverse: bool = False,
) -> int | None:
    if segment.size < 4:
        return None

    data = segment[::-1] if reverse else segment
    slope = np.abs(np.diff(data, prepend=data[0]))
    strong_mask = (np.abs(data) >= amplitude_threshold) | (slope >= slope_threshold)
    indices = np.flatnonzero(strong_mask)
    if indices.size == 0 or indices[0] > max(2, start_tolerance):
        return None

    end = int(indices[0])
    gap = 0
    for idx in range(end, data.size):
        if strong_mask[idx]:
            end = idx
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break

    if reverse:
        return int(segment.size - end - 1)
    return end


def _trace_bounds(trace_y: np.ndarray) -> tuple[int | None, int | None]:
    valid = np.flatnonzero(np.isfinite(trace_y))
    if valid.size == 0:
        return None, None
    return int(valid[0]), int(valid[-1])


def _keep_primary_trace_run(trace_y: np.ndarray) -> np.ndarray:
    runs = _mask_runs(np.isfinite(trace_y), min_length=2)
    if not runs:
        return trace_y

    start, end = max(runs, key=lambda item: item[1] - item[0])
    primary = np.full(trace_y.size, np.nan, dtype=float)
    primary[start:end] = trace_y[start:end]
    return primary


def _trace_continuity(trace_y: np.ndarray, region_height: int) -> float:
    valid = np.isfinite(trace_y)
    if valid.sum() < 2:
        return 0.0
    finite = trace_y[valid]
    diffs = np.abs(np.diff(finite))
    tolerance = max(4.0, region_height * 0.18)
    continuity = float(np.mean(diffs <= tolerance)) if diffs.size else 1.0
    return float(np.clip(continuity, 0.0, 1.0))


def _trace_span_ratio(trace_y: np.ndarray, region_height: int) -> float:
    finite = trace_y[np.isfinite(trace_y)]
    if finite.size < 2 or region_height <= 0:
        return 0.0
    span = float(np.max(finite) - np.min(finite))
    return float(np.clip(span / region_height, 0.0, 1.0))


def _trace_thinness(mask: np.ndarray) -> float:
    if mask.size == 0:
        return 0.0
    occupancy = np.mean(np.sum(mask, axis=0))
    if occupancy <= 3.0:
        return 1.0
    if occupancy >= 14.0:
        return 0.0
    return float(np.clip(1.0 - ((occupancy - 3.0) / 11.0), 0.0, 1.0))
