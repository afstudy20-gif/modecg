from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass
class ECGRecording:
    lead_names: list[str]
    signal: FloatArray
    sample_rate_hz: float
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DigitizedImageResult:
    recording: ECGRecording
    grayscale: FloatArray
    corrected_grayscale: FloatArray
    mask: NDArray[np.bool_]
    trace_y: FloatArray
    selected_bounds: tuple[int, int, int, int]
    trace_segments: list[FloatArray] = field(default_factory=list)
    calibration_segments: list[FloatArray] = field(default_factory=list)
    selected_regions: list[tuple[int, int, int, int]] = field(default_factory=list)


@dataclass
class LeadProcessingResult:
    processed_signal: FloatArray
    envelope: FloatArray
    r_peaks: IntArray
    score: float


@dataclass
class AnalysisResult:
    lead_name: str
    analysis_lead_index: int
    raw_signal: FloatArray
    processed_signal: FloatArray
    envelope: FloatArray
    r_peaks: IntArray
    heart_rate_bpm: float | None
    rr_intervals_ms: list[float]
    rhythm_regularity: str
    signal_quality_score: float
    confidence_score: float
    triage_level: str
    review_required: bool
    findings: list[str]
    recommendations: list[str]
    summary: str
    limitations: list[str]
    measurements: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
