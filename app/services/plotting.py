from __future__ import annotations

import base64
import io
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "ecg-studio-mpl"))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from app.models import ECGRecording
from app.services.signal_processing import process_lead


matplotlib.use("Agg")


def render_signal_plot(signal: np.ndarray, sample_rate_hz: float, r_peaks: np.ndarray | None = None, title: str = "") -> str:
    time_axis = np.arange(signal.size) / sample_rate_hz
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(time_axis, signal, color="#0b6e4f", linewidth=1.3)

    if r_peaks is not None and len(r_peaks):
        ax.scatter(time_axis[r_peaks], signal[r_peaks], color="#d94841", s=26, zorder=3, label="R peaks")
        ax.legend(loc="upper right", frameon=False)

    ax.set_title(title or "ECG Signal", fontsize=12)
    ax.set_xlabel("Seconds")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _figure_to_data_uri(fig)


def render_digitization_plot(
    grayscale: np.ndarray,
    corrected_grayscale: np.ndarray,
    mask: np.ndarray,
    trace_y: np.ndarray,
    selected_bounds: tuple[int, int, int, int] | None = None,
    trace_segments: list[np.ndarray] | None = None,
    calibration_segments: list[np.ndarray] | None = None,
    selected_regions: list[tuple[int, int, int, int]] | None = None,
) -> str:
    fig, axes = plt.subplots(3, 1, figsize=(13.4, 10.6))

    axes[0].imshow(grayscale, cmap="gray", aspect="auto")
    if selected_regions:
        _draw_selection_boxes(axes[0], selected_regions)
    elif selected_bounds is not None:
        _draw_selection_boxes(axes[0], [selected_bounds])
    axes[0].set_title("Original scan")
    axes[0].axis("off")

    axes[1].imshow(corrected_grayscale, cmap="gray", aspect="auto")
    if trace_segments:
        for segment in trace_segments:
            axes[1].plot(np.arange(segment.size), segment, color="#d94841", linewidth=1.0)
    else:
        axes[1].plot(np.arange(trace_y.size), trace_y, color="#d94841", linewidth=1.1)
    if calibration_segments:
        for idx, segment in enumerate(calibration_segments):
            label = "Calibration trace" if idx == 0 else None
            axes[1].plot(np.arange(segment.size), segment, color="#d88328", linewidth=1.5, alpha=0.95, label=label)
    if selected_regions:
        _draw_selection_boxes(axes[1], selected_regions)
    elif selected_bounds is not None:
        _draw_selection_boxes(axes[1], [selected_bounds])
    axes[1].set_title("Background corrected")
    axes[1].axis("off")
    if calibration_segments:
        axes[1].legend(loc="upper right", frameon=False, fontsize=8)

    axes[2].imshow(mask, cmap="gray", aspect="auto")
    if selected_regions:
        _draw_selection_boxes(axes[2], selected_regions)
    elif selected_bounds is not None:
        _draw_selection_boxes(axes[2], [selected_bounds])
    axes[2].set_title("Waveform mask")
    axes[2].axis("off")

    for axis in axes:
        axis.set_facecolor("white")

    fig.tight_layout(h_pad=1.1)
    return _figure_to_data_uri(fig)


def render_lead_confidence_plot(recording: ECGRecording, max_leads: int = 12) -> str:
    lead_count = min(len(recording.lead_names), recording.signal.shape[0], max_leads)
    if lead_count <= 0:
        raise ValueError("No leads are available for confidence plotting.")
    noise_profile = str(recording.metadata.get("noise_profile", "standard"))

    cols = min(3, lead_count)
    rows = int(np.ceil(lead_count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.1 * cols, 2.2 * rows), squeeze=False)
    axes_flat = axes.flatten()

    for idx in range(lead_count):
        axis = axes_flat[idx]
        lead_name = recording.lead_names[idx]
        raw_signal = np.asarray(recording.signal[idx], dtype=float)
        processed = process_lead(raw_signal, recording.sample_rate_hz, noise_profile=noise_profile)
        normalized = _normalize_for_display(raw_signal)
        time_axis = np.arange(normalized.size) / recording.sample_rate_hz

        confidence = _estimate_lead_confidence(processed.processed_signal, processed.r_peaks, recording.sample_rate_hz)
        label = _confidence_label(confidence)
        overlay_peaks = _select_overlay_peaks(processed.processed_signal, processed.r_peaks)
        half_width_s = 0.045

        axis.set_facecolor("#fffefb")
        for peak in overlay_peaks:
            center_s = peak / recording.sample_rate_hz
            axis.axvspan(center_s - half_width_s, center_s + half_width_s, color="#2f66ff", alpha=0.22, linewidth=0)

        axis.plot(time_axis, normalized, color="#4c5d72", linewidth=1.25)
        axis.set_xlim(time_axis[0], time_axis[-1] if len(time_axis) > 1 else 1.0)
        axis.set_yticks([])
        axis.tick_params(axis="x", length=0, labelbottom=False)
        axis.grid(True, alpha=0.14, linewidth=0.6)
        axis.text(
            0.01,
            0.98,
            f"{label} confidence ({confidence:.0f}%)",
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#40362d",
            bbox={"facecolor": "#f6d59f" if confidence >= 35 else "#f4f0ea", "edgecolor": "none", "pad": 2.5},
        )
        axis.text(
            0.01,
            0.83,
            lead_name,
            transform=axis.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            fontweight="bold",
            color="#26415a",
        )

        for spine in axis.spines.values():
            spine.set_linewidth(0.8)
            spine.set_color("#2c2c2c")

    for idx in range(lead_count, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.tight_layout()
    return _figure_to_data_uri(fig)


def _figure_to_data_uri(fig: plt.Figure) -> str:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _draw_selection_boxes(axis: plt.Axes, bounds_list: list[tuple[int, int, int, int]]) -> None:
    colors = ["#d88328", "#0d7b60", "#1577a1", "#cf4f3f", "#7f5af0", "#1f8f73"]
    for idx, bounds in enumerate(bounds_list):
        top, bottom, left, right = bounds
        color = colors[idx % len(colors)]
        axis.add_patch(
            plt.Rectangle(
                (left, top),
                max(1, right - left),
                max(1, bottom - top),
                fill=False,
                edgecolor=color,
                linewidth=1.9,
            )
        )
        axis.text(
            left + 3,
            max(10, top - 4),
            f"S{idx + 1}",
            color=color,
            fontsize=8,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.6, "alpha": 0.9},
        )


def _normalize_for_display(signal: np.ndarray) -> np.ndarray:
    x = np.asarray(signal, dtype=float)
    x = x - np.nanmedian(x)
    scale = np.nanpercentile(np.abs(x), 95)
    if not np.isfinite(scale) or scale <= 1e-6:
        scale = 1.0
    return np.clip(x / scale, -2.4, 2.4)


def _estimate_lead_confidence(processed_signal: np.ndarray, r_peaks: np.ndarray, sample_rate_hz: float) -> float:
    duration_seconds = processed_signal.size / sample_rate_hz if sample_rate_hz > 0 else 0.0
    peak_density = len(r_peaks) / duration_seconds if duration_seconds > 0 else 0.0
    density_term = min(peak_density / 1.5, 1.0)

    if len(r_peaks):
        peak_strength = float(np.median(np.abs(processed_signal[r_peaks])))
    else:
        peak_strength = 0.0

    residual = processed_signal - np.convolve(processed_signal, np.ones(9) / 9.0, mode="same")
    noise = float(np.std(residual)) + 1e-6
    snr_term = min(peak_strength / (noise * 3.2), 1.0)
    amplitude_term = min(float(np.percentile(np.abs(processed_signal), 95)), 1.2) / 1.2

    score = 100.0 * (0.55 * snr_term + 0.25 * density_term + 0.20 * amplitude_term)
    return float(np.clip(score, 5.0, 95.0))


def _confidence_label(confidence: float) -> str:
    if confidence >= 35.0:
        return "High"
    if confidence >= 20.0:
        return "Mid"
    return "Low"


def _select_overlay_peaks(processed_signal: np.ndarray, r_peaks: np.ndarray) -> np.ndarray:
    if len(r_peaks) == 0:
        return np.array([], dtype=int)

    amplitudes = np.abs(processed_signal[r_peaks])
    order = np.argsort(amplitudes)[::-1]
    top = r_peaks[order[: min(6, len(order))]]
    return np.sort(top.astype(int))
