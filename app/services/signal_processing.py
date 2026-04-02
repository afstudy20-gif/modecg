from __future__ import annotations

import numpy as np
from scipy import signal

from app.models import LeadProcessingResult


NOISE_PROFILE_CONFIG: dict[str, dict[str, float | int]] = {
    "light": {"notch_q": 24.0, "low_hz": 0.4, "high_hz": 45.0, "bandpass_order": 2, "smooth_ms": 0.0, "final_smooth_ms": 0.0},
    "standard": {"notch_q": 30.0, "low_hz": 0.5, "high_hz": 40.0, "bandpass_order": 3, "smooth_ms": 6.0, "final_smooth_ms": 0.0},
    "strong": {"notch_q": 40.0, "low_hz": 0.7, "high_hz": 24.0, "bandpass_order": 4, "smooth_ms": 20.0, "final_smooth_ms": 60.0},
}


def preprocess_lead(
    raw_signal: np.ndarray,
    sample_rate_hz: float,
    mains_hz: float = 50.0,
    noise_profile: str = "standard",
) -> np.ndarray:
    x = np.asarray(raw_signal, dtype=float)
    x = np.nan_to_num(x, nan=0.0)
    x = x - np.median(x)
    config = NOISE_PROFILE_CONFIG.get(_normalize_noise_profile(noise_profile), NOISE_PROFILE_CONFIG["standard"])

    if sample_rate_hz > mains_hz * 2.2:
        notch_b, notch_a = signal.iirnotch(w0=mains_hz / (sample_rate_hz / 2.0), Q=float(config["notch_q"]))
        x = signal.filtfilt(notch_b, notch_a, x)

    low_hz = float(config["low_hz"])
    high_hz = min(float(config["high_hz"]), sample_rate_hz / 2.0 - 1.0)
    if high_hz > low_hz + 0.25:
        sos = signal.butter(
            N=int(config["bandpass_order"]),
            Wn=(low_hz / (sample_rate_hz / 2.0), high_hz / (sample_rate_hz / 2.0)),
            btype="bandpass",
            output="sos",
        )
        x = signal.sosfiltfilt(sos, x)
    else:
        x = signal.detrend(x)

    smooth_window = int(round((float(config["smooth_ms"]) / 1000.0) * sample_rate_hz))
    if smooth_window >= 3:
        max_window = x.size if x.size % 2 == 1 else x.size - 1
        if max_window >= 3:
            if smooth_window % 2 == 0:
                smooth_window += 1
            window_length = max(3, min(smooth_window, max_window))
            x = signal.savgol_filter(x, window_length=window_length, polyorder=min(2, window_length - 1), mode="interp")

    scale = np.percentile(np.abs(x), 95)
    if scale > 0:
        x = x / scale

    final_smooth_window = int(round((float(config["final_smooth_ms"]) / 1000.0) * sample_rate_hz))
    if final_smooth_window >= 3:
        max_window = x.size if x.size % 2 == 1 else x.size - 1
        if max_window >= 3:
            if final_smooth_window % 2 == 0:
                final_smooth_window += 1
            window_length = max(3, min(final_smooth_window, max_window))
            x = signal.savgol_filter(x, window_length=window_length, polyorder=min(2, window_length - 1), mode="interp")
    return x


def build_qrs_envelope(processed_signal: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    qrs_signal = _bandpass_qrs_signal(processed_signal, sample_rate_hz)
    derivative = np.diff(qrs_signal, prepend=qrs_signal[0])
    squared = derivative * derivative
    window = max(1, int(round(0.08 * sample_rate_hz)))
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(squared, kernel, mode="same")


def detect_r_peaks(processed_signal: np.ndarray, sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    envelope = build_qrs_envelope(processed_signal, sample_rate_hz)
    refractory = max(1, int(round(0.35 * sample_rate_hz)))
    threshold = float(np.percentile(envelope, 65)) if envelope.size else 0.0
    if threshold <= 0:
        threshold = float(np.max(envelope) * 0.10) if envelope.size else 0.0

    prominence = max(threshold * 0.30, 1e-6)
    candidates, _ = signal.find_peaks(
        envelope,
        distance=refractory,
        height=threshold,
        prominence=prominence,
    )
    if candidates.size == 0:
        fallback_threshold = float(np.percentile(envelope, 50)) if envelope.size else 0.0
        candidates, _ = signal.find_peaks(envelope, distance=refractory, height=fallback_threshold)
    if candidates.size == 0:
        abs_signal = np.abs(processed_signal)
        fallback_scale = float(np.percentile(abs_signal, 75)) if abs_signal.size else 0.0
        fallback_prom = max(fallback_scale * 0.18, 1e-6)
        candidates, _ = signal.find_peaks(abs_signal, distance=refractory, prominence=fallback_prom)

    candidates = _fix_doubling(candidates, envelope)

    refine_window = max(1, int(round(0.025 * sample_rate_hz)))
    refined = []
    for idx in candidates:
        start = max(0, idx - refine_window)
        stop = min(processed_signal.size, idx + refine_window + 1)
        local = start + int(np.argmax(np.abs(processed_signal[start:stop])))
        refined.append(local)

    deduped = _deduplicate_peaks(np.asarray(refined, dtype=np.int64), processed_signal, max(1, int(round(0.20 * sample_rate_hz))))
    edge_margin = max(1, int(round(0.18 * sample_rate_hz)))
    if processed_signal.size > edge_margin * 4:
        interior = deduped[(deduped >= edge_margin) & (deduped <= processed_signal.size - edge_margin)]
        if interior.size:
            deduped = interior
    deduped = _filter_peak_amplitudes(deduped, processed_signal)
    deduped = _validate_rr_consistency(deduped, processed_signal)
    return deduped, envelope


def process_lead(raw_signal: np.ndarray, sample_rate_hz: float, noise_profile: str = "standard") -> LeadProcessingResult:
    processed = preprocess_lead(raw_signal, sample_rate_hz, noise_profile=noise_profile)
    r_peaks, envelope = detect_r_peaks(processed, sample_rate_hz)

    duration_seconds = raw_signal.size / sample_rate_hz if sample_rate_hz > 0 else 0.0
    bpm_proxy = (len(r_peaks) / duration_seconds) * 60.0 if duration_seconds > 0 else 0.0
    plausible_rate_bonus = 100.0 if 25.0 <= bpm_proxy <= 240.0 else 0.0
    amplitude_bonus = float(np.median(np.abs(processed[r_peaks]))) if len(r_peaks) else 0.0
    score = plausible_rate_bonus + len(r_peaks) + (amplitude_bonus * 10.0)

    return LeadProcessingResult(
        processed_signal=processed,
        envelope=envelope,
        r_peaks=r_peaks,
        score=score,
    )


def _normalize_noise_profile(noise_profile: str | None) -> str:
    normalized = str(noise_profile or "standard").strip().lower()
    if normalized in NOISE_PROFILE_CONFIG:
        return normalized
    aliases = {
        "low": "light",
        "minimal": "light",
        "medium": "standard",
        "default": "standard",
        "aggressive": "strong",
        "high": "strong",
    }
    return aliases.get(normalized, "standard")


def _deduplicate_peaks(peaks: np.ndarray, processed_signal: np.ndarray, min_distance: int) -> np.ndarray:
    if peaks.size == 0:
        return peaks

    peaks = np.unique(np.sort(peaks))
    kept = [int(peaks[0])]
    for peak in peaks[1:]:
        if peak - kept[-1] >= min_distance:
            kept.append(int(peak))
            continue

        previous = kept[-1]
        if abs(processed_signal[peak]) > abs(processed_signal[previous]):
            kept[-1] = int(peak)

    return np.asarray(kept, dtype=np.int64)


def _bandpass_qrs_signal(processed_signal: np.ndarray, sample_rate_hz: float) -> np.ndarray:
    nyquist = sample_rate_hz / 2.0
    if nyquist <= 8.0 or processed_signal.size < 30:
        return processed_signal
    low = 6.0 / nyquist
    high = min(25.0 / nyquist, 0.98)
    if low >= high:
        return processed_signal
    try:
        sos = signal.butter(3, [low, high], btype="bandpass", output="sos")
        return signal.sosfiltfilt(sos, processed_signal)
    except Exception:
        return processed_signal


def _validate_rr_consistency(peaks: np.ndarray, processed_signal: np.ndarray) -> np.ndarray:
    if peaks.size < 3:
        return peaks

    result = [int(peak) for peak in np.sort(peaks)]
    idx = 0
    while idx < len(result) - 1:
        rr = np.diff(np.asarray(result, dtype=float))
        median_rr = float(np.median(rr)) if rr.size else 0.0
        min_rr = max(median_rr * 0.75, 5.0)
        if result[idx + 1] - result[idx] < min_rr:
            if abs(processed_signal[result[idx]]) >= abs(processed_signal[result[idx + 1]]):
                result.pop(idx + 1)
            else:
                result.pop(idx)
            continue
        idx += 1

    return np.asarray(result, dtype=np.int64)


def _fix_doubling(peaks: np.ndarray, envelope: np.ndarray) -> np.ndarray:
    if peaks.size < 4:
        return peaks

    rr = np.diff(peaks.astype(float))
    if rr.size < 2:
        return peaks
    rr_mean = float(np.mean(rr))
    if rr_mean <= 0:
        return peaks

    cv_all = float(np.std(rr) / rr_mean)
    rr_even = rr[0::2]
    rr_odd = rr[1::2]
    cv_even = float(np.std(rr_even) / np.mean(rr_even)) if rr_even.size > 1 and np.mean(rr_even) > 0 else cv_all
    cv_odd = float(np.std(rr_odd) / np.mean(rr_odd)) if rr_odd.size > 1 and np.mean(rr_odd) > 0 else cv_all
    best_cv = min(cv_even, cv_odd)

    if cv_all > 0.15 and best_cv < cv_all * 0.45:
        peaks_even = peaks[0::2]
        peaks_odd = peaks[1::2]
        even_strength = float(np.mean(envelope[peaks_even])) if peaks_even.size else 0.0
        odd_strength = float(np.mean(envelope[peaks_odd])) if peaks_odd.size else 0.0
        return peaks_even if even_strength >= odd_strength else peaks_odd
    return peaks


def _filter_peak_amplitudes(peaks: np.ndarray, processed_signal: np.ndarray) -> np.ndarray:
    if peaks.size <= 2:
        return peaks
    amplitudes = np.abs(processed_signal[peaks])
    threshold = float(np.max(amplitudes) * 0.40) if amplitudes.size else 0.0
    kept = peaks[amplitudes >= threshold]
    return kept if kept.size else peaks
