from __future__ import annotations

import numpy as np

from app.models import AnalysisResult, ECGRecording
from app.services.signal_processing import process_lead


MEASUREMENT_ORDER = [
    "p_wave",
    "p_peak_time",
    "pr_interval",
    "pr_segment",
    "qrs_width",
    "j_point",
    "t_peak_time",
    "tpeak_tend",
    "t_wave",
    "qt_interval",
    "jt_interval",
]

MEASUREMENT_LABELS = {
    "p_wave": "P Wave",
    "p_peak_time": "P Peak Time",
    "pr_interval": "PR Interval",
    "pr_segment": "PR Segment",
    "qrs_width": "QRS Width",
    "j_point": "J Point",
    "t_peak_time": "T Peak Time",
    "tpeak_tend": "Tpeak-Tend",
    "t_wave": "T Wave",
    "qt_interval": "QT Interval",
    "jt_interval": "JT Interval",
}

MEASUREMENT_LEAD_PREFERENCES = {
    "p_wave": ["II", "V5", "V4", "aVF", "I"],
    "p_peak_time": ["II", "V5", "V4", "aVF", "I"],
    "pr_interval": ["II", "V5", "V4", "aVF", "I"],
    "pr_segment": ["II", "V5", "V4", "aVF", "I"],
    "qrs_width": ["II", "V5", "V4", "V1", "I", "V6"],
    "j_point": ["V5", "V4", "V6", "II", "V3", "V2"],
    "t_peak_time": ["V5", "V4", "V6", "II", "V3"],
    "tpeak_tend": ["V5", "V4", "V6", "II", "V3"],
    "t_wave": ["V5", "V4", "V6", "II", "V3"],
    "qt_interval": ["V5", "V4", "V6", "II", "V3"],
    "jt_interval": ["V5", "V4", "V6", "II", "V3"],
}

MEASUREMENT_RULE_DESCRIPTIONS = {
    "p_sequence": "P onset, peak, and offset ordering must stay inside the same P wave.",
    "p_before_qrs": "P offset must not extend beyond QRS onset.",
    "qrs_sequence": "QRS onset must occur before QRS end.",
    "j_equals_qrs_end": "J point must match the QRS end sample.",
    "qrs_before_t": "T wave onset must start after the QRS has ended.",
    "t_sequence": "T onset, peak, and end must preserve their temporal order.",
    "pr_ge_p": "PR interval must fully contain the P-wave duration.",
    "qt_ge_qrs": "QT interval must be at least as long as the QRS width.",
    "t_wave_composition": "T wave duration must equal T-peak time plus Tpeak-Tend.",
    "qt_composition": "QT interval must equal QRS width plus JT interval.",
    "pr_segment_non_negative": "PR segment cannot become negative.",
}

MEASUREMENT_RULE_MAP = {
    "p_wave": ["p_sequence"],
    "p_peak_time": ["p_sequence"],
    "pr_interval": ["p_sequence", "p_before_qrs", "pr_ge_p"],
    "pr_segment": ["p_before_qrs", "pr_segment_non_negative"],
    "qrs_width": ["qrs_sequence"],
    "j_point": ["qrs_sequence", "j_equals_qrs_end"],
    "t_peak_time": ["qrs_before_t", "t_sequence"],
    "tpeak_tend": ["t_sequence", "t_wave_composition"],
    "t_wave": ["t_sequence", "t_wave_composition"],
    "qt_interval": ["qrs_sequence", "t_sequence", "qt_ge_qrs", "qt_composition"],
    "jt_interval": ["qrs_sequence", "j_equals_qrs_end", "t_sequence", "qt_composition"],
}

THRESHOLD_PROFILE_INFO = {
    "name": "heuristic_calibrated_v1",
    "version": "2026-04-02",
}


def analyze_recording(recording: ECGRecording) -> AnalysisResult:
    noise_profile = str(recording.metadata.get("noise_profile", "standard"))
    lead_results = [
        process_lead(recording.signal[idx], recording.sample_rate_hz, noise_profile=noise_profile)
        for idx in range(recording.signal.shape[0])
    ]
    sample_rate_origin = str(recording.metadata.get("sample_rate_origin", "provided"))
    lead_analyses = [
        _build_lead_analysis(recording, idx, lead_results[idx], sample_rate_origin)
        for idx in range(recording.signal.shape[0])
    ]
    if recording.source == "image" and len(lead_analyses) >= 4:
        _apply_cross_lead_alignment(recording, lead_results, lead_analyses, sample_rate_origin)

    ranking_scores = [
        float(lead.score)
        * (0.55 + (0.45 * float(summary.get("signal_quality_score", 0.0))))
        * (0.60 + (0.40 * float(summary.get("alignment_score", 1.0))))
        for lead, summary in zip(lead_results, lead_analyses)
    ]
    best_index = int(np.argmax(ranking_scores))
    best = lead_results[best_index]
    best_summary = lead_analyses[best_index]
    selected_measurement_profiles = _select_global_measurement_profiles(lead_analyses, recording.lead_names[best_index])

    rr_intervals_ms = np.asarray(best_summary["rr_intervals_ms"], dtype=float)
    heart_rate_bpm = best_summary["heart_rate_bpm"]
    rr_cv = best_summary["rr_cv"]
    rr_caliper = best_summary["calipers"]["rr_interval"]
    qrs_caliper = best_summary["calipers"]["qrs_width"]
    p_wave_caliper = best_summary["calipers"].get("p_wave")
    p_peak_time_caliper = best_summary["calipers"].get("p_peak_time")
    pr_caliper = best_summary["calipers"].get("pr_interval")
    j_point_caliper = best_summary["calipers"].get("j_point")
    t_peak_time_caliper = best_summary["calipers"].get("t_peak_time")
    tpeak_tend_caliper = best_summary["calipers"].get("tpeak_tend")
    p_wave_height = best_summary["p_wave_height"]
    p_duration_ms = _profile_value_ms(selected_measurement_profiles, "p_wave")
    p_peak_time_ms = _profile_value_ms(selected_measurement_profiles, "p_peak_time")
    pr_interval_ms = _profile_value_ms(selected_measurement_profiles, "pr_interval")
    pr_segment_ms = _profile_value_ms(selected_measurement_profiles, "pr_segment")
    qrs_width_ms = _profile_value_ms(selected_measurement_profiles, "qrs_width")
    qt_interval_ms = _profile_value_ms(selected_measurement_profiles, "qt_interval")
    qtc_ms = best_summary["qtc_ms"]
    jt_interval_ms = _profile_value_ms(selected_measurement_profiles, "jt_interval")
    j_point_ms = _profile_value_ms(selected_measurement_profiles, "j_point")
    t_peak_time_ms = _profile_value_ms(selected_measurement_profiles, "t_peak_time")
    tpeak_tend_ms = _profile_value_ms(selected_measurement_profiles, "tpeak_tend")
    t_wave_ms = _profile_value_ms(selected_measurement_profiles, "t_wave")
    frontal_axis_deg = _estimate_frontal_axis(recording, lead_results)
    frontal_axis_label = _classify_axis(frontal_axis_deg)
    quality_score = best_summary["signal_quality_score"]
    quality_label = _quality_label(quality_score)
    quality_gate = best_summary["quality_gate"]
    rhythm_regularity = best_summary["rhythm_regularity"]
    confidence_score = best_summary["confidence_score"]
    triage_level = best_summary["triage_level"]
    review_required = best_summary["review_required"]
    threshold_assessments = _build_threshold_assessments(
        selected_measurement_profiles=selected_measurement_profiles,
        heart_rate_bpm=heart_rate_bpm,
        qtc_ms=qtc_ms,
        analysis_lead_name=recording.lead_names[best_index],
        analysis_confidence_score=confidence_score,
    )
    _attach_threshold_assessments_to_profiles(selected_measurement_profiles, threshold_assessments)
    measurement_review = _summarize_measurement_profiles(selected_measurement_profiles)

    findings: list[str] = []
    heart_rate_assessment = threshold_assessments.get("heart_rate_bpm")
    if heart_rate_bpm is None or heart_rate_assessment is None:
        findings.append("Insufficient beats detected for stable rate estimation.")
    else:
        heart_rate_status = str(heart_rate_assessment.get("status"))
        if heart_rate_status == "low_abnormal":
            findings.append("Estimated bradycardic rate.")
        elif heart_rate_status == "high_abnormal":
            findings.append("Estimated tachycardic rate.")
        elif heart_rate_status in {"low_borderline", "high_borderline"}:
            findings.append("Estimated rate is near the configured abnormal threshold.")
        else:
            findings.append("Estimated rate is within the normal adult resting range.")

    if rr_cv is not None:
        if rr_cv >= 0.18:
            findings.append("Marked beat-to-beat variability; rhythm appears irregular.")
        elif rr_cv >= 0.08:
            findings.append("Mild beat-to-beat variability is present.")
        else:
            findings.append("Beat spacing appears regular.")

    qrs_assessment = threshold_assessments.get("qrs_width")
    if qrs_width_ms is not None and qrs_assessment is not None:
        qrs_status = str(qrs_assessment.get("status"))
        if qrs_status == "high_abnormal":
            findings.append("Estimated QRS width is prolonged, which can reflect a wide-complex pattern or conduction delay.")
        elif qrs_status == "high_borderline":
            findings.append("Estimated QRS width is near the wide-complex threshold.")
        else:
            findings.append("Estimated QRS width is in a narrow range.")

    pr_assessment = threshold_assessments.get("pr_interval")
    if pr_interval_ms is not None and pr_assessment is not None:
        pr_status = str(pr_assessment.get("status"))
        if pr_status == "high_abnormal":
            findings.append("Estimated PR interval is prolonged.")
        elif pr_status == "low_abnormal":
            findings.append("Estimated PR interval is short.")
        elif pr_status in {"high_borderline", "low_borderline"}:
            findings.append("Estimated PR interval is near an abnormal threshold.")

    qtc_assessment = threshold_assessments.get("qtc_ms")
    if qt_interval_ms is not None and qtc_ms is not None and qtc_assessment is not None:
        qtc_status = str(qtc_assessment.get("status"))
        if qtc_status == "high_abnormal":
            findings.append("Estimated QTc is prolonged.")
        elif qtc_status == "low_abnormal":
            findings.append("Estimated QTc is short.")
        elif qtc_status in {"high_borderline", "low_borderline"}:
            findings.append("Estimated QTc is near a configured abnormal threshold.")

    p_wave_assessment = threshold_assessments.get("p_wave")
    if p_duration_ms is not None and p_wave_assessment is not None:
        p_wave_status = str(p_wave_assessment.get("status"))
        if p_wave_status == "high_abnormal":
            findings.append("Estimated P-wave duration is prolonged.")
        elif p_wave_status == "high_borderline":
            findings.append("Estimated P-wave duration is near the upper limit.")

    unreliable_measurement_count = int(measurement_review.get("unreliable_count", 0))
    if unreliable_measurement_count:
        findings.append(f"{unreliable_measurement_count} structured wave measurements failed the expected temporal rules or confidence gate and were marked low-confidence.")
    if int(measurement_review.get("review_required_count", 0)):
        findings.append("Some interval measurements still need visual review even though a numeric estimate was produced.")

    if frontal_axis_label != "unavailable":
        findings.append(f"Coarse frontal axis estimate suggests {frontal_axis_label}.")

    if quality_score < 0.45:
        findings.append("Signal quality is low; interpretation may be unreliable.")
    elif quality_score < 0.75:
        findings.append("Signal quality is moderate; verify visually before acting on the report.")

    if recording.source == "image":
        alignment_scores = [float(item.get("alignment_score", 1.0)) for item in lead_analyses]
        low_alignment = sum(1 for score in alignment_scores if score < 0.45)
        if low_alignment:
            findings.append("Some scanned leads do not align well with the shared beat timing, so part of the reverse-digitized ECG may need manual verification.")

    if np.std(recording.signal[best_index]) < 0.02:
        findings.append("Very low-amplitude trace detected; flatline or calibration issues are possible.")

    if sample_rate_origin == "assumed":
        findings.append("Sampling rate was assumed from default settings, so interval and rate measurements need manual verification.")

    limitations = [
        "This MVP uses classical heuristics and is not a validated medical device.",
        "No full 12-lead diagnostic classifier or wave delineation model is active yet.",
    ]
    if recording.source == "image":
        limitations.append("Image timing and amplitude are estimated from the scan and depend on the assumed duration.")
        limitations.append("Scanned-image support is strongest for a clean rhythm strip or cropped single lead.")

    recommendations = _build_recommendations(
        recording=recording,
        quality_gate=quality_gate,
        triage_level=triage_level,
        rhythm_regularity=rhythm_regularity,
        qrs_width_ms=qrs_width_ms,
        sample_rate_origin=sample_rate_origin,
    )

    summary = _build_summary(
        lead_name=recording.lead_names[best_index],
        heart_rate_bpm=heart_rate_bpm,
        rhythm_regularity=rhythm_regularity,
        quality_label=quality_label,
        source=recording.source,
        triage_level=triage_level,
    )

    measurements = {
        "heart_rate_bpm": None if heart_rate_bpm is None else round(heart_rate_bpm, 1),
        "rr_mean_ms": None if rr_intervals_ms.size == 0 else round(float(np.mean(rr_intervals_ms)), 1),
        "rr_std_ms": None if rr_intervals_ms.size < 2 else round(float(np.std(rr_intervals_ms, ddof=1)), 1),
        "rr_intervals_ms": np.round(rr_intervals_ms, 1).tolist(),
        "qrs_width_ms": qrs_width_ms,
        "p_duration_ms": p_duration_ms,
        "p_peak_time_ms": p_peak_time_ms,
        "pr_interval_ms": pr_interval_ms,
        "pr_segment_ms": pr_segment_ms,
        "qt_interval_ms": qt_interval_ms,
        "qtc_ms": qtc_ms,
        "j_point_ms": j_point_ms,
        "jt_interval_ms": jt_interval_ms,
        "t_peak_time_ms": t_peak_time_ms,
        "tpeak_tend_ms": tpeak_tend_ms,
        "t_wave_ms": t_wave_ms,
        "p_wave_height": p_wave_height,
        "frontal_axis_deg": frontal_axis_deg,
        "frontal_axis_label": frontal_axis_label,
        "detected_beats": int(len(best.r_peaks)),
        "duration_seconds": round(recording.signal.shape[1] / recording.sample_rate_hz, 3),
        "lead_analyses": lead_analyses,
        "measurement_profiles": selected_measurement_profiles,
        "measurement_review": measurement_review,
        "threshold_profile": dict(THRESHOLD_PROFILE_INFO),
        "threshold_assessments": threshold_assessments,
        "calipers": {
            "rr_interval": rr_caliper,
            "p_wave": p_wave_caliper,
            "p_peak_time": p_peak_time_caliper,
            "pr_interval": pr_caliper,
            "pr_segment": best_summary["calipers"].get("pr_segment"),
            "j_point": j_point_caliper,
            "qrs_width": qrs_caliper,
            "qt_interval": best_summary["calipers"].get("qt_interval"),
            "jt_interval": best_summary["calipers"].get("jt_interval"),
            "t_peak_time": t_peak_time_caliper,
            "tpeak_tend": tpeak_tend_caliper,
        },
    }

    return AnalysisResult(
        lead_name=recording.lead_names[best_index],
        analysis_lead_index=best_index,
        raw_signal=recording.signal[best_index].astype(float, copy=False),
        processed_signal=best.processed_signal,
        envelope=best.envelope,
        r_peaks=best.r_peaks,
        heart_rate_bpm=heart_rate_bpm,
        rr_intervals_ms=np.round(rr_intervals_ms, 1).tolist(),
        rhythm_regularity=rhythm_regularity,
        signal_quality_score=round(quality_score, 3),
        confidence_score=confidence_score,
        triage_level=triage_level,
        review_required=review_required,
        findings=findings,
        recommendations=recommendations,
        summary=summary,
        limitations=limitations,
        measurements=measurements,
        metadata={
            "quality_label": quality_label,
            "quality_gate": quality_gate,
            "rr_cv": None if rr_cv is None else round(rr_cv, 4),
            "detected_beats": int(len(best.r_peaks)),
            "lead_count_analyzed": int(len(lead_analyses)),
            "duration_seconds": round(recording.signal.shape[1] / recording.sample_rate_hz, 3),
            "source_type": recording.source,
            "sample_rate_origin": sample_rate_origin,
            "noise_profile": noise_profile,
            "threshold_profile": THRESHOLD_PROFILE_INFO["name"],
        },
    )


def _build_lead_analysis(
    recording: ECGRecording,
    lead_index: int,
    lead_result,
    sample_rate_origin: str,
) -> dict:
    rr_intervals_ms = (
        np.diff(lead_result.r_peaks).astype(float) / recording.sample_rate_hz * 1000.0
        if lead_result.r_peaks.size >= 2
        else np.array([], dtype=float)
    )
    heart_rate_bpm = float(60000.0 / np.median(rr_intervals_ms)) if rr_intervals_ms.size else None
    rr_cv = (
        float(np.std(rr_intervals_ms) / np.mean(rr_intervals_ms))
        if rr_intervals_ms.size >= 2 and np.mean(rr_intervals_ms) > 0
        else None
    )
    rr_caliper = _select_rr_caliper(lead_result.r_peaks, recording.sample_rate_hz, recording.signal.shape[1])
    qrs_spans = _measure_qrs_spans(lead_result.processed_signal, lead_result.r_peaks, recording.sample_rate_hz)
    qrs_caliper = _select_qrs_caliper(qrs_spans, lead_result.r_peaks, recording.sample_rate_hz, recording.signal.shape[1])
    quality_score = _estimate_signal_quality(recording, lead_result.processed_signal, lead_result.r_peaks)
    rhythm_regularity = _classify_regularity(rr_cv, len(lead_result.r_peaks))
    provisional_confidence = _estimate_confidence(
        recording=recording,
        quality_score=quality_score,
        heart_rate_bpm=heart_rate_bpm,
        beat_count=len(lead_result.r_peaks),
        rhythm_regularity=rhythm_regularity,
        sample_rate_origin=sample_rate_origin,
    )
    beat_measurements = _build_beat_measurements(qrs_spans, recording.sample_rate_hz)
    measurement_profiles = _aggregate_measurement_profiles(
        beat_measurements,
        lead_name=recording.lead_names[lead_index],
        sample_rate_hz=recording.sample_rate_hz,
        quality_score=quality_score,
        confidence_score=provisional_confidence,
    )
    additional_calipers = _build_additional_calipers(
        qrs_spans,
        beat_measurements,
        lead_result.r_peaks,
        recording.sample_rate_hz,
        recording.signal.shape[1],
    )
    p_wave_height = _estimate_p_wave_height(recording.signal[lead_index], qrs_caliper, recording.sample_rate_hz)
    if qrs_caliper is not None:
        qrs_caliper["p_wave_height"] = p_wave_height
    for caliper_key in ("p_wave", "p_peak_time", "pr_interval", "pr_segment"):
        if additional_calipers.get(caliper_key) is not None:
            additional_calipers[caliper_key]["p_wave_height"] = p_wave_height
    qrs_width_ms = _profile_value_ms(measurement_profiles, "qrs_width")
    interval_measurements = _compute_interval_measurements(qrs_spans, rr_intervals_ms, recording.sample_rate_hz)
    quality_gate = _quality_gate(quality_score)
    confidence_score = _estimate_confidence(
        recording=recording,
        quality_score=quality_score,
        heart_rate_bpm=heart_rate_bpm,
        beat_count=len(lead_result.r_peaks),
        rhythm_regularity=rhythm_regularity,
        sample_rate_origin=sample_rate_origin,
    )
    triage_level, review_required = _triage_decision(
        heart_rate_bpm=heart_rate_bpm,
        quality_score=quality_score,
        rhythm_regularity=rhythm_regularity,
        qrs_width_ms=qrs_width_ms,
        sample_rate_origin=sample_rate_origin,
    )
    return {
        "lead_index": int(lead_index),
        "lead_name": recording.lead_names[lead_index],
        "score": round(float(lead_result.score), 3),
        "heart_rate_bpm": None if heart_rate_bpm is None else round(float(heart_rate_bpm), 1),
        "rr_mean_ms": None if rr_intervals_ms.size == 0 else round(float(np.mean(rr_intervals_ms)), 1),
        "rr_std_ms": None if rr_intervals_ms.size < 2 else round(float(np.std(rr_intervals_ms, ddof=1)), 1),
        "rr_intervals_ms": np.round(rr_intervals_ms, 1).tolist(),
        "rr_cv": None if rr_cv is None else round(float(rr_cv), 4),
        "rhythm_regularity": rhythm_regularity,
        "qrs_width_ms": qrs_width_ms,
        "p_duration_ms": _profile_value_ms(measurement_profiles, "p_wave") or interval_measurements["p_duration_ms"],
        "p_peak_time_ms": _profile_value_ms(measurement_profiles, "p_peak_time") or interval_measurements["p_peak_time_ms"],
        "pr_interval_ms": _profile_value_ms(measurement_profiles, "pr_interval") or interval_measurements["pr_interval_ms"],
        "pr_segment_ms": _profile_value_ms(measurement_profiles, "pr_segment"),
        "qt_interval_ms": _profile_value_ms(measurement_profiles, "qt_interval") or interval_measurements["qt_interval_ms"],
        "qtc_ms": interval_measurements["qtc_ms"],
        "j_point_ms": _profile_value_ms(measurement_profiles, "j_point"),
        "jt_interval_ms": _profile_value_ms(measurement_profiles, "jt_interval"),
        "t_peak_time_ms": _profile_value_ms(measurement_profiles, "t_peak_time") or interval_measurements["t_peak_time_ms"],
        "tpeak_tend_ms": _profile_value_ms(measurement_profiles, "tpeak_tend") or interval_measurements["tpeak_tend_ms"],
        "t_wave_ms": _profile_value_ms(measurement_profiles, "t_wave"),
        "p_wave_height": p_wave_height,
        "signal_quality_score": round(float(quality_score), 3),
        "quality_gate": quality_gate,
        "quality_label": _quality_label(quality_score),
        "confidence_score": confidence_score,
        "triage_level": triage_level,
        "review_required": review_required,
        "detected_beats": int(len(lead_result.r_peaks)),
        "alignment_score": 1.0,
        "measurement_profiles": measurement_profiles,
        "calipers": {
            "rr_interval": rr_caliper,
            "qrs_width": qrs_caliper,
            "p_wave": additional_calipers.get("p_wave"),
            "p_peak_time": additional_calipers.get("p_peak_time"),
            "pr_interval": additional_calipers.get("pr_interval"),
            "pr_segment": additional_calipers.get("pr_segment"),
            "j_point": additional_calipers.get("j_point"),
            "qt_interval": additional_calipers.get("qt_interval"),
            "jt_interval": additional_calipers.get("jt_interval"),
            "t_peak_time": additional_calipers.get("t_peak_time"),
            "tpeak_tend": additional_calipers.get("tpeak_tend"),
        },
    }


def _apply_cross_lead_alignment(
    recording: ECGRecording,
    lead_results: list,
    lead_analyses: list[dict],
    sample_rate_origin: str,
) -> None:
    candidate_indices = [
        idx
        for idx, (lead_result, summary) in enumerate(zip(lead_results, lead_analyses))
        if len(lead_result.r_peaks) >= 3 and float(summary.get("signal_quality_score", 0.0)) >= 0.30
    ]
    if len(candidate_indices) < 3:
        return

    anchor_index = max(
        candidate_indices,
        key=lambda idx: (0.7 * float(lead_analyses[idx].get("signal_quality_score", 0.0))) + (0.3 * float(lead_results[idx].score)),
    )
    anchor_peaks = np.asarray(lead_results[anchor_index].r_peaks, dtype=int)
    if anchor_peaks.size < 3:
        return

    tolerance_samples = max(1, int(round(recording.sample_rate_hz * 0.09)))
    for idx, (lead_result, summary) in enumerate(zip(lead_results, lead_analyses)):
        alignment_score = _peak_alignment_score(anchor_peaks, np.asarray(lead_result.r_peaks, dtype=int), tolerance_samples)
        summary["alignment_score"] = round(float(alignment_score), 3)

        if idx == anchor_index:
            continue

        base_quality = float(summary.get("signal_quality_score", 0.0))
        adjusted_quality = base_quality if alignment_score >= 0.70 else (base_quality * (0.35 + (0.65 * alignment_score)))
        adjusted_quality = float(np.clip(adjusted_quality, 0.0, 1.0))
        summary["signal_quality_score"] = round(adjusted_quality, 3)
        summary["quality_gate"] = _quality_gate(adjusted_quality)
        summary["quality_label"] = _quality_label(adjusted_quality)
        summary["confidence_score"] = _estimate_confidence(
            recording=recording,
            quality_score=adjusted_quality,
            heart_rate_bpm=summary.get("heart_rate_bpm"),
            beat_count=int(summary.get("detected_beats", 0)),
            rhythm_regularity=str(summary.get("rhythm_regularity", "unknown")),
            sample_rate_origin=sample_rate_origin,
        )
        triage_level, review_required = _triage_decision(
            heart_rate_bpm=summary.get("heart_rate_bpm"),
            quality_score=adjusted_quality,
            rhythm_regularity=str(summary.get("rhythm_regularity", "unknown")),
            qrs_width_ms=summary.get("qrs_width_ms"),
            sample_rate_origin=sample_rate_origin,
        )
        summary["triage_level"] = triage_level
        summary["review_required"] = review_required


def _peak_alignment_score(anchor_peaks: np.ndarray, candidate_peaks: np.ndarray, tolerance_samples: int) -> float:
    if anchor_peaks.size < 2 or candidate_peaks.size < 2:
        return 0.0

    nearest_distances = []
    matched = 0
    for peak in anchor_peaks:
        distance = int(np.min(np.abs(candidate_peaks - peak)))
        nearest_distances.append(distance)
        if distance <= tolerance_samples:
            matched += 1

    median_distance = float(np.median(nearest_distances)) if nearest_distances else float(tolerance_samples * 2)
    coverage = matched / max(int(anchor_peaks.size), 1)
    proximity = float(np.clip(1.0 - (median_distance / max(float(tolerance_samples) * 1.25, 1.0)), 0.0, 1.0))
    count_similarity = 1.0 - (abs(int(candidate_peaks.size) - int(anchor_peaks.size)) / max(int(anchor_peaks.size), int(candidate_peaks.size), 1))
    score = (0.55 * coverage) + (0.30 * proximity) + (0.15 * count_similarity)
    return float(np.clip(score, 0.0, 1.0))


def _estimate_signal_quality(recording: ECGRecording, processed_signal: np.ndarray, r_peaks: np.ndarray) -> float:
    duration_seconds = recording.signal.shape[1] / recording.sample_rate_hz
    beats_per_second = len(r_peaks) / duration_seconds if duration_seconds > 0 else 0.0
    beat_density = min(beats_per_second / 1.2, 1.0)

    if len(r_peaks):
        peak_strength = float(np.median(np.abs(processed_signal[r_peaks])))
    else:
        peak_strength = 0.0

    residual = processed_signal - np.convolve(processed_signal, np.ones(9) / 9.0, mode="same")
    noise = float(np.std(residual)) + 1e-6
    snr_proxy = min(peak_strength / (noise * 3.0), 1.0)

    trace_ratio = float(recording.metadata.get("trace_valid_ratio", 1.0))
    score = 0.35 * beat_density + 0.40 * snr_proxy + 0.25 * trace_ratio
    return float(np.clip(score, 0.0, 1.0))


def _estimate_p_wave_height(raw_signal: np.ndarray, qrs_caliper: dict | None, sample_rate_hz: float) -> float | None:
    if not qrs_caliper:
        return None

    p_peak_sample = qrs_caliper.get("p_peak_sample")
    if p_peak_sample is None:
        return None

    p_peak_sample = int(p_peak_sample)
    baseline_gap = max(2, int(round(0.02 * sample_rate_hz)))
    baseline_window = max(4, int(round(0.06 * sample_rate_hz)))
    peak_window = max(1, int(round(0.01 * sample_rate_hz)))

    peak_start = max(0, p_peak_sample - peak_window)
    peak_stop = min(raw_signal.size, p_peak_sample + peak_window + 1)
    if peak_stop - peak_start < 1:
        return None

    baseline_stop = max(0, p_peak_sample - baseline_gap)
    baseline_start = max(0, baseline_stop - baseline_window)
    if baseline_stop - baseline_start < 2:
        return None

    peak_value = float(np.median(raw_signal[peak_start:peak_stop]))
    baseline_value = float(np.median(raw_signal[baseline_start:baseline_stop]))
    return round(abs(peak_value - baseline_value), 4)


def _quality_label(score: float) -> str:
    if score >= 0.75:
        return "good"
    if score >= 0.45:
        return "moderate"
    return "low"


def _quality_gate(score: float) -> str:
    if score >= 0.75:
        return "pass"
    if score >= 0.45:
        return "review"
    return "fail"


def _classify_regularity(rr_cv: float | None, beat_count: int) -> str:
    if beat_count < 3 or rr_cv is None:
        return "insufficient data"
    if rr_cv < 0.08:
        return "regular"
    if rr_cv < 0.18:
        return "mildly irregular"
    return "irregular"


def _measure_qrs_spans(processed_signal: np.ndarray, r_peaks: np.ndarray, sample_rate_hz: float) -> list[dict]:
    if len(r_peaks) == 0:
        return []

    spans: list[dict] = []
    smoothed_signal = np.convolve(
        processed_signal,
        np.ones(max(3, int(round(0.02 * sample_rate_hz))), dtype=float) / max(3, int(round(0.02 * sample_rate_hz))),
        mode="same",
    )
    max_side = max(1, int(round(0.12 * sample_rate_hz)))
    smooth_window = max(3, int(round(0.01 * sample_rate_hz)))
    if smooth_window % 2 == 0:
        smooth_window += 1
    magnitude = np.convolve(np.abs(processed_signal), np.ones(smooth_window, dtype=float) / smooth_window, mode="same")
    min_width_samples = max(2, int(round(0.07 * sample_rate_hz)))
    onset_padding_samples = max(1, int(round(0.006 * sample_rate_hz)))
    terminal_tail_padding_samples = max(1, int(round(0.006 * sample_rate_hz)))
    p_search_delay = max(2, int(round(0.03 * sample_rate_hz)))
    p_search_window = max(p_search_delay + 2, int(round(0.32 * sample_rate_hz)))
    p_tail_margin = max(2, int(round(0.10 * sample_rate_hz)))
    p_qrs_guard = max(p_search_delay + 6, int(round(0.06 * sample_rate_hz)))
    s_search_window = max(2, int(round(0.08 * sample_rate_hz)))
    t_search_delay = max(2, int(round(0.09 * sample_rate_hz)))
    t_search_window = max(t_search_delay + 2, int(round(0.36 * sample_rate_hz)))
    t_tail_margin = max(2, int(round(0.08 * sample_rate_hz)))

    for peak_idx, peak in enumerate(r_peaks):
        amplitude = float(magnitude[peak])
        if amplitude < 0.08:
            continue

        local_start = max(0, int(peak) - max_side)
        local_stop = min(processed_signal.size, int(peak) + max_side + 1)
        local_magnitude = magnitude[local_start:local_stop]
        noise_floor = float(np.percentile(local_magnitude, 40)) if local_magnitude.size else 0.0
        threshold = max(0.06 * amplitude, noise_floor * 1.35, 0.015)

        left = int(peak)
        while left > 0 and peak - left < max_side and float(magnitude[left]) > threshold:
            left -= 1

        right = int(peak)
        while right < processed_signal.size - 1 and right - peak < max_side and float(magnitude[right]) > threshold:
            right += 1

        left = max(0, left - onset_padding_samples)
        current_width = right - left
        min_width_applied = False
        if current_width <= min_width_samples:
            min_width_applied = True
            deficit = min_width_samples - current_width
            expand_left = deficit // 2
            expand_right = deficit - expand_left
            left = max(0, left - expand_left)
            right = min(processed_signal.size - 1, right + expand_right)
        if min_width_applied:
            right = min(processed_signal.size - 1, right + terminal_tail_padding_samples)

        width_ms = (right - left) / sample_rate_hz * 1000.0
        if 20.0 <= width_ms <= 240.0:
            p_peak_sample = None
            p_peak_amplitude = None
            p_onset_sample = None
            p_offset_sample = None
            s_peak_sample = None
            s_peak_amplitude = None
            t_onset_sample = None
            t_peak_sample = None
            t_peak_amplitude = None
            t_offset_sample = None
            previous_peak = int(r_peaks[peak_idx - 1]) if peak_idx > 0 else 0
            p_search_stop = min(max(int(left) - p_qrs_guard, 0), int(peak) - p_search_delay)
            p_search_start = max(0, int(peak) - p_search_window, previous_peak + p_tail_margin)
            if p_search_stop - p_search_start >= 2:
                p_window = smoothed_signal[p_search_start:p_search_stop]
                p_baseline = _estimate_wave_baseline(p_window)
                p_centered = p_window - p_baseline
                p_margin = max(1, int(round(0.01 * sample_rate_hz)))
                if p_centered.size > (p_margin * 2):
                    p_inner = p_centered[p_margin:-p_margin]
                    p_relative = int(np.argmax(np.abs(p_inner))) + p_margin
                else:
                    p_relative = int(np.argmax(np.abs(p_centered)))
                p_peak_sample = int(p_search_start + p_relative)
                p_peak_amplitude = round(float(processed_signal[p_peak_sample]), 4)
                p_onset_sample = int(
                    p_search_start
                    + _find_wave_boundary_by_amplitude(p_window, p_relative, direction=-1, threshold_fraction=0.18, baseline=p_baseline)
                )
                p_offset_sample = int(
                    p_search_start
                    + _find_wave_boundary_by_amplitude(p_window, p_relative, direction=1, threshold_fraction=0.18, baseline=p_baseline)
                )

            s_search_start = min(int(peak) + 1, processed_signal.size - 1)
            s_search_stop = min(processed_signal.size, max(int(peak) + 2, min(right + 1, int(peak) + s_search_window + 1)))
            if s_search_stop - s_search_start >= 1:
                s_window = processed_signal[s_search_start:s_search_stop]
                s_relative = int(np.argmin(s_window))
                s_peak_sample = int(s_search_start + s_relative)
                s_peak_amplitude = round(float(processed_signal[s_peak_sample]), 4)

            next_peak = int(r_peaks[peak_idx + 1]) if peak_idx < len(r_peaks) - 1 else processed_signal.size
            t_search_start = max(int(right) + 1, int(peak) + t_search_delay)
            t_search_stop = min(processed_signal.size, int(peak) + t_search_window + 1, max(t_search_start + 1, next_peak - t_tail_margin))
            if t_search_stop - t_search_start >= 2:
                t_window = smoothed_signal[t_search_start:t_search_stop]
                t_baseline = _estimate_wave_baseline(t_window)
                t_centered = t_window - t_baseline
                t_margin = max(1, int(round(0.012 * sample_rate_hz)))
                if t_centered.size > (t_margin * 2):
                    t_inner = t_centered[t_margin:-t_margin]
                    t_relative = int(np.argmax(np.abs(t_inner))) + t_margin
                else:
                    t_relative = int(np.argmax(np.abs(t_centered)))
                t_peak_sample = int(t_search_start + t_relative)
                t_peak_amplitude = round(float(processed_signal[t_peak_sample]), 4)
                t_onset_sample = int(
                    t_search_start
                    + _find_wave_boundary_by_amplitude(t_window, t_relative, direction=-1, threshold_fraction=0.14, baseline=t_baseline)
                )
                if t_onset_sample < int(right):
                    t_onset_sample = int(right)
                t_offset_sample = int(
                    t_search_start
                    + _find_t_wave_end_by_baseline(
                        t_window,
                        t_relative,
                        baseline=t_baseline,
                        sample_rate_hz=sample_rate_hz,
                        threshold_fraction=0.025,
                    )
                )

            spans.append(
                {
                    "start_sample": int(left),
                    "peak_sample": int(peak),
                    "end_sample": int(right),
                    "mid_sample": int(round((left + right) / 2)),
                    "peak_amplitude": round(float(abs(processed_signal[peak])), 4),
                    "p_onset_sample": p_onset_sample,
                    "p_peak_sample": p_peak_sample,
                    "p_peak_amplitude": p_peak_amplitude,
                    "p_offset_sample": p_offset_sample,
                    "s_peak_sample": s_peak_sample,
                    "s_peak_amplitude": s_peak_amplitude,
                    "t_onset_sample": t_onset_sample,
                    "t_peak_sample": t_peak_sample,
                    "t_peak_amplitude": t_peak_amplitude,
                    "t_offset_sample": t_offset_sample,
                    "duration_ms": round(float(width_ms), 1),
                }
            )
    return spans


def _select_rr_caliper(r_peaks: np.ndarray, sample_rate_hz: float, signal_length: int) -> dict | None:
    if len(r_peaks) < 2:
        return None

    durations_ms = np.diff(r_peaks).astype(float) / sample_rate_hz * 1000.0
    target = float(np.median(durations_ms))
    record_center = signal_length / 2.0
    pair_midpoints = (r_peaks[:-1] + r_peaks[1:]) / 2.0
    score = np.abs(durations_ms - target) + (np.abs(pair_midpoints - record_center) / max(signal_length, 1)) * 120.0
    best_idx = int(np.argmin(score))
    start_sample = int(r_peaks[best_idx])
    end_sample = int(r_peaks[best_idx + 1])
    duration_ms = round(float(durations_ms[best_idx]), 1)
    return {
        "label": "RR Interval",
        "kind": "rr_interval",
        "start_sample": start_sample,
        "end_sample": end_sample,
        "start_time_s": round(start_sample / sample_rate_hz, 4),
        "end_time_s": round(end_sample / sample_rate_hz, 4),
        "duration_ms": duration_ms,
        "derived_heart_rate_bpm": round(60000.0 / duration_ms, 1) if duration_ms > 0 else None,
    }


def _select_qrs_caliper(qrs_spans: list[dict], r_peaks: np.ndarray, sample_rate_hz: float, signal_length: int) -> dict | None:
    if not qrs_spans:
        return None

    durations = np.asarray([span["duration_ms"] for span in qrs_spans], dtype=float)
    amplitudes = np.asarray([span.get("peak_amplitude", 0.0) for span in qrs_spans], dtype=float)
    target = float(np.median(durations))
    median_amplitude = float(np.median(amplitudes)) if amplitudes.size else 0.0
    record_center = signal_length / 2.0
    rr_samples = np.diff(r_peaks).astype(float) if len(r_peaks) >= 2 else np.array([], dtype=float)
    rr_target = float(np.median(rr_samples)) if rr_samples.size else None
    peak_indices = {int(peak): idx for idx, peak in enumerate(r_peaks.tolist())}
    scores = []
    for span in qrs_spans:
        duration_score = abs(float(span["duration_ms"]) - target)
        normalized_center = abs(float(span["mid_sample"]) - record_center) / max(signal_length / 2.0, 1.0)
        center_score = (normalized_center**1.4) * 58.0

        peak_sample = int(span["peak_sample"])
        edge_ratio = min(peak_sample, max(signal_length - peak_sample, 0)) / max(signal_length, 1)
        edge_penalty = 0.0
        if edge_ratio < 0.08:
            edge_penalty += 42.0
        elif edge_ratio < 0.16:
            edge_penalty += 20.0

        amplitude_score = abs(float(span.get("peak_amplitude", 0.0)) - median_amplitude) * 18.0
        rr_penalty = 0.0
        peak_idx = peak_indices.get(peak_sample)
        if rr_target is not None and peak_idx is not None:
            local_rrs = []
            if peak_idx > 0:
                local_rrs.append(float(r_peaks[peak_idx] - r_peaks[peak_idx - 1]))
            if peak_idx < len(r_peaks) - 1:
                local_rrs.append(float(r_peaks[peak_idx + 1] - r_peaks[peak_idx]))

            if local_rrs:
                rr_penalty = float(np.mean([abs(rr - rr_target) / max(rr_target, 1.0) for rr in local_rrs])) * 60.0
            else:
                rr_penalty = 16.0
        elif rr_target is not None:
            rr_penalty = 20.0

        scores.append(duration_score + center_score + edge_penalty + amplitude_score + rr_penalty)
    best_idx = int(np.argmin(np.asarray(scores, dtype=float)))
    span = qrs_spans[best_idx]
    return {
        "label": "QRS Width",
        "kind": "qrs_width",
        "start_sample": int(span["start_sample"]),
        "end_sample": int(span["end_sample"]),
        "anchor_sample": int(span["peak_sample"]),
        "peak_sample": int(span["peak_sample"]),
        "qrs_onset_sample": int(span["start_sample"]),
        "qrs_end_sample": int(span["end_sample"]),
        "p_onset_sample": None if span.get("p_onset_sample") is None else int(span["p_onset_sample"]),
        "p_peak_sample": None if span.get("p_peak_sample") is None else int(span["p_peak_sample"]),
        "p_peak_amplitude": span.get("p_peak_amplitude"),
        "p_offset_sample": None if span.get("p_offset_sample") is None else int(span["p_offset_sample"]),
        "s_peak_sample": None if span.get("s_peak_sample") is None else int(span["s_peak_sample"]),
        "s_peak_amplitude": span.get("s_peak_amplitude"),
        "j_point_sample": int(span["end_sample"]),
        "t_onset_sample": None if span.get("t_onset_sample") is None else int(span["t_onset_sample"]),
        "t_peak_sample": None if span.get("t_peak_sample") is None else int(span["t_peak_sample"]),
        "t_peak_amplitude": span.get("t_peak_amplitude"),
        "t_offset_sample": None if span.get("t_offset_sample") is None else int(span["t_offset_sample"]),
        "start_time_s": round(float(span["start_sample"]) / sample_rate_hz, 4),
        "end_time_s": round(float(span["end_sample"]) / sample_rate_hz, 4),
        "duration_ms": round(float(span["duration_ms"]), 1),
    }


def _build_additional_calipers(
    qrs_spans: list[dict],
    beat_measurements: list[dict],
    r_peaks: np.ndarray,
    sample_rate_hz: float,
    signal_length: int,
) -> dict[str, dict | None]:
    if not qrs_spans:
        return {
            "p_wave": None,
            "p_peak_time": None,
            "pr_interval": None,
            "pr_segment": None,
            "j_point": None,
            "qt_interval": None,
            "jt_interval": None,
            "t_peak_time": None,
            "tpeak_tend": None,
            "t_wave": None,
        }
    representative_spans = _select_representative_spans(qrs_spans, beat_measurements, signal_length)
    return {
        "p_wave": _build_caliper_from_span(representative_spans.get("p_wave"), sample_rate_hz, "P Wave", "p_wave", "p_onset_sample", "p_offset_sample"),
        "p_peak_time": _build_caliper_from_span(representative_spans.get("p_peak_time"), sample_rate_hz, "P Peak Time", "p_peak_time", "p_onset_sample", "p_peak_sample"),
        "pr_interval": _build_caliper_from_span(representative_spans.get("pr_interval"), sample_rate_hz, "PR Interval", "pr_interval", "p_onset_sample", "start_sample"),
        "pr_segment": _build_caliper_from_span(representative_spans.get("pr_segment"), sample_rate_hz, "PR Segment", "pr_segment", "p_offset_sample", "start_sample"),
        "j_point": _build_point_caliper(representative_spans.get("j_point"), sample_rate_hz, "J Point", "j_point", "end_sample"),
        "qt_interval": _build_caliper_from_span(representative_spans.get("qt_interval"), sample_rate_hz, "QT Interval", "qt_interval", "start_sample", "t_offset_sample"),
        "jt_interval": _build_caliper_from_span(representative_spans.get("jt_interval"), sample_rate_hz, "JT Interval", "jt_interval", "end_sample", "t_offset_sample"),
        "t_peak_time": _build_caliper_from_span(representative_spans.get("t_peak_time"), sample_rate_hz, "T Peak Time", "t_peak_time", "t_onset_sample", "t_peak_sample"),
        "tpeak_tend": _build_caliper_from_span(representative_spans.get("tpeak_tend"), sample_rate_hz, "Tpeak-Tend", "tpeak_tend", "t_peak_sample", "t_offset_sample"),
        "t_wave": _build_caliper_from_span(representative_spans.get("t_wave"), sample_rate_hz, "T Wave", "t_wave", "t_onset_sample", "t_offset_sample"),
    }


def _select_representative_spans(qrs_spans: list[dict], beat_measurements: list[dict], signal_length: int) -> dict[str, dict | None]:
    representatives: dict[str, dict | None] = {key: None for key in MEASUREMENT_ORDER}
    if not qrs_spans or not beat_measurements:
        return representatives

    for key in MEASUREMENT_ORDER:
        representative_idx = _choose_representative_beat_index(beat_measurements, key, signal_length)
        if representative_idx is not None and 0 <= representative_idx < len(qrs_spans):
            representatives[key] = qrs_spans[representative_idx]
    return representatives


def _choose_representative_beat_index(beat_measurements: list[dict], measurement_key: str, signal_length: int) -> int | None:
    candidates = []
    valid_candidates = []
    target_values = []

    for beat in beat_measurements:
        profile = beat.get("measurement_values", {}).get(measurement_key)
        if profile is None:
            continue
        entry = {
            "beat_index": int(beat["beat_index"]),
            "value_samples": int(profile["value_samples"]),
            "mid_sample": int(beat["indices"].get("qrs_onset_idx", 0) + beat["indices"].get("qrs_end_idx", 0)) // 2,
            "is_reliable": bool(beat.get("measurement_validities", {}).get(measurement_key)),
        }
        candidates.append(entry)
        if entry["is_reliable"]:
            valid_candidates.append(entry)
            target_values.append(entry["value_samples"])

    pool = valid_candidates or candidates
    if not pool:
        return None

    target = float(np.median(target_values or [entry["value_samples"] for entry in pool]))
    record_center = signal_length / 2.0
    best_entry = min(
        pool,
        key=lambda entry: abs(entry["value_samples"] - target)
        + (abs(entry["mid_sample"] - record_center) / max(signal_length, 1)) * 240.0,
    )
    return int(best_entry["beat_index"])


def _build_caliper_from_span(
    span: dict | None,
    sample_rate_hz: float,
    label: str,
    kind: str,
    start_key: str,
    end_key: str,
) -> dict | None:
    if not span:
        return None

    start_value = span.get(start_key)
    end_value = span.get(end_key)
    anchor_value = span.get("peak_sample")
    if start_value is None or end_value is None or anchor_value is None:
        return None

    start_sample = int(start_value)
    end_sample = int(end_value)
    allow_zero = kind == "pr_segment"
    if allow_zero:
        if end_sample < start_sample:
            return None
    elif end_sample <= start_sample:
        return None
    display_end_sample = end_sample if end_sample > start_sample else (end_sample + 1)

    peak_value = span.get("p_peak_sample") if kind in {"p_wave", "p_peak_time", "pr_interval"} else span.get("t_peak_sample")
    if kind == "pr_interval":
        peak_value = span.get("p_peak_sample")
    if kind == "t_peak_time":
        peak_value = span.get("t_peak_sample")
    if kind == "tpeak_tend":
        peak_value = span.get("t_peak_sample")

    return {
        "label": label,
        "kind": kind,
        "start_sample": start_sample,
        "end_sample": display_end_sample,
        "anchor_sample": int(anchor_value),
        "peak_sample": None if peak_value is None else int(peak_value),
        "qrs_onset_sample": None if span.get("start_sample") is None else int(span["start_sample"]),
        "qrs_end_sample": None if span.get("end_sample") is None else int(span["end_sample"]),
        "p_onset_sample": None if span.get("p_onset_sample") is None else int(span["p_onset_sample"]),
        "p_peak_sample": None if span.get("p_peak_sample") is None else int(span["p_peak_sample"]),
        "p_peak_amplitude": span.get("p_peak_amplitude"),
        "p_offset_sample": None if span.get("p_offset_sample") is None else int(span["p_offset_sample"]),
        "s_peak_sample": None if span.get("s_peak_sample") is None else int(span["s_peak_sample"]),
        "s_peak_amplitude": span.get("s_peak_amplitude"),
        "j_point_sample": None if span.get("end_sample") is None else int(span["end_sample"]),
        "t_onset_sample": None if span.get("t_onset_sample") is None else int(span["t_onset_sample"]),
        "t_peak_sample": None if span.get("t_peak_sample") is None else int(span["t_peak_sample"]),
        "t_peak_amplitude": span.get("t_peak_amplitude"),
        "t_offset_sample": None if span.get("t_offset_sample") is None else int(span["t_offset_sample"]),
        "start_time_s": round(float(start_sample) / sample_rate_hz, 4),
        "end_time_s": round(float(end_sample) / sample_rate_hz, 4),
        "duration_ms": round(float((end_sample - start_sample) / sample_rate_hz * 1000.0), 1),
    }


def _build_point_caliper(
    span: dict | None,
    sample_rate_hz: float,
    label: str,
    kind: str,
    point_key: str,
) -> dict | None:
    if not span:
        return None

    point_value = span.get(point_key)
    anchor_value = span.get("peak_sample")
    if point_value is None or anchor_value is None:
        return None

    point_sample = int(point_value)
    point_pad = max(1, int(round(0.006 * sample_rate_hz)))
    start_sample = max(0, point_sample - point_pad)
    end_sample = point_sample + point_pad

    return {
        "label": label,
        "kind": kind,
        "start_sample": int(start_sample),
        "end_sample": int(end_sample),
        "anchor_sample": int(anchor_value),
        "peak_sample": None,
        "qrs_onset_sample": None if span.get("start_sample") is None else int(span["start_sample"]),
        "qrs_end_sample": None if span.get("end_sample") is None else int(span["end_sample"]),
        "p_onset_sample": None if span.get("p_onset_sample") is None else int(span["p_onset_sample"]),
        "p_peak_sample": None if span.get("p_peak_sample") is None else int(span["p_peak_sample"]),
        "p_peak_amplitude": span.get("p_peak_amplitude"),
        "p_offset_sample": None if span.get("p_offset_sample") is None else int(span["p_offset_sample"]),
        "s_peak_sample": None if span.get("s_peak_sample") is None else int(span["s_peak_sample"]),
        "s_peak_amplitude": span.get("s_peak_amplitude"),
        "j_point_sample": point_sample,
        "t_onset_sample": None if span.get("t_onset_sample") is None else int(span["t_onset_sample"]),
        "t_peak_sample": None if span.get("t_peak_sample") is None else int(span["t_peak_sample"]),
        "t_peak_amplitude": span.get("t_peak_amplitude"),
        "t_offset_sample": None if span.get("t_offset_sample") is None else int(span["t_offset_sample"]),
        "start_time_s": round(float(start_sample) / sample_rate_hz, 4),
        "end_time_s": round(float(end_sample) / sample_rate_hz, 4),
        "duration_ms": round(float((end_sample - start_sample) / sample_rate_hz * 1000.0), 1),
    }


def _find_wave_boundary(signal_window: np.ndarray, peak_idx: int, direction: int, threshold_fraction: float = 0.05) -> int:
    if signal_window.size == 0:
        return int(peak_idx)

    derivative = np.abs(np.diff(signal_window, prepend=signal_window[0]))
    peak_idx = int(np.clip(peak_idx, 0, signal_window.size - 1))
    peak_derivative = float(derivative[peak_idx]) if peak_idx < derivative.size else 0.0
    threshold = max(peak_derivative * threshold_fraction, 1e-6)
    idx = peak_idx
    while 0 < idx < signal_window.size - 1:
        idx += int(direction)
        if derivative[idx] < threshold:
            return int(idx)
    return int(idx)


def _estimate_wave_baseline(signal_window: np.ndarray) -> float:
    if signal_window.size == 0:
        return 0.0
    edge = max(1, min(signal_window.size // 8, signal_window.size // 2))
    if edge <= 0 or (edge * 2) >= signal_window.size:
        return float(np.median(signal_window))
    edge_samples = np.concatenate((signal_window[:edge], signal_window[-edge:]))
    return float(np.median(edge_samples))


def _find_wave_boundary_by_amplitude(
    signal_window: np.ndarray,
    peak_idx: int,
    direction: int,
    threshold_fraction: float = 0.18,
    baseline: float | None = None,
) -> int:
    if signal_window.size == 0:
        return int(peak_idx)

    peak_idx = int(np.clip(peak_idx, 0, signal_window.size - 1))
    centered = signal_window - (baseline if baseline is not None else _estimate_wave_baseline(signal_window))
    peak_amplitude = float(abs(centered[peak_idx]))
    if peak_amplitude <= 1e-8:
        return int(peak_idx)

    threshold = max(peak_amplitude * threshold_fraction, float(np.std(centered)) * 0.10, 1e-6)
    step = -1 if direction < 0 else 1
    idx = peak_idx
    while True:
        next_idx = idx + step
        if next_idx < 0 or next_idx >= signal_window.size:
            return int(idx)
        idx = next_idx
        if abs(centered[idx]) <= threshold:
            return int(idx)


def _find_t_wave_end_by_baseline(
    signal_window: np.ndarray,
    peak_idx: int,
    baseline: float | None,
    sample_rate_hz: float,
    threshold_fraction: float = 0.025,
) -> int:
    if signal_window.size == 0:
        return int(peak_idx)

    peak_idx = int(np.clip(peak_idx, 0, signal_window.size - 1))
    centered = signal_window - (baseline if baseline is not None else _estimate_wave_baseline(signal_window))
    peak_amplitude = float(abs(centered[peak_idx]))
    if peak_amplitude <= 1e-8:
        return int(peak_idx)

    threshold = max(peak_amplitude * threshold_fraction, float(np.std(centered)) * 0.03, 1e-6)
    stable_samples = max(5, int(round(0.04 * sample_rate_hz)))
    min_tail_samples = max(3, int(round(0.04 * sample_rate_hz)))
    start_idx = min(signal_window.size - 1, peak_idx + min_tail_samples)
    min_end_idx = min(signal_window.size - 1, peak_idx + min_tail_samples)
    stable_idx: int | None = None

    for idx in range(start_idx, signal_window.size):
        stop = min(signal_window.size, idx + stable_samples)
        window = centered[idx:stop]
        if window.size < stable_samples:
            break
        if np.max(np.abs(window)) <= threshold:
            stable_idx = int(idx)
            break

    tangent_idx = _estimate_t_end_by_tangent(centered, peak_idx, start_idx)
    last_above_idx = None
    above_indices = np.flatnonzero(np.abs(centered[start_idx:]) > threshold)
    if above_indices.size:
        last_above_idx = int(start_idx + above_indices[-1] + 1)

    candidates = [min_end_idx]
    if tangent_idx is not None:
        candidates.append(int(tangent_idx))
    if last_above_idx is not None:
        candidates.append(int(last_above_idx))

    candidate_end = int(max(candidates))
    if stable_idx is not None:
        candidate_end = min(max(candidate_end, min_end_idx), max(stable_idx, min_end_idx))
    return int(np.clip(candidate_end, min_end_idx, signal_window.size - 1))


def _estimate_t_end_by_tangent(centered_signal: np.ndarray, peak_idx: int, start_idx: int) -> int | None:
    if centered_signal.size <= start_idx + 2:
        return None

    polarity = 1.0 if centered_signal[peak_idx] >= 0 else -1.0
    derivative = np.gradient(centered_signal.astype(float))
    if polarity >= 0:
        slope_search = derivative[start_idx:]
        if slope_search.size == 0:
            return None
        slope_idx = int(np.argmin(slope_search)) + start_idx
    else:
        slope_search = derivative[start_idx:]
        if slope_search.size == 0:
            return None
        slope_idx = int(np.argmax(slope_search)) + start_idx

    slope = float(derivative[slope_idx])
    if abs(slope) <= 1e-8:
        return None
    intercept = slope_idx - (float(centered_signal[slope_idx]) / slope)
    if not np.isfinite(intercept):
        return None
    return int(np.clip(round(intercept), start_idx, centered_signal.size - 1))


def _compute_interval_measurements(qrs_spans: list[dict], rr_intervals_ms: np.ndarray, sample_rate_hz: float) -> dict[str, float | None]:
    p_durations: list[float] = []
    p_peak_times: list[float] = []
    pr_intervals: list[float] = []
    qt_intervals: list[float] = []
    t_peak_times: list[float] = []
    tpeak_tends: list[float] = []

    for span in qrs_spans:
        p_onset = span.get("p_onset_sample")
        p_peak = span.get("p_peak_sample")
        p_offset = span.get("p_offset_sample")
        qrs_onset = span.get("start_sample")
        j_point = span.get("end_sample")
        t_peak = span.get("t_peak_sample")
        t_offset = span.get("t_offset_sample")
        if p_onset is not None and p_offset is not None and int(p_offset) > int(p_onset):
            p_durations.append((int(p_offset) - int(p_onset)) / sample_rate_hz * 1000.0)
        if p_onset is not None and p_peak is not None and int(p_peak) > int(p_onset):
            p_peak_times.append((int(p_peak) - int(p_onset)) / sample_rate_hz * 1000.0)
        if p_onset is not None and qrs_onset is not None and int(qrs_onset) > int(p_onset):
            pr_intervals.append((int(qrs_onset) - int(p_onset)) / sample_rate_hz * 1000.0)
        if qrs_onset is not None and t_offset is not None and int(t_offset) > int(qrs_onset):
            qt_intervals.append((int(t_offset) - int(qrs_onset)) / sample_rate_hz * 1000.0)
        if j_point is not None and t_peak is not None and int(t_peak) > int(j_point):
            t_peak_times.append((int(t_peak) - int(j_point)) / sample_rate_hz * 1000.0)
        if t_peak is not None and t_offset is not None and int(t_offset) > int(t_peak):
            tpeak_tends.append((int(t_offset) - int(t_peak)) / sample_rate_hz * 1000.0)

    p_duration_ms = _median_or_none(p_durations)
    p_peak_time_ms = _median_or_none(p_peak_times)
    pr_interval_ms = _median_or_none(pr_intervals)
    qt_interval_ms = _median_or_none(qt_intervals)
    t_peak_time_ms = _median_or_none(t_peak_times)
    tpeak_tend_ms = _median_or_none(tpeak_tends)
    rr_median_ms = _median_or_none(rr_intervals_ms.tolist() if isinstance(rr_intervals_ms, np.ndarray) else rr_intervals_ms)
    qtc_ms = None
    if qt_interval_ms is not None and rr_median_ms is not None and rr_median_ms > 0:
        qtc_ms = round(float(qt_interval_ms / np.sqrt(rr_median_ms / 1000.0)), 1)

    return {
        "p_duration_ms": p_duration_ms,
        "p_peak_time_ms": p_peak_time_ms,
        "pr_interval_ms": pr_interval_ms,
        "qt_interval_ms": qt_interval_ms,
        "qtc_ms": qtc_ms,
        "t_peak_time_ms": t_peak_time_ms,
        "tpeak_tend_ms": tpeak_tend_ms,
    }


def _build_beat_measurements(qrs_spans: list[dict], sample_rate_hz: float) -> list[dict]:
    beat_measurements: list[dict] = []
    for beat_index, span in enumerate(qrs_spans):
        indices = {
            "p_onset_idx": _as_int_or_none(span.get("p_onset_sample")),
            "p_peak_idx": _as_int_or_none(span.get("p_peak_sample")),
            "p_offset_idx": _as_int_or_none(span.get("p_offset_sample")),
            "qrs_onset_idx": _as_int_or_none(span.get("start_sample")),
            "qrs_end_idx": _as_int_or_none(span.get("end_sample")),
            "j_idx": _as_int_or_none(span.get("end_sample")),
            "t_onset_idx": _as_int_or_none(span.get("t_onset_sample")),
            "t_peak_idx": _as_int_or_none(span.get("t_peak_sample")),
            "t_end_idx": _as_int_or_none(span.get("t_offset_sample")),
        }
        values = _compute_measurement_values(indices, sample_rate_hz)
        rule_checks, measurement_validities = _validate_measurement_logic(indices, values)
        beat_measurements.append(
            {
                "beat_index": int(beat_index),
                "indices": indices,
                "measurement_values": values,
                "rule_checks": rule_checks,
                "measurement_validities": measurement_validities,
                "measurement_status": "reliable" if all(rule_checks.values()) else "unreliable",
            }
        )
    return beat_measurements


def _compute_measurement_values(indices: dict[str, int | None], sample_rate_hz: float) -> dict[str, dict[str, int | float] | None]:
    def duration(start_key: str, end_key: str, allow_zero: bool = False) -> dict[str, int | float] | None:
        start = indices.get(start_key)
        end = indices.get(end_key)
        if start is None or end is None:
            return None
        if allow_zero:
            if end < start:
                return None
        elif end <= start:
            return None
        sample_count = int(end - start)
        return {
            "value_samples": sample_count,
            "value_ms": round(float(1000.0 * sample_count / sample_rate_hz), 1),
        }

    def point(point_key: str) -> dict[str, int | float] | None:
        point_value = indices.get(point_key)
        if point_value is None:
            return None
        return {
            "value_samples": int(point_value),
            "value_ms": round(float(1000.0 * point_value / sample_rate_hz), 1),
        }

    return {
        "p_wave": duration("p_onset_idx", "p_offset_idx"),
        "p_peak_time": duration("p_onset_idx", "p_peak_idx"),
        "pr_interval": duration("p_onset_idx", "qrs_onset_idx"),
        "pr_segment": duration("p_offset_idx", "qrs_onset_idx", allow_zero=True),
        "qrs_width": duration("qrs_onset_idx", "qrs_end_idx"),
        "j_point": point("j_idx"),
        "t_peak_time": duration("t_onset_idx", "t_peak_idx"),
        "tpeak_tend": duration("t_peak_idx", "t_end_idx"),
        "t_wave": duration("t_onset_idx", "t_end_idx"),
        "qt_interval": duration("qrs_onset_idx", "t_end_idx"),
        "jt_interval": duration("j_idx", "t_end_idx"),
    }


def _validate_measurement_logic(
    indices: dict[str, int | None],
    values: dict[str, dict[str, int | float] | None],
) -> tuple[dict[str, bool], dict[str, bool]]:
    p_onset = indices.get("p_onset_idx")
    p_peak = indices.get("p_peak_idx")
    p_offset = indices.get("p_offset_idx")
    qrs_onset = indices.get("qrs_onset_idx")
    qrs_end = indices.get("qrs_end_idx")
    j_idx = indices.get("j_idx")
    t_onset = indices.get("t_onset_idx")
    t_peak = indices.get("t_peak_idx")
    t_end = indices.get("t_end_idx")

    rule_checks = {
        "p_sequence": p_onset is not None and p_peak is not None and p_offset is not None and p_onset < p_peak < p_offset,
        "p_before_qrs": p_offset is not None and qrs_onset is not None and p_offset <= qrs_onset,
        "qrs_sequence": qrs_onset is not None and qrs_end is not None and qrs_onset < qrs_end,
        "j_equals_qrs_end": j_idx is not None and qrs_end is not None and j_idx == qrs_end,
        "qrs_before_t": qrs_end is not None and t_onset is not None and qrs_end <= t_onset,
        "t_sequence": t_onset is not None and t_peak is not None and t_end is not None and t_onset < t_peak < t_end,
        "pr_ge_p": values.get("pr_interval") is not None and values.get("p_wave") is not None and int(values["pr_interval"]["value_samples"]) >= int(values["p_wave"]["value_samples"]),
        "qt_ge_qrs": values.get("qt_interval") is not None and values.get("qrs_width") is not None and int(values["qt_interval"]["value_samples"]) >= int(values["qrs_width"]["value_samples"]),
        "t_wave_composition": values.get("t_wave") is not None and values.get("t_peak_time") is not None and values.get("tpeak_tend") is not None and int(values["t_wave"]["value_samples"]) == int(values["t_peak_time"]["value_samples"]) + int(values["tpeak_tend"]["value_samples"]),
        "qt_composition": values.get("qt_interval") is not None and values.get("qrs_width") is not None and values.get("jt_interval") is not None and int(values["qt_interval"]["value_samples"]) == int(values["qrs_width"]["value_samples"]) + int(values["jt_interval"]["value_samples"]),
        "pr_segment_non_negative": values.get("pr_segment") is not None,
    }

    measurement_validities = {
        "p_wave": rule_checks["p_sequence"],
        "p_peak_time": rule_checks["p_sequence"],
        "pr_interval": rule_checks["p_sequence"] and rule_checks["p_before_qrs"] and rule_checks["pr_ge_p"],
        "pr_segment": rule_checks["p_before_qrs"] and rule_checks["pr_segment_non_negative"],
        "qrs_width": rule_checks["qrs_sequence"],
        "j_point": rule_checks["qrs_sequence"] and rule_checks["j_equals_qrs_end"],
        "t_peak_time": rule_checks["qrs_before_t"] and rule_checks["t_sequence"],
        "tpeak_tend": rule_checks["t_sequence"] and rule_checks["t_wave_composition"],
        "t_wave": rule_checks["t_sequence"] and rule_checks["t_wave_composition"],
        "qt_interval": rule_checks["qrs_sequence"] and rule_checks["t_sequence"] and rule_checks["qt_ge_qrs"] and rule_checks["qt_composition"],
        "jt_interval": rule_checks["qrs_sequence"] and rule_checks["j_equals_qrs_end"] and rule_checks["t_sequence"] and rule_checks["qt_composition"],
    }
    return rule_checks, measurement_validities


def _aggregate_measurement_profiles(
    beat_measurements: list[dict],
    lead_name: str,
    sample_rate_hz: float,
    quality_score: float,
    confidence_score: float,
) -> dict[str, dict | None]:
    profiles: dict[str, dict | None] = {}
    for key in MEASUREMENT_ORDER:
        candidates = [
            beat
            for beat in beat_measurements
            if beat.get("measurement_values", {}).get(key) is not None
        ]
        reliable = [beat for beat in candidates if beat.get("measurement_validities", {}).get(key)]
        pool = reliable or candidates
        if not pool:
            profiles[key] = None
            continue

        values = [int(beat["measurement_values"][key]["value_samples"]) for beat in pool]
        target = float(np.median(np.asarray(values, dtype=float)))
        representative = min(
            pool,
            key=lambda beat: abs(int(beat["measurement_values"][key]["value_samples"]) - target),
        )
        valid_ratio = (len(reliable) / len(candidates)) if candidates else 0.0
        confidence_value = float(np.clip((quality_score * 58.0) + (confidence_score * 0.28) + (valid_ratio * 24.0), 5.0, 98.0))
        if representative not in reliable:
            confidence_value *= 0.62
        measurement_status = "reliable" if reliable and valid_ratio >= 0.5 and confidence_value >= 40.0 else "unreliable"
        rule_failures = _collect_measurement_rule_failures(key, candidates)
        reliability_reasons = _build_measurement_reliability_reasons(
            measurement_key=key,
            candidates=candidates,
            reliable=reliable,
            representative=representative,
            rule_failures=rule_failures,
            valid_ratio=valid_ratio,
            quality_score=quality_score,
            confidence_value=confidence_value,
            measurement_status=measurement_status,
        )
        profiles[key] = {
            "label": MEASUREMENT_LABELS[key],
            "value_samples": int(round(target)),
            "value_ms": round(float(1000.0 * target / sample_rate_hz), 1),
            "selected_lead": lead_name,
            "confidence": _measurement_confidence_label(confidence_value),
            "confidence_score": round(confidence_value, 1),
            "measurement_status": measurement_status,
            "valid_ratio": round(valid_ratio, 3),
            "representative_beat_index": int(representative["beat_index"]),
            "landmarks": representative.get("indices", {}),
            "rule_failures": rule_failures,
            "reliability_reasons": reliability_reasons,
            "review_required": bool(measurement_status != "reliable" or confidence_value < 55.0),
            "confidence_components": {
                "lead_quality_score": round(float(quality_score), 3),
                "lead_confidence_score": round(float(confidence_score), 1),
                "valid_ratio": round(valid_ratio, 3),
                "candidate_beats": int(len(candidates)),
                "reliable_beats": int(len(reliable)),
                "representative_is_reliable": bool(representative in reliable),
            },
        }
    return profiles


def _select_global_measurement_profiles(lead_analyses: list[dict], default_lead_name: str) -> dict[str, dict | None]:
    selected: dict[str, dict | None] = {}
    for key in MEASUREMENT_ORDER:
        candidates: list[dict] = []
        for lead in lead_analyses:
            profile = lead.get("measurement_profiles", {}).get(key)
            if not profile:
                continue
            lead_name = str(lead.get("lead_name", ""))
            quality_bonus = float(lead.get("signal_quality_score", 0.0)) * 24.0
            alignment_bonus = float(lead.get("alignment_score", 1.0)) * 8.0
            reliability_bonus = 18.0 if str(profile.get("measurement_status")) == "reliable" else 0.0
            score = float(profile.get("confidence_score", 0.0))
            score += quality_bonus
            score += alignment_bonus
            if str(profile.get("measurement_status")) == "reliable":
                score += reliability_bonus
            preferred_leads = MEASUREMENT_LEAD_PREFERENCES.get(key, [])
            preference_bonus = 0.0
            if lead_name in preferred_leads:
                preference_bonus = max(0.0, 16.0 - (preferred_leads.index(lead_name) * 2.5))
                score += preference_bonus
            default_bonus = 0.0
            if lead_name == default_lead_name and lead_name not in preferred_leads:
                default_bonus = 4.0
                score += default_bonus
            candidates.append(
                {
                    "score": score,
                    "profile": dict(profile),
                    "lead_name": lead_name,
                    "measurement_status": str(profile.get("measurement_status", "unavailable")),
                    "confidence_score": float(profile.get("confidence_score", 0.0)),
                    "signal_quality_score": float(lead.get("signal_quality_score", 0.0)),
                    "alignment_score": float(lead.get("alignment_score", 1.0)),
                    "score_breakdown": {
                        "profile_confidence": round(float(profile.get("confidence_score", 0.0)), 1),
                        "quality_bonus": round(quality_bonus, 1),
                        "alignment_bonus": round(alignment_bonus, 1),
                        "reliability_bonus": round(reliability_bonus, 1),
                        "preference_bonus": round(preference_bonus, 1),
                        "default_lead_bonus": round(default_bonus, 1),
                    },
                }
            )

        if not candidates:
            selected[key] = None
            continue
        candidates.sort(key=lambda item: item["score"], reverse=True)
        winner = candidates[0]
        chosen_profile = dict(winner["profile"])
        chosen_profile["selection_score"] = round(float(winner["score"]), 1)
        chosen_profile["preferred_leads"] = list(MEASUREMENT_LEAD_PREFERENCES.get(key, []))
        chosen_profile["selection_score_breakdown"] = winner["score_breakdown"]
        chosen_profile["selection_candidates"] = [
            {
                "lead_name": item["lead_name"],
                "score": round(float(item["score"]), 1),
                "measurement_status": item["measurement_status"],
                "confidence_score": round(float(item["confidence_score"]), 1),
                "signal_quality_score": round(float(item["signal_quality_score"]), 3),
                "alignment_score": round(float(item["alignment_score"]), 3),
            }
            for item in candidates[:3]
        ]
        chosen_profile["lead_selection_reason"] = _build_lead_selection_reason(
            measurement_key=key,
            winner=winner,
            candidates=candidates,
            default_lead_name=default_lead_name,
        )
        selected[key] = chosen_profile
    return selected


def _profile_value_ms(profiles: dict[str, dict | None], key: str) -> float | None:
    profile = profiles.get(key)
    if not profile:
        return None
    value = profile.get("value_ms")
    return None if value is None else round(float(value), 1)


def _measurement_confidence_label(confidence_value: float) -> str:
    if confidence_value >= 75.0:
        return "high"
    if confidence_value >= 45.0:
        return "medium"
    return "low"


def _collect_measurement_rule_failures(measurement_key: str, candidates: list[dict]) -> list[dict]:
    rule_counts: dict[str, int] = {}
    for beat in candidates:
        rule_checks = beat.get("rule_checks", {})
        for rule_key in MEASUREMENT_RULE_MAP.get(measurement_key, []):
            if not bool(rule_checks.get(rule_key, False)):
                rule_counts[rule_key] = rule_counts.get(rule_key, 0) + 1

    return [
        {
            "rule": rule_key,
            "description": MEASUREMENT_RULE_DESCRIPTIONS.get(rule_key, rule_key),
            "failed_beats": int(failed_beats),
        }
        for rule_key, failed_beats in sorted(rule_counts.items(), key=lambda item: (-item[1], item[0]))
    ]


def _build_measurement_reliability_reasons(
    measurement_key: str,
    candidates: list[dict],
    reliable: list[dict],
    representative: dict,
    rule_failures: list[dict],
    valid_ratio: float,
    quality_score: float,
    confidence_value: float,
    measurement_status: str,
) -> list[str]:
    candidate_count = len(candidates)
    reliable_count = len(reliable)
    reasons: list[str] = []
    coverage = round(valid_ratio * 100.0, 1)
    label = MEASUREMENT_LABELS.get(measurement_key, measurement_key)
    if measurement_status == "reliable":
        reasons.append(f"{label} passed its temporal rule set on {reliable_count}/{candidate_count} candidate beats ({coverage}%).")
    else:
        if reliable_count:
            reasons.append(f"Only {reliable_count}/{candidate_count} candidate beats ({coverage}%) satisfied the expected timing rules for {label}.")
        else:
            reasons.append(f"No candidate beat satisfied the full temporal rule set for {label}.")

    if rule_failures:
        dominant = ", ".join(
            f'{item["description"]} ({item["failed_beats"]})'
            for item in rule_failures[:2]
        )
        reasons.append(f"Most common rule breaks: {dominant}.")

    if representative not in reliable and measurement_status != "reliable":
        reasons.append("The representative beat itself did not pass all ordering rules, so visual review is recommended.")
    elif quality_score < 0.65:
        reasons.append("Lead quality is only moderate, so the waveform should still be checked visually.")

    if confidence_value < 40.0:
        reasons.append("Combined lead quality, beat validity, and delineation confidence stayed below the acceptance threshold.")

    return reasons[:3]


def _build_lead_selection_reason(
    measurement_key: str,
    winner: dict,
    candidates: list[dict],
    default_lead_name: str,
) -> str:
    lead_name = str(winner.get("lead_name", "Unavailable"))
    preferred_leads = MEASUREMENT_LEAD_PREFERENCES.get(measurement_key, [])
    reasons: list[str] = []
    if lead_name in preferred_leads:
        preference_rank = preferred_leads.index(lead_name) + 1
        reasons.append(f"{lead_name} is preference {preference_rank}/{len(preferred_leads)} for {MEASUREMENT_LABELS.get(measurement_key, measurement_key)}.")
    if str(winner.get("measurement_status")) == "reliable":
        reasons.append("Reliable delineation increased this lead's selection score.")
    if float(winner.get("signal_quality_score", 0.0)) >= 0.75:
        reasons.append("Signal quality was strong on the selected lead.")
    if float(winner.get("alignment_score", 0.0)) >= 0.8:
        reasons.append("Cross-lead beat alignment was strong.")
    if not reasons and lead_name == default_lead_name:
        reasons.append("The main analysis lead was used as the fallback.")

    runner_ups = [
        f'{candidate["lead_name"]} ({round(float(candidate["score"]), 1)})'
        for candidate in candidates[1:3]
    ]
    if runner_ups:
        reasons.append(f"Next best options were {', '.join(runner_ups)}.")
    return " ".join(reasons[:3])


def _summarize_measurement_profiles(profiles: dict[str, dict | None]) -> dict[str, int | list[str]]:
    available = [profile for profile in profiles.values() if profile]
    unreliable = [profile for profile in available if str(profile.get("measurement_status")) != "reliable"]
    review_required = [profile for profile in available if bool(profile.get("review_required"))]
    return {
        "available_count": int(len(available)),
        "reliable_count": int(len(available) - len(unreliable)),
        "unreliable_count": int(len(unreliable)),
        "review_required_count": int(len(review_required)),
        "unreliable_measurements": [str(profile.get("label", "")) for profile in unreliable],
    }


def _attach_threshold_assessments_to_profiles(
    profiles: dict[str, dict | None],
    threshold_assessments: dict[str, dict],
) -> None:
    for measurement_key in ("p_wave", "pr_interval", "qrs_width"):
        if profiles.get(measurement_key) and threshold_assessments.get(measurement_key):
            profiles[measurement_key]["threshold_assessment"] = threshold_assessments[measurement_key]


def _build_threshold_assessments(
    selected_measurement_profiles: dict[str, dict | None],
    heart_rate_bpm: float | None,
    qtc_ms: float | None,
    analysis_lead_name: str,
    analysis_confidence_score: float,
) -> dict[str, dict]:
    overall_confidence = _measurement_confidence_label(float(analysis_confidence_score))
    assessments = {
        "heart_rate_bpm": _evaluate_threshold_assessment(
            key="heart_rate_bpm",
            label="Heart Rate",
            value=heart_rate_bpm,
            unit="bpm",
            selected_lead=analysis_lead_name,
            confidence=overall_confidence,
            confidence_score=analysis_confidence_score,
            measurement_status="review" if heart_rate_bpm is None else "reliable",
            normal_low=60.0,
            normal_high=100.0,
            borderline_low=65.0,
            borderline_high=95.0,
            low_abnormal_label="bradycardic",
            high_abnormal_label="tachycardic",
            low_borderline_label="near bradycardic threshold",
            high_borderline_label="near tachycardic threshold",
        ),
    }

    profile_configs = {
        "p_wave": {
            "label": "P Wave",
            "unit": "ms",
            "normal_high": 120.0,
            "borderline_high": 110.0,
            "high_abnormal_inclusive": False,
            "high_abnormal_label": "prolonged",
            "high_borderline_label": "near upper limit",
        },
        "pr_interval": {
            "label": "PR Interval",
            "unit": "ms",
            "normal_low": 120.0,
            "normal_high": 200.0,
            "borderline_low": 130.0,
            "borderline_high": 190.0,
            "low_abnormal_label": "short",
            "high_abnormal_label": "prolonged",
            "low_borderline_label": "borderline short",
            "high_borderline_label": "borderline prolonged",
        },
        "qrs_width": {
            "label": "QRS Width",
            "unit": "ms",
            "normal_high": 120.0,
            "borderline_high": 110.0,
            "high_abnormal_inclusive": True,
            "high_abnormal_label": "wide",
            "high_borderline_label": "borderline wide",
        },
    }

    for key, config in profile_configs.items():
        profile = selected_measurement_profiles.get(key)
        assessments[key] = _evaluate_threshold_assessment(
            key=key,
            label=str(config["label"]),
            value=None if not profile else profile.get("value_ms"),
            unit=str(config["unit"]),
            selected_lead=analysis_lead_name if not profile else str(profile.get("selected_lead", analysis_lead_name)),
            confidence="low" if not profile else str(profile.get("confidence", "low")),
            confidence_score=0.0 if not profile else float(profile.get("confidence_score", 0.0)),
            measurement_status="unavailable" if not profile else str(profile.get("measurement_status", "unavailable")),
            normal_low=config.get("normal_low"),
            normal_high=config.get("normal_high"),
            borderline_low=config.get("borderline_low"),
            borderline_high=config.get("borderline_high"),
            high_abnormal_inclusive=bool(config.get("high_abnormal_inclusive", False)),
            low_abnormal_label=str(config.get("low_abnormal_label", "low")),
            high_abnormal_label=str(config.get("high_abnormal_label", "high")),
            low_borderline_label=str(config.get("low_borderline_label", "borderline low")),
            high_borderline_label=str(config.get("high_borderline_label", "borderline high")),
        )

    assessments["qtc_ms"] = _evaluate_threshold_assessment(
        key="qtc_ms",
        label="QTc",
        value=qtc_ms,
        unit="ms",
        selected_lead=analysis_lead_name,
        confidence=overall_confidence,
        confidence_score=analysis_confidence_score,
        measurement_status="review" if qtc_ms is None else "reliable",
        normal_low=340.0,
        normal_high=460.0,
        borderline_low=360.0,
        borderline_high=440.0,
        low_abnormal_inclusive=True,
        high_abnormal_inclusive=True,
        low_abnormal_label="short",
        high_abnormal_label="prolonged",
        low_borderline_label="borderline short",
        high_borderline_label="borderline prolonged",
    )
    return assessments


def _evaluate_threshold_assessment(
    key: str,
    label: str,
    value: float | None,
    unit: str,
    selected_lead: str,
    confidence: str,
    confidence_score: float,
    measurement_status: str,
    normal_low: float | None = None,
    normal_high: float | None = None,
    borderline_low: float | None = None,
    borderline_high: float | None = None,
    low_abnormal_inclusive: bool = False,
    high_abnormal_inclusive: bool = False,
    low_abnormal_label: str = "low",
    high_abnormal_label: str = "high",
    low_borderline_label: str = "borderline low",
    high_borderline_label: str = "borderline high",
) -> dict:
    if value is None:
        return {
            "key": key,
            "label": label,
            "value": None,
            "unit": unit,
            "selected_lead": selected_lead,
            "confidence": confidence,
            "confidence_score": round(float(confidence_score), 1),
            "measurement_status": measurement_status,
            "status": "unavailable",
            "status_label": "Unavailable",
            "summary": "No numeric threshold review was possible for this measurement.",
            "reference_band": _format_reference_band(normal_low, normal_high, unit),
            "profile_name": THRESHOLD_PROFILE_INFO["name"],
        }

    numeric_value = float(value)
    status = "normal"
    status_label = "Normal"
    if normal_low is not None:
        is_low_abnormal = numeric_value <= normal_low if low_abnormal_inclusive else numeric_value < normal_low
        if is_low_abnormal:
            status = "low_abnormal"
            status_label = low_abnormal_label
        elif borderline_low is not None and numeric_value < float(borderline_low):
            status = "low_borderline"
            status_label = low_borderline_label
    if status == "normal" and normal_high is not None:
        is_high_abnormal = numeric_value >= normal_high if high_abnormal_inclusive else numeric_value > normal_high
        if is_high_abnormal:
            status = "high_abnormal"
            status_label = high_abnormal_label
        elif borderline_high is not None and numeric_value >= float(borderline_high):
            status = "high_borderline"
            status_label = high_borderline_label

    reference_band = _format_reference_band(normal_low, normal_high, unit)
    if status == "normal":
        summary = f"Within the configured normal band ({reference_band})." if reference_band else "Within the configured normal band."
    elif status == "low_abnormal":
        summary = f"{label} is {low_abnormal_label} relative to the configured threshold ({reference_band})." if reference_band else f"{label} is {low_abnormal_label}."
    elif status == "high_abnormal":
        summary = f"{label} is {high_abnormal_label} relative to the configured threshold ({reference_band})." if reference_band else f"{label} is {high_abnormal_label}."
    elif status == "low_borderline":
        summary = f"{label} is close to the low abnormal boundary ({reference_band})." if reference_band else f"{label} is close to the low abnormal boundary."
    else:
        summary = f"{label} is close to the high abnormal boundary ({reference_band})." if reference_band else f"{label} is close to the high abnormal boundary."

    return {
        "key": key,
        "label": label,
        "value": round(numeric_value, 1),
        "unit": unit,
        "selected_lead": selected_lead,
        "confidence": confidence,
        "confidence_score": round(float(confidence_score), 1),
        "measurement_status": measurement_status,
        "status": status,
        "status_label": str(status_label).title(),
        "summary": summary,
        "reference_band": reference_band,
        "profile_name": THRESHOLD_PROFILE_INFO["name"],
    }


def _format_reference_band(normal_low: float | None, normal_high: float | None, unit: str) -> str:
    if normal_low is not None and normal_high is not None:
        return f"{int(round(normal_low))}-{int(round(normal_high))} {unit}"
    if normal_high is not None:
        return f"<= {int(round(normal_high))} {unit}"
    if normal_low is not None:
        return f">= {int(round(normal_low))} {unit}"
    return ""


def _as_int_or_none(value: int | float | None) -> int | None:
    if value is None:
        return None
    return int(value)


def _median_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(np.median(np.asarray(values, dtype=float))), 1)


def _estimate_frontal_axis(recording: ECGRecording, lead_results: list) -> float | None:
    lead_i_idx = _find_lead_index(recording.lead_names, {"i", "leadi"})
    lead_avf_idx = _find_lead_index(recording.lead_names, {"avf", "leadavf"})
    if lead_i_idx is None or lead_avf_idx is None:
        return None

    i_area = _mean_signed_qrs_area(lead_results[lead_i_idx].processed_signal, lead_results[lead_i_idx].r_peaks, recording.sample_rate_hz)
    avf_area = _mean_signed_qrs_area(lead_results[lead_avf_idx].processed_signal, lead_results[lead_avf_idx].r_peaks, recording.sample_rate_hz)
    if i_area is None or avf_area is None:
        return None

    magnitude = float(np.hypot(i_area, avf_area))
    if magnitude < 0.05:
        return None

    angle = float(np.degrees(np.arctan2(avf_area, i_area)))
    if angle > 180:
        angle -= 360
    if angle <= -180:
        angle += 360
    return round(angle, 1)


def _find_lead_index(lead_names: list[str], aliases: set[str]) -> int | None:
    for idx, name in enumerate(lead_names):
        normalized = str(name).lower().replace(" ", "").replace("_", "").replace("-", "")
        normalized = normalized.replace("lead", "")
        if normalized in aliases:
            return idx
    return None


def _mean_signed_qrs_area(processed_signal: np.ndarray, r_peaks: np.ndarray, sample_rate_hz: float) -> float | None:
    if len(r_peaks) < 2:
        return None
    left = max(1, int(round(0.04 * sample_rate_hz)))
    right = max(1, int(round(0.06 * sample_rate_hz)))
    windows: list[float] = []
    for peak in r_peaks:
        start = max(0, int(peak) - left)
        stop = min(processed_signal.size, int(peak) + right)
        if stop - start < 3:
            continue
        windows.append(float(np.trapz(processed_signal[start:stop])))
    if not windows:
        return None
    return float(np.median(windows))


def _classify_axis(axis_deg: float | None) -> str:
    if axis_deg is None:
        return "unavailable"
    if -30.0 <= axis_deg <= 90.0:
        return "normal axis"
    if -90.0 < axis_deg < -30.0:
        return "left axis deviation"
    if 90.0 < axis_deg <= 180.0:
        return "right axis deviation"
    return "extreme axis deviation"


def _estimate_confidence(
    recording: ECGRecording,
    quality_score: float,
    heart_rate_bpm: float | None,
    beat_count: int,
    rhythm_regularity: str,
    sample_rate_origin: str,
) -> float:
    score = 22.0 + (quality_score * 68.0)
    if heart_rate_bpm is None:
        score -= 28.0
    elif beat_count < 5:
        score -= 8.0
    if recording.source == "image":
        score -= 5.0
    if sample_rate_origin == "assumed":
        score -= 12.0
    if rhythm_regularity == "insufficient data":
        score -= 10.0
    return round(float(np.clip(score, 5.0, 98.0)), 1)


def _triage_decision(
    heart_rate_bpm: float | None,
    quality_score: float,
    rhythm_regularity: str,
    qrs_width_ms: float | None,
    sample_rate_origin: str,
) -> tuple[str, bool]:
    if quality_score < 0.30 or heart_rate_bpm is None:
        return "needs review", True
    if heart_rate_bpm < 40 or heart_rate_bpm > 150:
        return "urgent review", True
    if qrs_width_ms is not None and qrs_width_ms >= 140:
        return "priority review", True
    if rhythm_regularity == "irregular" and heart_rate_bpm > 110:
        return "priority review", True
    if sample_rate_origin == "assumed":
        return "needs review", True
    if rhythm_regularity == "irregular":
        return "needs review", True
    if quality_score < 0.75:
        return "needs review", True
    return "routine screen", False


def _build_recommendations(
    recording: ECGRecording,
    quality_gate: str,
    triage_level: str,
    rhythm_regularity: str,
    qrs_width_ms: float | None,
    sample_rate_origin: str,
) -> list[str]:
    recommendations: list[str] = []
    if quality_gate == "fail":
        recommendations.append("Retake the ECG or upload a cleaner crop before relying on the automated interpretation.")
    elif quality_gate == "review":
        recommendations.append("Visually verify the waveform and intervals before using this result in a workflow.")

    if recording.source == "image":
        recommendations.append("Verify paper speed and gain on the scanned ECG; a digital CSV export is preferred when available.")
    elif sample_rate_origin == "assumed":
        recommendations.append("Provide the true sampling rate or include a time column so interval measurements can be recalculated reliably.")

    if triage_level in {"urgent review", "priority review"}:
        recommendations.append("Escalate to clinician review promptly and compare with a full 12-lead ECG if this was a single-strip analysis.")
    elif triage_level == "needs review":
        recommendations.append("Keep a human-in-the-loop review step before documenting a final interpretation.")

    if rhythm_regularity == "irregular":
        recommendations.append("Capture a longer rhythm strip or full 12-lead recording to characterize the irregular rhythm.")

    if qrs_width_ms is not None and qrs_width_ms >= 120:
        recommendations.append("Compare with prior ECGs or obtain a full 12-lead tracing to assess possible conduction delay or wide-complex rhythm.")

    if not recommendations:
        recommendations.append("Archive the report and compare with prior ECGs if baseline data is available.")
    return recommendations


def _build_summary(
    lead_name: str,
    heart_rate_bpm: float | None,
    rhythm_regularity: str,
    quality_label: str,
    source: str,
    triage_level: str,
) -> str:
    if heart_rate_bpm is None:
        return (
            f"Analysis used {lead_name}, but the system could not estimate a stable heart rate from the {source} input. "
            f"Current workflow status: {triage_level}."
        )
    return (
        f"Analysis used {lead_name}. Estimated heart rate is {heart_rate_bpm:.1f} bpm, "
        f"the rhythm appears {rhythm_regularity}, signal quality is {quality_label}, and the current workflow status is {triage_level}."
    )
