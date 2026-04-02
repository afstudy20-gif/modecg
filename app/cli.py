from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.services.analysis import analyze_recording
from app.services.csv_ingest import load_csv_recording
from app.services.image_digitizer import digitize_scanned_ecg
from app.services.reporting import build_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze ECG CSV files or scanned ECG images.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    csv_parser = subparsers.add_parser("csv", help="Analyze an ECG CSV file.")
    csv_parser.add_argument("path", type=Path)
    csv_parser.add_argument("--sample-rate", type=float, default=None, dest="sample_rate")

    image_parser = subparsers.add_parser("image", help="Analyze a scanned ECG image.")
    image_parser.add_argument("path", type=Path)
    image_parser.add_argument("--duration-seconds", type=float, default=10.0)
    image_parser.add_argument("--sample-rate", type=float, default=500.0, dest="sample_rate")

    args = parser.parse_args()

    if args.command == "csv":
        recording = load_csv_recording(args.path.read_bytes(), sample_rate_hz=args.sample_rate)
    else:
        digitized = digitize_scanned_ecg(
            args.path.read_bytes(),
            duration_seconds=args.duration_seconds,
            sample_rate_hz=args.sample_rate,
        )
        recording = digitized.recording

    analysis = analyze_recording(recording)
    report = build_report(recording, analysis)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
