# ECG Studio

`ECG Studio` is a practical ECG analysis MVP designed for two input types:

- scanned ECG images
- ECG CSV files

It combines the strongest ideas from the GitHub projects we reviewed:

- modular pipeline structure inspired by `HilbertYang/ECG_classification`
- classical filtering and R-peak detection ideas from `Gyungeose/ECG-Signal-Processor` and `ranaumarnadeem/ECG-Signal-Processing-Using-MATLAB`
- image digitization direction from `Saubhagya7008/Image-to-CSV-Converter_python`
- clean reporting and future evaluation mindset from `cristopher-d-delgado/ecg-ai-statistical-evaluation`
- room for later ECG-to-text and classification modules informed by `shaobroad/ECG-Language-Models`

## What it does today

- accepts CSV uploads and infers lead/time columns when possible
- accepts scanned ECG images and digitizes a dominant waveform trace
- corrects uneven scan background before waveform extraction
- auto-selects multiple strip candidates from multi-panel scans
- supports manual strip cropping for multi-panel scanned ECGs
- filters signals with a classical bandpass and optional mains notch
- detects R peaks with a Pan-Tompkins-inspired envelope approach
- estimates heart rate, RR variability, rhythm regularity, and signal quality
- renders a lead-by-lead confidence map with highlighted time regions
- produces a structured report plus diagnostic plots
- serves both a web UI and a CLI

## Current limitations

- scanned image support is best for a single rhythm strip or a clean cropped lead
- arbitrary 12-lead paper layouts are not yet segmented into separate leads
- the analysis is heuristic and educational, not a validated medical device
- there is no P/QRS/T delineation model yet
- there is no full diagnostic classifier yet

## Project layout

```text
ecg-studio/
  app/
    main.py
    cli.py
    models.py
    static/index.html
    services/
      csv_ingest.py
      image_digitizer.py
      signal_processing.py
      analysis.py
      reporting.py
      plotting.py
  tests/
    test_analysis.py
```

## Run locally

```bash
cd /Users/yh/Documents/Playground/ecg-studio
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

## CLI examples

Analyze a CSV:

```bash
ecg-studio csv /path/to/ecg.csv --sample-rate 500
```

Analyze a scanned ECG image:

```bash
ecg-studio image /path/to/ecg.png --duration-seconds 10 --sample-rate 500
```

## Next build steps

- add paper-layout segmentation for 12-lead scanned ECGs
- add beat- and wave-delineation models using LUDB-style segmentation heads
- add 12-lead diagnostic classification for digital ECGs
- add stronger evaluation, calibration, and dataset benchmarking
