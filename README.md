<p align="center">
  <img src="assets/branding/banner.svg" alt="VOXGUARD — VOICE DEEPFAKE VERIFICATION" width="100%"/>
</p>

<p align="center">
  <a href="#problem-statement">Problem</a> ·
  <a href="#proposed-solution">Solution</a> ·
  <a href="#core-capabilities">Capabilities</a> ·
  <a href="#system-architecture">Architecture</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#testing--evaluation">Testing</a> ·
  <a href="#security-considerations">Security</a>
</p>

---

**VOXGUARD** — Real-time AI voice clone defense on ASVspoof 2019 (GOTCHA-inspired).


## Problem Statement

Real-time neural vocoders enable convincing voice-cloning phone fraud that defeats human ear checks and static speaker verification.

## Proposed Solution

VoxGuard pairs 120-dimensional MFCC spectral velocity analysis with dynamic challenge-response prompts transcribed offline by OpenAI Whisper and fused into a unified `CLEAN`/`BLOCKED` verdict.

---

## Core Capabilities

- 120-D MFCC extraction capturing vocoder velocity discontinuities (>90% weight in dynamic deltas)
- Context-bound caller challenges verified offline via local OpenAI Whisper CPU ASR
- Codec and packet-loss channel simulation (GSM, AMR-NB) via FFmpeg

---

## System Architecture

<p align="center">
  <img src="docs/architecture/system-architecture.svg" alt="VOXGUARD System Architecture" width="100%"/>
</p>

```mermaid
flowchart LR
  Audio[1.5s Audio Window] --> MFCC[120-D MFCC Extractor]
  MFCC --> Passive[Passive Classifier]
  Passive --> Chal[Dynamic Challenge + Whisper ASR]
  Chal --> Fuser[Logistic Fuser -> CLEAN/BLOCKED]
```

---

## Technology Stack

Python 3.10+, FastAPI, Scikit-Learn, Librosa, OpenAI Whisper, FFmpeg, Matplotlib

---

## Installation

```bash
git clone https://github.com/nayefsiddique-eng/VoxGuard.git
cd VoxGuard && pip install -r requirements.txt
python -m uvicorn src.pipeline.api:app --reload
```

See [`.env.example`](.env.example) for required environment variables and [`CONTRIBUTING.md`](CONTRIBUTING.md) for development guidelines.

## API & Interactive Documentation

When running locally, interactive OpenAPI / Swagger documentation is served at `http://127.0.0.1:8000/docs`.

---

## Testing & Evaluation

- **Evaluation:** Retains `0.9310` ROC-AUC under combined telephony degradation profiles on ASVspoof 2019 evaluation artifacts (`docs/roc_curves.png`).
- **API Check:** `python -m pytest -q tests/test_results_api.py`.

---

## Security Considerations

Audio uploads are bounded to 10 MiB / 120s; challenges expire after 5 minutes and consume one response.

See [`SECURITY.md`](SECURITY.md) for vulnerability reporting and disclosure practices.

## Known Limitations

Live audio pipeline execution requires `librosa`, `soundfile`, FFmpeg, and the ASVspoof 2019 Logical Access dataset (not installed in the lightweight demo capture environment; existing evaluation charts in `docs/` are preserved).

## Roadmap

- RawNet2 / WavLM neural front-end comparison against MFCC baseline
