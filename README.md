# Bus EDS Reader

A web app that reads Singapore bus electronic destination signs (EDS) from a
camera or photo and says the bus service and destination aloud, for commuters
with low vision.

```mermaid
flowchart LR
    A["📷 Camera frame<br/>or photo"] --> B["🔍 Detect<br/>YOLO11s"]
    B --> C["✂️ Crop fields<br/>number · destination · route"]
    C --> D["🔤 Read text<br/>fine-tuned PaddleOCR"]
    D --> E["📋 Match<br/>route reference table"]
    E --> F["🔊 Speak<br/>ElevenLabs or browser voice"]

    classDef stage fill:#EFF2EE,stroke:#25634F,stroke-width:2px,color:#323E3C
    class A,B,C,D,E,F stage
```

**Contents:**
1. [Run the app](#1-run-the-app)
2. [Use the app](#2-use-the-app)
3. [How the pipeline works](#3-how-the-pipeline-works)
4. [Results](#4-results)
5. [Project structure](#5-project-structure)
6. [Tests](#6-tests)
7. [Further reading](#7-further-reading)

---

## 1. Run the app

Tested on macOS (Apple M1) with Python 3.14. The commands use `bash`, so on
Windows run them in WSL.

```mermaid
flowchart LR
    S1["1 · Clone"] --> S2["2 · Set up app<br/>environment"]
    S2 --> S3["3 · Set up PaddleOCR<br/>environment"]
    S3 --> S4["4 · Optional:<br/>voice key, TrOCR"]
    S4 --> S5["5 · Start server"]
    S5 --> S6["6 · Open<br/>127.0.0.1:8000"]

    classDef step fill:#EFF2EE,stroke:#25634F,stroke-width:2px,color:#323E3C
    classDef opt fill:#FFFFFF,stroke:#323E3C,stroke-dasharray:5 4,color:#323E3C
    class S1,S2,S3,S5,S6 step
    class S4 opt
```

### Step 1: Clone

```sh
git clone https://github.com/busyclasher/P1-14_CVDL_EDS_BusReader.git
cd P1-14_CVDL_EDS_BusReader
```

The selected detector checkpoint (YOLO11s, 18 MB) and the fine-tuned PaddleOCR
weights are included in the repository. Both are checked against a SHA-256
hash at start-up.

### Step 2: Set up the app environment

```sh
bash scripts/setup.sh
```

This creates `.venv`, installs `requirements-app.txt` and downloads the EasyOCR
model once.

### Step 3: Set up the PaddleOCR environment

PaddleOCR is the default OCR engine. PaddlePaddle doesn't support the app's
Python version, so it runs in its own Python 3.12 environment, which the app
starts as a worker process:

```sh
python3.12 -m venv .cache/paddle-baseline-env
.cache/paddle-baseline-env/bin/pip install paddlepaddle==3.2.2 paddleocr==3.3.2
```

Use another location by setting `EDS_PADDLE_PYTHON`. If this environment is
missing, PaddleOCR shows as unavailable and the other engines still work.

### Step 4 (optional): Voice key and TrOCR

**Natural voice (ElevenLabs).** Create an untracked `.env.local` in the
repository root:

```sh
ELEVENLABS_API_KEY=your-key
```

`ELEVENLABS_VOICE_ID_EN`, `ELEVENLABS_VOICE_ID_ZH` and `ELEVENLABS_MODEL_ID`
are optional. The key stays on the server. Without a key, the app uses the
browser's built-in voice.

**Fine-tuned TrOCR (about 1.3 GB, not in Git).** Download run
`20261117-031848` from the team Drive (`CVDL-OCR-finetune/trocr/`), then:

```sh
.venv/bin/python scripts/install_trocr.py --from ~/Downloads/20261117-031848-....zip
```

### Step 5: Start the server

```sh
bash scripts/run.sh          # or double-click start.command on a Mac
```

### Step 6: Open the app

Go to **http://127.0.0.1:8000/**. Check **http://127.0.0.1:8000/api/health**
if a page reports that models aren't loaded. Stop the server with Ctrl+C.

<details>
<summary>Settings and troubleshooting</summary>

- Settings are `EDS_` environment variables (see `.env.example`). Export them
  in the terminal before `run.sh`; only `.env.local` is read automatically,
  and only for the ElevenLabs settings.
- Use another port with `BUS_EDS_PORT=8001 bash scripts/run.sh`.
- PaddleOCR worker messages: `.runtime/logs/paddle_worker.log`.
- Keep a single server worker. The detector runs on CPU by default.

</details>

---

## 2. Use the app

| Page | What it does |
| --- | --- |
| `/` | Home page |
| `/detect` | Upload a photo, pick a sample or take one camera frame. Shows boxes, crops, OCR and the matched result |
| `/live` | Continuous camera reading with automatic spoken announcements and aiming hints |
| `/evaluation` | Runs PaddleOCR, EasyOCR and TrOCR on the same detections and compares them |
| `/models` | Model sources, confidence definitions and methods |
| `/docs` | Interactive API documentation |

**For a first try:** open `/detect`, choose a sample image and press
**Read result aloud**.

---

## 3. How the pipeline works

### 3.1 System overview

```mermaid
flowchart LR
    subgraph Browser["Browser (HTML, CSS, JS modules)"]
        UI["Detect · Live · Evaluation"]
        SP["Speech<br/>EN / 中文"]
    end
    subgraph Server["FastAPI server"]
        DET["YOLO11s detector"]
        OCR["OCR engines<br/>PaddleOCR · EasyOCR · TrOCR"]
        MAT["Reference matching"]
        TTS["Speech service"]
    end
    W["PaddleOCR worker<br/>Python 3.12"]
    EL["ElevenLabs API"]
    REF[("Route reference table<br/>CSV")]

    UI -- "frame" --> DET --> OCR --> MAT
    OCR <--> W
    MAT --- REF
    MAT -- "result" --> UI
    SP -- "sentence" --> TTS <--> EL
```

The four stages below match the four parts of the project. Each has its own
detailed document in [Further reading](#7-further-reading).

### 3.2 Data preparation

```mermaid
flowchart LR
    R["Collect bus photos<br/>and video frames"] --> SP["Freeze splits<br/>train · val · test"]
    SP --> AN["Auto-annotate<br/>then review every image"]
    AN --> AU["Audit labels<br/>and overlap"]
    AU --> AG["Augment<br/>training set only"]
    AG --> DS[("Reviewed dataset<br/>735 · 53 · 53")]
```

Each image is labelled with four box classes: **EDS panel**, **service
number**, **route / landmark** and **destination**. Validation and test images
are never augmented. Sign-free images (147 train, 10 validation, 12 test) teach
the detector when to find nothing.

```mermaid
xychart-beta
    title "Reviewed dataset (images)"
    x-axis ["Train", "Validation", "Test"]
    y-axis "Images" 0 --> 800
    bar [735, 53, 53]
```

<details>
<summary>Commands to prepare a new batch of images</summary>

Use the separate data-preparation environment (`requirements.txt`), not `.venv`;
the two need different Transformers versions. Replace the date consistently.

```sh
python -m pip install -r requirements.txt

# 1. Put raw images in data/raw/2026-10-31/, then freeze their splits.
python scripts/01_prepare_and_split.py --cutoff 2026-10-31 --output "data/raw/2026-10-31/splits" --write

# 2. Annotate, then review every image in the local editor.
python scripts/02_auto_annotate.py --cutoff 2026-10-31 --input "data/raw/2026-10-31/splits" --output "experiments/eds_autodistill/outputs/2026-10-31-run-001" --limit 0 --run --review

# 3. Export the reviewed labels (skip if exported from the editor).
python scripts/review_annotations.py --run-dir "experiments/eds_autodistill/outputs/2026-10-31-run-001" --export "data/labelled/2026-10-31"

# 4. Audit. Continue only when it reports automated_checks_passed: true.
python scripts/00_audit_dataset.py --input "data/labelled/2026-10-31" --report ".runtime/labelled-audit-2026-10-31.json"

# 5. Augment the training split.
python scripts/03_augment_dataset.py --cutoff 2026-10-31 --input "data/labelled/2026-10-31" --output "data/training/2026-10-31" --multiplier 3 --write
```

Details: [scripts/README.md](scripts/README.md),
[data preparation](docs/data_preparation/README.md),
[annotation guide](docs/annotation/guide.md).

</details>

### 3.3 Detection

YOLO11n, YOLO11s and DETR-ResNet50 were trained on the same dataset (640 px,
batch 4, up to 60 epochs). **YOLO11s** was selected for the highest validation
mAP50:95 and zero false alarms on sign-free validation images.

```mermaid
xychart-beta
    title "Validation mAP50:95 (higher is better)"
    x-axis ["YOLO11n", "YOLO11s (selected)", "DETR-ResNet50"]
    y-axis "mAP50:95" 0 --> 0.4
    bar [0.3383, 0.3510, 0.1746]
```

On the held-out test set, YOLO11s scored **mAP50 0.631** and **mAP50:95
0.327**. The app uses confidence 0.50 and NMS 0.70.

### 3.4 OCR (reading the text)

```mermaid
flowchart LR
    S["Detected sign"] --> C["Field crops"]
    C --> L["Split into<br/>text lines"]
    L --> P["Fine-tuned PaddleOCR<br/>PP-OCRv5 mobile"]
    P --> T["Text +<br/>confidence"]
    S -. "no usable field crop" .-> WD["Pretrained PaddleOCR<br/>reads whole display"]
    WD -.-> T
```

Three OCR models were fine-tuned on our crops and compared: PaddleOCR (CNN +
CTC), EasyOCR (CNN + BiLSTM + CTC) and TrOCR (vision transformer + text
decoder). **Fine-tuned PaddleOCR** was selected and is the default.

```mermaid
xychart-beta
    title "PaddleOCR exact match on test crops: pretrained vs fine-tuned (%)"
    x-axis ["All: before", "All: after", "Dest.: before", "Dest.: after"]
    y-axis "Exact match (%)" 0 --> 100
    bar [64.4, 82.2, 41.2, 70.6]
```

On 45 test crops, character error rate fell from 11.6% to 8.2%, and all 24
service numbers were read correctly.

### 3.5 Reference matching

OCR text can be slightly wrong (`TOR PRYOH INT`). Matching checks it against
the official route table and only shows what it can confirm.

```mermaid
flowchart TD
    N["Service number read"] --> Q1{"Exact match in<br/>route table?"}
    Q1 -- No --> X1["Number withheld<br/>'unable to detect'"]
    Q1 -- Yes --> D["Destination read"]
    D --> Q2{"Similarity ≥ 65<br/>and 10 ahead of<br/>the next option?"}
    Q2 -- Yes --> OK["✅ Show and speak<br/>the reference name"]
    Q2 -- No --> SW{"Line swap: try the<br/>route line and<br/>whole display"}
    SW -- Match --> OK
    SW -- No match --> X2["Destination withheld<br/>raw OCR kept"]

    classDef good fill:#DDE8C8,stroke:#25634F,color:#25634F
    classDef hold fill:#FFF4D6,stroke:#323E3C,color:#323E3C
    class OK good
    class X1,X2 hold
```

If a destination fits another service better, the number read is kept and the
result is flagged as a conflict.

```mermaid
xychart-beta
    title "Destinations correct on the test set (%)"
    x-axis ["Raw OCR, exact", "After matching"]
    y-axis "Correct (%)" 0 --> 100
    bar [68.8, 93.8]
```

On the test set, 15 of 16 destinations were shown correctly after matching
(11 before), with no wrong destinations added. Services: 22 of 24 shown, 0
wrong; the other 2 aren't in the route table.

### 3.6 Speech

```mermaid
flowchart TD
    R["Matched result"] --> Q{"Full match?"}
    Q -- Yes --> S1["Speak on the<br/>first frame"]
    Q -- "Partial" --> S2["Wait for 2 frames<br/>that agree"]
    S1 --> G{"Same bus as<br/>last time?"}
    S2 --> G
    G -- Yes --> N["Stay silent"]
    G -- No --> T["Wait until 3 s after<br/>the last announcement"]
    T --> V["Speak, nearest bus first<br/>ElevenLabs → browser voice fallback"]
```

Example sentences:
- English: "Bus 1 7 4 to Kampong Bahru Bus Terminal, via Corporation Road."
- 中文: "174号巴士，开往Kampong Bahru Bus Terminal，途经Corporation Road。"
- Partial: "Bus 6 4 is approaching. Destination could not be read."

The wording was tested with Whisper as a stand-in listener (not a user study):

```mermaid
xychart-beta
    title "Heard correctly by Whisper (%): original vs current wording"
    x-axis ["Dest.: before", "Dest.: now", "63A: before", "63A: now"]
    y-axis "Heard correctly (%)" 0 --> 100
    bar [20.4, 62.2, 91.0, 99.7]
```

On Live, the app also gives spoken **aiming hints** when no sign can be read,
for example "Sign cut off on the left. Turn slightly left."

---

## 4. Results

| Stage | Test result | Source |
| --- | --- | --- |
| Detection (YOLO11s) | mAP50 0.631, mAP50:95 0.327 (53 images) | [RESULTS.md](evaluation/object_detection/01760a841333/runs/v4-reviewed-01/RESULTS.md) |
| OCR (fine-tuned PaddleOCR) | Exact match 64.4% → 82.2%, CER 11.6% → 8.2% (45 crops) | [OCR_RESULTS.md](evaluation/OCR_RESULTS.md) |
| Reference matching | Destinations 68.8% → 93.8% correct (16 displays) | [REFERENCE_MATCHING_RESULTS.md](evaluation/reference_matching/REFERENCE_MATCHING_RESULTS.md) |
| Speech wording | Destinations heard exactly 20.4% → 62.2% | [evaluation/tts](evaluation/tts/README.md) |
| Speed (Apple M1, CPU) | Median 357 ms per frame, p95 713 ms (135 requests) | [evaluation/latency](evaluation/latency/latency.json) |

Where the time goes (median per frame, ms):

```mermaid
xychart-beta
    title "Median time per stage (ms)"
    x-axis ["Preprocess", "Detection", "OCR", "Matching"]
    y-axis "Milliseconds" 0 --> 250
    bar [8.1, 95.5, 224.1, 0.5]
```

```mermaid
xychart-beta
    title "Median time per frame by signs in view (ms)"
    x-axis ["0 signs", "1 sign", "2+ signs"]
    y-axis "Milliseconds" 0 --> 500
    bar [75.3, 324.8, 476.1]
```

OCR takes about two-thirds of the time, and it grows with the number of signs.

**Limits:** these are results on our labelled photos, not on moving buses in
the field, and the speech wording hasn't been tested with visually impaired
users yet.

---

## 5. Project structure

```text
backend/app/        FastAPI app: API routes, detector, OCR, matching, speech
frontend/           Pages (Detect, Live, Evaluation, Models) and JS modules
src/                Data-preparation library
scripts/            Setup, launch, data preparation, evaluation
colab/ocr_finetune/ OCR fine-tuning notebooks and training scripts
models/             Fine-tuned and pretrained PaddleOCR weights
data/               Reference route table, samples, dataset manifests
evaluation/         Detector runs, OCR scores, matching, speech and latency results
tests/              Backend, frontend and browser tests
docs/               Detailed documentation
```

Three Python environments are used:

| Environment | Used for | Install |
| --- | --- | --- |
| `.venv` | The web app | `bash scripts/setup.sh` |
| `.cache/paddle-baseline-env` (3.12) | PaddleOCR worker | Step 3 above |
| Separate venv | Data preparation | `pip install -r requirements.txt` |

---

## 6. Tests

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
npm ci
npm test
npm run test:browser   # needs Google Chrome and the server running
```

---

## 7. Further reading

| Topic | Document |
| --- | --- |
| Data preparation | [docs/data_preparation](docs/data_preparation/README.md), [annotation guide](docs/annotation/guide.md) |
| Detection | [Run results](evaluation/object_detection/01760a841333/runs/v4-reviewed-01/RESULTS.md), [deployment](docs/OBJECT_DETECTION_DEPLOYMENT.md) |
| OCR | [OCR overview](docs/OCR_README.md), [results](evaluation/OCR_RESULTS.md), [fine-tuning](colab/ocr_finetune/README.md) |
| Reference matching | [Rules and settings](docs/REFERENCE_MATCHING.md), [results](evaluation/reference_matching/REFERENCE_MATCHING_RESULTS.md) |
| Speech | [Wording evaluation](evaluation/tts/README.md) |
| App internals | [Development contract](docs/DEVELOPMENT_CONTRACT.md), [evaluation tools](docs/EVALUATION.md) |
