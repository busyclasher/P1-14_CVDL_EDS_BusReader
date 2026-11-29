# Bus EDS Reader

A web app that reads the electronic destination sign (EDS) on the front or side
of a Singapore bus from a camera frame or photo, and says the service number and
destination aloud. It is built for commuters who are blind or have low vision
and cannot read an approaching bus's sign in time to board it.

This repository is the finalised and cleaned-up version of the original
project repository, [waiyan0x/CVDL-P1-14](https://github.com/waiyan0x/CVDL-P1-14).

**Live app:** <https://eds-reader.livelystone-f8250308.southeastasia.azurecontainerapps.io/> (hosted on Azure Container Apps in Singapore; see
[6.2](#62-cloud-torchserve-on-azure)). The app scales to zero when idle, so the
first visit after a quiet period loads more slowly while the container starts.

**Results at a glance** (details and caveats in [section 8](#8-results)):

- **Detector (YOLO11s, trained on the v9 dataset of 3,030 images):** test
  mAP50 90.5% and mAP50:95 68.2% on a test set of real and generated images.
  The OpenVINO export runs 6 times faster on a CPU.
- **Whole app on 53 real test photos** (measured with the earlier v4 detector):
  the correct service number for 17 of 22 legible signs and the correct
  destination for 10 of 16, with 1 wrong of each; nothing announced on the 12
  photos without a sign.
- **OCR (fine-tuned PaddleOCR):** exact match on test crops rose from 64.4% to
  82.2% after fine-tuning.
- **Speed:** 357 ms per frame on a laptop CPU, 536 ms through the Azure
  deployment, including the network (measured with the v4 detector; v9 uses
  the same YOLO11s network and input size).
- The OCR model and the matching cutoff were chosen with the test data in view,
  so the OCR and whole-app figures are not untouched estimates.

```mermaid
flowchart LR
    A["Camera frame<br/>or photo"] --> B["Detect sign and fields<br/>YOLO11s"]
    B --> C["Crop fields<br/>number · destination · route"]
    C --> D["Read text<br/>fine-tuned PaddleOCR"]
    D --> E["Check against<br/>route table"]
    E --> F["Speak<br/>English or Mandarin"]

    classDef stage fill:#EFF2EE,stroke:#25634F,stroke-width:2px,color:#323E3C
    class A,B,C,D,E,F stage
```

**Contents**

1. [Problem and users](#1-problem-and-users)
2. [Run the app](#2-run-the-app)
3. [Using the app](#3-using-the-app)
4. [Dataset](#4-dataset)
5. [Model development](#5-model-development)
6. [Deployment](#6-deployment)
7. [User interface design](#7-user-interface-design)
8. [Results](#8-results)
9. [Scalability and future work](#9-scalability-and-future-work)
10. [Limitations](#10-limitations)
11. [Project structure and tests](#11-project-structure-and-tests)
12. [Team](#12-team)
13. [References](#13-references)

---

## 1. Problem and users

A bus EDS shows the service number, the destination and sometimes the roads on
the way. A commuter with low vision often cannot read it until the bus has
stopped, and may miss the bus or need to ask someone. Singapore buses come from
several operators with different sign layouts, LED colours and positions.

EDS Reader runs on a phone or laptop camera. It finds the sign, reads each field,
checks the reading against Singapore's route list so that a misread is withheld
instead of spoken, and announces the result.

---

## 2. Run the app

Tested on macOS (Apple M1) with Python 3.14. The commands use `bash`; on Windows,
run them in WSL, or use the Docker route below.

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

The app's detector checkpoint (YOLO11s trained on v9, 18 MB) and the fine-tuned PaddleOCR
weights are stored as normal files. The detector is checked against its SHA-256
at start-up. On Windows, run `git config --global core.longpaths true` before
cloning; some OCR crop file names are longer than the default Windows path limit.

The other v4 and v9 checkpoints (about 925 MB) are stored with
[Git LFS](https://git-lfs.com). The app does not need them. To clone without
downloading them:

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/busyclasher/P1-14_CVDL_EDS_BusReader.git
```

### Step 2: Set up the app environment

```sh
bash scripts/setup.sh
```

This creates `.venv`, installs `requirements-app.txt` and downloads the EasyOCR
model once.

### Step 3: Set up the PaddleOCR environment

PaddleOCR is the default OCR engine. PaddlePaddle does not support the app's
Python version, so it runs in its own Python 3.12 environment, which the app
starts as a worker process:

```sh
python3.12 -m venv .cache/paddle-baseline-env
.cache/paddle-baseline-env/bin/pip install paddlepaddle==3.2.2 paddleocr==3.3.2
```

To use another location, set `EDS_PADDLE_PYTHON`. Without this environment,
PaddleOCR shows as unavailable and the other engines still work.

### Step 4 (optional): Voice key and TrOCR

**Natural voice (ElevenLabs).** Create `.env.local` in the repository root (it is
ignored by Git):

```sh
ELEVENLABS_API_KEY=your-key
```

The key stays on the server. Without a key, the app uses the browser's
built-in voice.

**Fine-tuned TrOCR (about 1.3 GB, not in Git).** Download the `best/` folder of
run `20261117-031848` from the
[team Drive](https://drive.google.com/drive/folders/1KunucTf93zycUacwDdGtxfmQZdVYdnwN)
as a ZIP, then:

```sh
.venv/bin/python scripts/install_trocr.py --from ~/Downloads/20261117-031848-....zip
```

Without it, TrOCR shows as unavailable and the other engines still work.

### Step 5: Start the server

```sh
bash scripts/run.sh          # or double-click start.command on a Mac
```

### Step 6: Open the app

Go to **http://127.0.0.1:8000/**. If a page reports that models are not loaded,
check **http://127.0.0.1:8000/api/health**. Stop the server with Ctrl+C.

<details>
<summary>Settings, Docker and troubleshooting</summary>

- All settings are optional `EDS_` variables, listed in `.env.example`. Put them
  in `.env.local` or export them before `run.sh`; exported values win.
- Use another port with `BUS_EDS_PORT=8001 bash scripts/run.sh`.
- Run an optimised detector with `EDS_DETECTOR_WEIGHTS` (create it first, see
  [6.3](#63-optimised-detector-openvino-and-onnx)).
- PaddleOCR worker messages: `.runtime/logs/paddle_worker.log`.
- Keep a single server worker. The detector runs on the CPU by default.
- **Docker (any OS):** see [docs/HOSTING.md](docs/HOSTING.md). It builds one
  image with all three OCR engines and serves it on port 8080.

</details>

---

## 3. Using the app

| Page | What it does |
| --- | --- |
| `/` | Start page with a link to Live |
| `/live` | Continuous camera reading with automatic spoken announcements, aiming hints and optional distance estimate |
| `/detect` | One image at a time: upload a photo, pick a sample or take one camera frame. Shows boxes, crops, OCR text and the matched result |
| `/evaluation` | Runs PaddleOCR, EasyOCR and TrOCR on the same detector crops of one image and shows each engine's text, confidence and time |
| `/models` | "How it works": a step-by-step walkthrough of one photo through detection, OCR, matching and speech, with each step's timing |
| `/docs` | Interactive API documentation |

**For a first try:** open `/detect`, choose a sample image and press
**Read result aloud**.

---

## 4. Dataset

### 4.1 Detection dataset

Photos of Singapore buses were collected and annotated with four box classes:

| Class | What is boxed |
| --- | --- |
| `front_eds` | The whole lit display panel (front or side; rear displays are excluded) |
| `front_eds_num` | The service number, such as `174` or `92B` |
| `front_eds_route` | Smaller text naming roads or landmarks on the way |
| `front_eds_destination` | The large destination text, including its arrow |

- **Sources (v4, 354 source photos):** 164 phone screenshots, 41 photos
  collected by team members and 34 phone camera photos taken for this project
  (239 in total), plus 114 photos carried over from an earlier 128-photo set.
  They cover different viewing angles, distances, lighting, sign layouts,
  operators, crowded scenes and distracting text such as bus-stop signs and
  adverts ([coverage guide](data/IMAGE_CATEGORIES.md),
  [one example per scene type](data/samples/README.md)).
- **Synthetic images (v9):** v9 grows to 3,030 source images. The images added
  from 20 November are AI-generated scenes of Singapore buses, produced from
  written prompts that set the service, destination, route text, weather,
  viewpoint and sign layout, with the route text checked against the SimplyGo bus route
  guide. Each scene was generated in three or four versions.
- **Annotation:** in Roboflow. Roboflow Auto Label drafted boxes from written
  class descriptions (one relabelling job produced 795 boxes on 178 images),
  then the team reviewed, corrected and approved the images. Class
  rules are decided by text size and meaning, not by position, because operators
  place the route line above or below the destination
  ([annotation guide](docs/annotation/guide.md)).
- **Empty images** (no EDS, or only a rear sign or bus-stop sign) are kept so
  the detector learns when to return nothing.
- **Split hygiene:** validation and test images are never augmented. Images
  whose source photo already appears in another split are removed.

| Version | Source images | Train / valid / test (after augmentation and clean-up) | Empty images | Used for |
| --- | ---: | --- | --- | --- |
| v4 reviewed | 354 real photos | 735 / 53 / 53 | 147 / 10 / 12 | Earlier detector; OCR crops and whole-app test |
| v9 stem-isolated | 3,030 (real + AI-generated) | 6,858 / 294 / 299 | 579 / 20 / 20 | **Detector in the app** |

**Samples in this repository.** The full datasets are not in Git (145 MB and
1.7 GB). [data/dataset_samples](data/dataset_samples/README.md) holds 32 labelled
v4 images with COCO annotations and box previews, the source of all 354 v4
photos, and 12 generated v9 images with their prompts. Both full datasets are
public on [Roboflow Universe](https://universe.roboflow.com/jy-workspace/front-eds)
(CC BY 4.0).

| v4 sample with its boxes | Generated v9 scene |
| --- | --- |
| <img src="data/dataset_samples/detection_v4/previews/test/IMG20261024204414_jpg.rf.77dd1ec648171073ad8e11e874791eef.jpg" alt="Phone photo of a bus with the panel, number, route and destination boxes drawn" width="380"> | <img src="data/dataset_samples/synthetic_v9/A017_svc133_front_three_quarter_nose_left_wet_window_heavy_rain_route_above_destination_v3.jpg" alt="AI-generated image of service 133 to Shenton Way Terminal in heavy rain" width="380"> |

```mermaid
xychart-beta
    title "Boxes per class in the v9 training split"
    x-axis ["Panel", "Number", "Route", "Destination"]
    y-axis "Boxes" 0 --> 8000
    bar [7827, 7410, 5133, 5505]
```

**Augmentation.** Only the training split was augmented, in Roboflow, with
three outputs per photo. Each augmentation copies a change that happens when a
person photographs an approaching bus, and each is kept small enough that the
text inside every labelled box stays readable.

| Augmentation | v4 | v9 | Real-world change it copies |
| --- | --- | --- | --- |
| Rotation | ±5° | ±5° | A phone held slightly tilted, or a bus leaning on a cambered road or a bend |
| Brightness | ±15% | ±20% | Time of day, shade and overcast weather |
| Exposure | ±10% | ±15% | The phone over- or under-exposing because the bright LED panel sits on a darker bus front |
| Blur | up to 1 px | up to 2 px | A moving bus, hand shake or missed focus |
| Noise | 1.01% of pixels | up to 1.49% of pixels | Sensor noise in low light and image compression |

These augmentations were not used:

| Augmentation | Why it was not used |
| --- | --- |
| Horizontal flip | Mirrors the numbers and text, giving signs that never appear on a real bus |
| Vertical flip | Turns the bus and its text upside down |
| 90° rotation | Gives sideways or upside-down signs; small tilts are realistic, quarter turns are not |
| Heavy cropping | Can remove a small side display or cut off numbers and text, losing the layout needed to tell route from destination |
| Heavy blur | Can erase thin route text and small service numbers while their boxes stay labelled |
| Large cutout | Can hide a whole small display or its text while its label remains, giving contradictory training examples |

For the same reasons, YOLO's own training-time augmentations (mosaic, flips,
rotation, colour changes) were switched off; see [5.2](#52-object-detection).
Details: [data/training/README.md](data/training/README.md).

### 4.2 OCR dataset

Field crops were cut from the annotated boxes, then split into single text
lines with a fixed line layout so every OCR model reads the same input.

| Split | Crops | How the text labels were made | Use |
| --- | ---: | --- | --- |
| Train | 387 (366 line images) | Drafted by an AI assistant, 50 checked by a team member | Fine-tuning |
| Validation | 258 | Drafted by an AI assistant, every crop checked by a team member | Checkpoint selection and comparison |
| Test | 118 (45 fully legible, scored) | Drafted by an AI assistant, every crop checked and 19 corrected by a team member | Model comparison |
| Route hold-out | 139 | Typed by a team member without any suggestion | Extra check on route text |

Unreadable parts are marked `[UNK]` and only fully legible crops are scored.
Details: [OCR/README.md](OCR/README.md).

### 4.3 Route reference table

`data/bus_information.csv` lists each service's origin and destination. It was
web-scraped from Wikipedia's [List of bus routes in Singapore](https://en.wikipedia.org/wiki/List_of_bus_routes_in_Singapore) and added to
the project on 6 October 2026. It was cleaned without adding services: 2 duplicate rows dropped, 1 spelling fixed,
spaces and letter case tidied ([data/reference/README.md](data/reference/README.md)).
An abbreviation list (`AVE` → `AVENUE`, `INT` → `INTERCHANGE`, ...) maps sign
text and table names to the same form before comparison.

---

## 5. Model development

### 5.1 System overview

```mermaid
flowchart LR
    subgraph Browser["Browser (HTML, CSS, JS modules)"]
        UI["Live · Detect · Evaluation"]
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

The detector finds the panel and its fields in one pass, instead of first
detecting the bus and then the sign. The four classes are nested: number, route
and destination boxes sit inside a panel box, and fields are grouped into one
display by containment. Each field is then read separately, so the matcher knows
which text is the number and which is the destination.

### 5.2 Object detection

Three architectures were fine-tuned from COCO-pretrained weights on the same
data and compared on validation:

| Model | Type | Why it was tried |
| --- | --- | --- |
| YOLO11n | One-stage CNN detector, 2.6 M parameters | Fastest; suits a phone or a small cloud instance |
| YOLO11s | One-stage CNN detector, 9.4 M parameters | More capacity for small text boxes |
| DETR-ResNet50 | Transformer detector with object queries, no NMS | Tests whether global attention helps with nested boxes |

**Training setup**

| Setting | YOLO11n / YOLO11s | DETR-ResNet50 |
| --- | --- | --- |
| Loss | `7.5 × CIoU box + 0.5 × BCE class + 1.5 × distribution focal loss` | Hungarian matching, then cross-entropy class + L1 box + GIoU |
| Optimiser | AdamW, learning rate 0.00125, linear decay to 1%, 3 warm-up epochs (Ultralytics `auto`) | AdamW, learning rate 1e-5, weight decay 1e-4 |
| Epochs | Up to 60, early stopping after 15 epochs without improvement | 60 |
| Batch | 4 (v4 dataset), 32 (v9 dataset) | 4 (v4), 32 by gradient accumulation (v9) |
| Input / seed | 640 px / 42 | 640 px / 42 |
| Built-in augmentation | Off: no mosaic, flips, rotation or colour change, to keep text readable and panels whole | Off |

**Model selection.** The model with the highest validation mAP50:95 was chosen,
then the confidence threshold (0.50) was chosen on validation, and only then was
the test split evaluated once.

**Why these choices.** Each setting below is either measured in this project's
training logs or is a standard practice; the evidence column says which.

| Choice | Reason | Evidence |
| --- | --- | --- |
| Start from COCO-pretrained weights and fine-tune the whole network | 354 real photos (735 training images) are far too few to learn visual features from zero. COCO weights already respond to edges, shapes and texture; fine-tuning every layer lets them adapt to LED dot text, which looks unlike COCO objects. | Standard transfer learning; `pretrained` in each run's `args.yaml` |
| YOLO11n and YOLO11s, with DETR as a contrast | YOLO11 is a one-stage detector built for real-time use, which the Live page needs. Two sizes test whether extra capacity helps the small text boxes. DETR tests a different design: transformer, set prediction, no NMS. | Table above |
| 640 px input | The size the YOLO11 COCO weights were trained at, and fast enough for Live. 800 px was tested (strategy B): YOLO11s scored 65.3% against 68.4% for strategy A at 640 px, and needed half the batch. | [v9 results](Object-Detection/v9/RESULTS.md) |
| AdamW, learning rate 0.00125, 3 warm-up epochs, linear decay (YOLO) | Ultralytics `optimizer=auto` picks AdamW for short runs and sets the rate to 0.002 × 5 / (4 + classes) = 0.00125 for 4 classes. Warm-up keeps early updates small so they do not damage the pretrained weights. | The `lr/pg0` column of each `results.csv` peaks at 0.0012 |
| AdamW, learning rate 1e-5, weight decay 1e-4 (DETR) | The rate the DETR authors used for the pretrained backbone; a low rate protects pretrained weights on a small dataset. | DETR paper; `settings.json` |
| Up to 60 epochs, early stopping after 15 without improvement | Training stops once validation mAP stops improving, and the kept checkpoint is the best validation epoch, not the last. On v9 the baselines stopped at epochs 21 to 23 (best at 6 to 8). On v4, YOLO11s used all 60 epochs (best at 51), so a longer run might have gained slightly. | `results.csv` of each run |
| Batch 4 (v4), 32 (v9) | v4 has 735 training images, so batch 4 still gives 184 updates per epoch. For the 6,858 v9 images, batch 32 gives steadier gradients and shorter epochs. The 800 px runs used 16, and DETR used 2 images × 16 accumulation steps, to fit GPU memory. | `args.yaml`, DETR `settings.json` |
| No mosaic, flips, rotation or colour change inside YOLO | Flips mirror the text, mosaic cuts panels away from the text boxes inside them, and the Roboflow export already adds small rotation, brightness, blur and noise changes. | [Tuning plan](Object-Detection/TUNING_PLAN.md) |
| Gentle augmentation for v9 (strategy A) | Without augmentation the v9 baselines peaked by epoch 6 to 8. With 2% shifts, 10% scaling and 8% brightness changes, YOLO11s kept improving until epoch 32 and scored 68.4% against 63.9%. | `results.csv`, [v9 results](Object-Detection/v9/RESULTS.md) |
| Select by validation mAP50:95 | It averages box overlap from 0.50 to 0.95, so it rewards tight boxes. Loose boxes cut or pad the text crops that OCR reads. | Standard COCO metric |
| Confidence 0.50, NMS IoU 0.70 | A five-point validation sweep gave the best F1 at 0.50, with no detections on the 10 empty validation images. NMS 0.70 is the Ultralytics default; 0.50 changed validation mAP50:95 by only 0.002. | [v4 results](Object-Detection/v4/01760a841333/runs/v4-reviewed-01/RESULTS.md) |
| Seed 42 | Repeatable runs. | `args.yaml` |

DETR was still improving when training ended (lowest validation loss at epoch
48 of 60 on v4 and 57 of 60 on v9). The DETR authors trained for 300 to 500
epochs, so DETR's scores here show what it reaches within the same budget as
YOLO, not its best possible result.

**Detector results, v4 against v9.** The same three models were trained on
both datasets. The v9 dataset (3,030 images) raised every model's score.

<img src="docs/images/detector_v4_vs_v9.png" alt="Grouped bar charts of mAP50 and mAP50:95 for the v4 and v9 datasets. Validation mAP50 rises from 0.625 to 0.914 for YOLO11n, 0.613 to 0.922 for YOLO11s and 0.438 to 0.887 for DETR; on the held-out test the selected model rises from 0.631 (v4 YOLO11s) to 0.905 (v9 YOLO11s-A). mAP50:95 rises from 0.338 to 0.635, 0.351 to 0.639 and 0.175 to 0.543 on validation, and from 0.327 to 0.682 on the held-out test" width="100%">

| Model | v4: mAP50 / mAP50:95 | v9: mAP50 / mAP50:95 |
| --- | ---: | ---: |
| YOLO11n (validation) | 0.625 / 0.338 | 0.914 / 0.635 |
| YOLO11s (validation) | 0.613 / 0.351 | 0.922 / 0.639 |
| DETR-ResNet50 (validation) | 0.438 / 0.175 | 0.887 / 0.543 |
| **Selected model, held-out test** | YOLO11s: 0.631 / 0.327 (53 real photos) | **YOLO11s-A: 0.905 / 0.682** (299 images) |

The v9 validation rows are the baselines without augmentation. With gentle
augmentation (strategy A, below) YOLO11s reached 0.920 / 0.684 on validation
and was selected. The app runs this v9 YOLO11s (median 16 ms per image on a
CUDA GPU); it replaced the v4 YOLO11s, which the app used before. The chart is drawn
by `scripts/plot_detector_comparison.py`.
[v4 results](Object-Detection/v4/01760a841333/runs/v4-reviewed-01/RESULTS.md),
[v9 results](Object-Detection/v9/RESULTS.md).

**Training behaviour.** The curves below come from each run's `results.csv`
(Ultralytics' own validation pass during training, so the v9 values differ
slightly from the common benchmark in the table further down).

<img src="docs/images/detector_training_curves.png" alt="Three line charts: v4 YOLO11s training box loss falls to 0.16 while validation box loss stays near 1.36 from epoch 20; v4 validation mAP50:95 rises slowly to 0.427 at epoch 51; on v9, YOLO11s without augmentation swings between 0.56 and 0.69 and stops at epoch 23, while gentle augmentation climbs steadily to 0.75 and stops at epoch 47" width="100%">

- On v4, training loss keeps falling while validation loss levels off after
  about 20 epochs: with 735 training images the model starts to memorise
  them. Validation mAP still rises slowly to its best at epoch 51, and early
  stopping keeps that checkpoint rather than the last one.
- On v9 without augmentation, validation mAP swings widely and training stops at
  epoch 23. Gentle augmentation makes it rise steadily for longer and end
  higher, which is why strategy A was selected.

**Where the detector fails.** At the app's settings (confidence 0.50, NMS 0.70),
the v4 detector found 131 of the 221 labelled validation boxes, made 29 false
detections and missed 90; it made no detection on the 10 validation images
without a sign. A review of the 12 hardest validation images found three main
causes ([full review](Object-Detection/v4/01760a841333/runs/v4-reviewed-01/validation_review/REVIEW.md)):

| Small, distant signs are missed | Night side view: nothing detected |
| --- | --- |
| <img src="Object-Detection/v4/01760a841333/runs/v4-reviewed-01/validation_review/overlays/case_01.jpg" alt="Wet road with several buses; only the nearest bus's sign has detected boxes, the three distant buses' signs have labelled boxes but no detections" width="420"> | <img src="Object-Detection/v4/01760a841333/runs/v4-reviewed-01/validation_review/overlays/case_03.jpg" alt="Bus at night seen from the side; its front and side signs have labelled boxes but no detections" width="420"> |

Orange boxes are the labels (`GT`), green boxes are detections (`P`).

1. **Small, distant signs:** those 12 images hold 55 of the 90 misses and 67
   labelled boxes smaller than 0.25% of the image area.
2. **Oblique side views, especially at night:** the text is compressed and
   often over-exposed.
3. **Nested route and destination lines:** 13 unmatched boxes were possible
   confusions between the route and destination classes.

The v9 experiment (about nine times more training images) and strategy B
(larger input for small boxes) both target these causes.

**Training-strategy experiments (v9 dataset).** With the larger v9 dataset, two
strategies were tested on top of each YOLO baseline:

- **A, gentle augmentation:** small shifts (2%), scaling (10%) and brightness
  changes (8%) during training.
- **B, localisation:** larger input (800 px) and box-loss weight raised from 7.5
  to 8.5, to place small field boxes more tightly.

| Model | Baseline | A: gentle augmentation | B: localisation |
| --- | ---: | ---: | ---: |
| YOLO11n | 91.4% / 63.5% | 91.7% / 66.8% | 91.9% / 67.4% |
| YOLO11s | 92.2% / 63.9% | **92.0% / 68.4% (selected)** | 93.1% / 65.3% |
| DETR-ResNet50 | 88.7% / 54.3% | not run | not run |

*Validation mAP50 / mAP50:95, 294 images. Selection used mAP50:95.*

Both strategies raised mAP50:95 for both model sizes. YOLO11s-A scored
**90.5% mAP50 and 68.2% mAP50:95** on the 299-image held-out test. This test
set includes AI-generated scenes, and other versions of some of those scenes are
in the training split, so the v9 test score is likely higher than it would be on
unseen real photos.
DETR was the weakest on both datasets and produced the most false detections on
empty images. [v9 results](Object-Detection/v9/RESULTS.md),
[experiment design](Object-Detection/TUNING_PLAN.md),
[benchmark notebook](Object-Detection/notebooks/object_detection_benchmark.ipynb),
[all detector runs](Object-Detection/README.md).

The app now runs the v9 YOLO11s. The whole-app and speed results in sections
6 and 8 were measured earlier with the v4 YOLO11s. v9 uses the same network and
input size, so the speed is unchanged; the whole-app accuracy will be measured
again with v9.

### 5.3 OCR (reading the text)

```mermaid
flowchart LR
    S["Detected sign"] --> C["Field crops"]
    C --> L["Split into<br/>text lines"]
    L --> P["Fine-tuned PaddleOCR<br/>PP-OCRv5 mobile"]
    P --> T["Text +<br/>confidence"]
    S -. "no usable field crop" .-> WD["Pretrained PaddleOCR<br/>reads whole display"]
    WD -.-> T
```

Three OCR models with different designs were fine-tuned on the same line images
(Colab T4 GPU):

| Model | Architecture | Loss | Optimiser |
| --- | --- | --- | --- |
| PaddleOCR (PP-OCRv5 mobile) | CNN + CTC decoder | CTC | Adam, cosine decay |
| EasyOCR (English g2) | CNN + BiLSTM + CTC | CTC | Adam, constant rate |
| TrOCR (base-printed) | Vision transformer encoder + text decoder | Token cross-entropy | AdamW, linear decay, 10% warm-up |

All three: learning rate 5e-5, batch 8, up to 20 epochs, no augmentation, and
the checkpoint with the lowest validation character error rate (CER) kept.
EasyOCR and TrOCR stopped early after 3 epochs without improvement; PaddleOCR
ran all 20 epochs.

**Why these choices.**

| Choice | Reason | Evidence |
| --- | --- | --- |
| Three models of different design | Tests which recogniser family reads LED dot text best: a CNN with CTC decoding, a CNN with a BiLSTM and CTC, and a transformer encoder-decoder. | Results below |
| Fine-tune pretrained recognisers | 366 training line images are too few to learn reading from zero; the pretrained models already read printed English. | Pretrained columns in the chart below |
| Same learning rate, batch and epoch limit for all three | Keeps the comparison fair: only each framework's own optimiser and schedule differ. | [Training settings](OCR/colab/ocr_finetune/README.md) |
| Learning rate 5e-5 | A small rate stops a pretrained recogniser from forgetting general text reading while it adapts to 366 lines. The best epochs came early (TrOCR epoch 2, EasyOCR epoch 10). | `epoch_log.csv`, `selection.json` |
| Each framework's own optimiser and schedule | Each model is trained with the recipe its authors provide (PaddleOCR config, EasyOCR trainer, Hugging Face trainer). | Training scripts in `OCR/colab/ocr_finetune/` |
| 10% warm-up for TrOCR | An earlier TrOCR run without warm-up reached only 65.6% validation CER; with warm-up it reached 20.2%. | [Fine-tuning notes](OCR/colab/ocr_finetune/README.md) |
| Early stopping with patience 3 (EasyOCR, TrOCR) | Stops when validation CER stops improving. PaddleOCR's training tool runs a fixed number of epochs; its checkpoint is still chosen by validation CER. | `epoch_log.csv` |
| No extra augmentation | The training crops already carry the Roboflow augmentation: the 387 crops are 129 groups of three augmented copies of each photo (rotation, brightness, exposure, blur, noise). | [Labels](OCR/README.md) |
| Checkpoint chosen by validation crop CER | CER counts single-letter errors, and one wrong letter can change a destination. Each framework's default accuracy measure does not. | `selection.json` |
| PP-OCRv5 **mobile** recogniser | The smaller PaddleOCR recogniser, made for CPUs and edge devices; the app runs on CPU locally and on Azure. Its fine-tuned weights are 7.8 MB. | `models/paddleocr-finetuned/` |
| Selection rule: best on at least two of CER, WER and exact match | Avoids choosing on a single metric. | [OCR results](OCR/OCR_RESULTS.md) |

```mermaid
xychart-beta
    title "Test CER (%) before and after fine-tuning, 45 crops (lower is better)"
    x-axis ["PaddleOCR pre", "PaddleOCR fine", "TrOCR pre", "TrOCR fine", "EasyOCR pre", "EasyOCR fine"]
    y-axis "CER (%)" 0 --> 35
    bar [11.6, 8.2, 17.9, 17.4, 32.7, 21.6]
```

| Model (fine-tuned) | CER | WER | Exact match |
| --- | ---: | ---: | ---: |
| **PaddleOCR** | **8.2%** | **19.1%** | **82.2%** |
| TrOCR | 17.4% | 38.3% | 62.2% |
| EasyOCR | 21.6% | 45.7% | 60.0% |

Fine-tuned PaddleOCR was selected. It read all 24 service numbers correctly and
raised destination exact match from 41.2% to 70.6%. The same test crops were
used to choose the model, so these figures are not an independent estimate.

**Synthetic-data experiments.** Two attempts to add generated training text
were tested:

| Run | Added to the 366 real line images | Result | Kept? |
| --- | --- | --- | --- |
| Round 2 (18 Nov) | 2,169 rendered sign-text lines | Test CER: PaddleOCR 8.2% → 9.8%, TrOCR 17.4% → 34.6%, EasyOCR 21.6% → 19.5% | No |
| EDS lines (25 Nov) | 502 lines cut from AI-generated sign images | PaddleOCR validation crop CER 15.2% → 14.1%, exact match 77.7% → 75.4% (not run on test) | No |

The real-only round 1 model stays in the app. [Round 2 results](OCR/OCR_RESULTS_SYNTHETIC.md),
[EDS-line run](OCR/training/eds-20261125-123556/README.md).

[Full OCR results](OCR/OCR_RESULTS.md), [fine-tuning code and settings](OCR/colab/ocr_finetune/README.md).

### 5.4 Reference matching

OCR text can be slightly wrong (`TOR PRYOH INT`). Matching checks it against the
route table and only shows what it can confirm.

```mermaid
flowchart TD
    N["Service number read"] --> Q1{"Exact match in<br/>route table?"}
    Q1 -- No --> X1["Number withheld<br/>'unable to detect'"]
    Q1 -- Yes --> D["Destination read"]
    D --> Q2{"Similarity ≥ 65<br/>and 10 ahead of<br/>the next option?"}
    Q2 -- Yes --> OK["Show and speak<br/>the reference name"]
    Q2 -- No --> SW{"Line swap: try the<br/>route line and<br/>whole display"}
    SW -- Match --> OK
    SW -- No match --> X2["Destination withheld<br/>raw OCR kept"]

    classDef good fill:#DDE8C8,stroke:#25634F,color:#25634F
    classDef hold fill:#FFF4D6,stroke:#323E3C,color:#323E3C
    class OK good
    class X1,X2 hold
```

- Similarity is RapidFuzz `ratio` (0–100) after abbreviations are expanded.
- The 10-point lead stops a reading that fits two destinations equally well.
- **Line swap:** if the detector labels the route line as the destination (or
  the reverse), the other line and a whole-display reading are tried.
- If a destination fits another service better, the number read is kept and the
  result is flagged as a conflict.

```mermaid
xychart-beta
    title "Destinations correct on the test set (%)"
    x-axis ["Raw OCR, exact", "After matching"]
    y-axis "Correct (%)" 0 --> 100
    bar [68.8, 93.8]
```

On the test displays, 15 of 16 destinations were shown correctly after matching
(11 before), with no wrong destination shown. Services: 22 of 24 shown, none
wrong; the other 2 are not in the route table. The cutoff of 65 was chosen
after looking at validation, test and 40 extra AI-generated images, so these
test figures are not untouched. [Rules and settings](docs/REFERENCE_MATCHING.md),
[results](evaluation/reference_matching/REFERENCE_MATCHING_RESULTS.md).

### 5.5 Speech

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

Why these rules: a full match is already confirmed against the route table, so
it is spoken at once. A partial match waits for a second frame that agrees, so a
single misread frame does not trigger speech; this costs one extra frame, about
0.4 s on a laptop and 0.5 s in the cloud at the measured frame rates. The 3 s gap stops two buses being
read back to back. The 3 s value was set by the team and has not been tested
with users.

Example sentences:
- English: "Bus 1 7 4 to Kampong Bahru Bus Terminal, via Corporation Road."
- 中文: "174号巴士，开往Kampong Bahru Bus Terminal，途经Corporation Road。"
- Partial: "Bus 6 4 is approaching. Destination could not be read."

The wording was tuned by playing every route's announcement through three
Windows voices and transcribing it with Whisper (a speech-recognition model used
as a stand-in listener, not a user study):

```mermaid
xychart-beta
    title "Heard correctly by Whisper (%): original vs current wording"
    x-axis ["Dest.: before", "Dest.: now", "63A: before", "63A: now"]
    y-axis "Heard correctly (%)" 0 --> 100
    bar [20.4, 62.2, 91.0, 99.7]
```

[Speech evaluation](evaluation/tts/README.md).

---

## 6. Deployment

### 6.1 Local

The app runs on a laptop with the steps in [section 2](#2-run-the-app). Speed was
measured the same way on the laptop and on the cloud deployment
([6.2](#62-cloud-torchserve-on-azure)): 45 sample photos, each sent 3 times
through the running app, with PaddleOCR (`evaluation/latency/run_latency.py`).
Times are median / p95 in milliseconds, measured with the v4 detector (v9 uses
the same YOLO11s network and input size).

| Measure | Local: Apple M1 CPU, PyTorch | Cloud: Azure, TorchServe, from a laptop in Singapore |
| --- | ---: | ---: |
| Whole request, upload to result | 357 / 713 | 536 / 771 |
| Server processing | 354 / 709 | 436 / 674 |
| Detection | 96 / 169 | 193 / 305 |
| OCR | 224 / 547 | 205 / 465 |
| Matching | 0.5 / 1.2 | 0.9 / 1.8 |
| Sustained rate | 2.8 frames/s | 1.9 frames/s |

In the cloud, the network adds about 100 ms per request. The cloud serves the
same SHA-256-verified PyTorch checkpoint through TorchServe. The ONNX export can
be packaged for TorchServe with `scripts/prepare_torchserve_context.py --onnx`,
and the OpenVINO export runs the same model 6 times faster on a CPU
([6.3](#63-optimised-detector-openvino-and-onnx)).
Raw timings: [local](evaluation/latency/latency.json),
[cloud](evaluation/latency/latency_azure.json).

```mermaid
xychart-beta
    title "Laptop: median time per frame by signs in view (ms)"
    x-axis ["0 signs", "1 sign", "2+ signs"]
    y-axis "Milliseconds" 0 --> 500
    bar [75.3, 324.8, 476.1]
```

On the laptop, OCR takes about two-thirds of the time and grows with the
number of signs.

### 6.2 Cloud (TorchServe on Azure)

Live app: <https://eds-reader.livelystone-f8250308.southeastasia.azurecontainerapps.io/>

```mermaid
flowchart LR
    L["Local project"] --> D["Linux Docker image<br/>linux/amd64"]
    D --> R["Private Azure<br/>Container Registry"]
    R --> A["Azure Container Apps<br/>Southeast Asia (Singapore)"]
    A --> W["Public HTTPS<br/>website"]
```

Inside the running container:

```mermaid
flowchart LR
    U["Browser<br/>(phone or laptop)"] -- HTTPS --> G
    subgraph C["Azure Container App (one container)"]
        G["Web gateway<br/>FastAPI, port 8080"]
        T["TorchServe 0.12<br/>eds-detector.mar<br/>YOLO11s"]
        O["OCR engines<br/>+ matching + speech"]
    end
    G -- "frame, loopback" --> T
    G --> O
```

- The detector is packaged as a TorchServe model archive (`eds-detector.mar`)
  with a custom handler (`deploy/torchserve/eds_handler.py`) and served by
  TorchServe inside the container. The web gateway sends each frame to it over
  the container's loopback interface; only port 8080 is public.
- Hosted on Azure Container Apps under Azure for Students (free student credit),
  scaling between zero and one replica.
- `/readyz` reports ready only after the TorchServe worker and all three OCR
  engines have loaded; `/api/health` shows `detector_runtime: torchserve`.
- A Google Cloud Run route is also documented.

Build and deploy commands: [docs/HOSTING.md](docs/HOSTING.md).

### 6.3 Optimised detector (OpenVINO and ONNX)

`scripts/export_optimised_detector.py` exports the app's YOLO11s and runs each
version on the same 44 sample photos with the app's settings (2-core x86 CPU,
detector call only). The table was measured on the v4 checkpoint; v9 has the
same network, so the speed-ups carry over:

| Format | Size | Median ms | Speed-up | PyTorch boxes found (of 161) |
| --- | ---: | ---: | ---: | ---: |
| PyTorch `.pt` (default) | 18.3 MB | 163.0 | 1.0× | (reference) |
| ONNX Runtime, dynamic shape | 36.6 MB | 116.1 | 1.4× | 161 |
| **OpenVINO FP32** | 36.3 MB | **27.2** | **6.0×** | 161 |
| OpenVINO INT8 | 9.8 MB | 29.1 | 5.6× | 160 |

OpenVINO FP32 gives the same boxes as PyTorch six times faster on this CPU.
INT8 is the smallest file but was not faster here and missed one box. To run
the app with an export:

```sh
.venv/bin/python -m pip install -r requirements-optimised.txt
.venv/bin/python scripts/export_optimised_detector.py --formats openvino
EDS_DETECTOR_WEIGHTS=models/detector/yolo11s-v9_openvino_model bash scripts/run.sh
```

[Full comparison](Object-Detection/optimisation/README.md).

---

## 7. User interface design

Design choices for blind and low-vision users:

- **Audio first.** Live announces each new bus automatically; no button press
  is needed once the camera is running. A bus that was just announced is not
  announced again, and the nearest (largest) sign is read first.
- **Only confirmed text is spoken.** A misread number or destination is withheld
  and the announcement says what could not be read.
- **Aiming hints.** When no sign can be read, Live says which way to turn, for
  example "Sign cut off on the left. Turn slightly left." A new bus
  announcement interrupts a hint. On re-framed sample photos, no hint was given
  for 84% of centred signs (the correct behaviour), and the correct hint was
  given for 57–71% of signs with 20% cut off at one edge
  ([evaluation](evaluation/guiding_prompts/summary-table.md)).
- **English and Mandarin** voices, with ElevenLabs when a key is set and the
  browser voice otherwise.
- **Large yellow-on-black result card** shaped like an LED bus sign, with dashes
  until a reading is confirmed. Detection boxes have thick outlines and are
  named in a legend below the image instead of on the box, where a label would
  cover a small sign. Boxes can be hidden.
- **Accessibility support in the page code:** a skip-to-content link on every
  page, `aria-live` status messages read by screen readers, visible keyboard
  focus, and support for reduced-motion and Windows high-contrast settings.
- **Clear error messages** for camera permission, missing camera and server
  problems, each with the next step to take.
- **Distance estimate (demo).** After calibrating with one bus at a measured
  distance, Live estimates how far later buses are.

**Automated accessibility check.** An axe-core audit against WCAG 2.0 and 2.1
levels A and AA found **no violations** on any of the five pages, and the
browser tests check that every page fits screens from 320 px to 1440 px wide
without sideways scrolling ([audit results](evaluation/accessibility/axe_results.json);
re-run with `node scripts/capture_ui_evidence.cjs`). Automated checks do not
replace testing with blind and low-vision users.

| Live (camera simulated with a sample photo): detected fields and the LED-style result card | Detect on a phone (390 px wide) |
| --- | --- |
| <img src="docs/images/live.png" alt="Live page reading bus 124 to Saint Michael's Bus Terminal from the camera feed" width="560"> | <img src="docs/images/detect-phone.png" alt="Detect page on a phone-sized screen" width="200"> |

| Detect: sample photo, numbered boxes, crops, OCR text and matched result | How it works: step-by-step walkthrough of one photo |
| --- | --- |
| <img src="docs/images/detect.png" alt="Detect page showing bus 176 matched to Bukit Merah Bus Interchange" width="420"> | <img src="docs/images/how-it-works.png" alt="How it works page at step 2, Find the sign" width="420"> |

| Start page | Evaluation: the same crops read by each OCR engine |
| --- | --- |
| <img src="docs/images/home.png" alt="Start page with a pixel-art bus arriving at a stop" width="420"> | <img src="docs/images/evaluation.png" alt="Evaluation page comparing OCR engines on one image" width="420"> |

No study with visually impaired users has been run yet (see
[Limitations](#10-limitations)).

---

## 8. Results

| Stage | Test result | Source |
| --- | --- | --- |
| Detection, model in the app (v9 YOLO11s-A) | mAP50 0.905, mAP50:95 0.682 (299 images)\*\* | [RESULTS.md](Object-Detection/v9/RESULTS.md) |
| Detection, earlier model (v4 YOLO11s) | mAP50 0.631, mAP50:95 0.327 (53 images) | [RESULTS.md](Object-Detection/v4/01760a841333/runs/v4-reviewed-01/RESULTS.md) |
| OCR (fine-tuned PaddleOCR) | Exact match 64.4% → 82.2%, CER 11.6% → 8.2% (45 crops)\* | [OCR_RESULTS.md](OCR/OCR_RESULTS.md) |
| **Whole app on real test photos** (v4 detector + OCR + matching) | Services 17 of 22 correct, 1 wrong; destinations 10 of 16 correct, 1 wrong; 0 announcements on 12 photos without a sign\* | [end_to_end/RESULTS.md](evaluation/end_to_end/RESULTS.md) |
| Reference matching (labelled sign boxes) | Destinations 68.8% → 93.8% correct, 0 wrong (16 displays)\* | [REFERENCE_MATCHING_RESULTS.md](evaluation/reference_matching/REFERENCE_MATCHING_RESULTS.md) |
| Speech wording | Destinations heard exactly 20.4% → 62.2% (Whisper) | [evaluation/tts](evaluation/tts/README.md) |
| Speed, local (Apple M1, CPU, v4 detector) | Median 357 ms per frame, p95 713 ms (135 requests) | [latency.json](evaluation/latency/latency.json) |
| Speed, cloud (Azure, TorchServe, v4 detector) | Median 536 ms per frame including network, p95 771 ms (135 requests) | [latency_azure.json](evaluation/latency/latency_azure.json) |

\* The OCR model and the matching cutoff were chosen with the test data in view,
so these figures are not independent estimates.

**Whole app against the stage results.** With the sign boxes drawn by people,
matching confirms 22 of 22 service numbers and 15 of 16 destinations. Through
the whole app, with the detector's own boxes, it is 17 of 22 and 10 of 16: the
detector missed 12 of the 53 signs, and its boxes give OCR slightly different
text. Detection therefore offered the largest gain, which is why the app now
uses the v9 detector. Two partial readings ("98" from a 983 sign, "5" from a partly hidden
75) matched other real services as partial matches; on the Live page a partial
match is only spoken after two frames in a row agree.
[Details](evaluation/end_to_end/RESULTS.md).

\*\* The v9 test set mixes real and AI-generated images, and other versions of
some generated test scenes are in training, so this figure is likely optimistic.
The v4 detector figure is an independent estimate on real photos.

---

## 9. Scalability and future work

**Serving more users**

- The detector already runs as a separate TorchServe model server, so it can be
  given more workers (`default_workers_per_model`), request batching or a GPU
  without changing the web app.
- The image API is stateless; with the video-session API removed or moved to a
  shared store (for example Redis), the gateway can run several replicas behind
  the Container Apps ingress. Today it is limited to one replica because of that
  in-memory state.
- OCR is the slowest stage and grows with the number of signs. It can be moved
  into its own TorchServe or Paddle Serving model and the field crops of one
  frame sent as one batch.
- The detector already runs as OpenVINO (6× faster on a CPU) and ONNX. These
  exports can be converted further for phones (Core ML, TensorFlow Lite) to read
  signs on the device without a server.
- Package the OpenVINO or ONNX detector in the TorchServe image to cut cloud
  CPU time per frame (`scripts/prepare_torchserve_context.py --onnx`).

**More buses and places**

- New or changed routes need only an updated CSV; no retraining.
- Other operators or cities: add a few hundred annotated photos with the same
  four classes and fine-tune from the current weights.
- Re-measure the whole app with the v9 detector on new real photos that are in
  neither the v4 nor the v9 training data.
- Track each bus over several frames to combine readings and to announce when a
  bus is arriving or leaving.

**Other uses of the same pipeline**

The pipeline (detect a display, crop its fields, read them, check against a
known list, speak the result) is not specific to buses. With a new dataset and
reference list it could read:

- MRT and LRT platform screens and train destination displays;
- medicine packaging and prescription labels, checked against a drug list, for
  patients with low vision;
- readings on medical devices with segment or LED displays (blood pressure
  monitors, glucose meters);
- shop and street signs, checked against a map.

---

## 10. Limitations

- All accuracy figures come from still photos and crops, not from moving buses
  recorded in the field.
- The announcements have not been tested with blind or low-vision users;
  Whisper was used as a stand-in listener.
- OCR training labels and the matching answer key were drafted by an AI
  assistant; OCR validation and test labels were checked by a team member, and
  the answer key was checked against the route table.
- v9 adds AI-generated images. Its test split shares generated scenes with
  training, and its scores are not separated into real and generated images.
- The 40-image benchmark used to set the matching cutoff is AI-generated.
- Test sets are small for OCR (45 crops), matching (16 destinations) and the
  whole-app test (22 scorable service numbers, 16 destinations).
- The OCR model and matching cutoff were chosen with test data in view.
- The route table comes from Wikipedia, which is edited by volunteers, so it can
  lag behind route changes; some services seen on real signs (for example 147E,
  74E, 350) are missing and are reported as "unable to detect".
- The route table has no road names and no travel direction, so route text is
  shown but not checked, and a matched destination may be either end of the
  route.

---

## 11. Project structure and tests

```text
Object-Detection/   Detector: runs and results per dataset version, checkpoints, exports
  baseline/  v4/  v9/     Runs for each dataset version (v9 = the app's detector)
  weights/  optimisation/  notebooks/   Checkpoint backups, ONNX/OpenVINO exports, benchmark notebook
OCR/                OCR: results, raw runs, scoring, labels, fine-tuning code and runs
  runs/  scoring/  training/  colab/  dataset/  review/  layouts/  annotations/
evaluation/         Whole-system results: matching, speech, latency, accessibility, generated-image benchmark
data/               Route reference table, dataset samples, dataset documentation
models/             Fine-tuned and pretrained PaddleOCR weights loaded by the app
backend/app/        FastAPI app: API routes, detector, OCR, matching, speech
frontend/           Pages (Live, Detect, Evaluation, How it works) and JS modules
deploy/torchserve/  TorchServe handler, config and Dockerfile for the cloud image
src/                Data-preparation library
scripts/            Setup, launch, data preparation, training, evaluation, export
notebooks/          Data visual checks
tests/              Backend, frontend and browser tests
docs/               Cross-cutting documentation (older working notes in docs/archive/)
```

Each of `Object-Detection/` and `OCR/` has a README that indexes its folders:
[Object-Detection/README.md](Object-Detection/README.md),
[OCR/README.md](OCR/README.md).

Three Python environments are used:

| Environment | Used for | Install |
| --- | --- | --- |
| `.venv` | The web app | `bash scripts/setup.sh` |
| `.cache/paddle-baseline-env` (3.12) | PaddleOCR worker | Step 3 above |
| Separate venv | Data preparation | `pip install -r requirements.txt` |

Tests:

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
npm ci
npm test
npm run test:browser   # needs Google Chrome and the server running
```

Further reading:

| Topic | Document |
| --- | --- |
| Data | [data/README.md](data/README.md), [dataset samples](data/dataset_samples/README.md), [training datasets](data/training/README.md), [annotation guide](docs/annotation/guide.md), [data-preparation phases](docs/data_preparation/README.md) |
| Detection | [overview and all runs](Object-Detection/README.md), [v9 results (app)](Object-Detection/v9/RESULTS.md), [v4 results](Object-Detection/v4/01760a841333/runs/v4-reviewed-01/RESULTS.md), [benchmark notebook](Object-Detection/notebooks/object_detection_benchmark.ipynb), [detector deployment](Object-Detection/DEPLOYMENT.md) |
| OCR | [overview and folder index](OCR/README.md), [results](OCR/OCR_RESULTS.md), [run index](OCR/runs/README.md), [fine-tuning](OCR/colab/ocr_finetune/README.md) |
| Reference matching | [rules and settings](docs/REFERENCE_MATCHING.md), [results](evaluation/reference_matching/REFERENCE_MATCHING_RESULTS.md) |
| Speech | [wording evaluation](evaluation/tts/README.md) |
| Hosting | [docs/HOSTING.md](docs/HOSTING.md) |
| All evaluation results | [docs/EVALUATION.md](docs/EVALUATION.md) |

---

## 12. Team

| Member | Main responsibilities |
| --- | --- |
| Jun Yong Goh (junyonggoh2004) | Data preparation scripts, dataset documentation, object detection and OCR evaluation and experiments, reference matching, latency measurement |
| Brendan Chan (brendanc2122) | Detection dataset (Roboflow v4, v9), detector training and benchmarks (YOLO11n/s, DETR), v9 training-strategy experiments |
| Cody T. (busyclasher) | OCR transcription, fine-tuning and evaluation of PaddleOCR, EasyOCR and TrOCR; ElevenLabs voices; low-vision display changes |
| Sitt Min Naing (smn-sit10) | App integration, Live page, aiming hints, speech wording and its Whisper evaluation, OCR run with generated EDS lines |
| Wai Yan (waiyan0x) | Web application, Docker image, TorchServe and Azure deployment |

Names in brackets are GitHub usernames. Wai Yan's account was previously named
CharmTzy, which appears on older commits.

---

## 13. References

- G. Jocher et al., *Ultralytics YOLO11*, 2024. https://docs.ultralytics.com/models/yolo11
- N. Carion et al., "End-to-End Object Detection with Transformers" (DETR), ECCV 2020.
- PaddlePaddle, *PaddleOCR 3.x and PP-OCRv5*. https://github.com/PaddlePaddle/PaddleOCR
- M. Li et al., "TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models", AAAI 2023.
- JaidedAI, *EasyOCR*. https://github.com/JaidedAI/EasyOCR
- A. Graves et al., "Connectionist Temporal Classification", ICML 2006.
- Z. Zheng et al., "Distance-IoU Loss" (CIoU), AAAI 2020; X. Li et al., "Generalized Focal Loss" (DFL), NeurIPS 2020.
- Roboflow (annotation, Auto Label and augmentation). https://roboflow.com
- PyTorch, *TorchServe*. https://pytorch.org/serve
- ONNX Runtime. https://onnxruntime.ai
- Intel, *OpenVINO toolkit*. https://docs.openvino.ai
- RapidFuzz. https://github.com/rapidfuzz/RapidFuzz
- Wikipedia, "List of bus routes in Singapore" (source of the route table). https://en.wikipedia.org/wiki/List_of_bus_routes_in_Singapore
- A. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper), 2022.
- ElevenLabs text-to-speech API. https://elevenlabs.io
