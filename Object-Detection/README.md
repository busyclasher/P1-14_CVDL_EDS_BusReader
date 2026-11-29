# Object detection

Everything for the sign detector: training runs, results, checkpoints,
optimised exports and design documents. The detector finds the sign panel and
its number, route and destination fields in one pass (four classes). The app
uses the YOLO11s trained on the Roboflow v9 dataset with gentle augmentation.

## Folder contents

| Folder or file | What it holds |
| --- | --- |
| [`baseline/`](baseline/bf938f526d2c/runs/baseline-01/RESULTS.md) | First three-model comparison on the earlier 2026-10-30 export (411 / 39 / 20 images) |
| [`v4/`](v4/01760a841333/runs/v4-reviewed-01/RESULTS.md) | Reviewed Roboflow v4 dataset (735 / 53 / 53 images): the detector the app used before v9 |
| [`v4/ocr_handoff_package/`](v4/ocr_handoff_package/README.md) | The v4 crops, photos and checkpoint packaged for the OCR stage (one Git LFS ZIP) |
| [`v9/`](v9/RESULTS.md) | Roboflow v9 dataset (6,858 / 294 / 299 images): 3 baselines and 4 training-strategy variants; **YOLO11s-A is the detector used by the app** |
| [`weights/`](weights/v9/README.md) | YOLO `best.pt` and `last.pt` backups for v4 and v9 (Git LFS) |
| [`optimisation/`](optimisation/README.md) | ONNX and OpenVINO exports of the app's detector and their CPU speed |
| [`notebooks/`](notebooks/object_detection_benchmark.ipynb) | Benchmark notebook: training, validation, test and per-class tables |
| [TUNING_PLAN.md](TUNING_PLAN.md) | Design and settings of the v9 A/B training-strategy experiments |
| [DEPLOYMENT.md](DEPLOYMENT.md) | How the app loads, checks and runs the detector |
| [HANDOFF.md](HANDOFF.md) | Notes passed from detection to OCR (Brendan to Cody) |

Inside each version folder, runs are stored by dataset fingerprint (the first
12 characters of the dataset manifest's SHA-256), then run ID, then model:
`<fingerprint>/runs/<run-id>/<model>/` with `train/`, `validation/`, `test/`,
`checkpoints/` and `status.json`. The fingerprint changes whenever any image or
label changes, so a run can always be traced to the exact data it used.

## Results

| Version | Selected model | Validation mAP50 / mAP50:95 | Test mAP50 / mAP50:95 | Test images |
| --- | --- | ---: | ---: | ---: |
| [baseline](baseline/bf938f526d2c/runs/baseline-01/RESULTS.md) | YOLO11s | 67.3% / 42.7% | 70.8% / 39.4% | 20 |
| [v4](v4/01760a841333/runs/v4-reviewed-01/RESULTS.md) | YOLO11s | 61.3% / 35.1% | 63.1% / 32.7% | 53 |
| [v9](v9/RESULTS.md) (in the app) | YOLO11s-A | 92.0% / 68.4% | **90.5% / 68.2%** | 299 |

![v4 against v9 detector scores](../docs/images/detector_v4_vs_v9.png)

The three datasets have different test sets, so the scores are not directly
comparable. The v9 test set includes AI-generated scenes related to training
scenes, so its score is likely optimistic (see the v9 results). In every run,
validation chose the model and the threshold, and the test split was evaluated
once for the selected model only. Do not reuse a test split to change a model or
threshold; make a new run ID instead.

## Files and storage

- Metric files (`benchmark.json`, `results.csv`, `args.yaml`, `history.json`,
  `status.json`, plots) are normal files in Git.
- The app's detector,
  `v9/43159c679cbe/runs/v9-tuning-01/yolo11s-gentle_aug/checkpoints/yolo11s-best.pt` (18 MB), is
  a normal file. The app checks it against the SHA-256 in `detector_config.json`
  at start-up. The earlier v4 detector,
  `v4/01760a841333/runs/v4-reviewed-01/checkpoints/yolo11s-best.pt`, is also a
  normal file.
- All other checkpoints (`*.pt`, `*.safetensors`) and the handoff ZIP are
  stored with Git LFS (about 925 MB). The app does not need them; clone with
  `GIT_LFS_SKIP_SMUDGE=1` to skip them.
- Training datasets stay local under the ignored `data/training/`; samples are
  in [`data/dataset_samples/`](../data/dataset_samples/README.md).
- Run records written before 29 November 2026 (for example `args.yaml`,
  `report.json`, `integration_verification.json`) list the paths used at the
  time, such as `evaluation/object_detection/…` or `Object-Detection-v9/…`.
  Those folders are now `v4/`, `baseline/` and `v9/` here. The records were not
  edited, so their stored hashes still match.

## Training a new run

Use the [benchmark notebook](notebooks/object_detection_benchmark.ipynb) or
`scripts/train_object_detection.py`. Training starts from the published
COCO-pretrained YOLO11 or DETR weights and refuses to overwrite an existing run
folder. New runs are saved under the version folder for their dataset
(`scripts/object_detection_artifacts.py`, `VERSION_FOLDERS`); a dataset that is
not listed there goes to `unversioned/`. To copy finished local YOLO runs into
the archive without training, run:

```sh
python scripts/sync_object_detection_artifacts.py
```
