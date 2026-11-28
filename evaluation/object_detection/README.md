# Object detection runs

Each dataset version has a folder named after the first 12 characters of its
manifest SHA-256. The v4 runs are in this folder; the v9 runs are in
[`Object-Detection-v9/`](../../Object-Detection-v9/README.md), and a copy of the
v4 runs with all their checkpoints is in
[`Object-Detection-v4/`](../../Object-Detection-v4/README.md). Runs sit under `runs/<run-id>/<model>/`, each with `train/`,
`validation/`, `test/` and `checkpoints/`, plus `status.json`.

| Folder | Dataset | Purpose | Selected model | Validation mAP50:95 | Test mAP50:95 |
| --- | --- | --- | --- | ---: | ---: |
| [`Object-Detection-v9/…/43159c679cbe/`](../../Object-Detection-v9/RESULTS.md) | Roboflow v9, 6,858 / 294 / 299 images | Latest experiment: 3 baselines + 4 training-strategy variants | YOLO11s-A | 68.4% | 68.2% |
| [`01760a841333/runs/v4-reviewed-01/`](01760a841333/runs/v4-reviewed-01/RESULTS.md) | Roboflow v4 reviewed, 735 / 53 / 53 images | **Detector used by the app** | YOLO11s | 35.1% | 32.7% |
| [`bf938f526d2c/runs/baseline-01/`](bf938f526d2c/runs/baseline-01/RESULTS.md) | Earlier export, 411 / 39 / 20 images | First three-model comparison | YOLO11s | 42.7% | 39.4% |

The three datasets have different test sets, so their scores are not directly
comparable. In every run, validation chose the model and the test split was
evaluated once for the selected model only. Do not reuse a test split to change a
model or threshold; make a new run ID instead.

## Files

- Metric files (`benchmark.json`, `results.csv`, `args.yaml`, `history.json`,
  `status.json`, plots) are tracked in Git.
- Checkpoints in `checkpoints/` are ignored, except the app's detector
  `01760a841333/runs/v4-reviewed-01/checkpoints/yolo11s-best.pt`, which is
  committed and checked against its SHA-256 at start-up.
- v9 checkpoints, and the v4 checkpoints in the archive, are stored with Git
  LFS in `Object-Detection-v9/`, `Object-Detection-v4/` and `YOLO_Weights/`.
- Training datasets stay local under the ignored `data/training/`.

## Training a new run

Use the [benchmark notebook](../../notebooks/object_detection_benchmark.ipynb) or
`scripts/train_object_detection.py`. Training starts from the published
pretrained YOLO11 or DETR weights and refuses to overwrite an existing run
folder. To copy finished local YOLO runs into this folder without training, run:

```sh
python scripts/sync_object_detection_artifacts.py
```
