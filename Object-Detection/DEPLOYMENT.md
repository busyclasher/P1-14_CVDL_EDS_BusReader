# Detector deployment

The app uses **YOLO11s with gentle augmentation from run `v9-tuning-01`** (Roboflow v9 dataset).

| Item | Value |
| --- | --- |
| Checkpoint | `Object-Detection/v9/43159c679cbe/runs/v9-tuning-01/yolo11s-gentle_aug/checkpoints/yolo11s-best.pt` (committed, 18 MB) |
| SHA-256 | `44bec14038815655341ddb8b9d8859ed9fe52d8223d29bcadc3cd30c1d6f3522` |
| Input size | 640 px |
| Confidence threshold | 0.50 (chosen on validation) |
| NMS IoU | 0.70 |
| Maximum detections | 100 |
| Configuration | [detector_config.json](v9/43159c679cbe/runs/v9-tuning-01/yolo11s-gentle_aug/detector_config.json) |
| Results | [RESULTS.md](v9/RESULTS.md) (held-out test: mAP50 0.905, mAP50:95 0.682) |

At start-up the app checks the checkpoint's SHA-256 and that its class names are,
in order, `front_eds`, `front_eds_num`, `front_eds_route`, `front_eds_destination`;
it refuses to start the detector otherwise. Users can change the confidence
threshold in the page's Advanced settings.

The app used the v4 YOLO11s ([results](v4/01760a841333/runs/v4-reviewed-01/RESULTS.md),
[configuration](v4/01760a841333/runs/v4-reviewed-01/detector_config.json)) before
the switch to v9; its checkpoint is still committed and can be selected with
`EDS_DETECTOR_WEIGHTS`. Other detector runs are listed in the
[detector overview](README.md).

## Class contract

| Model ID | Model label | API label | Use in the app |
| ---: | --- | --- | --- |
| 0 | `front_eds` | `eds` | Groups the fields of one display and supplies the whole-panel crop |
| 1 | `front_eds_num` | `bus_number` | OCR, then exact lookup in the route table |
| 2 | `front_eds_route` | `route` | OCR; shown but not checked (the route table has no road names) |
| 3 | `front_eds_destination` | `destination` | OCR, then fuzzy match to a route endpoint |

Fields are assigned to a display by box containment. Detection, OCR and matching
confidence are reported separately.

## Ways to run the detector

| Runtime | Where | How to select it |
| --- | --- | --- |
| PyTorch (Ultralytics) | Local app, Docker, Cloud Run | Default |
| OpenVINO FP32 (6× faster than PyTorch on a 2-core x86 CPU) | Local app | `EDS_DETECTOR_WEIGHTS=models/detector/yolo11s-v9_openvino_model` |
| ONNX Runtime (1.4× faster) | Local app | `EDS_DETECTOR_WEIGHTS=models/detector/yolo11s-v9.onnx` |
| TorchServe 0.12 | Azure Container Apps image | Built by `scripts/prepare_torchserve_context.py`; add `--onnx` to package the ONNX model instead of the PyTorch checkpoint |

Create the exports with `scripts/export_optimised_detector.py`. The comparison with PyTorch is in
[Object-Detection/optimisation](optimisation/README.md).
Hosting steps: [HOSTING.md](../docs/HOSTING.md).

## Verifying or reinstalling the checkpoint

```sh
python scripts/install_selected_detector.py --verify-only
```

`install_selected_detector.py` without `--verify-only` copies a checkpoint from
`--source PATH` and checks its hash before and after copying. Pass
`--config Object-Detection/v4/01760a841333/runs/v4-reviewed-01/detector_config.json`
or `--config Object-Detection/baseline/bf938f526d2c/runs/baseline-01/deployment/detector_config.json`
to verify an earlier checkpoint instead.

`scripts/verify_v4_detector_handoff.py` runs the app's detection, grouping and
cropping code on v4 validation images with the v4 checkpoint; it needs the local
v4 dataset.

## Limits

- Tested on still photos only; moving buses, glare and real cameras have not
  been measured.
- Route text is read but not verified.
