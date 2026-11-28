# Detector deployment

The app uses **YOLO11s from run `v4-reviewed-01`** (Roboflow v4 dataset).

| Item | Value |
| --- | --- |
| Checkpoint | `evaluation/object_detection/01760a841333/runs/v4-reviewed-01/checkpoints/yolo11s-best.pt` (committed, 18 MB) |
| SHA-256 | `97150601de39a999754015648cad2ef930842d52e8e37eb77d7576ffe2da33b5` |
| Input size | 640 px |
| Confidence threshold | 0.50 (chosen on validation) |
| NMS IoU | 0.70 |
| Maximum detections | 100 |
| Configuration | [detector_config.json](../evaluation/object_detection/01760a841333/runs/v4-reviewed-01/detector_config.json) |
| Results | [RESULTS.md](../evaluation/object_detection/01760a841333/runs/v4-reviewed-01/RESULTS.md) |

At start-up the app checks the checkpoint's SHA-256 and that its class names are,
in order, `front_eds`, `front_eds_num`, `front_eds_route`, `front_eds_destination`;
it refuses to start the detector otherwise. Users can change the confidence
threshold in the page's Advanced settings.

The newer v9 detector ([results](../Object-Detection-v9/RESULTS.md)) is not
installed in the app. Earlier detector runs and their checkpoints are kept in the
[v4 archive](../Object-Detection-v4/README.md).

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
| OpenVINO FP32 (6× faster than PyTorch on a 2-core x86 CPU) | Local app | `EDS_DETECTOR_WEIGHTS=models/detector/yolo11s-v4_openvino_model` |
| ONNX Runtime (1.4× faster) | Local app | `EDS_DETECTOR_WEIGHTS=models/detector/yolo11s-v4.onnx` |
| TorchServe 0.12 | Azure Container Apps image | Built by `scripts/prepare_torchserve_context.py`; add `--onnx` to package the ONNX model instead of the PyTorch checkpoint |

Create the exports with `scripts/export_optimised_detector.py`. The comparison with PyTorch is in
[evaluation/detector_optimisation](../evaluation/detector_optimisation/README.md).
Hosting steps: [HOSTING.md](HOSTING.md).

## Verifying or reinstalling the checkpoint

```sh
python scripts/install_selected_detector.py --verify-only
```

`install_selected_detector.py` without `--verify-only` copies a checkpoint from
`--source PATH` and checks its hash before and after copying. Pass
`--config evaluation/object_detection/bf938f526d2c/runs/baseline-01/deployment/detector_config.json`
to verify the earlier baseline checkpoint instead.

`scripts/verify_v4_detector_handoff.py` runs the app's detection, grouping and
cropping code on validation images; it needs the local v4 dataset.

## Limits

- Tested on still photos only; moving buses, glare and real cameras have not
  been measured.
- Route text is read but not verified.
