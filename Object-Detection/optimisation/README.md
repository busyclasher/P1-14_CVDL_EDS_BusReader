# Optimised detector exports

The YOLO11s detector the app used at the time (v4, `yolo11s-best.pt`) was exported to ONNX and
OpenVINO and compared with the PyTorch checkpoint on the same 44 sample photos
(`data/samples/`, excluding the augmentation previews), 3 repeats each, with the
app's settings: 640 px, confidence 0.50, NMS IoU 0.70.

Machine: 2-core x86-64 Linux cloud VM, Python 3.13, PyTorch 2.9.0 (2 threads),
Ultralytics 8.3.158, ONNX Runtime 1.32, OpenVINO 2026.4. Times are for the
detector call only (pre-processing, model and NMS), not the whole app request.

| Format | File size | Median ms | p95 ms | Speed-up (median) | Boxes matched (of 161) | Mean IoU with PyTorch boxes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch `.pt` (current app default) | 18.3 MB | 163.0 | 217.0 | 1.0× | (reference) | (reference) |
| ONNX, dynamic input shape | 36.6 MB | 116.1 | 165.6 | 1.4× | 161 | 1.000 |
| ONNX, fixed 640 × 640 input | 36.2 MB | 185.6 | 214.8 | 0.9× | 161 | 0.995 |
| **OpenVINO FP32** | 36.3 MB | **27.2** | 94.0 | **6.0×** | 161 | 0.992 |
| OpenVINO INT8 | 9.8 MB | 29.1 | 208.0 | 5.6× | 160 | 0.979 |

Findings:

- **OpenVINO FP32** was six times faster than PyTorch on this CPU and found
  every PyTorch box (largest confidence difference 0.013).
- **INT8** cut the file size to about half of the `.pt` (a quarter of the FP32
  exports) but was not faster than FP32 here and missed one of the 161 boxes. It
  was calibrated on only the 44 sample photos.
- The **fixed-size ONNX** model was slower than PyTorch because it always pads
  each photo to 640 × 640, while PyTorch and the dynamic exports pad only to the
  photo's own aspect ratio. Its boxes therefore differ slightly.
- The p95 values for the OpenVINO models include the first run at each new
  image shape, when OpenVINO compiles the model for that shape.
- Agreement with PyTorch is not an accuracy measurement; the test-set mAP of
  the exports has not been measured because the v4 dataset is not in Git.

Raw numbers: [results.json](results.json).

The app now uses the v9 YOLO11s. It has the same network and input size, so the
speed-ups above apply to it; the box agreement figures are for v4. The export
script now exports the v9 checkpoint (`yolo11s-v9*` files) and rewrites
`results.json` when run.

## Reproduce

```sh
.venv/bin/python -m pip install -r requirements-optimised.txt
.venv/bin/python scripts/export_optimised_detector.py --formats onnx,onnx-static,openvino,openvino-int8
```

Exports are written to `models/detector/` (ignored by Git).

## Use an export in the app

```sh
EDS_DETECTOR_WEIGHTS=models/detector/yolo11s-v9_openvino_model bash scripts/run.sh   # OpenVINO
EDS_DETECTOR_WEIGHTS=models/detector/yolo11s-v9.onnx bash scripts/run.sh             # ONNX
```

The app loads the export through Ultralytics, checks that the four class names
match, and otherwise behaves the same. The export's hash is not checked at
start-up (only the default `.pt` is), so the Models page labels it a custom
detector.

For the TorchServe image, `scripts/prepare_torchserve_context.py --onnx` packages
the ONNX export in place of the `.pt` file. This option has not yet been built
and measured on Azure.
