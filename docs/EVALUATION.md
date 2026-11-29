# Evaluation index

Where each result lives and how it was measured. All scores below were measured
on still images or crops, not on moving buses.

Detector results are under [`Object-Detection/`](../Object-Detection/README.md),
OCR results under [`OCR/`](../OCR/README.md), and whole-system results
(matching, speech, speed, accessibility) under `evaluation/`.

| Stage | Result file | Data | Main metric |
| --- | --- | --- | --- |
| Detection, model in the app (v9, 7 models compared) | [RESULTS.md](../Object-Detection/v9/RESULTS.md) | 299 test images | mAP50 90.5%, mAP50:95 68.2% (YOLO11s-A) |
| Detection, earlier app model (v4 YOLO11s) | [RESULTS.md](../Object-Detection/v4/01760a841333/runs/v4-reviewed-01/RESULTS.md) | 53 test images | mAP50 63.1%, mAP50:95 32.7% |
| Detection, first baseline (2026-10-30 export) | [RESULTS.md](../Object-Detection/baseline/bf938f526d2c/runs/baseline-01/RESULTS.md) | 20 test images | mAP50 70.8%, mAP50:95 39.4% (YOLO11s) |
| Detection, optimised exports (ONNX, OpenVINO) | [README.md](../Object-Detection/optimisation/README.md) | 44 sample photos | CPU latency and agreement with PyTorch |
| OCR, three models before and after fine-tuning | [OCR_RESULTS.md](../OCR/OCR_RESULTS.md), raw predictions: [run index](../OCR/runs/README.md) | 45 test crops, 130 validation crops | CER, WER, exact match |
| OCR, real + synthetic training | [OCR_RESULTS_SYNTHETIC.md](../OCR/OCR_RESULTS_SYNTHETIC.md) | Same crops | CER, WER, exact match |
| Whole app on real test photos (v4 detector + OCR + matching) | [RESULTS.md](../evaluation/end_to_end/RESULTS.md) | 53 v4 test photos (53 signs, 12 photos without a sign) | Services and destinations announced correctly / wrongly / withheld |
| Reference matching | [REFERENCE_MATCHING_RESULTS.md](../evaluation/reference_matching/REFERENCE_MATCHING_RESULTS.md) | 64 + 49 validation displays, 53 test displays | Correct / withheld / wrong |
| Matching cutoff on whole images | [PHOTO_BENCHMARK.md](../evaluation/photo_benchmark/PHOTO_BENCHMARK.md) | 40 AI-generated images | Correct destinations |
| Spoken wording | [tts/README.md](../evaluation/tts/README.md) | 1,923 + 2,748 transcribed clips (two rounds, three Windows voices) | Whisper transcription accuracy |
| Aiming prompts | [summary-table.md](../evaluation/guiding_prompts/summary-table.md) | Sample photos re-framed into 23 situations (30–31 frames each) | Correct prompt rate |
| Accessibility (automated) | [axe_results.json](../evaluation/accessibility/axe_results.json) | 5 pages | WCAG 2.0/2.1 A and AA violations (0) |
| End-to-end speed, local and cloud (v4 detector) | [latency.json](../evaluation/latency/latency.json), [latency_azure.json](../evaluation/latency/latency_azure.json) | 45 sample photos × 3 | ms per frame by stage |

## Which numbers are independent

- **Detector (v4, used by the app before v9):** validation chose the model and threshold;
  the test split was evaluated once. The test result is independent.
- **Detector (v9, used by the app):** also chosen on validation, but v9 contains AI-generated
  scenes made in three or four versions each, and versions of one scene can be in
  both training and test. The v9 test score is likely optimistic.
- **OCR:** the app model was chosen on the test crops, so the OCR test scores
  are not an independent estimate.
- **Whole app:** uses the same test photos, so it inherits the OCR and matching
  caveats above; the detector part of it is independent.
- **Matching:** the similarity cutoff (65) was chosen after looking at
  validation, test and the 40 generated images, so none of these is an untouched result.

## Tools

- `scripts/evaluate_detector.py`: detector mAP with the Ultralytics validation API.
- `scripts/plot_detector_comparison.py`: v4 against v9 detector chart in the README.
- `scripts/score_ocr_crops.py` and `backend/app/evaluation/crop_scoring.py`:
  CER, WER and exact match on saved OCR predictions
  ([method](archive/ocr/OCR_CROP_SCORING.md)).
- `scripts/evaluate_reference_matching.py`: matching on saved OCR readings.
- `scripts/evaluate_end_to_end.py`: whole app on test photos through the running app.
- `evaluation/latency/run_latency.py`: per-stage timing through the running app.
  `--server <url>` measures another deployment; `--output <file>` keeps the local
  M1 result in `latency.json` from being overwritten.
- `scripts/export_optimised_detector.py`: ONNX and OpenVINO export and CPU comparison.
- `scripts/capture_ui_evidence.cjs`: page screenshots and the axe accessibility audit.
- `scripts/evaluate.py --manifest <reviewed.json>`: whole-image evaluation
  through the running app, using a reviewed image manifest
  ([format](../backend/app/evaluation/MANIFEST_FORMAT.md)).

The Evaluation page in the app runs the three OCR engines on the same detector
crops for one image. It shows each engine's text, confidence and time; it is a
side-by-side demonstration, not an accuracy measurement.

## Known data limits

- The route table (`data/bus_information.csv`) has one row per route direction,
  some duplicates and no road names; services seen on signs but missing from it
  (for example `147E`, `74E`, `350`) are withheld.
- Exact-hash and filename-stem checks remove copied images between splits, but
  cannot detect different photos of the same bus taken seconds apart.
- Camera and video tests in `tests/browser/` use simulated frames; they test the
  controls and data flow, not real cameras or moving buses.
