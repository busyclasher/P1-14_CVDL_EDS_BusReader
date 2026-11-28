# OCR raw-inference runs

Each folder holds the raw output of one OCR engine on one set of crops:
`predictions.jsonl` (one line per crop: text, confidence, time) and
`report.json` (settings, environment, input hashes). Scores are not
calculated here; the scoring snapshots in [`../ocr_scoring/`](../ocr_scoring/)
read these files and produce CER, WER and exact match.

## Pretrained and fine-tuned runs

Folder name: `<engine>-<weights>-<crops>`.

- **Engine:** `paddleocr` (PP-OCRv5 mobile), `easyocr`, `trocr` (trocr-base-printed).
- **Weights:** `pretrained` (published weights, no training), `finetuned`
  (round 1, real crops only), `finetunedsyn` (round 2, real + synthetic crops).
- **Crops:** `train`, `valid`, `test` annotation-box crops. `valid` runs also
  include detector crops. `-layoutv2` and `-layoutv3` are re-runs of
  validation after the line layouts were corrected
  (`../ocr_layouts/v4-lines-v2`, `v4-lines-v3`).

All three engines have a run for every combination below.

| Weights | train | valid | valid-layoutv2 | valid-layoutv3 | test |
| --- | :---: | :---: | :---: | :---: | :---: |
| pretrained | ✓ | ✓ | ✓ | ✓ | ✓ |
| finetuned | ✓ | ✓ | ✓ | ✓ | ✓ |
| finetunedsyn | (in the scoring snapshot) | | ✓ | ✓ | ✓ |

Where the scores are:

| Scoring snapshot | Runs it reads | Reported in |
| --- | --- | --- |
| [`normalised-v5-step6-20261117`](../ocr_scoring/normalised-v5-step6-20261117/scores/OCR_RESULTS.md) | pretrained and finetuned: `train`, `valid`, `test` | [OCR_RESULTS.md](../OCR_RESULTS.md) (app model) |
| [`normalised-v7-round2-syn`](../ocr_scoring/normalised-v7-round2-syn/ROUND2_RESULTS.md) | all three weights: `valid-layoutv2`, `test` | [OCR_RESULTS_SYNTHETIC.md](../OCR_RESULTS_SYNTHETIC.md) |
| [`normalised-v8-layoutv3`](../ocr_scoring/normalised-v8-layoutv3/ROUND2_RESULTS.md) | all three weights: `valid-layoutv3`, `test` | [OCR_RESULTS_SYNTHETIC.md](../OCR_RESULTS_SYNTHETIC.md) |
| `normalised-v2-valid` to `normalised-v4-valid-human-corrected` | pretrained `valid` only | Earlier validation-label rounds |

Train predictions are filtered to the 387 selected training crops before
scoring; the filtered copies are inside each snapshot (`train_runs_filtered/`).

`paddleocr-finetuned-panels-validtest` reads whole display panels instead of
field crops. It is the input to the whole-display fallback in
[reference matching](../reference_matching/inputs/PROVENANCE.md).

## Early runs (before the benchmark protocol)

These runs tested line splitting and the run scripts. They have no accuracy
scores.

- [easyocr-v4-mps-baseline-01](easyocr-v4-mps-baseline-01/README.md): first
  automatic line splitting (`row_projection_v1`); it treated LED dot rows as text
  lines.
- [easyocr-v4-mps-baseline-02](easyocr-v4-mps-baseline-02/README.md):
  `row_projection_v2`; all 271 crops ran, but some skewed or clipped multi-line
  signs were still split wrongly.
- [easyocr-v4-mps-fixed-lines-01](easyocr-v4-mps-fixed-lines-01/README.md):
  first run with fixed line regions; 251 crops ran, 20 had no usable layout.
- [easyocr-v4-mps-fixed-lines-02](easyocr-v4-mps-fixed-lines-02/README.md):
  checks the updated run script; same text and line geometry as fixed-lines-01.
- [easyocr-v4-mps-fixed-lines-20261112-01](easyocr-v4-mps-fixed-lines-20261112-01/README.md),
  [trocr-base-printed-v4-mps-fixed-lines-20261112-01](trocr-base-printed-v4-mps-fixed-lines-20261112-01/README.md),
  [trocr-base-printed-v4-mps-fixed-lines-20261112-02](trocr-base-printed-v4-mps-fixed-lines-20261112-02/README.md):
  pretrained EasyOCR and TrOCR on the same fixed lines.
- `easyocr-v4-cpu-fixed-lines-20261112-01`: a CPU run that stopped before
  reading any crop (a system-information call failed). It is kept because
  [`weights-comparison-20261112`](weights-comparison-20261112/comparison.json)
  lists it.

Run times differ between machines and runs; they are not an accuracy ranking.
Protocol and limits: [OCR_CROP_BASELINE.md](../../docs/archive/ocr/OCR_CROP_BASELINE.md).
Do not overwrite a run; use a new folder name.
