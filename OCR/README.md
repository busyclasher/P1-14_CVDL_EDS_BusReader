# OCR stage

Reads the service number, destination and route text from the detector's crops
of a bus sign. The app uses **fine-tuned PaddleOCR** (round 1, run
`20261117-031848`). Older working documents are in
[`docs/archive/ocr/`](../docs/archive/ocr/) (index at the end).

## Folder contents

| Folder or file | What it holds |
| --- | --- |
| [OCR_RESULTS.md](OCR_RESULTS.md) | Pretrained vs fine-tuned results for all three models (app model selection) |
| [OCR_RESULTS_SYNTHETIC.md](OCR_RESULTS_SYNTHETIC.md), [OCR_RESULTS_SYNTHETIC_V2.md](OCR_RESULTS_SYNTHETIC_V2.md), [OCR_RESULTS_FINETUNED_NEW.md](OCR_RESULTS_FINETUNED_NEW.md) | Later experiments: synthetic training data, the 10k consolidation, the 5k split |
| [`annotations/`](annotations/) | Crop workspace cut from the v4 dataset's labelled boxes |
| [`layouts/`](layouts/) | Frozen line layouts used by every model (`v4-lines-v1` to `v3`) |
| [`review/`](review/) | Human verification of validation and test labels |
| [`dataset/`](dataset/README.md) | Text-label exports used for training and evaluation |
| [`training/`](training/) | Fine-tuning runs: configs, epoch logs, checkpoint selection |
| [`colab/ocr_finetune/`](colab/ocr_finetune/README.md) | Fine-tuning code and Colab notebooks for all three models |
| [`runs/`](runs/README.md) | Raw predictions of every pretrained and fine-tuned run |
| [`scoring/`](scoring/) | Scoring snapshots: CER, WER, exact match per crop and per model |
| [`baselines/`](baselines/), [`preprocessing/`](preprocessing/) | Early pretrained baselines and the image-preprocessing sweep |
| [`notebooks/`](notebooks/) | Colab comparison and EDS-line fine-tuning notebooks |
| `ground_truth.template.csv`, `ground_truth.examples.csv` | Blank transcription form and filled examples |

The fine-tuned PaddleOCR weights used by the app are in
[`models/paddleocr-finetuned/`](../models/paddleocr-finetuned/), next to the
pretrained weights, because the app loads them at run time. Run records written
before 29 November 2026 list the paths used at the time (`evaluation/ocr_runs/…`
and similar); those folders are now `runs/`, `scoring/` and so on here. The
records were not edited, so their stored hashes still match.

## Pipeline

1. **Crops.** Brendan's reviewed-v4 package: text-field crops cut from the
   dataset's labelled boxes (`front_eds_num`, `front_eds_destination`,
   `front_eds_route`) plus whole-display `front_eds` crops, and 160 YOLO11s
   validation detector crops. The test split has annotation-box crops only.
2. **Line layout.** Each crop is split into text lines using a frozen layout
   (`OCR/layouts/`), identical for every model. Crops with an
   unresolved layout get no prediction and count as empty.
3. **Recognition.** `scripts/run_easyocr_crops.py` (EasyOCR, TrOCR) and
   `scripts/run_paddle_crops.py` (PaddleOCR) write `predictions.jsonl` and
   `report.json` to `OCR/runs/<model>-<pretrained|finetuned>-<split>/`.
   Fine-tuned weights load with `--finetuned-from` (and `--recog-network
   eds_english_g2` for EasyOCR); `scripts/run_finetuned_ocr.sh` runs all splits.
4. **Scoring.** `scripts/build_step6_scoring.py` freezes the labels and scores
   all six model versions with `backend/app/evaluation/crop_scoring.py`.
5. **Matching inputs.** `scripts/prepare_ocr_matching_handoff.py --selected`
   packages the selected model's readings for reference matching.

## Labels

Current crop-to-text reference export:
[`OCR/dataset/reviewed-20261119/`](dataset/reviewed-20261119/README.md).
It includes manual corrections and preserves unreadable/excluded rows with
their status. Use its `evaluation_labels.csv` (130 validation + 45 test rows)
for both pretrained and fine-tuned evaluation. The older top-level dataset CSV
contains superseded test proposals; it remains a historical training artifact.
Local packages (not in Git): text labels `.runtime/ocr-text-labels-reviewed-20261119.zip`;
matching inputs `.runtime/ocr-matching-final-20261119.zip` (final labels, raw
OCR, images, route reference and weights).

| Split | Source | Status |
| --- | --- | --- |
| Train | 387 crops transcribed by an AI assistant (Codex), then a 50-crop human spot-check | Used for fine-tuning; train scores are diagnostic only (spot-check: text consistent on 41 of 50; 27 of 50 not fully legible to a person) |
| Validation | 258 crops checked by a team member (16 Nov), `OCR/review/human-verification-20261116/` | 79 annotation + 51 detector crops scored |
| Test | 118 crops checked by a team member (17 Nov), `OCR/review/test_labels.csv` | 45 annotation crops scored |

Transcription rules (full version: `archive/ocr/OCR_TRANSCRIPTION_RULES.md`):
transcribe only visible text, never from route data or other frames; keep case,
punctuation and abbreviations; one space between words; real newlines between
lines; `[UNK]` for each unreadable or cut-off span. Legibility is `full` (no
`[UNK]`), `partial` (some `[UNK]`) or `illegible` (exactly `[UNK]`).

## Scoring rules

- Only `full`-legibility crops without `[UNK]` are scored. Also excluded: blank,
  wrong-field, challenge-only and validation crops sharing a scene with training.
- Text is normalised before comparison: Unicode NFC, casefold, whitespace
  collapsed. Punctuation and abbreviations are kept.
- CER and WER are micro-averaged edit rates; exact match is per crop.
- Failed or missing predictions count as empty text.
- Annotation-crop scores measure OCR given a correctly drawn box, not the full
  detector-plus-OCR pipeline.

## Fine-tuning

Colab T4, run `20261117-031848`; code in `OCR/colab/ocr_finetune/` (see its README).
366 training line images, seed 0, batch 8, learning rate 5e-5, at most 20 epochs,
no augmentation; best checkpoint by validation crop CER. Losses: CTC (PaddleOCR,
EasyOCR) and token cross-entropy (TrOCR). The fine-tuned PaddleOCR weights used
by the app are committed in `models/paddleocr-finetuned/`; EasyOCR and TrOCR
weights are on the team Drive (`DRIVE/CVDL-OCR-finetune/<model>/20261117-031848/best/`).
During training, PaddleOCR's validation crop CER was 15.2% on 130 crops
(annotation and detector crops together); the scoring runner gives 10.1% on the
79 validation annotation crops. The results tables use the runner.

## Results and selection

Full tables: `OCR/OCR_RESULTS.md`. Test annotation crops, All fields, n=45:

| Model | Pretrained CER / WER / exact (%) | Fine-tuned CER / WER / exact (%) |
| --- | --- | --- |
| PaddleOCR | 11.6 / 30.9 / 64.4 | **8.2 / 19.1 / 82.2** |
| TrOCR | 17.9 / 37.2 / 64.4 | 17.4 / 38.3 / 62.2 |
| EasyOCR | 32.7 / 57.4 / 53.3 | 21.6 / 45.7 / 60.0 |

Selection rule (team decision): fine-tuned models only, test annotation crops,
all fields; best on at least two of CER, WER and exact match. Fine-tuned
PaddleOCR is best on all three. Because the test crops were used to choose the
model, these test scores are not an independent estimate.

**Synthetic-data experiment (round 2).** Adding 2,169 synthetic line images to
the 366 real ones made PaddleOCR slightly worse on test (CER 8.2% → 9.8%) and
TrOCR much worse (17.4% → 34.6%); EasyOCR improved slightly (21.6% → 19.5%).
The round 1 model was kept. Details:
[OCR_RESULTS_SYNTHETIC.md](OCR_RESULTS_SYNTHETIC.md).

**EDS-line experiment (25 Nov).** Adding 502 lines cut from AI-generated sign
images gave validation crop CER 14.1% against 15.2% for round 1, but exact match
fell from 77.7% to 75.4%. It was not run on test and was not adopted.
Details: [eds-20261125-123556](training/eds-20261125-123556/README.md).

## Limits

- Small test set: 45 scored crops, only 4 of them route text.
- Training labels were drafted by an AI assistant; train scores are diagnostic only.
- The figures here score OCR on its own. The whole app (detector + OCR + matching)
  on the 53 real test photos is scored in
  [evaluation/end_to_end](../evaluation/end_to_end/RESULTS.md).
- Fields are grouped into one bus display by box containment; this grouping
  was not checked by hand on every image.

## Archive index (`docs/archive/ocr/`)

| Document | Covers |
| --- | --- |
| OCR_TRANSCRIPTION_RULES.md | Full transcription conventions and examples |
| OCR_CROP_SCORING.md | Scorer usage, snapshots, normalisation details |
| OCR_LINE_LAYOUT.md | Frozen line-layout method and contract |
| OCR_CROP_BASELINE.md | Runner method, outputs and timing boundaries |
| OCR_MATCHING_HANDOFF.md | Matching package schema and next-owner rules |
| OCR_HUMAN_VERIFICATION.md | Preparing and importing human review forms |
| OCR_REVIEW_DECISIONS.md | Importing review decisions; recorded checks |
| OCR_ANNOTATION_PACKAGE.md | V4 annotation workspace |
| OCR_REVIEW_SCORING_PRD.md | Original review and scoring proposal (12 Nov) |
| OCR_HANDOFF_TASKS.md | Task list used during OCR and matching work |
| OCR_CODY_HANDOFF.md, INFERENCE_MATCHING_PREP.md | Working notes passed between team members |
| OCR_PRETRAINING_DELIVERABLE.md | Three-model pretrained baseline audit (13 Nov) |
| OCR_MODEL_SELECTION.md | Early model-candidate register (superseded) |
| OCR_MODEL_HANDOFF.md | Historical pretrained-weights handoff (superseded) |

These documents are kept unchanged as a record of the work.
