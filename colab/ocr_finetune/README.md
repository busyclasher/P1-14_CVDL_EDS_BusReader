# OCR fine-tuning (Colab)

Three OCR models were fine-tuned on a Colab T4 GPU: PaddleOCR (PP-OCRv5 mobile
recogniser, CNN + CTC), EasyOCR (English g2, CNN + BiLSTM + CTC) and TrOCR
(`trocr-base-printed`, vision transformer encoder + text decoder).

## Training runs

| Run | Notebook | Training data | Result | Status |
| --- | --- | --- | --- | --- |
| **Round 1, `20261117-031848`** | `ocr_finetune.ipynb` | 366 real line images | PaddleOCR test CER 11.6% → 8.2%, exact 64.4% → 82.2% | **Model used by the app** |
| Round 2, real + synthetic | `ocr_finetune.ipynb` with the `-syn` bundle | 366 real + 2,169 synthetic lines | Did not beat round 1 (PaddleOCR test CER 9.8%) | Not used |
| 5k split, `ocr5k-split-b32-e20-20261120-084105` | `ocr_finetune_5k_split.ipynb` | 4,000 lines (297 real, 3,703 rendered) | Validation only; test not opened | Not used |
| EDS lines, `20261125-123556` | [`notebooks/ocr_finetune_eds_no_drive.ipynb`](../../notebooks/ocr_finetune_eds_no_drive.ipynb) | 366 real + 502 lines cut from AI-generated sign images | Validation crop CER 14.1% (round 1: 15.2%), exact 75.4% (77.7%); test not run | Not used |
| Synthetic v2 | `ocr_finetune_synthetic_v2.ipynb` | 10,000 synthetic crops | Prepared, not trained | Not used |

Results: [round 1](../../evaluation/OCR_RESULTS.md),
[round 2](../../evaluation/OCR_RESULTS_SYNTHETIC.md),
[5k split](../../evaluation/OCR_RESULTS_FINETUNED_NEW.md),
[EDS lines](../../evaluation/ocr_training/eds-20261125-123556/README.md),
[synthetic v2 preparation](../../evaluation/OCR_RESULTS_SYNTHETIC_V2.md).

The round 1 TrOCR, EasyOCR and PaddleOCR outputs are in the team Drive folder
[`CVDL-OCR-finetune`](https://drive.google.com/drive/folders/1vyN6h9J_FLK-zR4_A3IA6Z4K7hXSE3il).

## Training settings (round 1)

| | PaddleOCR | EasyOCR | TrOCR |
| --- | --- | --- | --- |
| Loss | CTC | CTC | Cross-entropy on decoder tokens |
| Optimiser / schedule | Adam, cosine decay | Adam, constant | AdamW, linear decay, 10% warm-up |
| Initial learning rate | 5e-5 | 5e-5 | 5e-5 |
| Batch, epochs | 8, up to 20 | 8, up to 20 | 8, up to 20 |
| Early stopping | None (20 epochs run) | Patience 3 | Patience 3 |
| Augmentation | None | None | None |
| Checkpoint chosen by | Lowest validation crop CER | Lowest validation crop CER | Lowest validation crop CER |

Seed 0 for all three. Each run writes `config.json`, `epoch_log.csv`,
`selection.json` and `best/`. From 20 November the notebooks use batch 32 and
patience 3 for all three models (used by the 5k-split run).

## Build and upload

From the repository root:

```sh
.venv/bin/python scripts/export_ocr_finetune_bundle.py --output .runtime/ocr_finetune_bundle-20261117.zip
# Optional: add synthetic training crops (train split only) -> the bundle the notebook now expects
.venv/bin/python scripts/generate_synthetic_eds_crops.py          # .runtime/synthetic-eds-20261117/
.venv/bin/python scripts/add_synthetic_to_bundle.py               # .runtime/ocr_finetune_bundle-20261118-syn.zip
python3 -m zipfile -c .runtime/ocr_finetune_code.zip colab/ocr_finetune
```

The notebook's `EXPECTED_BUNDLE_SHA256` pins `ocr_finetune_bundle-20261118-syn.zip`
(366 real + 2,169 synthetic train line pairs; validation unchanged). Synthetic
lines are `lines/train/SYN*`; their labels come from the synthetic `labels.csv`,
paired per line with automatic segmentation (12 crops skipped: 3 region/text
mismatches and 9 whose joined label needs more than the 40 CTC steps PaddleOCR
emits at 48x320, see `skipped.csv`; 258 two-line crops read as one region and
labelled with the lines joined, as for real crops). The 17 November `-syn`
bundle (SHA `7a8b86ae…`) failed the PaddleOCR dry run on those 9 labels. To
train on real data only, revert that hash to
`7db8ff380c56737e979b2d269d1d3eeff1c31d950d2bd886be7558694d80ab46` and upload
the original bundle.

The exporter refuses an existing output. Use a new name for another export;
do not overwrite a previously reviewed bundle. Upload both ZIPs to `My Drive/DRIVE`. Rename the data ZIP to
`ocr_finetune_bundle.zip`; keep `ocr_finetune_code.zip` unchanged. The notebook
downloads and hash-verifies initial weights directly into
`DRIVE/CVDL-OCR-inputs/weights/`; no manual weight upload is normally needed.
If a download cannot match the lock, use the original packaged model files,
including all HF processor/config files. Weights/checkpoints never belong in Git.

Open `ocr_finetune.ipynb` in Colab, choose a T4 GPU, and configure `INPUT` and
`OUTPUT`. The default output is
`/content/drive/MyDrive/DRIVE/CVDL-OCR-finetune/<model>/<run_id>/`.
Use your actual shared/team Drive path when needed. The notebook copies only
the small data/code ZIPs to temporary Colab storage. Initial weights stay on
Drive; Paddle's training checkpoint is downloaded directly to Drive and its
official URL and SHA-256 are recorded. Existing inference `.pdiparams` cannot
replace the training `.pdparams`.

## Verified input policy

The current export contains:

| Item | Count |
| --- | ---: |
| Original training crops / groups | 387 / 129 |
| Training line pairs | 366 |
| Skipped training crops | 24 |
| Joined two-label-line / one-region training crops | 9 |
| Validation line pairs | 124 |
| Validation inference region images | 128 |
| Validation crops in crop CER | 130 |
| Test files | 0 |

All 129 augmented groups remain in their original training split. No new
split is made. Eight training crops with two regions/one text line and sixteen
with no region are skipped and listed individually in `skipped.csv`. Nine
one-region/two-text-line labels are joined with one space, logged in `joined.csv`.
Other text is preserved exactly. Literal charset is derived from exported
training labels, not from this README or examples. See `charset.txt` and
`dictionary_check.json`.

**Validation assumption:** retain every eligible crop in crop CER. Four
zero-region crops remain empty hypotheses. Two crops with two regions but one
reference line have no invented line labels: their native inference regions
are retained for crop-level recognition, while their line-label pairs are
skipped. Thus six validation pairing issues are logged, but only four crops
have no inference image. Line CER has 124 labelled pairs; crop CER has 130 crops.

Line extraction imports the repository's `extract_region`: PIL RGB, OpenCV
RGB-to-gray, frozen quadrilateral extraction, lossless grayscale PNG. TrOCR and
Paddle replicate grayscale to RGB at load/decode time. Five seeded validation
crops with regions passed readback equality against evaluation's grayscale
pixel-array bytes. PNG compression bytes themselves are not the model input.
The manifest records sampled IDs, pixel hashes, input file hashes, crop hashes,
source commit and extraction source hash. Every source hash is checked again
before the ZIP is completed to detect concurrent input edits.

## Training and exports

Run `20261117-031848` used no synthetic text; the `-syn` bundle adds synthetic
training lines. Deterministic operations are requested where the framework
supports them. Each framework keeps its own optimiser and schedule (table above).

Each run writes `config.json`, `epoch_log.csv` and `best/`. CSV columns are
`epoch,train_loss,val_line_CER,val_crop_CER,val_crop_exact`. CER/exact values are
fractions, not percentages. Normalisation is copied from the repository:
NFC, casefold, NFC, collapsed whitespace. Punctuation/abbreviations stay intact.
Failed line predictions and absent regions contribute empty text. Best model
selection always uses lowest **crop CER**, not line accuracy or exact match.

- **TrOCR:** uses packaged `trocr-base-printed` only, verifies its hash lock,
  checks tokenizer round trips, uses `Seq2SeqTrainer`, per-epoch validation,
  `metric_for_best_model=cer`, `greater_is_better=False`, best-model reload and
  early stopping patience 3. `best/` is HF model + processor + provenance.
- **EasyOCR:** imports the official pinned `trainer/model.py` Model. An epoch
  CTC loop selects by full crop CER; it does not use the upstream trainer's
  default accuracy selector. The original English g2 alphabet/checkpoint is
  retained with strict state loading. `best/` contains
  `eds_english_g2.pth/.yaml/.py` and the exact `easyocr.Reader` load call.
- **Paddle:** clones tag `v3.3.2` and verifies its commit, derives the English
  v5 mobile config and writes an explicit dictionary covering this charset.
  The current dictionary needs **zero added characters**. Future missing
  characters fail with an exact list rather than silently dropping labels or
  resizing a pretrained head incorrectly. The training stops with a list
  instead of resizing the output layer.
  Training uses `tools/train.py`; custom `cer_score=1/(1+crop_CER)` makes the
  upstream maximum selector equivalent to minimum CER. The historical filename
  `best_accuracy` therefore holds the CER-selected checkpoint. It is exported
  with `tools/export_model.py`; the script requires `inference.json`,
  `inference.pdiparams`, `inference.yml` and writes provenance under `best/`.

Paddle's separate `eval_io_not_ground_truth.tsv` contains `?` placeholders
only to satisfy its upstream label-encoding transform. Its metric ignores
those labels and reads actual line/crop references from the bundle. The
placeholders never enter `train.tsv`, `valid.tsv` or scoring truth.

Pinned direct package versions are in the notebook. Actual resolved versions
are saved with each runtime and each run.

## Round 1 GPU runs (17 November 2026)

Full training completed on a Colab T4 (compute capability 7.5) for all three
models, run ID `20261117-031848`, outputs under
`DRIVE/CVDL-OCR-finetune/<model>/20261117-031848/`. Each folder was checked for
`config.json`, `epoch_log.csv`, `selection.json` and a populated `best/`.

| Model | Lowest val crop CER | Exact | Selected epoch | Epochs run |
| --- | ---: | ---: | ---: | ---: |
| PaddleOCR | 0.1522 | 0.777 | 19 (tied with epoch 4; upstream keeps the later) | 20 |
| TrOCR | 0.2019 | 0.685 | 2 | 5 (early stop) |
| EasyOCR | 0.2896 | 0.600 | 10 | 13 (early stop) |

- TrOCR untouched-model baseline (epoch 0, same validation pass): crop CER
  0.2125, exact 0.592. Reloading `best/` reproduced 0.2019 / 0.685 exactly.
  The `missing keys: decoder.output_projection.weight` warning is harmless:
  that weight is tied to `embed_tokens` and is not stored separately.
- The TrOCR run in this folder used the current `train_trocr.py` (10% warmup,
  epoch-0 baseline, `validation_predictions.jsonl`). An earlier TrOCR run with
  the previous script (no warmup; best crop CER 0.656 at epoch 3) wrote to the
  same folder and was overwritten. Only its console log survives.
- Validation line images `lines/valid/A095_00.png` (144×4) and
  `lines/valid/P034_00.png` (87×3) are degenerate layout regions. In training
  validation, P034_00 triggers an ambiguous-channel warning and is read
  channels-first.
- Measured training seconds on the T4: Paddle 313, TrOCR 450 (from
  `selection.json`). EasyOCR time was not recorded here.
- These validation scores chose the checkpoints, so they are optimistic. They
  are not test results; see `evaluation/OCR_RESULTS.md` Table 3 for the
  comparison with pretrained models.

## CPU smoke checks

Each trainer supports `--dry-run`: eight pairs, two CPU optimiser steps, no
weight/checkpoint saving. On Colab, after the notebook installs both isolated
environments and copies the inputs, run its dry-run cell, or these exact commands
(replace `$RUN_ID` and the configurable Drive input path):

```sh
/content/ocr-torch-py312/bin/python /content/ocr-finetune/code/colab/ocr_finetune/train_trocr.py --data /content/ocr-finetune/data --pretrained /content/drive/MyDrive/DRIVE/CVDL-OCR-inputs/weights/trocr --output /content/drive/MyDrive/DRIVE/CVDL-OCR-finetune/trocr/$RUN_ID-dry --dry-run
/content/ocr-torch-py312/bin/python /content/ocr-finetune/code/colab/ocr_finetune/train_easyocr.py --data /content/ocr-finetune/data --repo /content/EasyOCR --pretrained /content/drive/MyDrive/DRIVE/CVDL-OCR-inputs/weights/easyocr/english_g2.pth --output /content/drive/MyDrive/DRIVE/CVDL-OCR-finetune/easyocr/$RUN_ID-dry --dry-run
/content/ocr-paddle-py312/bin/python /content/ocr-finetune/code/colab/ocr_finetune/train_paddle.py --data /content/ocr-finetune/data --repo /content/PaddleOCR --pretrained /content/drive/MyDrive/DRIVE/CVDL-OCR-inputs/weights/paddle-training/en_PP-OCRv5_mobile_rec_pretrained.pdparams --output /content/drive/MyDrive/DRIVE/CVDL-OCR-finetune/paddleocr/$RUN_ID-dry --dry-run
```

Run the dry runs in Colab: the official Paddle training checkpoint is
downloaded there, and the local Mac environment does not have the training
frameworks installed.

## T4 runtime

Measured training times for run `20261117-031848` are listed above (Paddle
313 s, TrOCR 450 s). Allow 1–3 hours in total for setup, downloads and the three
runs.

## Step 6 runs (runner changes applied)

`scripts/run_easyocr_crops.py` and `scripts/run_paddle_crops.py` accept
`--finetuned-from <Drive run folder>`, which labels the report `fine_tuned: true`
and checks that `best/provenance.json` agrees (TrOCR, Paddle). EasyOCR also takes
`--recog-network eds_english_g2`, loading `.pth/.yaml/.py` from `--cache best/`.
Without these flags the runners behave as before, so pretrained runs reproduce.

1. Download each `DRIVE/CVDL-OCR-finetune/<model>/20261117-031848/best/` folder
   to `.cache/finetuned/<model>/` (`easyocr`, `trocr`, `paddleocr`). Not Git.
   Completed 17 November 2026 from the three Drive ZIPs: 4
   EasyOCR files, 10 TrOCR files and 4 PaddleOCR files, directly inside each
   model directory. ZIP CRC checks passed; Paddle's exported file hashes match
   its provenance. Local SHA-256 inventory and source archive/folder mappings:
   `.cache/finetuned/import_manifest.json`. Extraction does not verify model reload.
2. Run `scripts/run_finetuned_ocr.sh` (all three) or name models, e.g.
   `scripts/run_finetuned_ocr.sh paddleocr`. Each model runs train, valid and
   test with the same crops, frozen layouts, seed and warmup as its pretrained
   runs; full outputs go to `.cache/ocr_runs/<model>-finetuned-<split>/` and
   `predictions.jsonl` + `report.json` are copied to `evaluation/ocr_runs/`.
3. `scripts/run_finetuned_ocr.sh pretrained-test` produces the missing
   pretrained TrOCR and Paddle test runs.
4. Score train and validation, then test (118 human-checked labels).

The app model was selected on the test annotation crops (all fields), so the
round 1 test scores are not an independent estimate; see
[OCR_RESULTS.md](../../evaluation/OCR_RESULTS.md).

## Official implementation references

- [HF Trainer](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer)
- [EasyOCR v1.7.2 trainer](https://github.com/JaidedAI/EasyOCR/tree/v1.7.2/trainer)
- [English Paddle v5 config](https://github.com/PaddlePaddle/PaddleOCR/blob/v3.3.2/configs/rec/PP-OCRv5/multi_language/en_PP-OCRv5_mobile_rec.yaml)
- [Paddle training](https://github.com/PaddlePaddle/PaddleOCR/blob/v3.3.2/tools/train.py)
- [Paddle recognition model list](https://github.com/PaddlePaddle/PaddleOCR/blob/v3.3.2/docs/version3.x/module_usage/text_recognition.en.md)

## Colab run checklist and restart corrections

- Select Runtime > Change runtime type > T4 GPU. The first code cell runs `nvidia-smi` to confirm the GPU before any downloads.
- After a runtime restart, run cells from the top. Drive ZIPs, verified initial weights and saved model outputs persist; temporary environments and variables must be recreated. Valid existing weights are reused.
- Keep the bundle/hash/test-use checks. Run all three CPU dry runs in Colab before full GPU training. Do not bypass failures.
- Run one model at a time on that same Colab GPU. Record the exact model/run_id folder. Keep hyperparameters unchanged and report errors, including CUDA out of memory.
- Round 1: TrOCR and EasyOCR used patience-3 early stopping and Paddle ran all 20 epochs. From 20 November all three use patience 3. All three keep the checkpoint with the lowest validation crop CER.
- Preserve disconnected runs as incomplete. EasyOCR/Paddle checkpoints are on Drive; TrOCR keeps per-epoch checkpoints (model only, `save_only_model`) on Colab's local disk and saves only `best/` to Drive, so free Drive space is not exhausted. Automatic resume is not implemented; start a new run ID rather than overwriting a completed run.
- Do not blanket-ignore newly initialised/missing-weight warnings; inspect their parameter names first.
- Check each completed run for config.json, epoch_log.csv, selection.json and a populated best/, then reload the model. Record its lowest val_crop_CER and Drive folder. Dry-run folders are separate and are not trained models.
- When all three are complete and verified, disconnect/delete the Colab runtime to release it. Files on Drive remain. No TEST data is used in this notebook.

From 20 November 2026: batch size 32, maximum 20 epochs, and validation crop-CER early stopping (patience 3) for all three models. The updated notebook requires `ocr_finetune_code-20261120-earlystop.zip`; the data ZIP is unchanged. Seven local preparation tests pass. Paddle early-stop/export integration still needs Colab verification.
