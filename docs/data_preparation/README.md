# Data-preparation phases

The scripts run independently. Each reads files saved by the previous phase;
no notebook is required. Run commands from the repository root.

These scripts built the first exports (`2026-10-24`, `2026-10-30-torchvision`).
The v4 and v9 detector datasets were annotated and augmented in Roboflow; their
settings are in [data/training/README.md](../../data/training/README.md). The
split, audit and annotation-review steps below still apply to any new batch.

## 1. Inspect, group and split

`scripts/01_prepare_and_split.py` decodes raw images with OpenCV, excludes
`annotated_` copies, deduplicates decoded pixels, and groups similar scenes.
Pillow supplies the AVIF codec when a source file's extension is misleading.
An optional `source,group` CSV joins frames from the same recording or capture.
Similarity flags likely duplicates for review; it does not prove two files are unrelated.

Scikit-learn `GroupShuffleSplit` targets a 70/20/10 train/validation/test split
by groups, so image proportions are approximate. `--write` copies into a new raw split
directory and freezes source hashes, settings and membership in `manifest.json`.
Raw originals are preserved. Never rerun a different split over annotated data.
The current `splits/` already contains images; use it as the annotation input.

## 2. Annotate and review

`scripts/02_auto_annotate.py` uses a local Autodistill Grounding DINO adapter.
It plans by default; `--run` explicitly downloads weights and generates proposals.
See the [annotation README](../annotation/README.md) and
[annotation guide](../annotation/guide.md) for scope and classes.

Draft output stays under `experiments/eds_autodistill/outputs/<run>/`, with plain
images and COCO JSON separate from rendered overlays. It never writes accepted
labels automatically. Use the
[local box editor](../annotation/README.md#local-box-editor-no-additional-dependencies)
to correct boxes, confirm positives/negatives and export accepted labels to
`data/labelled/<cutoff>/{train,val,test}`. The editor opens after inference with
`--review`; automatic checks flag structural issues but do not confirm semantic
correctness. External editors may instead mark image `review_status` as
`accepted` and copy the reviewed export manually. Existing manual exports are accepted
without requiring this experimental metadata. Keep the original split membership.

## 3. Validate and augment

`scripts/03_augment_dataset.py` checks COCO IDs, classes, image dimensions, boxes,
negative examples and duplicate pixels. It reports similar scenes across splits
for review and refuses explicitly unreviewed draft images. COCO boxes use
`[x, y, width, height]`; nested panel and content boxes remain distinct objects.

| Enabled transform | Range | Reason |
| --- | --- | --- |
| Brightness | 0.90–1.10 factor | Mild lighting changes without washing out LEDs |
| Rotation | −3° to +3° | Camera tilt with paired image and bounding-box transforms |
| Salt/pepper noise | 1% expected pixel rate | Mild sensor corruption; channels change together |
| Gaussian blur | sigma sampled 0–1 pixel; kernel up to 7 | Slight defocus; inspect thin text for loss of readability |

Torchvision v2 applies geometry to images and boxes together. Rotation uses a
padded canvas to retain the original scene. Seeds derive from the source hash,
variant number and configured seed. Only training expands: the default multiplier
of 3 means one original plus two variants, all together in the final
`data/training/<cutoff>/train/`.
Validation/test images and JSON are copied byte-for-byte. Null images keep no boxes.

Flips, 90° rotation, crops, shear, cutout and mosaic are disabled to protect
readable text and complete panels. Exposure, hue, saturation, grayscale, motion
blur and gain are disabled to avoid redundant or unrealistic corruption.

`--write` builds the complete export in a staging folder before moving it into
place. The manifest records source hashes, parameters, library versions, the
recipe hash and output checksums. Any change to inputs or settings needs a new
dataset version. The recipe hash is taken from a
[frozen copy of the recipe](recipes/README.md), so editing this page does not
change a dataset's identity.

### Reviewed visual comparisons

Three original training examples cover a sheltered stop (176), daylight (131M)
and night (120). The notebook compares whole images without bbox crops or overlays.
On visual review, 10% dimming keeps the layout readable; 3° rotation tilts the
scene and keeps the panel in view; 1% noise adds speckles over thin strokes;
sigma-1 blur softens the smallest letters in the 176 panel. Check readability
at the model's input size before accepting a recipe, and reduce or disable blur
if text becomes unreadable.

## 4. Loading and model-specific preprocessing

`TRAINING_DATASET` in `src/data_preparation/config.py` points to
`data/training/2026-10-24/`, the default for these scripts. The detector runs
used later exports instead (v4 and v9, both built in Roboflow); see
[data/training/README.md](../../data/training/README.md) for their counts.
`load_coco_splits()` requires a `preparation_manifest.json` beside the export
and rejects a folder without one.

`src/data_preparation/datasets.py` supplies a PyTorch `Dataset` and a collate
function for variable numbers of boxes. `preprocessing.py` provides optional
letterbox resizing, conversion to tensors scaled to [0, 1], and normalisation
with statistics computed on training images only.

Keep images on disk as uint8 RGB. Apply a detector's own resizing and
normalisation once, at training time.
