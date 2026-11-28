# YOLO training-strategy experiments (v9 A/B)

Four extra runs tested two training strategies on YOLO11n and YOLO11s, using the
v9 dataset (6,858 train, 294 validation, 299 test images). Each run started from
the published COCO weights, not from a baseline checkpoint. Validation chose the
model; only the selected model was run on test. v9 includes AI-generated scenes
whose versions can fall in both training and test, so the test score is likely
optimistic (see the results page). Results:
[v9 RESULTS.md](../Object-Detection-v9/RESULTS.md).

## Baseline settings kept in every run

- Seed 42, 60-epoch cap, early-stopping patience 15, full fine-tuning.
- Optimiser: Ultralytics `auto` (AdamW, learning rate 0.00125, linear decay).
- Loss gains: `box 7.5`, `cls 0.5`, `dfl 1.5`.
- No mosaic, MixUp, copy-paste, rotation, translation, scaling, horizontal flip,
  hue or saturation change. Flips mirror the sign text, and mosaic cuts panels
  away from the text boxes inside them.

## Settings changed

| Setting | Baseline | A: gentle variation | B: localisation |
| --- | ---: | ---: | ---: |
| `imgsz` | 640 | 640 | **800** |
| `translate` | 0 | **0.02** | 0 |
| `scale` | 0 | **0.10** | 0 |
| `hsv_v` (brightness) | 0 | **0.08** | 0 |
| `box` loss gain | 7.5 | 7.5 | **8.5** |
| Batch | 32 | 32 | 16 |

The same table applies to YOLO11n and YOLO11s.

## A: gentle variation

**Question:** do small shifts in framing, distance and brightness help the
model generalise to other bus scenes without losing thin LED characters?

A 2% translation is about 13 pixels at 640 px. Scale and brightness changes are
kept small because the v9 training split already contains Roboflow-augmented
copies (rotation ±5°, brightness ±20%, exposure ±15%, blur up to 2 px, noise up
to 1.49% of pixels). These transforms are applied on the fly to training images
and their boxes; validation and test images are unchanged.

## B: localisation

**Question:** do more pixels and a higher box-loss weight place the small
number, route and destination boxes more tightly?

800 px raises each side by 25% (56% more pixels). The box-loss gain rises from
7.5 to 8.5 (about 13%). Both B runs needed batch 16 to fit in GPU memory, so B
changes three things at once; a gain supports the combination, not one setting.
B was evaluated at 800 px, so its latency is the 800 px latency.

## Result

| Model | Baseline mAP50:95 | A | B |
| --- | ---: | ---: | ---: |
| YOLO11n | 63.5% | 66.8% | 67.4% |
| YOLO11s | 63.9% | **68.4%** | 65.3% |

YOLO11s-A had the highest validation mAP50:95 and was selected. On the held-out
test it scored 68.2% mAP50:95 and 90.5% mAP50. YOLO11n-B produced the fewest
detections on empty validation images (3 against 13 for YOLO11s-A), which
matters if false announcements are the main concern.

## Where the runs are saved

Baselines are in `v9-local-01/` and the four variants in `v9-tuning-01/`
(`yolo11n-gentle_aug`, `yolo11n-localization`, `yolo11s-gentle_aug`,
`yolo11s-localization`) under
`Object-Detection-v9/object_detection/43159c679cbe/runs/`. Each variant has its
own checkpoint and a YOLO weight backup under `YOLO_Weights/v9/`. The
[common validation report](../Object-Detection-v9/object_detection/43159c679cbe/runs/v9-local-01/benchmark_yolo11n_yolo11s_yolo11n-gentle_aug_yolo11n-localization_yolo11s-gentle_aug_yolo11s-localization_validation.json)
covers all six YOLO candidates; the baseline report also covers DETR.

## Running a new experiment

In the [benchmark notebook](../notebooks/object_detection_benchmark.ipynb), keep
all switches off to view saved results. To train a new variant, set a new
`TUNING_RUN_ID`, set `RUN_TUNING=True`, and choose `TUNING_MODEL` and
`TUNING_VARIANT` in the first code cell. The trainer refuses to overwrite an
existing run folder.

References: [Ultralytics training settings](https://docs.ultralytics.com/modes/train),
[Ultralytics augmentation guide](https://docs.ultralytics.com/guides/yolo-data-augmentation).
