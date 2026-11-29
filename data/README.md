# Project data

Images, annotations and training exports stay on the team's machines and are
ignored by Git. Git tracks the route reference table, the sample gallery,
manifests and documentation.

```text
data/
  bus_information.csv          # Original route list, scraped from Wikipedia (never edited)
  reference/                   # Cleaned route table and abbreviation list used by matching
  samples/                     # 48 tracked example photos (coverage gallery)
  dataset_samples/             # Labelled sample of the v4 export + generated v9 images
  IMAGE_CATEGORIES.md          # What kinds of scenes the photos cover
  raw/<cutoff>/                # Collected photos (local)
  labelled/<cutoff>/           # Reviewed COCO annotations (local)
  training/<version>/          # Final train/valid/test exports used by models (local)
```

## Datasets used by the models

| Dataset | Images (train / valid / test) | Used for | Details |
| --- | --- | --- | --- |
| Roboflow Front EDS v9, source-stem isolated | 6,858 / 294 / 299 | **Detector used by the app** | [training/README.md](training/README.md#v9) |
| Roboflow Front EDS v4, reviewed | 735 / 53 / 53 | Earlier detector; OCR crops and whole-app test | [training/README.md](training/README.md#v4) |
| OCR crops and line images | 387 / 258 / 118 crops | OCR fine-tuning and scoring | [OCR/dataset](../OCR/dataset/README.md) |
| Route reference table | 1 CSV | Reference matching | [reference/README.md](reference/README.md) |

Earlier exports (`2026-10-24`, 479 images; `2026-10-30-torchvision`, 470
images) were used for the first detector baseline and are kept for history only.

## Where the images come from

- **v4 (354 source photos):** 164 phone screenshots, 114 photos carried over
  from an earlier 128-photo set, 41 photos collected by team members and 34
  phone camera photos (plus 1 copy with boxes drawn on it). Full list:
  [dataset_samples/v4_source_inventory.csv](dataset_samples/v4_source_inventory.csv).
- **v9 (3,030 source images):** the v4 photos, images added later on 5 November,
  and AI-generated scenes added from 20 November 2026.

Images were annotated in Roboflow with the four classes in the
[annotation guide](../docs/annotation/guide.md) and exported in COCO format.
Validation and test images are never augmented. Both datasets are public on
[Roboflow Universe](https://universe.roboflow.com/jy-workspace/front-eds).

**Samples in Git:** [dataset_samples/](dataset_samples/README.md) holds 32
labelled v4 images (with box previews) and 12 generated v9 images with their
generation prompts.

The [coverage guide](IMAGE_CATEGORIES.md) lists the scene types (viewing angle,
distance, lighting, sign layout, operators, crowding and distracting text), and
[samples/](samples/README.md) holds one example photo per type.

## Getting the data

Download v4 or v9 in COCO format from
[Roboflow Universe](https://universe.roboflow.com/jy-workspace/front-eds) and place
it under `data/training/<version>/`. Each export
has a `preparation_manifest.json`; the training scripts check it before loading.

To prepare a new batch of photos, follow the
[data-preparation phases](../docs/data_preparation/README.md) and
[scripts/README.md](../scripts/README.md).
