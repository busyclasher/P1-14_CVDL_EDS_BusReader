# Training datasets

All folders under `data/training/` are local and ignored by Git. Each export has
COCO JSON files per split and a `preparation_manifest.json` with file hashes;
the detector training script refuses an export without a valid manifest.

Classes (all versions): `front_eds` (whole display panel), `front_eds_num`
(service number), `front_eds_route` (route or landmark text) and
`front_eds_destination` (destination). Rules: [annotation guide](../../docs/annotation/guide.md).

<a id="v9"></a>
## v9: `2026-11-25-roboflow-v9-stem-isolated/` (latest experiment)

Source: Roboflow project Front EDS, version 9
([public on Roboflow Universe](https://universe.roboflow.com/jy-workspace/front-eds/dataset/9), CC BY 4.0).
It has 3,030 source images, against 354 in v4. The images added after
20 November are AI-generated scenes, each in three or four versions; see
[dataset samples](../dataset_samples/README.md#what-changed-in-v9) for how this
affects the v9 test score.

| Split | Roboflow originals | After Roboflow augmentation | After stem isolation (used) |
| --- | ---: | ---: | ---: |
| Train | 2,424 | 7,272 | 6,858 |
| Validation | 303 | 303 | 294 |
| Test | 303 | 303 | 299 |
| **Total** | **3,030** | **7,878** | **7,451** |

- **Augmentation (training split only, 3 outputs per original):** rotation ±5°,
  brightness ±20%, exposure ±15%, blur up to 2 px, noise up to 1.49% of pixels.
  No preprocessing.
- **Stem isolation:** `scripts/prepare_v9_object_detection_export.py` kept test
  first, then validation, then training, and removed any image whose source
  filename stem already appeared in an earlier split, plus three visually
  confirmed cross-split duplicates. This stops copies of one photo leaking
  between splits.
- **Empty images** (no EDS in view): 579 train, 20 validation, 20 test.
- **Boxes per class:**

| Class | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Panel | 7,827 | 348 | 354 |
| Service number | 7,410 | 335 | 340 |
| Route / landmark | 5,133 | 230 | 239 |
| Destination | 5,505 | 241 | 232 |

The export's `preparation_manifest.json` and `split_isolation_audit.json`
record file hashes and every removal. Verify a local copy before training with
`python scripts/verify_v9_object_detection_export.py`. The dataset is not in Git;
a new training or evaluation run needs the extracted export. Results:
[v9 detector results](../../Object-Detection/v9/RESULTS.md).

<a id="v4"></a>
## v4: `2026-11-05-roboflow-v4-reviewed/` (detector used by the app)

Source: Roboflow project Front EDS, version 4 (export dated 5 November 2026,
CC BY 4.0). 354 source photos: 164 phone screenshots, 114 carried over from an
earlier 128-photo set, 41 photos collected by team members, 34 phone camera
photos and 1 copy with boxes drawn on it (full list:
[v4_source_inventory.csv](../dataset_samples/v4_source_inventory.csv)).

| Split | Images | Empty images | Boxes |
| --- | ---: | ---: | ---: |
| Train | 735 | 147 | 2,784 before the 9 removals below |
| Validation | 53 | 10 | 221 |
| Test | 53 | 12 | 171 |

- Roboflow augmentation, training split only, three outputs per photo (248
  photos → 744 images): rotation ±5°, brightness ±15%, exposure ±10%, Gaussian
  blur 0–1 px, salt-and-pepper noise on 1.01% of pixels.
- An audit found six train/validation or train/test pairs showing the same scene
  and three training images with boxes drawn onto the pixels. Nine training
  images from those three source photos were removed; validation and test were
  not changed.
- Results: [v4 detector results](../../Object-Detection/v4/01760a841333/runs/v4-reviewed-01/RESULTS.md).

## Earlier exports (history only)

| Folder | Images (train / valid / test) | Notes |
| --- | --- | --- |
| `2026-10-30-torchvision/` | 411 / 39 / 20 | Built by `scripts/03_augment_dataset.py` (torchvision recipe below); used for `baseline-01` |
| `2026-10-24/` | 420 / 39 / 20 | Roboflow v2 export without a project manifest; not loadable by the training script |

## Augmentation recipe in this repository

`scripts/03_augment_dataset.py` applies brightness ±10%, rotation ±3°,
salt-and-pepper noise at 1% of pixels and Gaussian blur with sigma 0–1 px,
three outputs per original. It produced the earlier `2026-10-30-torchvision`
export. The v4 and v9 exports were augmented in Roboflow with the settings above
instead.

Why each augmentation was used, and why flips, 90° rotation, heavy cropping,
heavy blur and large cutout were not: [README section 4.1](../../README.md#41-detection-dataset).

```sh
python scripts/03_augment_dataset.py                                       # check the labelled source only
python scripts/03_augment_dataset.py --output data/training/<new-version> --write
```

`--write` refuses to overwrite an existing export. Use a new version folder for
any change to inputs or settings.
