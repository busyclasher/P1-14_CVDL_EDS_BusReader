# Whole-app evaluation on real test photos

This measures what a user would hear: each of the 53 photos in the v4 test split
was sent to the running app (`/api/analysis`, as the Detect page does) with the
app's settings: v4 YOLO11s, fine-tuned PaddleOCR and reference matching (cutoff
65, margin 10). Every earlier accuracy figure scores one stage on its own; this
one chains all of them.

The app has since switched to the v9 YOLO11s detector. These results are for the
v4 detector and have not yet been re-measured with v9. The v9 training data may
include these v4 test photos, so a re-run needs new real photos to be a fair
test.

- Photos: 53 real photos (41 with a sign, 53 signs in total; 12 with no sign).
  SHA-256 of each photo is in [results.json](results.json).
- Gold labels: the same human-checked service numbers and destination answer key
  used by the [matching evaluation](../reference_matching/REFERENCE_MATCHING_RESULTS.md)
  (`../reference_matching/displays.jsonl`, `../reference_matching/answer_key.csv`).
- A sign counts as found when an app display's panel box overlaps the labelled
  panel by IoU 0.5 or more (one-to-one). When the app finds the fields but not
  the panel, the display is paired if its fields lie inside the labelled panel
  (5 of the 41 found signs).
- Run on 28 November 2026, CPU, PyTorch detector; 18 s for the 53 photos.

## Results

| Measure | Result |
| --- | ---: |
| Signs found by the app | 41 of 53 (77%) |
| Service numbers announced correctly (legible number that is in the route table) | **17 of 22 (77%)** |
| ... announced wrongly | 1 (162 read as 167) |
| ... withheld (app said it could not read the number) | 2 |
| ... sign not found | 2 |
| Numbers not in the route table, correctly withheld | 2 of 2 |
| Destinations announced correctly (signs with an answer-key destination) | **10 of 16 (63%)** |
| ... announced wrongly | 1 (272 to Telok Blangah Rise instead of Bukit Merah Bus Interchange) |
| ... withheld | 4 |
| ... sign not found | 1 |
| Announcements on the 12 photos without a sign | **0** |

Per-sign detail: [per_sign.csv](per_sign.csv).

**Extra readings.** The app reported 7 displays that did not pair with a
labelled sign; 6 of them announced a service:

- 4 repeat a reading of a sign that is already counted, or sit on a sign whose
  number is only partly legible (983, 145, 190, 62). The 190 reading is
  correct, but its box overlaps the labelled panel by IoU 0.46, just under the
  0.5 rule, so that sign is counted as not found above.
- 2 are partial readings that match other real services: "98" from a 983 sign
  and "5" from a partly hidden 75. Both are partial matches (no destination
  confirmed), which the Live page only speaks after two frames in a row agree.

## How this compares with the stage results

| | Stage result (labelled boxes) | Whole app (detector boxes) |
| --- | ---: | ---: |
| Service numbers correct (in route table) | 22 of 22 | 17 of 22 |
| Destinations correct | 15 of 16 | 10 of 16 |
| Wrong destinations | 0 | 1 |

The difference comes from the detection stage: 12 signs were not found, and the
detector's boxes differ from the labelled ones, so OCR reads different text and
the matcher withholds more destinations. The same effect shows on validation,
where matching on detector crops confirmed 8 of 10 destinations against 16 of 17
on labelled boxes. Detection therefore offered the largest gain, which is why
the app now uses the v9 detector (about nine times more training images).

## Limits

- The OCR model and the matching cutoff were chosen with this test split in
  view, so these figures are not an untouched estimate.
- Small numbers: 22 scorable service numbers and 16 destinations.
- Still photos, one at a time; Live combines frames, which this does not
  measure.

## Reproduce

Start the app (README section 2), then:

```sh
.venv/bin/python scripts/evaluate_end_to_end.py --images "<Roboflow v4 export>/test"
```

The v4 export is on [Roboflow Universe](https://universe.roboflow.com/jy-workspace/front-eds);
a sample of its test photos is in `data/dataset_samples/detection_v4/test/`.
