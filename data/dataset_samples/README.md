# Dataset samples

The full datasets are not in Git: the v4 export is 145 MB and the v9 export is
1.7 GB, and both contain photos the team does not own outright. This folder holds
a small sample of each, so anyone can see exactly what the models were trained on
and run the training and evaluation code on real files. The full v4 and v9
datasets are public on Roboflow Universe:
[jy-workspace/front-eds](https://universe.roboflow.com/jy-workspace/front-eds)
(CC BY 4.0).

Rebuild this folder with:

```sh
python scripts/build_dataset_samples.py --v4 "path/to/Front EDS.v4i.coco" \
    --synthetic "path/to/2026-11-20-synthetic-eds-300"
```

The selection is fixed (seed 0): one augmented copy per source photo, no source
photo that appears in two splits, two empty images per split, and an even mix
of source types.

## What is here

| Folder | Contents |
| --- | --- |
| `detection_v4/train/`, `valid/`, `test/` | 32 images exactly as exported by Roboflow (16 / 8 / 8), each with a `_annotations.coco.json` holding only those images |
| `detection_v4/previews/` | The same 32 images with their boxes drawn (white: panel, yellow: number, blue: route, green: destination) |
| `v4_source_inventory.csv` | All 354 source photos of the v4 export: split and source type |
| `synthetic_v9/` | 12 AI-generated images from one of the synthetic batches added to v9, with `metadata.json` (service, destination, weather, viewpoint, sign layout, the route source used and the full image prompt) |
| `summary.json` | The counts quoted on this page |

The COCO files use the export's category IDs: 1 `front_eds`, 2
`front_eds_destination`, 3 `front_eds_num`, 4 `front_eds_route` (0 is an unused
parent category that Roboflow adds).

## Where the v4 photos came from

The v4 export has 354 source photos. Each training photo appears three times
(Roboflow augmentation), giving 744 training images; validation and test are not
augmented. Source types were identified from file names and camera metadata:

| Source type | Train | Valid | Test | Total | How it was identified |
| --- | ---: | ---: | ---: | ---: | --- |
| Phone screenshots | 111 | 28 | 25 | 164 | `Screenshot_…` names; Android metadata of an OPPO CPH2671 phone; taken 24 Oct and 1 Nov 2026 |
| Carried over from an earlier 128-photo set | 83 | 18 | 13 | 114 | All 114 match the team Drive folder "Existing 128"; mixed web and phone photos from before this project |
| Photos collected by team members | 30 | 4 | 7 | 41 | `IMAGE_…` and `photo_…` names; stored in the team Drive folders "Vehicles (Front/Side EDS)"; dated 22–29 Oct 2026 |
| Phone camera photos | 23 | 3 | 8 | 34 | `IMG2026…` names; OPPO phone camera metadata (for example Find N5, Reno11 Pro); dated 22–26 Oct 2026 |
| Copy with boxes drawn on the pixels | 1 | 0 | 0 | 1 | Removed in the reviewed v4 version |
| **Total** | **248** | **53** | **53** | **354** | |

About two-thirds of the v4 photos (239 of 354) were collected for this project
(screenshots, team photos and camera photos); the other third came from the
earlier set.

## What changed in v9

Roboflow's version history shows the project growing from 354 source photos in
v4 (5 Nov 2026) to 3,030 in v9 (25 Nov 2026). The newest images in the project
are AI-generated: they carry the file names of the generated batches sampled in
`synthetic_v9/` (for example
`A001_svc118_head_on_front_torrential_night_rain_route_above_destination_v1.png`),
and each generated batch comes with a generation plan and the image prompts.

Two consequences, both recorded in the
[v9 results](../../Object-Detection/v9/RESULTS.md):

- v9 is a mix of real and generated images, so its scores do not show
  performance on real photos alone.
- Each generated scene was produced in three or four versions (`_v1` to `_v4`)
  with the same bus, route, weather and viewpoint. The split clean-up removed
  repeated file stems, but these versions have different stems, so versions of
  one scene can sit in both the training and the test split. The v9 test score
  is therefore likely to be higher than on unseen scenes.

The exact number of generated images in v9 needs the project's full image list
(Roboflow project owner, or `split_isolation_audit.json` from the local v9 export).
