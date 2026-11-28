"""Copy a small, documented sample of the full (Git-ignored) datasets into data/dataset_samples/.

Usage (from the repository root):

    python scripts/build_dataset_samples.py \
        --v4 "path/to/Front EDS.v4i.coco" \
        --synthetic "path/to/2026-11-20-synthetic-eds-300"

What it writes:
- detection_v4/{train,valid,test}/: sampled images exactly as exported by Roboflow, with a
  _annotations.coco.json holding only those images (same category IDs as the export).
- detection_v4/previews/: the same images with their boxes drawn, for viewing on GitHub.
- v4_source_inventory.csv: every one of the export's source photos, its split and source type.
- synthetic_v9/: generated images from one synthetic batch (re-saved as JPEG, longest side
  1280 px) and metadata.json with each image's generation settings and prompt.
- summary.json: counts used in data/dataset_samples/README.md.

Selection is deterministic (seed 0). One augmented output is kept per source photo, source
photos that appear in more than one split are skipped, and empty images are included.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/dataset_samples'
SPLITS = {'train': 16, 'valid': 8, 'test': 8}
EMPTY_PER_SPLIT = 2
COLOURS = {'front_eds': (255, 255, 255), 'front_eds_num': (255, 196, 0),
           'front_eds_route': (0, 200, 255), 'front_eds_destination': (120, 255, 120)}
SHORT = {'front_eds': 'EDS', 'front_eds_num': 'number', 'front_eds_route': 'route',
         'front_eds_destination': 'destination'}


def source_stem(file_name):
    return re.sub(r'_(jpg|jpeg|png|webp|avif)\.rf\.[0-9a-f]+\.\w+$', '', file_name, flags=re.I)


def source_type(stem):
    if stem.startswith('Screenshot'):
        return 'phone screenshot'
    if stem.startswith('IMG'):
        return 'phone camera photo'
    if stem.startswith(('IMAGE_', 'photo_')):
        return 'photo shared by a team member'
    if re.match(r'^[0-9a-f]{8}[-_]', stem):
        return 'carried over from earlier 128-photo set'
    if stem.startswith('annotated_'):
        return 'copy with boxes drawn (excluded in v4-reviewed)'
    return 'other'


def draw_preview(image_path, annotations, names, target):
    with Image.open(image_path) as image:
        image = image.convert('RGB')
    scale = min(1.0, 1000 / max(image.size))
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for ann in annotations:
        name = names[ann['category_id']]
        x, y, w, h = (v * scale for v in ann['bbox'])
        colour = COLOURS.get(name, (255, 0, 255))
        draw.rectangle([x, y, x + w, y + h], outline=colour, width=3)
        label = SHORT.get(name, name)
        draw.rectangle([x, max(0, y - 12), x + 7 * len(label) + 4, y], fill=colour)
        draw.text((x + 2, max(0, y - 12)), label, fill=(0, 0, 0), font=font)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, quality=85)


def sample_v4(export, rng, summary):
    data = {split: json.loads((export / split / '_annotations.coco.json').read_text(encoding='utf-8'))
            for split in SPLITS}
    stems_by_split = {split: {source_stem(im['file_name']) for im in d['images']} for split, d in data.items()}
    stem_count = Counter(stem for stems in stems_by_split.values() for stem in stems)

    inventory = []
    for split, stems in stems_by_split.items():
        for stem in sorted(stems):
            inventory.append({'split': split, 'source_photo': stem, 'source_type': source_type(stem)})
    with (OUT / 'v4_source_inventory.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['split', 'source_photo', 'source_type'])
        writer.writeheader()
        writer.writerows(inventory)
    summary['v4_source_photos'] = {split: dict(Counter(row['source_type'] for row in inventory if row['split'] == split))
                                   for split in SPLITS}

    names = {c['id']: c['name'] for c in data['train']['categories']}
    summary['v4_samples'] = {}
    for split, wanted in SPLITS.items():
        d = data[split]
        anns = defaultdict(list)
        for ann in d['annotations']:
            anns[ann['image_id']].append(ann)
        by_stem = defaultdict(list)
        for im in sorted(d['images'], key=lambda im: im['file_name']):
            stem = source_stem(im['file_name'])
            if stem_count[stem] == 1 and not stem.startswith('annotated_'):
                by_stem[stem].append(im)
        first = [ims[0] for _, ims in sorted(by_stem.items())]
        empty = [im for im in first if not anns[im['id']]]
        full = [im for im in first if anns[im['id']]]
        chosen = rng.sample(empty, min(EMPTY_PER_SPLIT, len(empty)))
        by_type = defaultdict(list)
        for im in full:
            by_type[source_type(source_stem(im['file_name']))].append(im)
        while len(chosen) < wanted and any(by_type.values()):
            for kind in sorted(by_type):
                if by_type[kind] and len(chosen) < wanted:
                    chosen.append(by_type[kind].pop(rng.randrange(len(by_type[kind]))))
        chosen.sort(key=lambda im: im['file_name'])
        ids = {im['id'] for im in chosen}
        target = OUT / 'detection_v4' / split
        target.mkdir(parents=True, exist_ok=True)
        for im in chosen:
            shutil.copy2(export / split / im['file_name'], target / im['file_name'])
            draw_preview(export / split / im['file_name'], anns[im['id']], names,
                         OUT / 'detection_v4' / 'previews' / split / (Path(im['file_name']).stem + '.jpg'))
        subset = {'info': d.get('info', {}), 'licenses': d.get('licenses', []), 'categories': d['categories'],
                  'images': chosen, 'annotations': [a for a in d['annotations'] if a['image_id'] in ids]}
        (target / '_annotations.coco.json').write_text(json.dumps(subset, indent=1) + '\n', encoding='utf-8')
        summary['v4_samples'][split] = {
            'images': len(chosen), 'empty_images': sum(1 for im in chosen if not anns[im['id']]),
            'boxes': dict(Counter(names[a['category_id']] for a in subset['annotations'])),
            'source_types': dict(Counter(source_type(source_stem(im['file_name'])) for im in chosen)),
        }


def sample_synthetic(folder, rng, summary, count=12):
    plan = json.loads((folder / 'generation_plan.json').read_text(encoding='utf-8'))
    groups = defaultdict(list)
    for item in plan:
        if (folder / item['file']).is_file():
            groups[(item['condition'], item['eds_layout'])].append(item)
    keys = sorted(groups)
    rng.shuffle(keys)
    chosen = [rng.choice(groups[key]) for key in keys[:count]]
    target = OUT / 'synthetic_v9'
    target.mkdir(parents=True, exist_ok=True)
    keep = ['image_id', 'service_number', 'displayed_destination', 'verified_route_landmark', 'condition',
            'perspective', 'eds_layout', 'bus_model', 'deck', 'livery', 'source_url', 'prompt']
    records = []
    for item in sorted(chosen, key=lambda item: item['image_id']):
        name = Path(item['file']).stem + '.jpg'
        with Image.open(folder / item['file']) as image:
            image = image.convert('RGB')
            image.thumbnail((1280, 1280))
            image.save(target / name, quality=85)
        records.append({'file': name, 'original_file': item['file']} | {k: item.get(k) for k in keep})
    (target / 'metadata.json').write_text(json.dumps(records, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    summary['synthetic_samples'] = {'images': len(records), 'batch_size': len(plan),
                                    'conditions': sorted({r['condition'] for r in records})}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--v4', type=Path, required=True, help='Roboflow "Front EDS.v4i.coco" export folder')
    parser.add_argument('--synthetic', type=Path, required=True, help='folder holding generation_plan.json')
    args = parser.parse_args()
    if OUT.exists() and any(p.name != 'README.md' for p in OUT.iterdir()):
        raise SystemExit(f'{OUT} already has samples; move them away before rebuilding.')
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    summary = {}
    sample_v4(args.v4, rng, summary)
    sample_synthetic(args.synthetic, rng, summary)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
