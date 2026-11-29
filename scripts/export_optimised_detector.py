"""Export the app's YOLO11s detector to optimised formats and compare them with the PyTorch checkpoint.

Usage (from the repository root, in an environment with ultralytics, onnx, onnxslim, onnxruntime
and, for the OpenVINO formats, openvino and nncf):

    python scripts/export_optimised_detector.py --formats openvino   # fastest on x86 CPUs
    python scripts/export_optimised_detector.py --formats onnx,onnx-static,openvino,openvino-int8

Exports go to models/detector/ (ignored by Git). Set EDS_DETECTOR_WEIGHTS to an export to use
it in the app. Results go to
Object-Detection/optimisation/results.json. Every format runs on the CPU on the same sample
photos with the app's settings (640 px, confidence 0.50, NMS IoU 0.70). Agreement counts a
PyTorch box as matched when the exported model finds a box of the same class with IoU >= 0.5.
The INT8 model is calibrated on the sample photos.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

# Stop Ultralytics from reinstalling its own pinned onnx version during export.
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / 'Object-Detection/v9/43159c679cbe/runs/v9-tuning-01/yolo11s-gentle_aug/checkpoints/yolo11s-best.pt'
EXPORT_DIR = ROOT / 'models/detector'
OUT = ROOT / 'Object-Detection/optimisation/results.json'
SAMPLES = ROOT / 'data/samples'
SETTINGS = dict(imgsz=640, conf=.50, iou=.70, max_det=100, device='cpu', verbose=False)
FORMATS = {
    'onnx': dict(format='onnx', simplify=True, dynamic=True, name='yolo11s-v9.onnx'),
    'onnx-static': dict(format='onnx', simplify=True, dynamic=False, name='yolo11s-v9-static.onnx'),
    'openvino': dict(format='openvino', dynamic=True, name='yolo11s-v9_openvino_model'),
    'openvino-int8': dict(format='openvino', dynamic=True, int8=True, name='yolo11s-v9_int8_openvino_model'),
}


def size(path):
    return path.stat().st_size if path.is_file() else sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def sha256(path):
    if path.is_dir():
        path = next(path.glob('*.bin'))
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def sample_paths():
    return sorted(p for p in SAMPLES.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.avif', '.webp'}
                  and 'data-augmentation' not in p.parts)


def sample_images():
    images = []
    for path in sample_paths():
        with Image.open(path) as image:
            images.append((path.relative_to(ROOT).as_posix(), np.ascontiguousarray(np.asarray(image.convert('RGB'))[:, :, ::-1])))
    return images


def calibration_yaml(folder):
    """A YOLO data file whose validation images are the sample photos (JPEG copies, no labels)."""
    images = folder / 'images'
    images.mkdir(parents=True)
    for index, path in enumerate(sample_paths()):
        with Image.open(path) as image:
            image.convert('RGB').save(images / f'{index:03d}.jpg', quality=95)
    names = {0: 'front_eds', 1: 'front_eds_num', 2: 'front_eds_route', 3: 'front_eds_destination'}
    data = folder / 'data.yaml'
    data.write_text(json.dumps({'path': str(folder), 'train': 'images', 'val': 'images', 'names': names}), encoding='utf-8')
    return data


def use_torchscript_onnx_exporter():
    """Ultralytics 8.3 passes TorchScript-style arguments; PyTorch >= 2.9 defaults to the dynamo exporter."""
    import torch.onnx
    original = torch.onnx.export
    if getattr(original, 'eds_patched', False):
        return

    def export(*args, **kwargs):
        kwargs.setdefault('dynamo', False)
        return original(*args, **kwargs)
    export.eds_patched = True
    torch.onnx.export = export


def export(name, workdir):
    from ultralytics import YOLO
    use_torchscript_onnx_exporter()
    spec = dict(FORMATS[name])
    target = EXPORT_DIR / spec.pop('name')
    if target.exists():
        return target
    workdir.mkdir(parents=True, exist_ok=True)
    copy = workdir / 'yolo11s-v9.pt'
    shutil.copy2(CHECKPOINT, copy)
    if spec.get('int8'):
        spec['data'] = str(calibration_yaml(workdir / 'calibration'))
    exported = Path(YOLO(str(copy)).export(imgsz=640, half=False, **spec))
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported), target)
    return target


def boxes(result):
    return [(int(c), float(s), b) for c, s, b in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist())]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0


def timed(model, images, repeats):
    model.predict(images[0][1], **SETTINGS)  # warm-up
    times, outputs = [], {}
    for _ in range(repeats):
        for name, image in images:
            started = time.perf_counter()
            result = model.predict(image, **SETTINGS)[0]
            times.append((time.perf_counter() - started) * 1000)
            outputs[name] = boxes(result)
    return times, outputs


def summary(values):
    ordered = sorted(values)
    return {'median': round(statistics.median(ordered), 1), 'p95': round(ordered[round(.95 * (len(ordered) - 1))], 1),
            'mean': round(statistics.fmean(ordered), 1)}


def agreement(reference, other):
    matched, total, extra, conf_diffs, ious = 0, 0, 0, [], []
    for name, ref_boxes in reference.items():
        candidates = list(other[name])
        for cls, conf, box in ref_boxes:
            total += 1
            scored = [(iou(box, cand[2]), cand) for cand in candidates if cand[0] == cls]
            best = max(scored, key=lambda item: item[0], default=(0, None))
            if best[0] >= .5:
                matched += 1
                ious.append(best[0])
                conf_diffs.append(abs(conf - best[1][1]))
                candidates.remove(best[1])
        extra += len(candidates)
    return {'pytorch_boxes': total, 'matched': matched, 'extra_boxes': extra,
            'mean_iou_matched': round(statistics.fmean(ious), 4) if ious else None,
            'median_confidence_difference': round(statistics.median(conf_diffs), 4) if conf_diffs else None,
            'max_confidence_difference': round(max(conf_diffs), 4) if conf_diffs else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--formats', default='onnx,openvino', help=f'comma-separated: {", ".join(FORMATS)}')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO
    torch.set_num_threads(args.threads)
    names = [name.strip() for name in args.formats.split(',') if name.strip()]
    unknown = sorted(set(names) - set(FORMATS))
    if unknown:
        raise SystemExit(f'Unknown format(s): {", ".join(unknown)}')

    images = sample_images()
    torch_times, torch_boxes = timed(YOLO(str(CHECKPOINT)), images, args.repeats)
    result = {
        'hardware': {'cpu': platform.processor() or platform.machine(), 'platform': platform.platform(),
                     'python': platform.python_version(), 'threads': args.threads},
        'settings': SETTINGS | {'repeats': args.repeats, 'images': len(images)},
        'models': {'pytorch': {'file': CHECKPOINT.relative_to(ROOT).as_posix(), 'bytes': CHECKPOINT.stat().st_size,
                               'sha256': sha256(CHECKPOINT), 'latency_ms': summary(torch_times)}},
    }
    with tempfile.TemporaryDirectory() as workdir:
        for name in names:
            path = export(name, Path(workdir) / name)
            times, found = timed(YOLO(str(path), task='detect'), images, args.repeats)
            result['models'][name] = {'file': path.relative_to(ROOT).as_posix(), 'bytes': size(path),
                                      'sha256': sha256(path), 'latency_ms': summary(times),
                                      'agreement_with_pytorch': agreement(torch_boxes, found)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
