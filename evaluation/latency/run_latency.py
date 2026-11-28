"""End-to-end latency of one Live frame: decode, detect, OCR and match, through the running app.

Usage (app running, nothing else using it): .venv/bin/python evaluation/latency/run_latency.py [--repeats 3]

Each sample image is prepared the way the Live page captures a camera frame (longest side at most
1280 px, JPEG quality 90) and sent to POST /api/analysis. One warm-up request is discarded. Server
stage timings come from the response's `timings`; round trip is measured by this client and adds
upload, JSON encoding and HTTP overhead on localhost.
"""
from __future__ import annotations

import argparse
import io
import json
import platform
import statistics
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
STAGES = ('preprocessing_ms', 'detection_ms', 'ocr_ms', 'matching_ms', 'total_ms')


def live_frame(path):
    image = cv2.imread(str(path))
    if image is None:
        return None
    scale = min(1, 1280 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def post(server, jpeg, backend):
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    for name, value in (('backend', backend), ('source', 'camera')):
        body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="frame.jpg"\r\n'
               'Content-Type: image/jpeg\r\n\r\n'.encode() + jpeg + f'\r\n--{boundary}--\r\n'.encode())
    request = urllib.request.Request(f'{server}/api/analysis', data=body.getvalue(),
                                     headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.load(response)
    return data, (time.perf_counter() - started) * 1000


def percentile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    low, high = int(index), min(int(index) + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (index - low)


def summary(values):
    return {'median': round(statistics.median(values), 1), 'p95': round(percentile(values, .95), 1),
            'mean': round(statistics.fmean(values), 1), 'min': round(min(values), 1), 'max': round(max(values), 1)}


def cpu_name():
    try:  # macOS
        name = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip()
    except OSError:  # sysctl is not available on Windows
        name = ''
    return name or platform.processor()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server', default='http://127.0.0.1:8000')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--backend', default=None)
    parser.add_argument('--output', type=Path, default=OUT / 'latency.json',
                        help='report file (default: evaluation/latency/latency.json, the local M1 result)')
    args = parser.parse_args()
    with urllib.request.urlopen(f'{args.server}/api/health') as response:
        health = json.load(response)
    backend = args.backend or health['default_backend']
    frames = [(p, live_frame(p)) for p in sorted((ROOT / 'data/samples').rglob('*'))
              if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    frames = [(p, f) for p, f in frames if f]
    post(args.server, frames[0][1], backend)  # Warm-up, discarded.
    samples = []
    for _ in range(args.repeats):
        for path, jpeg in frames:
            data, round_trip = post(args.server, jpeg, backend)
            samples.append({'image': str(path.relative_to(ROOT / 'data/samples')), 'displays': len(data['results']),
                            'round_trip_ms': round(round_trip, 1), **{k: data['timings'][k] for k in STAGES}})
    by_displays = {}
    for s in samples:
        by_displays.setdefault(min(s['displays'], 2), []).append(s['total_ms'])
    report = {
        'backend': backend, 'images': len(frames), 'repeats': args.repeats, 'requests': len(samples),
        'server': args.server,
        # The machine running this script. For a remote server, timings are measured on the server but this
        # field describes the client.
        'hardware': {'cpu': cpu_name(), 'platform': platform.platform(), 'python': platform.python_version()},
        'stages': {k: summary([s[k] for s in samples]) for k in STAGES},
        'round_trip_ms': summary([s['round_trip_ms'] for s in samples]),
        'total_ms_by_displays': {('2+' if k == 2 else str(k)): summary(v) | {'n': len(v)} for k, v in sorted(by_displays.items())},
        'samples': samples,
    }
    report['sustained_fps'] = round(1000 / report['round_trip_ms']['median'], 2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'samples'}, indent=2))


if __name__ == '__main__':
    main()
