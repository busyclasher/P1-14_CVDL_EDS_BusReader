"""Score the whole app (detector -> OCR -> reference matching) on whole test photos.

Each photo is sent to a running app's /api/analysis, as the Detect page does. Each app
display is paired with a human-labelled sign (panel box IoU >= 0.5, one-to-one, highest IoU
first). Gold service numbers and destinations are the same ones used by
scripts/evaluate_reference_matching.py: the human-checked test labels in
evaluation/reference_matching/displays.jsonl and the destination answer key.

    python scripts/evaluate_end_to_end.py --images "<v4 export>/test" --server http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.request
import uuid
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from PIL import Image, ImageOps  # noqa: E402

from backend.app.services.reference_matching import normalise_service  # noqa: E402
from evaluate_reference_matching import Reference, gold, load_key, read_displays, same_place  # noqa: E402

OUT = ROOT / "evaluation/end_to_end"
IOU_MIN = 0.5


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def analyse(server, path, backend):
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="backend"\r\n\r\n{backend}\r\n'.encode(),
             f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
             'Content-Type: image/jpeg\r\n\r\n'.encode() + path.read_bytes() + f'\r\n--{boundary}--\r\n'.encode()]
    request = urllib.request.Request(f"{server}/api/analysis", data=b"".join(parts),
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def display_box(display):
    """The panel box, or for a field-only display (no panel found) the union of its field boxes."""
    if (display.get("screen") or {}).get("box"):
        return display["screen"]["box"]
    boxes = [f["box"] for f in (display.get("fields") or {}).values() if f and f.get("box")]
    if not boxes:
        return None
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def overlap(sign_box, display):
    """Panel IoU; a field-only display counts as overlapping (0.5) when its centre lies in the sign."""
    box = display_box(display)
    if box is None:
        return 0.0
    if (display.get("screen") or {}).get("box"):
        return iou(sign_box, box)
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return IOU_MIN if sign_box[0] <= cx <= sign_box[2] and sign_box[1] <= cy <= sign_box[3] else 0.0


def to_photo_frame(data, size):
    """The app reports boxes on its working copy (longest side at most 1920 px); scale them back."""
    sx, sy = size[0] / data["width"], size[1] / data["height"]
    for display in data["results"]:
        parts = [display.get("screen")] + list((display.get("fields") or {}).values())
        for part in parts:
            if part and part.get("box"):
                x1, y1, x2, y2 = part["box"]
                part["box"] = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
    return data["results"]


def pair(gold_signs, app_displays):
    """One-to-one pairing by panel IoU, highest first."""
    candidates = sorted(((overlap(g["panel"]["box"], a), gi, ai)
                         for gi, g in enumerate(gold_signs) for ai, a in enumerate(app_displays)), reverse=True)
    used_g, used_a, pairs = set(), set(), {}
    for score, gi, ai in candidates:
        if score < IOU_MIN or gi in used_g or ai in used_a:
            continue
        used_g.add(gi), used_a.add(ai)
        pairs[gi] = (ai, score)
    return pairs, [a for i, a in enumerate(app_displays) if i not in used_a]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=Path, required=True, help="folder with the v4 test photos")
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--backend", default="paddleocr")
    parser.add_argument("--displays", type=Path, default=ROOT / "evaluation/reference_matching/displays.jsonl")
    parser.add_argument("--key", type=Path, default=ROOT / "evaluation/reference_matching/answer_key.csv")
    parser.add_argument("--reference", type=Path, default=ROOT / "data/reference/bus_information.cleaned.csv")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args(argv)

    reference = Reference(args.reference)
    key, _ = load_key(args.key, reference)
    signs = defaultdict(list)
    for display in read_displays(args.displays):
        if display["split"] == "test":
            signs[display["image"]].append(display)
    photos = sorted(p for p in args.images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    with urllib.request.urlopen(f"{args.server}/api/health") as response:
        health = json.load(response)

    m, rows, extras, hashes = Counter(), [], [], {}
    started = time.perf_counter()
    for photo in photos:
        data = analyse(args.server, photo, args.backend)
        with Image.open(photo) as image:
            size = ImageOps.exif_transpose(image).size
        app = to_photo_frame(data, size)
        gold_signs = signs.get(photo.name, [])
        m["photos"] += 1
        m["photos_without_sign"] += not gold_signs
        pairs, unpaired = pair(gold_signs, app)
        hashes[photo.name] = hashlib.sha256(photo.read_bytes()).hexdigest()
        for display in unpaired:  # app displays not paired with a labelled sign
            service = display.get("match", {}).get("service")
            box = display_box(display)
            near = max((iou(g["panel"]["box"], box), g) for g in gold_signs) if gold_signs and box else (0.0, None)
            near_label = ((near[1] or {}).get("fields", {}).get("number") or {}).get("label_text")
            extras.append({"image": photo.name, "service": service, "box": box,
                           "on_photo_without_sign": not gold_signs, "best_sign_iou": round(near[0], 3),
                           "best_sign_number_label": near_label})
            m["extra_displays"] += 1
            m["extra_services_announced"] += bool(service)
            m["false_announcements_on_photos_without_sign"] += bool(service) and not gold_signs
        for gi, sign in enumerate(gold_signs):
            g_number, g_dest = gold(sign, key, reference)
            ai, overlap = pairs.get(gi, (None, 0.0))
            match = app[ai].get("match", {}) if ai is not None else {}
            out_service, out_dest = match.get("service"), match.get("destination")
            m["signs"] += 1
            m["signs_found"] += ai is not None
            m["signs_found_field_only"] += ai is not None and not (app[ai].get("screen") or {}).get("box")
            row = {"image": photo.name, "sign": sign["display_key"].rsplit(":", 1)[-1], "found": ai is not None,
                   "panel_iou": round(overlap, 3), "gold_service": g_number or "", "shown_service": out_service or "",
                   "gold_destination": g_dest or "", "shown_destination": out_dest or "", "service_result": "",
                   "destination_result": ""}
            if g_number:
                m["svc_gold"] += 1
                in_ref = reference.has_service(g_number)
                if not in_ref:
                    m["svc_not_in_reference"] += 1
                    result = "withheld (correct: not in table)" if not out_service else "wrong"
                elif out_service and normalise_service(out_service) == g_number:
                    result = "correct"
                elif out_service:
                    result = "wrong"
                else:
                    result = "withheld" if ai is not None else "sign not found"
                m["svc_" + ("not_in_table_" if not in_ref else "") + result.split(" (")[0].replace(" ", "_")] += 1
                row["service_result"] = result
            elif out_service:
                m["svc_shown_without_gold"] += 1
            if g_dest:
                m["dest_gold"] += 1
                if out_dest and same_place(out_dest, g_dest, reference):
                    result = "correct"
                elif out_dest:
                    result = "wrong"
                else:
                    result = "withheld" if ai is not None else "sign not found"
                m["dest_" + result.replace(" ", "_")] += 1
                row["destination_result"] = result
            rows.append(row)

    report = {
        "photos": f"{args.images.name} ({len(photos)} photos)", "photo_sha256": hashes, "server": args.server, "backend": args.backend,
        "detector_runtime": health.get("detector_runtime"), "panel_iou_min": IOU_MIN,
        "seconds": round(time.perf_counter() - started, 1), "counts": dict(sorted(m.items())),
        "extra_displays": [dict(e, box=[round(v, 1) for v in e["box"]] if e["box"] else None) for e in extras],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.output / "per_sign.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report["counts"], indent=2))


if __name__ == "__main__":
    main()
