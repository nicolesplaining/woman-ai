"""Can Claude measure hands? Compare, on BHaM development photos:
  (1) Claude's direct estimate of the measurements,
  (2) Claude's landmark positions as given,
  (3) Claude's landmarks snapped to the hand outline,
against BHaM's own landmark-based measurements. Also reports landmark position errors in mm.

Run: .venv/bin/python scripts/bham_claude_landmarks.py --n 30
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bham_benchmark as B  # noqa: E402

from app import ai  # noqa: E402
from app.design import _font  # noqa: E402
from app.photo import PPM  # noqa: E402

LANDMARKS = {
    "middle_fingertip": 21,  # BHaM point 22
    "wrist_crease_end_a": 2,  # point 3
    "wrist_crease_end_b": 40,  # point 41
    "knuckle_edge_index_side": 3,  # point 4
    "knuckle_edge_little_side": 32,  # point 33
}

PT = {"type": "object", "properties": {"x_mm": {"type": "number"}, "y_mm": {"type": "number"}}, "required": ["x_mm", "y_mm"], "additionalProperties": False}
SCHEMA = {
    "type": "object",
    "properties": {
        "middle_fingertip": PT,
        "wrist_crease_end_a": PT,
        "wrist_crease_end_b": PT,
        "knuckle_edge_index_side": PT,
        "knuckle_edge_little_side": PT,
        "direct_hand_length_mm": {"type": "number"},
        "direct_hand_breadth_mm": {"type": "number"},
        "direct_wrist_width_mm": {"type": "number"},
    },
    "required": [
        "middle_fingertip", "wrist_crease_end_a", "wrist_crease_end_b", "knuckle_edge_index_side",
        "knuckle_edge_little_side", "direct_hand_length_mm", "direct_hand_breadth_mm", "direct_wrist_width_mm",
    ],
    "additionalProperties": False,
}

PROMPT = (
    "This is a photo of an adult's hand lying flat, scaled so the grid lines are exactly 10 mm apart "
    "(labels are millimeters from the top-left corner; x to the right, y down).\n"
    "Give the position, in grid millimeters, of these anatomical landmarks, as precisely as you can:\n"
    "- middle_fingertip: the tip of the middle finger (furthest point).\n"
    "- wrist_crease_end_a / wrist_crease_end_b: the two ends of the distal wrist crease, on the two side edges of the wrist "
    "(where the crease line meets the outline of the arm).\n"
    "- knuckle_edge_index_side: the outer edge of the hand at the index finger's knuckle (MCP joint), not the thumb.\n"
    "- knuckle_edge_little_side: the outer edge of the hand at the little finger's knuckle (MCP joint).\n"
    "Then also give your direct estimates in mm of: hand length (wrist crease midpoint to middle fingertip), hand breadth "
    "(between the two knuckle edges), and wrist width (between the two crease ends)."
)


def grid_image(img: np.ndarray) -> bytes:
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil, "RGBA")
    h, w = img.shape[:2]
    f = _font(13)
    step = 10 * PPM
    for i, x in enumerate(np.arange(0, w, step)):
        major = i % 5 == 0
        d.line([(x, 0), (x, h)], fill=(255, 255, 255, 150 if major else 70), width=1)
        if major:
            d.text((x + 2, 2), str(i * 10), fill=(255, 255, 255, 255), font=f, stroke_width=2, stroke_fill=(0, 0, 0, 255))
    for j, y in enumerate(np.arange(0, h, step)):
        major = j % 5 == 0
        d.line([(0, y), (w, y)], fill=(255, 255, 255, 150 if major else 70), width=1)
        if major:
            d.text((2, y + 2), str(j * 10), fill=(255, 255, 255, 255), font=f, stroke_width=2, stroke_fill=(0, 0, 0, 255))
    buf = io.BytesIO()
    pil.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def snap(pt_px: np.ndarray, edge: np.ndarray, max_px: float) -> np.ndarray:
    """Move a point to the nearest outline pixel if it's within max_px."""
    d = np.linalg.norm(edge - pt_px, axis=1)
    i = int(np.argmin(d))
    return edge[i].astype(float) if d[i] <= max_px else pt_px


def run_one(pid, f, meas, pts_rows):
    rgb = np.asarray(f["HandImages"][pid][()])
    ppc = B.fnum(meas[pid]["PixelPerCM"])
    img = B.to_measure_space(rgb, ppc)
    s = PPM / (ppc / 10.0)
    r = pts_rows[pid]
    gt_px = np.array([[float(r[f"X{k}"]), float(r[f"Y{k}"])] for k in range(1, 50)]) * s  # measure-space pixels
    gt = {name: gt_px[i] / PPM for name, i in LANDMARKS.items()}  # mm
    mask = B.segment_skin(img) & B.sheet_region(img)
    edge = np.argwhere(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0)[:, ::-1]
    t0 = time.time()
    cache = B.OUT / "claude_cache" / f"{pid}.json"
    if cache.exists():
        out = json.loads(cache.read_text())
    else:
        data = base64.standard_b64encode(grid_image(img)).decode()
        out = ai._call(
            "You locate anatomical landmarks on hand photos precisely.",
            [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}, {"type": "text", "text": PROMPT}],
            SCHEMA,
            effort="medium",
            max_tokens=8000,
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(out))
    secs = time.time() - t0
    cl = {k: np.array([out[k]["x_mm"], out[k]["y_mm"]]) for k in LANDMARKS}
    # the two crease ends are interchangeable; so are the knuckle edges if Claude swapped sides
    def match(a, b, ga, gb):
        return (a, b) if np.linalg.norm(a - ga) + np.linalg.norm(b - gb) <= np.linalg.norm(a - gb) + np.linalg.norm(b - ga) else (b, a)

    cl["wrist_crease_end_a"], cl["wrist_crease_end_b"] = match(cl["wrist_crease_end_a"], cl["wrist_crease_end_b"], gt["wrist_crease_end_a"], gt["wrist_crease_end_b"])
    cl["knuckle_edge_index_side"], cl["knuckle_edge_little_side"] = match(cl["knuckle_edge_index_side"], cl["knuckle_edge_little_side"], gt["knuckle_edge_index_side"], gt["knuckle_edge_little_side"])
    snapped = {k: snap(v * PPM, edge, 8 * PPM) / PPM for k, v in cl.items()}

    def dims(p):
        mid = (p["wrist_crease_end_a"] + p["wrist_crease_end_b"]) / 2
        return {
            "hand_length": float(np.linalg.norm(p["middle_fingertip"] - mid)),
            "hand_breadth": float(np.linalg.norm(p["knuckle_edge_index_side"] - p["knuckle_edge_little_side"])),
            "wrist_width": float(np.linalg.norm(p["wrist_crease_end_a"] - p["wrist_crease_end_b"])),
        }

    g = dims(gt)
    res = {"id": pid, "secs": secs, "_claude": {k: v.tolist() for k, v in cl.items()}, "_gt": {k: v.tolist() for k, v in gt.items()}, "_gt_dims": g}
    res["landmark_err_mm"] = {k: float(np.linalg.norm(cl[k] - gt[k])) for k in LANDMARKS}
    res["landmark_err_snapped_mm"] = {k: float(np.linalg.norm(snapped[k] - gt[k])) for k in LANDMARKS}
    for label, d in (("landmarks", dims(cl)), ("snapped", dims(snapped)), ("direct", {"hand_length": out["direct_hand_length_mm"], "hand_breadth": out["direct_hand_breadth_mm"], "wrist_width": out["direct_wrist_width_mm"]})):
        res[label] = {k: d[k] - g[k] for k in g}
    return res


def main():
    import h5py

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    f = h5py.File(B.DATA / "PopulationDataset.hdf5", "r")
    meas, demo = B.load_tables()
    pts_rows = {r["PublishID"]: r for r in csv.DictReader(open(B.DATA / "HandImagePoints.csv", encoding="utf-8-sig"))}
    dev, _ = B.split_ids(sorted(f["HandImages"].keys()), meas, demo)
    dev = [i for i in dev if i in pts_rows and pts_rows[i]["X1"] not in ("", None)]
    rng = np.random.default_rng(1)
    ids = list(rng.permutation(dev)[: args.n])
    # read images serially (h5py), call Claude in parallel
    results = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = []
        for pid in ids:
            futs.append(ex.submit(lambda p=pid: run_one(p, f, meas, pts_rows)))
        for fu in futs:
            try:
                results.append(fu.result())
            except Exception as e:  # noqa: BLE001
                print("error:", str(e)[:120])
    print(f"photos {len(results)} of {len(ids)}; mean Claude time {np.mean([r['secs'] for r in results]):.1f}s")
    print("landmark position error (mm), median / mean:")
    for k in LANDMARKS:
        a = np.array([r["landmark_err_mm"][k] for r in results])
        b = np.array([r["landmark_err_snapped_mm"][k] for r in results])
        print(f"  {k:26s} raw {np.median(a):5.1f} / {a.mean():5.1f}   snapped {np.median(b):5.1f} / {b.mean():5.1f}")
    print("measurement error (mm): MAE | bias | within 5 mm")
    for label in ("direct", "landmarks", "snapped"):
        for k in ("hand_length", "hand_breadth", "wrist_width"):
            e = np.array([r[label][k] for r in results])
            print(f"  {label:9s} {k:12s} {np.abs(e).mean():5.1f} | {e.mean():+5.1f} | {(np.abs(e) <= 5).mean() * 100:4.0f}%")
    (B.OUT / "bham_claude_landmarks_dev.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
