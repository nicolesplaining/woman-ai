"""Real-photo benchmark of Fitted's hand measurement on BHaM (CC BY 4.0).

BHaM (Biomechanics Hand Modeling dataset, Scientific Data 2026): photos of 518 consenting adults'
hands flat on a blue background with a ruler, plus a pixels-per-cm scale and landmark-based
measurements for every photo. We measure hand length, hand breadth and wrist width with Fitted's
photo code (the same segmentation, width profile and wrist finding used for the sound-hand photo),
using BHaM's ruler scale in place of our marker sheet, and compare with BHaM's measurements.

Data: download from Kaggle (maximilliantdiaz/bham-biomechanics-hand-modeling-dataset) into
backend/data/external/bham/: PopulationDataset.hdf5, HandImageMeasurements.csv, Demographics.csv.

Run: .venv/bin/python scripts/bham_benchmark.py [--limit N] [--claude N]
Writes benchmark/bham_results.json and benchmark/bham_per_photo.csv.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import photo  # noqa: E402
from app.photo import MARGIN, PPM, PhotoError, refine_wrist, smooth_profile, width_profile  # noqa: E402

BACKEND = Path(__file__).resolve().parent.parent
DATA = BACKEND / "data" / "external" / "bham"
OUT = BACKEND / "benchmark"


class _Rect:
    """Minimal stand-in for photo.Rectified: an image already at PPM px/mm."""

    def __init__(self, image):
        self.image = image

    def to_px(self, xy_mm):
        return (np.asarray(xy_mm) + MARGIN) * PPM


def to_measure_space(rgb: np.ndarray, px_per_cm: float) -> np.ndarray:
    s = PPM / (px_per_cm / 10.0)
    return cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def segment_skin(img: np.ndarray) -> np.ndarray:
    """Background-agnostic hand segmentation: skin color in YCrCb seeds GrabCut; strongly blue,
    green or gray pixels are background. (Fitted's own segmenter assumes white paper.)"""
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb).astype(np.int16)
    Y, Cr, Cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    skin = (Cr >= 136) & (Cr <= 180) & (Cb >= 80) & (Cb <= 130) & (Y > 40)
    bg = (Cb > 135) | (Cr < 128) | ((np.abs(Cr - 128) < 6) & (np.abs(Cb - 128) < 6))
    k = np.ones((5, 5), np.uint8)
    sure_fg = cv2.erode(skin.astype(np.uint8), k, iterations=3) > 0
    mask = np.full(img.shape[:2], cv2.GC_PR_BGD, np.uint8)
    mask[skin] = cv2.GC_PR_FGD
    mask[bg] = cv2.GC_BGD
    mask[sure_fg] = cv2.GC_FGD
    if sure_fg.sum() < 500:
        raise PhotoError("no skin found", "")
    cv2.setRNGSeed(12345)
    bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), mask, None, bgd, fgd, 3, cv2.GC_INIT_WITH_MASK)
    fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * PPM),) * 2))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        raise PhotoError("no hand found", "")
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    fg = (lab == big).astype(np.uint8)
    inv = 1 - fg
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inv)
    for i in range(1, n2):
        x, y, w, h, _a = st2[i]
        if x > 0 and y > 0 and x + w < fg.shape[1] and y + h < fg.shape[0]:
            fg[lab2 == i] = 1
    return fg.astype(bool)


def _end_touches_border(mask: np.ndarray, p, valid: np.ndarray) -> bool:
    """True if the arm leaves the trusted region at this end (so it's the forearm end, not the fingertips)."""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1) / PPM - MARGIN
    s = (pts - p.origin) @ p.axis
    near = s < 8.0
    return bool((~valid[ys[near], xs[near]]).any())


def sheet_region(img: np.ndarray) -> np.ndarray:
    """The blue background sheet (convex hull of the biggest blue area), where measurement is trusted."""
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb).astype(np.int16)
    blue = ((ycc[..., 2] - ycc[..., 1]) > 12).astype(np.uint8)
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(blue)
    if n <= 1:
        return np.ones(img.shape[:2], bool)
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero((lab == big).astype(np.uint8))
    hull = cv2.convexHull(pts)
    region = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(region, hull, 1)
    return region.astype(bool)


def measure(rgb: np.ndarray, px_per_cm: float, wrist_estimate=None, knuckle_estimate=None) -> dict:
    img = to_measure_space(rgb, px_per_cm)
    b = int(3 * PPM)
    sheet = sheet_region(img)
    valid = cv2.erode(sheet.astype(np.uint8), np.ones((2 * b + 1, 2 * b + 1), np.uint8)) > 0
    mask = segment_skin(img) & sheet
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n > 1:
        mask = lab == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    # the fingertips are the end of the hand that stays inside the photo
    best = None
    for end in ("top", "bottom"):
        p = width_profile(mask, end, valid=valid)
        if not _end_touches_border(mask, p, valid):
            best = p
            break
    if best is None:
        raise PhotoError("fingertips not inside the photo", "")
    p = best
    wrist_s, how = refine_wrist(p, wrist_estimate)
    L = wrist_s
    k_s = knuckle_estimate if knuckle_estimate is not None and 0.30 * L <= wrist_s - knuckle_estimate <= 0.68 * L else wrist_s - 0.59 * L
    spr = smooth_profile(p)
    win = (np.abs(p.s - k_s) <= 12) & p.valid
    breadth = float(spr[win].max()) if win.any() else float(np.interp(k_s, p.s, spr))
    wrist_w = float(np.interp(wrist_s, p.s, spr))
    return {"hand_length": L, "hand_breadth": breadth, "wrist_width": wrist_w, "wrist_method": how, "profile": p, "mask": mask, "img": img}


def stats(err: np.ndarray) -> dict:
    err = err[~np.isnan(err)]
    if not len(err):
        return {}
    return {
        "n": int(len(err)),
        "mae_mm": round(float(np.abs(err).mean()), 2),
        "bias_mm": round(float(err.mean()), 2),
        "p90_abs_mm": round(float(np.percentile(np.abs(err), 90)), 2),
        "within_2mm_pct": round(float((np.abs(err) <= 2).mean() * 100), 1),
        "within_5mm_pct": round(float((np.abs(err) <= 5).mean() * 100), 1),
    }


def claude_landmarks(m: dict) -> tuple[float | None, float | None]:
    """Ask Claude for the wrist and knuckle positions the way the live app does."""
    from app import ai

    ov = photo.overlay(_Rect(m["img"]), m["mask"], m["profile"], "Photo sound", m["hand_length"])
    r = ai.inspect_photos([("sound", photo_desc(), ov)], {"note": "Research photo on a blue background with a ruler instead of the marker sheet."})
    p = next((x for x in r.get("photos", []) if x.get("photo") == "sound"), (r.get("photos") or [{}])[0])
    w, k = p.get("wrist_tick_mm", -1), p.get("knuckle_tick_mm", -1)
    return (float(w) if w is not None and w >= 0 else None, float(k) if k is not None and k >= 0 else None)


def photo_desc() -> str:
    return "sound (other) hand from above: flat, palm down"


def split_ids(ids, meas, demo, dev_frac: float = 0.3):
    """Fixed development / test split by subject, stratified by sex. Tune on dev, report on test."""
    import hashlib

    ids = [i for i in ids if i in meas and i in demo]
    key = lambda i: hashlib.sha1(i.encode()).hexdigest()  # noqa: E731
    dev, test = [], []
    for sex in sorted({demo[i]["Sex"] for i in ids}):
        group = sorted((i for i in ids if demo[i]["Sex"] == sex), key=key)
        k = int(round(dev_frac * len(group)))
        dev += group[:k]
        test += group[k:]
    return sorted(dev), sorted(test)


def load_tables():
    def rows(name):
        return {r["PublishID"]: r for r in csv.DictReader(open(DATA / name, encoding="utf-8-sig"))}

    return rows("HandImageMeasurements.csv"), rows("Demographics.csv")


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos")
    ap.add_argument("--claude", type=int, default=0, help="also run N photos (half women) with Claude reading the landmarks")
    ap.add_argument("--explore", action="store_true")
    ap.add_argument("--split", choices=["test", "dev", "all"], default="test")
    args = ap.parse_args()
    import h5py

    f = h5py.File(DATA / "PopulationDataset.hdf5", "r")
    if args.explore:
        def show(name, obj):
            if name.count("/") <= 2:
                print(name, getattr(obj, "shape", ""), getattr(obj, "dtype", ""), dict(obj.attrs) if len(obj.attrs) < 6 else "")
        f.visititems(show)
        return
    meas, demo = load_tables()
    images = image_index(f)
    dev_ids, test_ids = split_ids(sorted(images), meas, demo)
    ids = {"dev": dev_ids, "test": test_ids, "all": sorted(dev_ids + test_ids)}[args.split]
    if args.limit:
        ids = ids[: args.limit]
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    women = [i for i in ids if demo[i]["Sex"] == "Female"]
    men = [i for i in ids if demo[i]["Sex"] == "Male"]
    claude_ids = set(rng.permutation(women)[: args.claude // 2]) | set(rng.permutation(men)[: args.claude - args.claude // 2]) if args.claude else set()

    per = []
    t0 = time.time()
    for n, pid in enumerate(ids, 1):
        row = {"id": pid, "sex": demo[pid]["Sex"], "age": demo[pid]["Age"]}
        gt = {
            "hand_length": fnum(meas[pid]["Hand_Length_Digital_58_cm"]) * 10,
            "hand_breadth": fnum(meas[pid]["Hand_Width_Digital_62_cm"]) * 10,
            "wrist_width": fnum(meas[pid]["Wrist_Width_64_cm"]) * 10,
            "tape_length": fnum(demo[pid]["Hand_Length_cm"]) * 10,
            "tape_width": fnum(demo[pid]["Hand_Width_cm"]) * 10,
        }
        row.update({f"gt_{k}": v for k, v in gt.items()})
        try:
            rgb = read_image(images[pid])
            m = measure(rgb, fnum(meas[pid]["PixelPerCM"]))
            row.update({k: m[k] for k in ("hand_length", "hand_breadth", "wrist_width", "wrist_method")})
            if pid in claude_ids:
                try:
                    w, k = claude_landmarks(m)
                    mc = measure(rgb, fnum(meas[pid]["PixelPerCM"]), w, k)
                    row.update({f"claude_{k2}": mc[k2] for k2 in ("hand_length", "hand_breadth", "wrist_width")})
                except Exception as e:  # noqa: BLE001
                    row["claude_error"] = str(e)[:120]
            row["ok"] = True
        except Exception as e:  # noqa: BLE001
            row["ok"] = False
            row["error"] = str(e)[:120]
        per.append(row)
        if n % 25 == 0:
            print(f"{n}/{len(ids)} photos, {time.time() - t0:.0f}s", flush=True)

    def errs(rows, ours, ref):
        return np.array([r.get(ours, np.nan) - r.get(ref, np.nan) for r in rows], float)

    out = {
        "dataset": "BHaM population dataset (CC BY 4.0), Kaggle maximilliantdiaz/bham-biomechanics-hand-modeling-dataset",
        "reference": "BHaM landmark measurements on the same photos (Hand_Length_Digital, Hand_Width_Digital, Wrist_Width), ruler scale",
        "n_photos": len(per),
        "failures": sum(not r["ok"] for r in per),
        "failure_examples": [r.get("error") for r in per if not r["ok"]][:5],
    }
    ok = [r for r in per if r["ok"]]
    for label, sel in (("all", ok), ("women", [r for r in ok if r["sex"] == "Female"]), ("men", [r for r in ok if r["sex"] == "Male"])):
        out[label] = {
            "n": len(sel),
            "hand_length": stats(errs(sel, "hand_length", "gt_hand_length")),
            "hand_breadth": stats(errs(sel, "hand_breadth", "gt_hand_breadth")),
            "wrist_width": stats(errs(sel, "wrist_width", "gt_wrist_width")),
            "vs_tape_length": stats(errs(sel, "hand_length", "gt_tape_length")),
            "vs_tape_width": stats(errs(sel, "hand_breadth", "gt_tape_width")),
            "bham_photo_vs_tape_length": stats(errs(sel, "gt_hand_length", "gt_tape_length")),
        }
    cl = [r for r in ok if "claude_hand_length" in r]
    if cl:
        out["claude_subset"] = {
            "n": len(cl),
            "auto": {k: stats(errs(cl, k, f"gt_{k}")) for k in ("hand_length", "hand_breadth", "wrist_width")},
            "with_claude": {k: stats(errs(cl, f"claude_{k}", f"gt_{k}")) for k in ("hand_length", "hand_breadth", "wrist_width")},
        }
    (OUT / "bham_results.json").write_text(json.dumps(out, indent=1))
    keys = sorted({k for r in per for k in r})
    with open(OUT / "bham_per_photo.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in per:
            w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    print(json.dumps(out, indent=1))


def image_index(f) -> dict:
    """HandImages/<PublishID> -> (H, W, 3) uint8 photo."""
    return {k: f["HandImages"][k] for k in f["HandImages"].keys()}


def read_image(ds) -> np.ndarray:
    return np.asarray(ds[()])


if __name__ == "__main__":
    main()
