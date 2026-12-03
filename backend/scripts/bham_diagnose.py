"""Diagnose Fitted's hand measurement against BHaM landmarks on the development split.

For each photo: does our outline cover BHaM's landmarks, how far are our fingertip and wrist from
theirs, and what are the errors on length / breadth / wrist width. Saves overlays of the worst cases.
Run: .venv/bin/python scripts/bham_diagnose.py [--n 60]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bham_benchmark as B  # noqa: E402

from app.photo import MARGIN, PPM  # noqa: E402


def gt_points(pid, pts_rows) -> np.ndarray:
    r = pts_rows[pid]
    return np.array([[float(r[f"X{k}"]), float(r[f"Y{k}"])] for k in range(1, 50)])


def to_mm(p_px, px_per_cm):
    s = PPM / (px_per_cm / 10.0)
    return p_px * s / PPM - MARGIN  # same frame as width_profile


def main():
    import csv

    import h5py

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--save", type=int, default=8)
    args = ap.parse_args()
    f = h5py.File(B.DATA / "PopulationDataset.hdf5", "r")
    meas, demo = B.load_tables()
    pts_rows = {r["PublishID"]: r for r in csv.DictReader(open(B.DATA / "HandImagePoints.csv", encoding="utf-8-sig"))}
    dev, _ = B.split_ids(sorted(f["HandImages"].keys()), meas, demo)
    rows = []
    for pid in dev[: args.n]:
        try:
            gp = gt_points(pid, pts_rows)
        except (ValueError, KeyError):
            continue  # some photos have no landmarks
        rgb = np.asarray(f["HandImages"][pid][()])
        ppc = B.fnum(meas[pid]["PixelPerCM"])
        g = to_mm(gp, ppc)
        tip, wrist_mid = g[21], (g[2] + g[40]) / 2
        r = {"id": pid, "sex": demo[pid]["Sex"]}
        try:
            m = B.measure(rgb, ppc)
            p, mask = m["profile"], m["mask"]
            # coverage: share of landmarks inside the outline (dilated 3 mm)
            dil = cv2.dilate(mask.astype(np.uint8), np.ones((int(6 * PPM) + 1,) * 2, np.uint8)) > 0
            px = np.round((g + MARGIN) * PPM).astype(int)
            inb = (px[:, 0] >= 0) & (px[:, 0] < mask.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < mask.shape[0])
            r["coverage"] = float(dil[px[inb, 1], px[inb, 0]].mean()) if inb.any() else 0.0
            r["tip_err"] = float(np.linalg.norm(p.origin - tip))
            s_true = float((wrist_mid - p.origin) @ p.axis)
            r["wrist_s_err"] = m["hand_length"] - s_true
            r["axis_angle"] = float(np.degrees(np.arccos(np.clip(abs((wrist_mid - tip) @ p.axis) / np.linalg.norm(wrist_mid - tip), -1, 1))))
            gl = np.linalg.norm(tip - wrist_mid)
            gb = np.linalg.norm(g[3] - g[32])
            gw = np.linalg.norm(g[2] - g[40])
            r.update(len_err=m["hand_length"] - gl, br_err=m["hand_breadth"] - gb, wr_err=m["wrist_width"] - gw, ok=True)
            r["_m"] = m
            r["_g"] = g
        except Exception as e:  # noqa: BLE001
            r.update(ok=False, err=str(e)[:80])
        rows.append(r)
    ok = [r for r in rows if r["ok"]]
    print(f"dev photos {len(rows)}, measured {len(ok)}, failed {len(rows) - len(ok)}")
    for k in ("coverage", "tip_err", "wrist_s_err", "axis_angle", "len_err", "br_err", "wr_err"):
        v = np.array([r[k] for r in ok])
        print(f"  {k:12s} median {np.median(v):7.2f}  mean |x| {np.mean(np.abs(v)):7.2f}  p90 |x| {np.percentile(np.abs(v), 90):7.2f}")
    fails = [r for r in rows if not r["ok"]]
    from collections import Counter

    print("failures:", Counter(r["err"] for r in fails).most_common(4))
    worst = sorted(ok, key=lambda r: -abs(r["len_err"]) - abs(r["br_err"]))[: args.save]
    tiles = []
    for r in worst:
        m, g = r["_m"], r["_g"]
        ov = B.photo.overlay(B._Rect(m["img"]), m["mask"], m["profile"], f"{r['id']} len {r['len_err']:+.0f} br {r['br_err']:+.0f}", m["hand_length"])
        im = cv2.imdecode(np.frombuffer(ov, np.uint8), cv2.IMREAD_COLOR)
        for k, col in ((21, (0, 0, 255)), (2, (255, 0, 255)), (40, (255, 0, 255)), (3, (0, 200, 255)), (32, (0, 200, 255))):
            q = tuple(np.round((g[k] + MARGIN) * PPM).astype(int))
            cv2.circle(im, q, 7, col, -1)
        tiles.append(cv2.resize(im, (int(im.shape[1] * 360 / im.shape[0]), 360)))
    for r in fails[:4]:
        rgb = np.asarray(f["HandImages"][r["id"]][()])
        im = cv2.cvtColor(cv2.resize(rgb, None, fx=360 / rgb.shape[0], fy=360 / rgb.shape[0]), cv2.COLOR_RGB2BGR)
        cv2.putText(im, f"{r['id']} FAIL", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        tiles.append(im)
    if tiles:
        tiles = [cv2.resize(t, (480, 360)) for t in tiles]
        while len(tiles) % 4:
            tiles.append(np.full_like(tiles[0], 255))
        grid = np.vstack([np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)])
        out = B.OUT / "bham_worst_cases.jpg"
        cv2.imwrite(str(out), grid)
        print("saved", out)


if __name__ == "__main__":
    main()
