"""Evaluate landmark refinements on the BHaM development split using cached Claude answers
(no API calls). Prints errors for Claude's raw landmarks vs the refined measurement, and the
leave-one-out bias-corrected error (an honest estimate of what calibration buys).

Run: .venv/bin/python scripts/bham_refine.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bham_benchmark as B  # noqa: E402

from app import hand_measure  # noqa: E402
from app.photo import PPM  # noqa: E402

DIMS = ("hand_length", "hand_breadth", "wrist_width")


def gt_dims(pid, pts_rows, ppc):
    r = pts_rows[pid]
    g = np.array([[float(r[f"X{k}"]), float(r[f"Y{k}"])] for k in range(1, 50)]) * (PPM / (ppc / 10.0)) / PPM
    mid = (g[2] + g[40]) / 2
    return {"hand_length": float(np.linalg.norm(g[21] - mid)), "hand_breadth": float(np.linalg.norm(g[3] - g[32])), "wrist_width": float(np.linalg.norm(g[2] - g[40]))}


def claude_raw(out):
    p = {k: np.array([v["x_mm"], v["y_mm"]]) for k, v in out.items() if isinstance(v, dict)}
    mid = (p["wrist_crease_end_a"] + p["wrist_crease_end_b"]) / 2
    return {
        "hand_length": float(np.linalg.norm(p["middle_fingertip"] - mid)),
        "hand_breadth": float(np.linalg.norm(p["knuckle_edge_index_side"] - p["knuckle_edge_little_side"])),
        "wrist_width": float(np.linalg.norm(p["wrist_crease_end_a"] - p["wrist_crease_end_b"])),
    }


def report(name, errs):
    for k in DIMS:
        e = np.array([x[k] for x in errs])
        loo = e - (e.sum() - e) / (len(e) - 1)  # leave-one-out bias correction
        print(f"  {name:10s} {k:12s} MAE {np.abs(e).mean():4.1f}  bias {e.mean():+4.1f}  within 3 mm {(np.abs(e) <= 3).mean() * 100:3.0f}%  |  bias-corrected (LOO) MAE {np.abs(loo).mean():4.1f}, within 3 mm {(np.abs(loo) <= 3).mean() * 100:3.0f}%")


def main():
    import h5py

    f = h5py.File(B.DATA / "PopulationDataset.hdf5", "r")
    meas, demo = B.load_tables()
    pts_rows = {r["PublishID"]: r for r in csv.DictReader(open(B.DATA / "HandImagePoints.csv", encoding="utf-8-sig"))}
    cache = sorted((B.OUT / "claude_cache").glob("*.json"))
    raw_e, ref_e, by_sex = [], [], {}
    for c in cache:
        pid = c.stem
        out = json.loads(c.read_text())
        ppc = B.fnum(meas[pid]["PixelPerCM"])
        g = gt_dims(pid, pts_rows, ppc)
        img = B.to_measure_space(np.asarray(f["HandImages"][pid][()]), ppc)
        mask = B.segment_skin(img) & B.sheet_region(img)
        lm = {k: [v["x_mm"], v["y_mm"]] for k, v in out.items() if isinstance(v, dict)}
        r = hand_measure.refine(mask, lm)
        cr = claude_raw(out)
        raw_e.append({k: cr[k] - g[k] for k in DIMS})
        ref_e.append({k: r[k] - g[k] for k in DIMS})
        by_sex.setdefault(demo[pid]["Sex"], []).append(ref_e[-1])
    print(f"development photos: {len(cache)}")
    report("claude", raw_e)
    report("refined", ref_e)
    for sex, e in by_sex.items():
        report(f"ref {sex[:5]}", e)
    bias = {k: float(np.mean([x[k] for x in ref_e])) for k in DIMS}
    print("calibration (mean dev error to subtract):", {k: round(v, 2) for k, v in bias.items()})
    (B.OUT / "bham_calibration.json").write_text(json.dumps({"n_dev": len(cache), "subtract_mm": bias}, indent=1))


if __name__ == "__main__":
    main()
