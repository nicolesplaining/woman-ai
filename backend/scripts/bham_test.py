"""Final held-out benchmark on BHaM test photos (never used for tuning).

Method under test: app/hand_measure.py (Claude landmarks x3, median, snapped to the outline,
calibrated on the dev split). Reference: BHaM landmark measurements on the same photos.
Also reports Fitted's old automatic rule and BHaM's own photo-vs-tape disagreement for context.

Run: .venv/bin/python scripts/bham_test.py --n 100
Writes benchmark/bham_test_results.json and benchmark/bham_test_per_photo.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bham_benchmark as B  # noqa: E402
from bham_refine import gt_dims  # noqa: E402

from app import hand_measure  # noqa: E402

DIMS = ("hand_length", "hand_breadth", "wrist_width")
CACHE = B.OUT / "claude_cache_test"


def summarize(errs: np.ndarray) -> dict:
    e = errs[~np.isnan(errs)]
    if not len(e):
        return {"n": 0}
    return {
        "n": int(len(e)),
        "mae_mm": round(float(np.abs(e).mean()), 2),
        "bias_mm": round(float(e.mean()), 2),
        "p90_abs_mm": round(float(np.percentile(np.abs(e), 90)), 2),
        "within_2mm_pct": round(float((np.abs(e) <= 2).mean() * 100), 1),
        "within_3mm_pct": round(float((np.abs(e) <= 3).mean() * 100), 1),
        "within_5mm_pct": round(float((np.abs(e) <= 5).mean() * 100), 1),
    }


def main():
    import h5py

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    f = h5py.File(B.DATA / "PopulationDataset.hdf5", "r")
    meas, demo = B.load_tables()
    pts_rows = {r["PublishID"]: r for r in csv.DictReader(open(B.DATA / "HandImagePoints.csv", encoding="utf-8-sig"))}
    _, test = B.split_ids(sorted(f["HandImages"].keys()), meas, demo)
    test = [i for i in test if i in pts_rows and pts_rows[i]["X1"] not in ("", None)]
    key = lambda i: hashlib.sha1(("test" + i).encode()).hexdigest()  # noqa: E731
    women = sorted((i for i in test if demo[i]["Sex"] == "Female"), key=key)[: args.n // 2]
    men = sorted((i for i in test if demo[i]["Sex"] == "Male"), key=key)[: args.n - args.n // 2]
    ids = sorted(women + men)
    CACHE.mkdir(parents=True, exist_ok=True)

    # read photos serially (h5py), then call Claude in parallel
    prepared = {}
    for pid in ids:
        ppc = B.fnum(meas[pid]["PixelPerCM"])
        img = B.to_measure_space(np.asarray(f["HandImages"][pid][()]), ppc)
        prepared[pid] = (img, ppc)

    def answers_for(pid):
        path = CACHE / f"{pid}.json"
        if path.exists():
            return pid, json.loads(path.read_text())
        ans = hand_measure.ask_landmarks(prepared[pid][0], hand_measure.N_ANSWERS)
        path.write_text(json.dumps(ans))
        return pid, ans

    t0 = time.time()
    answers, failed = {}, {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fut in [ex.submit(answers_for, pid) for pid in ids]:
            try:
                pid, a = fut.result()
                answers[pid] = a
            except Exception as e:  # noqa: BLE001
                failed[str(e)[:80]] = failed.get(str(e)[:80], 0) + 1
    print(f"Claude answers for {len(answers)}/{len(ids)} photos in {time.time() - t0:.0f}s; failures {failed}")

    rows, excluded = [], []
    for pid in ids:
        img, ppc = prepared[pid]
        try:
            g = gt_dims(pid, pts_rows, ppc)
        except ValueError:
            excluded.append(pid)  # BHaM landmarks incomplete for this photo
            continue
        r = {"id": pid, "sex": demo[pid]["Sex"], "age": demo[pid]["Age"], **{f"gt_{k}": g[k] for k in DIMS}}
        r["tape_length"] = B.fnum(demo[pid]["Hand_Length_cm"]) * 10
        r["tape_width"] = B.fnum(demo[pid]["Hand_Width_cm"]) * 10
        mask = None
        try:
            mask = B.segment_skin(img) & B.sheet_region(img)
        except Exception:  # noqa: BLE001
            pass
        if pid in answers:
            m3 = hand_measure.measure(answers[pid], mask)
            m1 = hand_measure.measure(answers[pid][:1], mask)
            for k in DIMS:
                r[f"fitted3_{k}"] = m3[k]
                r[f"fitted1_{k}"] = m1[k]
        try:
            a = B.measure(np.asarray(f["HandImages"][pid][()]), ppc)
            for k in DIMS:
                r[f"auto_{k}"] = a[k]
        except Exception:  # noqa: BLE001
            r["auto_failed"] = True
        rows.append(r)

    def err(sel, prefix, k):
        return np.array([r.get(f"{prefix}_{k}", np.nan) - r[f"gt_{k}"] for r in sel], float)

    out = {
        "dataset": "BHaM population dataset, held-out test split (CC BY 4.0; Kaggle maximilliantdiaz/bham-biomechanics-hand-modeling-dataset)",
        "reference": "BHaM manual landmark measurements on the same photos (hand length = middle fingertip to wrist-crease midpoint; hand breadth = knuckle edges P4-P33; wrist width = crease ends P3-P41)",
        "method": "Fitted: Claude landmarks (3 answers, median), snapped to outline, calibrated on dev split",
        "n_photos": len(rows),
        "excluded_incomplete_reference": excluded,
        "claude_failures": failed,
        "auto_rule_failures": int(sum(1 for r in rows if r.get("auto_failed"))),
    }
    groups = {"all": rows, "women": [r for r in rows if r["sex"] == "Female"], "men": [r for r in rows if r["sex"] == "Male"]}
    for g, sel in groups.items():
        out[g] = {
            "fitted_3_answers": {k: summarize(err(sel, "fitted3", k)) for k in DIMS},
            "fitted_1_answer": {k: summarize(err(sel, "fitted1", k)) for k in DIMS},
            "old_auto_rule": {k: summarize(err(sel, "auto", k)) for k in DIMS},
            "context_bham_photo_vs_tape": {
                "hand_length": summarize(np.array([r["gt_hand_length"] - r["tape_length"] for r in sel])),
                "hand_breadth": summarize(np.array([r["gt_hand_breadth"] - r["tape_width"] for r in sel])),
            },
        }
    (B.OUT / "bham_test_results.json").write_text(json.dumps(out, indent=1))
    keys = sorted({k for r in rows for k in r})
    with open(B.OUT / "bham_test_per_photo.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    for g in ("all", "women", "men"):
        print(f"\n== {g} (n={len(groups[g])})")
        for method in ("fitted_3_answers", "fitted_1_answer", "old_auto_rule"):
            s = out[g][method]
            print(f"  {method:17s} " + " | ".join(f"{k}: MAE {s[k].get('mae_mm')} bias {s[k].get('bias_mm')} <=3mm {s[k].get('within_3mm_pct')}%" for k in DIMS))
        c = out[g]["context_bham_photo_vs_tape"]
        print(f"  context: BHaM photo vs tape  length MAE {c['hand_length'].get('mae_mm')} | breadth MAE {c['hand_breadth'].get('mae_mm')}")


if __name__ == "__main__":
    main()
