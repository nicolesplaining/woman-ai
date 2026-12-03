"""Hand measurement from a scaled photo (sound-hand photo, and the BHaM benchmark).

Claude places five anatomical landmarks on a millimeter grid (three times, in parallel; we take the
median), code snaps the wrist and knuckle points to the hand outline, and a constant offset learned
on the BHaM development split is removed. Chosen on BHaM development photos (scripts/bham_*.py):
hand-written geometric rules were 5-8x worse on real photos with spread fingers.

Coordinates are millimeters in an image scaled to PPM pixels per mm, x right, y down."""
from __future__ import annotations

import base64
import io
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import ai
from .design import _font
from .photo import PPM

# Mean error on the BHaM development split (60 photos), subtracted from every measurement.
CALIBRATION_MM = {"hand_length": 2.1, "hand_breadth": -2.4, "wrist_width": 0.8}
N_ANSWERS = 3

_PT = {"type": "object", "properties": {"x_mm": {"type": "number"}, "y_mm": {"type": "number"}}, "required": ["x_mm", "y_mm"], "additionalProperties": False}
LANDMARK_SCHEMA = {
    "type": "object",
    "properties": {
        "middle_fingertip": _PT,
        "wrist_crease_end_a": _PT,
        "wrist_crease_end_b": _PT,
        "knuckle_edge_index_side": _PT,
        "knuckle_edge_little_side": _PT,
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
LANDMARK_PROMPT = (
    "This is a photo of a hand lying flat, scaled so the grid lines are exactly 10 mm apart "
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


def ask_landmarks(img: np.ndarray, n: int = N_ANSWERS) -> list[dict]:
    """n independent Claude answers for the landmarks (run in parallel)."""
    data = base64.standard_b64encode(grid_image(img)).decode()
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}, {"type": "text", "text": LANDMARK_PROMPT}]

    def one(_):
        return ai._call("You locate anatomical landmarks on hand photos precisely.", content, LANDMARK_SCHEMA, effort="medium", max_tokens=8000)

    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(one, range(n)))


def _edge_points(mask: np.ndarray) -> np.ndarray:
    e = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    return np.argwhere(e)[:, ::-1] / PPM


def dims_from_answer(out: dict, edge: np.ndarray | None) -> np.ndarray:
    """(hand_length, hand_breadth, wrist_width) in mm from one Claude answer, before calibration."""

    def snap(p, r=8.0):
        if edge is None or not len(edge):
            return p
        d = np.linalg.norm(edge - p, axis=1)
        i = int(np.argmin(d))
        return edge[i] if d[i] <= r else p

    p = {k: np.array([v["x_mm"], v["y_mm"]], float) for k, v in out.items() if isinstance(v, dict)}
    length = np.linalg.norm(p["middle_fingertip"] - (p["wrist_crease_end_a"] + p["wrist_crease_end_b"]) / 2)
    breadth_snapped = np.linalg.norm(snap(p["knuckle_edge_index_side"]) - snap(p["knuckle_edge_little_side"]))
    breadth = (breadth_snapped + float(out["direct_hand_breadth_mm"])) / 2
    wrist = np.linalg.norm(snap(p["wrist_crease_end_a"]) - snap(p["wrist_crease_end_b"]))
    return np.array([length, breadth, wrist], float)


def measure(answers: list[dict], mask: np.ndarray | None, calibrate: bool = True) -> dict:
    edge = _edge_points(mask) if mask is not None else None
    d = np.median([dims_from_answer(a, edge) for a in answers], axis=0)
    out = {"hand_length": float(d[0]), "hand_breadth": float(d[1]), "wrist_width": float(d[2])}
    if calibrate:
        out = {k: v - CALIBRATION_MM[k] for k, v in out.items()}
    out["n_answers"] = len(answers)
    return out
