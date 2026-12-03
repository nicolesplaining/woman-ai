"""Auto-crop raw scans: remove the table, split what's left into objects, pick the arm, and cut
at the elbow. Claude confirms the object and the elbow cut from an overview render."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from .design import _font
from .render import Layer, project_ortho, render_ortho

PALETTE = [(91, 61, 245), (14, 159, 138), (240, 140, 40), (200, 60, 120), (60, 140, 220), (150, 150, 150)]


@dataclass
class Candidate:
    mesh: trimesh.Trimesh  # for point clouds: a rough surface used only for renders
    score: float
    length: float
    width: float
    points: np.ndarray | None = None


@dataclass
class CropPrep:
    candidates: list[Candidate]
    plane_removed: bool
    plane_normal: np.ndarray | None
    notes: list[str] = field(default_factory=list)


def _fit_plane(pts: np.ndarray, iters: int = 400, tol: float = 4.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    best, best_n, best_d = 0, None, None
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-6:
            continue
        n /= nn
        d = -n @ a
        count = int((np.abs(pts @ n + d) < tol).sum())
        if count > best:
            best, best_n, best_d = count, n, d
    return best / len(pts), best_n, best_d


def _arm_score(m) -> tuple[float, float, float]:
    pts = m.vertices if isinstance(m, trimesh.Trimesh) else m
    c = pts.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((pts - c).T))
    e = evecs[:, ::-1]
    proj = (pts - c) @ e
    length = float(np.ptp(proj[:, 0]))
    width = float(np.ptp(proj[:, 1]))
    elong = length / max(width, 1.0)
    score = 0.0
    score += 2.0 if 150 <= length <= 1100 else -2.0
    score += 1.5 if 30 <= width <= 140 else -1.5
    score += min(elong, 6) / 2
    score += np.log10(max(len(m.faces) if isinstance(m, trimesh.Trimesh) else len(m) / 3, 1)) / 2
    return score, length, width


def prepare(m: trimesh.Trimesh) -> CropPrep:
    """Remove a dominant plane (table/floor) if there is one and split into candidate objects."""
    notes = []
    pts, _ = trimesh.sample.sample_surface(m, 15000, seed=0)
    frac, n, d = _fit_plane(pts)
    plane_removed = False
    if n is not None and frac > 0.12:
        dist = m.vertices @ n + d
        # the arm is on the side with more material off the plane
        above = (dist > 8).sum()
        below = (dist < -8).sum()
        if below > above:
            n, d, dist = -n, -d, -dist
        keep_v = dist > 6.0
        keep_f = keep_v[m.faces].all(axis=1)
        if keep_f.sum() > 500:
            m = m.submesh([np.nonzero(keep_f)[0]], append=True)
            plane_removed = True
            notes.append(f"Removed a flat surface (table or floor) covering {frac * 100:.0f}% of the scan.")
    comps = trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(m.faces)), min_len=1)
    total = len(m.faces)
    cands = []
    for comp in comps:
        if len(comp) < max(300, 0.02 * total):
            continue
        sub = m.submesh([comp], append=True)
        s, L, W = _arm_score(sub)
        cands.append(Candidate(sub, s, L, W))
    cands.sort(key=lambda c: -c.score)
    if len(comps) > len(cands):
        notes.append(f"Ignored {len(comps) - len(cands)} small loose pieces.")
    return CropPrep(cands[:6], plane_removed, n if plane_removed else None, notes)


def prepare_points(pts: np.ndarray) -> CropPrep:
    """Same as prepare() for point clouds: drop the table plane, split into objects by voxel connectivity."""
    from scipy import ndimage

    from .lidar import viz_mesh

    notes = []
    rng = np.random.default_rng(0)
    sample = pts[rng.choice(len(pts), min(len(pts), 20000), replace=False)]
    frac, n, d = _fit_plane(sample)
    plane_removed = False
    if n is not None and frac > 0.12:
        dist = pts @ n + d
        if (dist < -8).sum() > (dist > 8).sum():
            n, d, dist = -n, -d, -dist
        pts = pts[dist > 7.0]
        plane_removed = True
        notes.append(f"Removed a flat surface (table or floor) covering {frac * 100:.0f}% of the scan.")
    vox = 6.0
    lo = pts.min(0)
    idx = np.floor((pts - lo) / vox).astype(np.int32)
    occ = np.zeros(idx.max(0) + 1, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    labels, k = ndimage.label(occ, structure=np.ones((3, 3, 3)))
    pl = labels[idx[:, 0], idx[:, 1], idx[:, 2]]
    sizes = np.bincount(pl, minlength=k + 1)
    cands = []
    for lab in np.argsort(sizes)[::-1]:
        if lab == 0 or sizes[lab] < max(3000, 0.02 * len(pts)):
            continue
        p = pts[pl == lab]
        s_, L, W = _arm_score(p)
        cands.append(Candidate(viz_mesh(p, 4.0), s_, L, W, p))
        if len(cands) >= 6:
            break
    small = int(((sizes > 0) & (sizes < max(3000, 0.02 * len(pts)))).sum())
    if small:
        notes.append(f"Ignored {small} small loose pieces.")
    cands.sort(key=lambda c: -c.score)
    return CropPrep(cands, plane_removed, n if plane_removed else None, notes)


def apply_cut_points(pts: np.ndarray, ov: Overview, hand_end: str, elbow_tick: float) -> np.ndarray:
    if elbow_tick is None or elbow_tick < 0:
        return pts
    tick = ov.s_top - (pts - ov.center) @ ov.axis
    keep = tick <= elbow_tick + 10 if hand_end == "top" else tick >= elbow_tick - 10
    return pts[keep] if keep.sum() > 5000 else pts


def needs_crop(m, prep: CropPrep) -> bool:
    if prep.plane_removed or len(prep.candidates) > 1:
        return True
    return bool(prep.candidates) and prep.candidates[0].length > 480


@dataclass
class Overview:
    image: bytes
    axis: np.ndarray
    center: np.ndarray
    s_top: float


def overview(prep: CropPrep, chosen: int = 0) -> Overview:
    """Top-down render: candidates numbered and colored; a mm ruler along the chosen one."""
    layers = [Layer(c.mesh, (222, 172, 140) if i == chosen else PALETTE[i % len(PALETTE)]) for i, c in enumerate(prep.candidates)]
    allv = np.vstack([c.mesh.vertices for c in prep.candidates])
    ch = prep.candidates[chosen].mesh
    c0 = ch.vertices.mean(0)
    evals, evecs = np.linalg.eigh(np.cov((ch.vertices - c0).T))
    e1 = evecs[:, -1]
    view = -prep.plane_normal if prep.plane_normal is not None else -evecs[:, 0]
    up = e1 - view * (e1 @ view)
    up /= np.linalg.norm(up)
    img, info = render_ortho(layers, view, up, size=(760, 900), center=(allv.min(0) + allv.max(0)) / 2, bg=(255, 255, 255))
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    f = _font(15)
    for i, c in enumerate(prep.candidates):
        p = project_ortho(c.mesh.vertices.mean(0)[None], info)[0]
        d.ellipse([p[0] - 13, p[1] - 13, p[0] + 13, p[1] + 13], fill=(255, 255, 255), outline=(30, 30, 30), width=2)
        d.text(tuple(p), str(i + 1), fill=(0, 0, 0), font=_font(16), anchor="mm")
    proj = (ch.vertices - c0) @ e1
    s_top = float(proj.max())
    side = np.cross(view / np.linalg.norm(view), e1)
    off = float(np.abs((ch.vertices - c0) @ side).max()) + 14
    for s in np.arange(0, np.ptp(proj), 10):
        p = project_ortho((c0 + e1 * (s_top - s) + side * off)[None], info)[0]
        half = 7 if int(s) % 50 == 0 else 3
        d.line([(p[0] - half, p[1]), (p[0] + half, p[1])], fill=(30, 90, 230), width=2)
        if int(s) % 50 == 0:
            d.text((p[0] + 26, p[1]), f"{int(s)}", fill=(20, 60, 200), font=f, anchor="mm")
    d.rectangle([0, 0, pil.width, 26], fill=(255, 255, 255))
    d.text((8, 4), "Raw scan, seen from above (table removed)" if prep.plane_removed else "Raw scan overview", fill=(0, 0, 0), font=_font(17))
    buf = io.BytesIO()
    pil.save(buf, "JPEG", quality=88)
    return Overview(buf.getvalue(), e1, c0, s_top)


def apply_cut(m: trimesh.Trimesh, ov: Overview, hand_end: str, elbow_tick: float) -> trimesh.Trimesh:
    """Keep the part of the arm from the hand end to the elbow (ticks are measured from the top of the image)."""
    if elbow_tick is None or elbow_tick < 0:
        return m
    proj = (m.triangles_center - ov.center) @ ov.axis
    tick = ov.s_top - proj  # tick coordinate of each face
    margin = 10.0
    keep = tick <= elbow_tick + margin if hand_end == "top" else tick >= elbow_tick - margin
    if keep.sum() < 500:
        return m
    out = m.submesh([np.nonzero(keep)[0]], append=True)
    comps = trimesh.graph.connected_components(out.face_adjacency, nodes=np.arange(len(out.faces)), min_len=1)
    big = max(comps, key=len)
    return out.submesh([big], append=True)
