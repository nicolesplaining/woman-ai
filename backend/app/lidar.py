"""LiDAR mode: clean up an uploaded scan, find the arm's axes, and slice it into the limb model."""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from .design import _font
from .limb import LimbModel, angles, smooth_circular
from .render import Layer, project_ortho, render_ortho


class ScanError(Exception):
    def __init__(self, message: str, retake: str):
        super().__init__(message)
        self.retake = retake


MESH_EXTS = ("obj", "stl", "ply", "glb", "gltf", "off")


def load_raw(data: bytes, filename: str) -> tuple["trimesh.Trimesh | np.ndarray", list[str]]:
    """Read a scan (or a .zip export containing one) in millimeters. Returns a mesh, or an (N, 3)
    array for point clouds (e.g. the Fitted Scan iOS app's fused LiDAR depth)."""
    notes = []
    ext = filename.rsplit(".", 1)[-1].lower()
    if ext == "usdz":
        raise ScanError("USDZ scans aren't supported yet.", "Export the scan as OBJ, PLY, STL or GLB instead (all scanner apps offer one).")
    if ext == "zip":
        import zipfile

        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = [n for n in z.namelist() if n.rsplit(".", 1)[-1].lower() in MESH_EXTS and not n.startswith("__MACOSX")]
            if not names:
                raise ScanError("The ZIP has no 3D model inside.", "Export the scan as OBJ, PLY, STL or GLB.")
            name = max(names, key=lambda n: z.getinfo(n).file_size)
            data, ext = z.read(name), name.rsplit(".", 1)[-1].lower()
            notes.append(f"Used {name.rsplit('/', 1)[-1]} from the ZIP.")
    try:
        m = trimesh.load(io.BytesIO(data), file_type=ext, process=True)
        if isinstance(m, trimesh.Scene):
            m = m.to_geometry() if hasattr(m, "to_geometry") else m.dump(concatenate=True)
    except Exception as e:
        raise ScanError(f"Couldn't read the scan file ({e}).", "Export the scan as OBJ, STL, PLY or GLB and upload it again.")
    points_only = isinstance(m, trimesh.PointCloud) or (isinstance(m, trimesh.Trimesh) and len(m.faces) == 0)
    pts = np.asarray(m.vertices, float)
    if points_only and len(pts) < 5000:
        raise ScanError("The scan has too few points.", "Scan a little longer, moving slowly around the arm.")
    if not points_only and len(m.faces) < 500:
        raise ScanError("The scan has too few triangles.", "Export the scan at a higher detail level.")
    diag = float(np.linalg.norm(np.ptp(pts, axis=0)))
    scale = 1000.0 if diag < 3 else (10.0 if diag < 100 else 1.0)
    if scale == 1000.0:
        notes.append("Scan was in meters; converted to millimeters.")
    elif scale == 10.0:
        notes.append("Scan looked like centimeters; converted to millimeters.")
    if points_only:
        notes.append(f"Read {len(pts):,} LiDAR points.")
        return pts * scale, notes
    if scale != 1.0:
        m.apply_scale(scale)
    if len(m.faces) > 400_000:
        try:
            m = m.simplify_quadric_decimation(face_count=400_000)
        except Exception:
            pass
    return m, notes


def viz_mesh(pts: np.ndarray, voxel: float = 3.0) -> trimesh.Trimesh:
    """A rough surface from points, only for renders and orientation (measurements use the points)."""
    from scipy import ndimage
    from skimage.measure import marching_cubes

    while np.prod(np.ceil(np.ptp(pts, axis=0) / voxel) + 8) > 30e6:
        voxel *= 1.25
    lo = pts.min(0) - 4 * voxel
    idx = np.floor((pts - lo) / voxel).astype(np.int32)
    occ = np.zeros(idx.max(0) + 5, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    ball = ndimage.generate_binary_structure(3, 1)
    occ = ndimage.binary_closing(occ, structure=ball, iterations=2)
    occ = ndimage.binary_fill_holes(occ)
    verts, faces, _, _ = marching_cubes(np.pad(occ, 1).astype(np.float32), 0.5, spacing=(voxel,) * 3)
    m = trimesh.Trimesh(verts + lo - voxel, faces[:, ::-1], process=True)
    if len(m.faces) > 150_000:
        try:
            m = m.simplify_quadric_decimation(face_count=150_000)
        except Exception:
            pass
    return m


def finalize_scan(m: trimesh.Trimesh) -> tuple[trimesh.Trimesh, list[str]]:
    """Largest piece, decimated, sanity-checked as a forearm."""
    notes = []
    comps = trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(m.faces)), min_len=1)
    if len(comps) > 1:
        big = max(comps, key=len)
        if len(big) < 0.98 * len(m.faces):
            notes.append(f"Removed {len(comps) - 1} loose pieces from the scan.")
        m = m.submesh([big], append=True)
    if len(m.faces) > 120_000:
        try:
            m = m.simplify_quadric_decimation(face_count=120_000)
        except Exception:
            pass
    length = float(np.ptp(m.vertices @ _pca(m)[1][:, 0]))
    if length < 120 or length > 900:
        raise ScanError(
            f"The scan is {length:.0f} mm long, which doesn't look like a forearm.",
            "Crop the scan to just the arm (hand to elbow) in your scanning app before exporting.",
        )
    return m, notes


def _pca(m: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    pts, _ = trimesh.sample.sample_surface(m, 20000, seed=0)
    c = pts.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((pts - c).T))
    order = np.argsort(evals)[::-1]
    return c, evecs[:, order]


@dataclass
class ScanViews:
    images: list[bytes]
    center: np.ndarray
    axes: np.ndarray  # columns e1 (long), e2 (width), e3 (depth)
    s_top: float  # e1 coordinate at the top edge tick 0


def scan_views(m: trimesh.Trimesh) -> ScanViews:
    c, E = _pca(m)
    e1, e2, e3 = E[:, 0], E[:, 1], E[:, 2]
    proj = (m.vertices - c) @ e1
    s_top = float(proj.max())
    imgs = []
    for k, vd in enumerate([-e3, e3]):
        img, info = render_ortho([Layer(m, (215, 170, 140))], vd, e1, size=(640, 900), center=c, bg=(255, 255, 255))
        pil = Image.fromarray(img)
        d = ImageDraw.Draw(pil)
        f = _font(15)
        side = (m.vertices - c) @ np.cross(vd, e1)
        off = float(np.abs(side).max()) + 12
        rvec = np.cross(vd / np.linalg.norm(vd), e1)
        for s in np.arange(0, np.ptp(proj), 10):
            p = c + e1 * (s_top - s) + rvec * off
            a = project_ortho(p[None], info)[0]
            half = 7 if int(s) % 20 == 0 else 4
            d.line([(a[0] - half, a[1]), (a[0] + half, a[1])], fill=(30, 90, 230), width=2)
            if int(s) % 20 == 0:
                d.text((a[0] + 24, a[1]), f"{int(s)}", fill=(20, 60, 200), font=f, anchor="mm")
        d.rectangle([0, 0, pil.width, 26], fill=(255, 255, 255))
        d.text((8, 4), f"Scan view {k + 1}", fill=(0, 0, 0), font=_font(17))
        buf = io.BytesIO()
        pil.save(buf, "JPEG", quality=88)
        imgs.append(buf.getvalue())
    return ScanViews(imgs, c, E, s_top)


def _radial_sample(segs: np.ndarray, n: int) -> np.ndarray | None:
    """segs: (M, 2, 2). Returns (n, 2) contour sampled by angle around the segment centroid."""
    if len(segs) < 8:
        return None
    p0, p1 = segs[:, 0], segs[:, 1]
    lens = np.linalg.norm(p1 - p0, axis=1)
    c = ((p0 + p1) / 2 * lens[:, None]).sum(0) / max(lens.sum(), 1e-9)
    th = angles(n)
    d = np.stack([np.cos(th), np.sin(th)], axis=1)
    e = p1 - p0
    q = p0 - c

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    den = cross(d[:, None, :], e[None, :, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(q[None, :, :], e[None, :, :]) / den
        u = cross(q[None, :, :], d[:, None, :]) / den
    ok = (np.abs(den) > 1e-9) & (u >= 0) & (u <= 1) & (t > 0)
    r = np.where(ok, t, np.nan)
    rmax = np.nanmax(np.where(np.isnan(r), -np.inf, r), axis=1)
    rmax[~np.isfinite(rmax)] = np.nan
    good = ~np.isnan(rmax)
    if good.mean() < 0.6:
        return None
    idx = np.arange(n)
    rr = np.interp(idx, np.concatenate([idx[good] - n, idx[good], idx[good] + n]), np.tile(rmax[good], 3))
    rr = smooth_circular(rr, 5)
    return np.stack([c[0] + rr * np.cos(th), c[1] + rr * np.sin(th)], axis=1)


def build_limb(m: trimesh.Trimesh, views: ScanViews, hand_end: str, wrist_tick: float, dorsal_view: int) -> LimbModel:
    E = views.axes
    e1, e3 = E[:, 0], E[:, 2]
    # tick 0 is at the top of the image (max e1); z grows toward the elbow
    if hand_end == "top":
        z_axis = -e1
        wrist_e1 = views.s_top - wrist_tick
    else:
        z_axis = e1
        wrist_e1 = views.s_top - wrist_tick
    y_axis = e3 if dorsal_view == 1 else -e3
    x_axis = np.cross(y_axis, z_axis)
    origin = views.center + e1 * wrist_e1
    R = np.stack([x_axis, y_axis, z_axis])  # rows
    v = (m.vertices - origin) @ R.T
    arm = trimesh.Trimesh(v, m.faces, process=False)
    zmin, zmax = float(v[:, 2].min()) + 2, float(v[:, 2].max()) - 2
    zs, cs = [], []
    for z in np.arange(zmin, zmax, 1.5):
        segs = trimesh.intersections.mesh_plane(arm, plane_normal=[0, 0, 1], plane_origin=[0, 0, z])
        if segs is None or len(segs) == 0:
            continue
        c = _radial_sample(segs[:, :, :2], 180)
        if c is not None:
            zs.append(z)
            cs.append(c)
    if len(zs) < 40:
        raise ScanError("Couldn't slice the scan into a forearm shape.", "Make sure the scan covers the wrist and at least 12 cm of forearm.")
    z = np.array(zs)
    C = np.stack(cs)
    from scipy.ndimage import uniform_filter1d

    C = uniform_filter1d(C, 3, axis=0, mode="nearest")
    limb = LimbModel(z=z, contours=C, source="lidar", uncertainty_mm=1.5)
    limb.measurements["scan_mesh"] = arm
    return limb


def guess_orientation(m: trimesh.Trimesh, views: ScanViews) -> dict:
    """Fallback when Claude is unavailable: the hand end is the narrower end; the wrist is the
    narrowest point 20-55% of the way from it. Dorsal side can't be told reliably."""
    E = views.axes
    e1, e2 = E[:, 0], E[:, 1]
    p1 = (m.vertices - views.center) @ e1
    p2 = (m.vertices - views.center) @ e2
    s = views.s_top - p1  # tick coordinate, 0 at the top
    L = float(s.max())
    bins = np.arange(0, L, 2.0)
    width = np.array([np.ptp(p2[(s >= b) & (s < b + 2)]) if ((s >= b) & (s < b + 2)).sum() > 5 else np.nan for b in bins])
    n = len(bins)
    top_w = np.nanmean(width[: max(n // 7, 1)])
    bot_w = np.nanmean(width[-max(n // 7, 1):])
    hand_end = "top" if top_w < bot_w else "bottom"
    frac = bins / L if hand_end == "top" else 1 - bins / L
    win = (frac > 0.2) & (frac < 0.55) & ~np.isnan(width)
    wrist = float(bins[win][np.argmin(width[win])] + 1) if win.any() else L * 0.3
    return {"hand_end": hand_end, "wrist_tick_mm": wrist, "dorsal_view": 1}


# ---------------------------------------------------------------- point clouds

def _fit_ellipse(P: np.ndarray):
    """Halir-Flusser direct least-squares ellipse fit. Returns conic coefficients or None."""
    x, y = P[:, 0], P[:, 1]
    mx, my = x.mean(), y.mean()
    sx = max(np.ptp(x), 1e-6)
    xn, yn = (x - mx) / sx, (y - my) / sx
    D1 = np.stack([xn * xn, xn * yn, yn * yn], 1)
    D2 = np.stack([xn, yn, np.ones_like(xn)], 1)
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    try:
        T = -np.linalg.solve(S3, S2.T)
    except np.linalg.LinAlgError:
        return None
    M = S1 + S2 @ T
    M = np.array([M[2] / 2, -M[1], M[0] / 2])
    w, v = np.linalg.eig(M)
    v = np.real(v)
    cond = 4 * v[0] * v[2] - v[1] ** 2
    ok = np.nonzero(cond > 0)[0]
    if not len(ok):
        return None
    a1 = v[:, ok[0]]
    a, b, c = a1
    d, e, f = T @ a1
    # undo normalization: x = mx + sx*xn
    A, B, C = a / sx**2, b / sx**2, c / sx**2
    Dc = d / sx - 2 * A * mx - B * my
    Ec = e / sx - 2 * C * my - B * mx
    Fc = f + A * mx**2 + B * mx * my + C * my**2 - d * mx / sx - e * my / sx
    return A, B, C, Dc, Ec, Fc


def _ellipse_center_radius(conic):
    A, B, C, D, E, F = conic
    den = B * B - 4 * A * C
    if abs(den) < 1e-12:
        return None
    x0 = (2 * C * D - B * E) / den
    y0 = (2 * A * E - B * D) / den
    F0 = A * x0**2 + B * x0 * y0 + C * y0**2 + D * x0 + E * y0 + F

    def radius(th):
        ct, st = np.cos(th), np.sin(th)
        q = A * ct * ct + B * ct * st + C * st * st
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.sqrt(-F0 / q)

    return np.array([x0, y0]), radius


def section_from_points(P: np.ndarray, n: int = 180) -> np.ndarray | None:
    """Cross-section contour from a noisy, partial ring of points: ellipse fit for the center and the
    unseen side, median radius per angle where there's data (unbiased by noise)."""
    if len(P) < 60:
        return None
    conic = _fit_ellipse(P)
    er = _ellipse_center_radius(conic) if conic is not None else None
    if er is None:
        return None
    c, radius = er
    d = P - c
    th = np.mod(np.arctan2(d[:, 1], d[:, 0]), 2 * np.pi)
    r = np.linalg.norm(d, axis=1)
    bins = np.minimum((th / (2 * np.pi) * n).astype(int), n - 1)
    med = np.full(n, np.nan)
    order = np.argsort(bins)
    bs, rs = bins[order], r[order]
    cuts = np.searchsorted(bs, np.arange(n + 1))
    for i in range(n):
        seg = rs[cuts[i] : cuts[i + 1]]
        if len(seg) >= 3:
            med[i] = np.median(seg)
    ang = angles(n)
    model = radius(ang)
    if not np.all(np.isfinite(model)) or model.max() > 200:
        return None
    seen = ~np.isnan(med)
    if seen.mean() < 0.35:
        return None
    ratio = np.median(med[seen] / model[seen])
    rr = np.where(seen, med, model * ratio)
    # reject outlier bins (stray points) relative to the model
    bad = np.abs(rr - model * ratio) > 0.25 * model * ratio
    rr[bad] = (model * ratio)[bad]
    rr = smooth_circular(rr, 5)
    return np.stack([c[0] + rr * np.cos(ang), c[1] + rr * np.sin(ang)], axis=1)


def build_limb_points(pts: np.ndarray, views: ScanViews, hand_end: str, wrist_tick: float, dorsal_view: int) -> LimbModel:
    E = views.axes
    e1, e3 = E[:, 0], E[:, 2]
    z_axis = -e1 if hand_end == "top" else e1
    y_axis = e3 if dorsal_view == 1 else -e3
    x_axis = np.cross(y_axis, z_axis)
    origin = views.center + e1 * (views.s_top - wrist_tick)
    R = np.stack([x_axis, y_axis, z_axis])
    v = (pts - origin) @ R.T
    order = np.argsort(v[:, 2])
    v = v[order]
    zs, cs = [], []
    for z in np.arange(v[:, 2].min() + 3, v[:, 2].max() - 3, 1.5):
        a, b = np.searchsorted(v[:, 2], [z - 1.5, z + 1.5])
        c = section_from_points(v[a:b, :2])
        if c is not None:
            zs.append(z)
            cs.append(c)
    if len(zs) < 40:
        raise ScanError("Couldn't slice the scan into a forearm shape.", "Scan slowly all the way around the arm, from the hand to the elbow.")
    from scipy.ndimage import median_filter, uniform_filter1d

    C = np.stack(cs)
    C = median_filter(C, size=(5, 1, 1), mode="nearest")
    C = uniform_filter1d(C, 3, axis=0, mode="nearest")
    limb = LimbModel(z=np.array(zs), contours=C, source="lidar", uncertainty_mm=2.0)
    return limb
