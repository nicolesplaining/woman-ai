"""Fitted web server. Run from backend/:  .venv/bin/uvicorn app.main:app --port 8000"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent.parent


def _load_env():
    if os.environ.get("FITTED_SKIP_DOTENV"):  # tests run without the real API key
        return
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_env()

from . import ai  # noqa: E402
from .design import FILAMENTS, MOTIFS  # noqa: E402
from .hand import PALM_BASE  # noqa: E402
from .photo import marker_sheet_pdf, marker_sheet_png  # noqa: E402
from .pipeline import SAMPLES_DIR, InputError, Inputs, sample_inputs, submit  # noqa: E402
from .pipeline import get_job as load_job  # noqa: E402
from .sizing import ansur_summary, population_check  # noqa: E402

app = FastAPI(title="Fitted")
ACCESS_CODE = os.environ.get("FITTED_ACCESS_CODE", "").strip()


def _is_local(request) -> bool:
    """A browser on this machine (not a request relayed by the public tunnel or a proxy)."""
    h = request.headers
    if h.get("cf-connecting-ip") or h.get("x-forwarded-for") or h.get("x-forwarded-host"):
        return False
    return bool(request.client) and request.client.host in ("127.0.0.1", "::1", "localhost")


def _check_code(request) -> None:
    """When FITTED_ACCESS_CODE is set (hosted demo), runs that call Claude need the code, except from this machine."""
    if ACCESS_CODE and not _is_local(request) and request.headers.get("x-access-code", "").strip() != ACCESS_CODE:
        raise HTTPException(401, "Access code required")
MAX_UPLOAD = 60 * 1024 * 1024


@lru_cache(maxsize=1)
def _meta() -> dict:
    return {
        "filaments": FILAMENTS,
        "motifs": MOTIFS,
        "population": population_check(),
        "ansur": ansur_summary(),
        "base": PALM_BASE,
        "ai_available": ai.available(),
        "access_required": bool(ACCESS_CODE),
    }


@app.get("/api/meta")
def meta(request: Request):
    return {**_meta(), "access_required": bool(ACCESS_CODE) and not _is_local(request)}


@app.get("/api/marker-sheet")
def sheet(paper: str = "letter", fmt: str = "pdf"):
    paper = "a4" if paper.lower() == "a4" else "letter"
    if fmt == "png":
        return Response(marker_sheet_png(paper), media_type="image/png")
    return Response(
        marker_sheet_pdf(paper),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="fitted-marker-sheet-{paper}.pdf"'},
    )


@app.get("/api/samples/{sample}/{name}")
def sample_file(sample: str, name: str):
    if not re.fullmatch(r"[a-z_]+", sample) or not re.fullmatch(r"[A-Za-z_]+\.(jpg|ply)", name):
        raise HTTPException(404)
    p = SAMPLES_DIR / sample / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


async def _read(f: Optional[UploadFile]) -> Optional[bytes]:
    if f is None:
        return None
    data = await f.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File too large (60 MB max).")
    return data or None


@app.post("/api/jobs")
async def create_job(
    request: Request,
    payload: str = Form(...),
    top: Optional[UploadFile] = File(None),
    side: Optional[UploadFile] = File(None),
    sound: Optional[UploadFile] = File(None),
    scan: Optional[UploadFile] = File(None),
    refs: list[UploadFile] = File(default=[]),
):
    _check_code(request)
    try:
        p = json.loads(payload)
    except json.JSONDecodeError:
        raise HTTPException(400, "Bad payload")
    mode = "lidar" if p.get("mode") == "lidar" else "photo"
    photos = {}
    for key, f in (("top", top), ("side", side), ("sound", sound)):
        data = await _read(f)
        if data:
            photos[key] = data
    scan_data = None
    if scan is not None:
        data = await _read(scan)
        if data:
            scan_data = (data, scan.filename or "scan.obj")
    if p.get("sample"):
        try:
            s = sample_inputs(p["sample"])
        except InputError as e:
            raise HTTPException(400, str(e))
        photos = {**s["photos"], **photos}
        if mode == "lidar":
            scan_data = scan_data or s["scan"]
            photos = {k: v for k, v in photos.items() if k == "sound"}
    ref_list = []
    for f in refs[:4]:
        data = await _read(f)
        if data:
            mt = f.content_type if f.content_type in ("image/jpeg", "image/png", "image/webp", "image/gif") else "image/jpeg"
            ref_list.append((data, mt))
    num = lambda v: float(v) if v not in (None, "") else None  # noqa: E731
    bed = p.get("bed") or {}
    inp = Inputs(
        mode=mode,
        photos=photos,
        scan=scan_data,
        refs=ref_list,
        recipient={k: p.get("recipient", {}).get(k) for k in ("name", "age", "sex", "side", "goals", "language")},
        tape={"wrist_circ": num(p.get("tape", {}).get("wrist_circ")), "forearm_circ": num(p.get("tape", {}).get("forearm_circ"))},
        manual={"sound_length": num(p.get("manual", {}).get("sound_length")), "sound_breadth": num(p.get("manual", {}).get("sound_breadth"))},
        design_text=(p.get("design_text") or "")[:600],
        bed=(num(bed.get("x")) or 220.0, num(bed.get("y")) or 220.0, num(bed.get("z")) or 250.0),
    )
    job = submit(inp)
    return {"id": job.id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = load_job(job_id)
    if not job:
        raise HTTPException(404)
    return JSONResponse(job.view())


def is_print_file(name: str) -> bool:
    """Files a volunteer could print from; the 3D-viewer copies (view_*.stl) are previews."""
    return name.endswith((".3mf", ".zip")) or (name.endswith(".stl") and not name.startswith("view_"))


@app.get("/api/jobs/{job_id}/files/{name}")
def job_file(job_id: str, name: str):
    job = load_job(job_id)
    if not job or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name.startswith("job.json"):
        raise HTTPException(404)
    p = job.dir / name
    if not p.is_file():
        raise HTTPException(404)
    if is_print_file(name) and not job.approved:
        raise HTTPException(403, "A volunteer needs to review and sign off on this device before the print files can be downloaded.")
    download = is_print_file(name) or name.endswith((".md", ".json"))
    return FileResponse(p, filename=name if download else None)


@app.post("/api/jobs/{job_id}/approve")
def approve(job_id: str, body: dict):
    job = load_job(job_id)
    if not job:
        raise HTTPException(404)
    if job.status != "done":
        raise HTTPException(409, "The job hasn't finished yet.")
    name = str(body.get("name") or "").strip()[:80]
    if not name:
        raise HTTPException(400, "Name required")
    job.approve(name)
    return {"ok": True}


# ---------------------------------------------------------------- phone hand-off
# The desktop page shows a QR code; the phone opens /phone.html, takes photos or uploads a scan,
# and the desktop page picks the files up by polling.
import socket  # noqa: E402
import time as _time  # noqa: E402
import uuid as _uuid  # noqa: E402

import segno  # noqa: E402
from fastapi import Request  # noqa: E402

HANDOFF: dict[str, dict] = {}
HANDOFF_KEYS = {"top", "side", "sound", "scan"}


def _lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packets are sent; this just picks the outgoing interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


@app.post("/api/handoff")
def handoff_create(request: Request, mode: str = "photo"):
    _check_code(request)
    for k in [k for k, v in HANDOFF.items() if _time.time() - v["created"] > 3600]:
        HANDOFF.pop(k, None)
    hid = _uuid.uuid4().hex[:10]
    HANDOFF[hid] = {"created": _time.time(), "files": {}}
    # Behind a hosting proxy use the public https address; on a laptop, swap localhost for the Wi-Fi address.
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or "localhost:8000").split(",")[0].strip()
    name, _, port = host.partition(":")
    if name in ("localhost", "127.0.0.1", "[::1]"):
        host = f"{_lan_ip()}:{port or 8000}"
    url = f"{scheme}://{host}/phone.html?h={hid}&mode={'lidar' if mode == 'lidar' else 'photo'}"
    return {"id": hid, "phone_url": url, "qr": f"/api/handoff/{hid}/qr.svg?u={url}"}


@app.get("/api/handoff/{hid}/qr.svg")
def handoff_qr(hid: str, u: str):
    if hid not in HANDOFF or f"h={hid}" not in u:
        raise HTTPException(404)
    buf = __import__("io").BytesIO()
    segno.make(u, error="m").save(buf, kind="svg", scale=8, border=2, dark="#16161a")
    return Response(buf.getvalue(), media_type="image/svg+xml")


@app.get("/api/handoff/{hid}")
def handoff_status(hid: str):
    h = HANDOFF.get(hid)
    if not h:
        raise HTTPException(404)
    return {"files": [{"key": k, "filename": v["filename"], "size": len(v["data"]), "at": v["at"]} for k, v in h["files"].items()]}


@app.post("/api/handoff/{hid}/upload")
async def handoff_upload(hid: str, key: str = Form(...), file: UploadFile = File(...)):
    h = HANDOFF.get(hid)
    if not h or key not in HANDOFF_KEYS:
        raise HTTPException(404)
    data = await _read(file)
    if not data:
        raise HTTPException(400, "Empty file")
    h["files"][key] = {"data": data, "filename": file.filename or key, "type": file.content_type or "application/octet-stream", "at": _time.time()}
    return {"ok": True}


@app.get("/api/handoff/{hid}/files/{key}")
def handoff_file(hid: str, key: str):
    h = HANDOFF.get(hid)
    if not h or key not in h["files"]:
        raise HTTPException(404)
    f = h["files"][key]
    return Response(f["data"], media_type=f["type"], headers={"X-Filename": f["filename"]})


class FreshStatic(StaticFiles):
    """Make browsers revalidate the frontend on every load, so a redeploy shows up at once."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


FRONTEND = ROOT / "frontend"
if FRONTEND.exists():
    app.mount("/", FreshStatic(directory=FRONTEND, html=True), name="frontend")
