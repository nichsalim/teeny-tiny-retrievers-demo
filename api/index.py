"""Search API for the Whiteboard UI, backed by the team's distilled students.

Local:   uvicorn api.index:app --port 8000      (then `npm run dev` in web/)
Vercel:  /api/* is rewritten to this function (see vercel.json).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from retrieval.engine import DEFAULT_K, MAX_K, Engine, RetrievalError  # noqa: E402
from retrieval.preprocess import open_upload  # noqa: E402

DATA_DIR = Path(os.environ.get("DEMO_DATA_DIR", ROOT / "data"))
MAX_UPLOAD_BYTES = 4 * 1024 * 1024  # Vercel caps a request body at 4.5 MB
MAX_PHOTOS = 6

app = FastAPI(title="Whiteboard: teeny-tiny retrievers", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
_engine: Engine | None = None


def engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine(DATA_DIR)
    return _engine


@app.exception_handler(RetrievalError)
async def _retrieval_error(_request, error: RetrievalError):
    return JSONResponse(status_code=400, content={"detail": str(error)})


class GalleryQuery(BaseModel):
    dataset: str
    index: int
    teacher: str
    size: str
    k: int = Field(default=DEFAULT_K, ge=1, le=MAX_K)


@app.get("/api/health")
def health() -> dict:
    config = engine().public_config()
    return {"ok": True, "placeholder": config["placeholder"], "datasets": list(config["datasets"])}


@app.get("/api/config")
def config() -> dict:
    return engine().public_config()


@app.get("/api/examples")
def examples(dataset: str, count: int = 12, seed: int = 0) -> dict:
    if not 1 <= count <= 48:
        raise HTTPException(status_code=400, detail="count must be between 1 and 48.")
    return {"dataset": dataset, "items": engine().sample_queries(dataset, count, seed)}


@app.post("/api/search/gallery")
def search_gallery(query: GalleryQuery) -> dict:
    """Teacher and student results for a gallery photo, with hits marked from the labels."""
    return engine().gallery_query(query.dataset, query.index, query.teacher, query.size, query.k)


@app.post("/api/search")
async def search(
    files: list[UploadFile] = File(...),
    dataset: str = Form(...),
    teacher: str = Form(...),
    size: str = Form(...),
    k: int = Form(DEFAULT_K),
) -> dict:
    """The student encodes the uploaded photos live; several photos are averaged into one query."""
    if not files:
        raise HTTPException(status_code=400, detail="Add at least one photo.")
    if len(files) > MAX_PHOTOS:
        raise HTTPException(status_code=400, detail=f"Use at most {MAX_PHOTOS} photos in one search.")
    images, total = [], 0
    for upload in files:
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        total += len(data)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="The photos add up to more than 4 MB. Use fewer or smaller photos.")
        try:
            images.append(open_upload(data))
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
    return engine().upload_query(dataset, images, teacher, size, k)


# Local convenience: after `npm run build`, one uvicorn process serves the page and the API.
# The gallery is mounted from web/public first, so a fresh export shows up without rebuilding.
_DIST = ROOT / "web" / "dist"
_GALLERY = ROOT / "web" / "public" / "gallery"
if not os.environ.get("VERCEL") and _DIST.is_dir():
    from fastapi.staticfiles import StaticFiles

    if _GALLERY.is_dir():
        app.mount("/gallery", StaticFiles(directory=_GALLERY), name="gallery")
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="web")
