"""Retrieval API for the Whiteboard UI."""

from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from src.config import IMAGE_DIR, RESULT_COUNT
from src.paths import image_name
from src.retrieval import Retriever


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever = Retriever()
    app.state.retriever = retriever
    app.state.valid_ids = {image_name(path) for path in retriever.paths}
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"ok": True, "count": len(app.state.valid_ids)}


@app.post("/api/search")
async def search(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Add at least one photo")
    images: list[Image.Image] = []
    try:
        for upload in files:
            raw = await upload.read()
            try:
                with Image.open(BytesIO(raw)) as image:
                    image.load()
                    images.append(image.convert("RGB"))
            except (UnidentifiedImageError, OSError):
                raise HTTPException(status_code=400, detail="Use a JPEG, PNG, or WebP photo") from None
        results, _timing = app.state.retriever.search_images(images, RESULT_COUNT)
    finally:
        for image in images:
            image.close()
    return {"results": [image_name(result.path) for result in results]}


@app.get("/api/images/{image_id}")
def image(image_id: str):
    name = image_name(image_id)
    if name != image_id or name not in app.state.valid_ids:
        raise HTTPException(status_code=404, detail="Photo not found")
    path = IMAGE_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Photo not found")
    return FileResponse(path)
