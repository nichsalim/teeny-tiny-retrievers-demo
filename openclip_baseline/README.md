# Whiteboard

Local image-to-image retrieval. An uploaded photo is encoded with OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`), averaged with any other query photos, and matched by cosine similarity against a fixed index of 5,000 images.

The index is already built:

- `artifacts/embeddings.npy` is a float32 matrix of shape `(5000, 512)`
- `artifacts/image_paths.json` is the same row order
- `data/images/` holds the JPEGs

Neighbors are visually similar. They are not labeled as relevant.

## Run locally

From this folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The first API start downloads the OpenCLIP weights into the Hugging Face cache.

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd web
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

**Query** takes one or more JPEG, PNG, or WebP photos. **Retrieve** fills the board with the 40 nearest photos. A double-click saves a photo. The corner mark selects several so **Save** can keep them together. **Saved** peeks the kept photos, and **Larger** opens them in an overlay. **One picture** downloads those photos as a single PNG.

Saved photos and the last result list stay in this browser (`localStorage`). They are not written on the server.

Without `VITE_IMAGE_BASE`, the board loads photos from `http://127.0.0.1:8000/api/images`.

## Deploy

Vercel Services (beta) ships the Vite board and a containerized search API together. The container image is `deploy/Dockerfile.vercel`. It installs CPU PyTorch and bakes in the same OpenCLIP checkpoint the index was built with. Hobby is enough (2 GB, 1 vCPU). The first Retrieve after the API has been idle starts the container and loads the weights. Later searches in that sitting encode the query on one CPU. Ranking the 5,000 rows is a few milliseconds.

Photos are uploaded once to a public Vercel Blob store. From `web/`, with a Blob read-write token:

```powershell
$env:BLOB_READ_WRITE_TOKEN = "<token>"
npm run upload-images
```

Set `VITE_IMAGE_BASE` on the Vercel project to the URL prefix the script prints, then deploy from this folder:

```powershell
npx vercel deploy
```

`/api` is rewritten to the container. Everything else is the static board. Query photos are resized in the browser before upload so the request stays under the 4.5 MB body limit.
