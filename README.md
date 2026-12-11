# Whiteboard: teeny-tiny image retrievers

A photo board for searching images with the team's distilled students. The deployed app runs one student: **ViT-Base distilled from a frozen MAE ViT-Base teacher** (best SOP student in the report), on a gallery of 1,003 photos from the Stanford Online Products test split. You give it one or more photos, a small ViT student encodes them, and the board fills with the most similar gallery images, the best match in the middle.

The students come from the report *Teeny-Tiny Image Retrievers from Vision Foundation Model Distillation*: ViT-Tiny, ViT-Small and ViT-Base students trained to copy the embeddings of a frozen SigLIP, DINOv3 or MAE ViT-Base teacher on Stanford Online Products (SOP).

## What the app shows

| Feature | Where | Notes |
| --- | --- | --- |
| Search with your own photos | **Query** | Up to 6 photos, fused into one query (mean of the normalized embeddings). Runs the student live with ONNX Runtime on CPU. |
| Labelled examples | **Examples** | Photos from the test split of the chosen gallery. Because their labels are known, hits and misses can be marked. |
| Teacher vs student | **Teacher vs student**, after an example | Top 10 of the frozen teacher and of the student for the same query, green frame for the same product or class, red for a different one. |
| Model choice | top left | Gallery (Products = SOP, Birds = CUB-200-2011, Cars = Stanford Cars), teacher, student size. Birds and Cars were never used in training, so they show zero-shot transfer. |
| Similarity scores and timing | board and status bar | Cosine similarity on every photo; encode and ranking time for uploads. |
| Save, One picture | **Saved** | Unchanged from the first version: keep photos and download them as one sheet. |

Teacher results exist only for the examples, because the teachers are not deployed (their embeddings for the gallery are precomputed). Uploads use the student alone.

## Results in this app

Measured on the app's own gallery (1,003 SOP test photos, whole products, every photo used once as a query with itself removed):

| Encoder | Recall@1 | Recall@10 |
| --- | --- | --- |
| MAE ViT-Base teacher (frozen) | 0.793 | 0.906 |
| ViT-Base student distilled from MAE | 0.682 | 0.860 |

These are higher than the report's SOP numbers (Recall@1 37.8 for this student) because the gallery is about 60 times smaller, so there are far fewer wrong products to confuse a query with. Compare encoders with each other here, not with the report's tables.

Checks done by the export: the ONNX student matches PyTorch to 4e-7, and the app's resize and crop match torchvision exactly.

**int8 model.** The deployed ONNX file is an int8 version of the student (`onnxruntime.quantize_dynamic`, 87 MB instead of 343 MB), so the function stays well under Vercel's size limit. On 144 gallery queries it gave the same Recall@1 as the fp32 model (0.674 for both), with a mean cosine of 0.9999 between their embeddings, and encoded a photo in about 330 ms instead of 480 ms on a Colab CPU. The gallery embeddings come from the fp32 PyTorch model.

## Folder layout

```
api/index.py            FastAPI search API (also the Vercel function)
retrieval/              preprocessing, ONNX engine, Recall@K
scripts/export_assets.py      Colab: exports the real students, embeddings and gallery
scripts/make_demo_assets.py   makes placeholder assets so the app runs without the models
data/                   manifest.json, embeddings/, models/*.onnx   (placeholders until exported)
web/                    the Whiteboard frontend (Vite + React)
web/public/gallery/     gallery photos, one folder per dataset
colab_export.ipynb      runs the export on a Colab GPU
openclip_baseline/      the first version of the app (OpenCLIP ViT-B/32 on Unsplash), kept for reference
tests/                  backend tests
```

## Run it on your laptop

Needs Python 3.10 to 3.13 and Node.js 20 or newer. In PowerShell, from this folder:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
python -m uvicorn api.index:app --port 8000
```

In a second terminal:

```powershell
cd web
npm install
npm run dev
```

Open http://127.0.0.1:5173. While `data/` holds the placeholders, a yellow note says so and the photos are drawn shapes.

To serve everything from one process instead, run `npm run build` in `web/` once; `uvicorn` then serves the page at http://127.0.0.1:8000 as well.

## Load the real models

The team chose one student for the app: **ViT-Base distilled from MAE** (`best_student.pt`, best on SOP in the report: Recall@1 37.8 on the test split, 49.4 on validation at epoch 24).

1. Put three files in `MyDrive/whiteboard_colab`: `best_student.pt`, `foundation_matrix.zip` and this folder as `prototype_v3.zip`.
2. Open `colab_export.ipynb` in Colab with a T4 GPU and run the cells in order. Without the team's run folder, the export rebuilds the SOP test manifest from TFDS (labels only), writes the 1,000 sampled gallery photos, and runs the frozen MAE teacher on them for the teacher vs student view.
3. The export checks that the ONNX file gives the same embedding as PyTorch (within 1e-3) and that the app's resize and crop match torchvision (within 1e-4). If a check fails it writes nothing.
4. Unzip the `demo_assets.zip` it saves to Drive into this folder. It replaces `data/` and `web/public/gallery/`.
5. Run `python scripts/quantize_int8.py` and delete `data/models/mae_base.onnx`, so only the 87 MB int8 file is deployed.

With the full run folder (`foundation_matrix_run`) the same script can export all nine students instead: drop `--checkpoint`, pass `--run-dir`, and choose `--teachers`, `--sizes` and `--live-sizes`.

## Deploy to Vercel

`vercel.json` builds the frontend from `web/` and deploys `api/index.py` as a Python function, with every `/api/...` request routed to it. Import the repository in Vercel, leave the root directory as this folder, and deploy.

Limits to keep in mind (from Vercel's documentation; check again before relying on them):

- A Python function, including its dependencies and `data/`, has to stay under 500 MB. A ViT-Base ONNX file alone is about 340 MB, so with the MAE Base student this is tight. The export prints the size of `data/` and warns above 350 MB.
- A request body can be at most 4.5 MB, so the page shrinks photos to 768 px before sending and the API refuses more than 4 MB.
- The gallery photos ship as static files with the page. If that becomes too large, upload them to Vercel Blob with `npm run upload-images` in `web/` (needs `BLOB_READ_WRITE_TOKEN`) and set `VITE_IMAGE_BASE` to the printed prefix.

## Tests

```powershell
pip install -r requirements-dev.txt
python scripts/make_demo_assets.py      # only if data/ is empty
python -m pytest -q tests
cd web; npm test                         # board layout tests from the first version
```

## Known limits

- Recall@K in the app is computed over **every** query in the exported gallery (one image at a time, itself removed). The report's CUB and Cars tables used one query per class, so the numbers will not match exactly.
- The gallery is a sample of whole classes from each test split (about 1,000 images per dataset), not the full split. Scores on the board are for that sample.
- The first version's Unsplash photos are not included: the Unsplash dataset terms do not allow redistributing the images.
