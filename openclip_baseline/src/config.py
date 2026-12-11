from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

UNSPLASH_TSV = Path(r"C:\Users\Alif Akbar Hafiz\Desktop\Datasets\Flickr10K\photos.tsv000")

DATA_DIR = PROJECT_ROOT / "data"
IMAGE_DIR = DATA_DIR / "images"
MANIFEST_PATH = DATA_DIR / "manifest.json"

ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
EMBEDDINGS_PATH = ARTIFACT_DIR / "embeddings.npy"
IMAGE_PATHS_PATH = ARTIFACT_DIR / "image_paths.json"
INDEX_META_PATH = ARTIFACT_DIR / "index_meta.json"

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
EMBEDDING_DIM = 512

IMAGE_LIMIT = 5000
DOWNLOAD_WIDTH = 512
BATCH_SIZE = 32

TOP_K_OPTIONS = (5, 10, 20)
RESULT_COUNT = 40
WHITEBOARD_STATE_PATH = ARTIFACT_DIR / "whiteboard_state.json"
