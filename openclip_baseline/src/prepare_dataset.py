"""Download a local JPEG subset from the Unsplash Lite photos table."""

import argparse
import csv
import json
import time
import urllib.error
import urllib.request

from PIL import Image

from src.config import DOWNLOAD_WIDTH, IMAGE_DIR, IMAGE_LIMIT, MANIFEST_PATH, UNSPLASH_TSV


def resized_url(url: str) -> str:
    if "?" in url:
        return url
    return f"{url}?w={DOWNLOAD_WIDTH}&q=80&fm=jpg"


def download_one(url: str, dest) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "clip-image-retrieval/0.1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = response.read()
    dest.write_bytes(data)
    with Image.open(dest) as image:
        image.verify()
    with Image.open(dest) as image:
        image.load()


def prepare(limit: int) -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    attempts = 0
    max_attempts = limit * 3

    with UNSPLASH_TSV.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if len(saved) >= limit or attempts >= max_attempts:
                break
            attempts += 1
            photo_id = row["photo_id"]
            source = row["photo_image_url"].strip()
            dest = IMAGE_DIR / f"{len(saved):05d}.jpg"
            try:
                download_one(resized_url(source), dest)
            except (urllib.error.URLError, TimeoutError, OSError, Image.UnidentifiedImageError) as exc:
                if dest.exists():
                    dest.unlink()
                print(f"skip {photo_id}: {exc}", flush=True)
                time.sleep(0.2)
                continue
            saved.append({"photo_id": photo_id, "source_url": source, "path": str(dest)})
            if len(saved) % 50 == 0:
                print(f"saved {len(saved)}/{limit}", flush=True)
            time.sleep(0.05)

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    print(f"wrote {len(saved)} images to {IMAGE_DIR}")
    if len(saved) < limit:
        raise SystemExit(f"Only downloaded {len(saved)} of {limit} images")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=IMAGE_LIMIT)
    args = parser.parse_args()
    prepare(args.limit)


if __name__ == "__main__":
    main()
