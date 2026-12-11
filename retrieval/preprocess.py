"""Image preprocessing that matches the training transform exactly.

The students were trained and evaluated with torchvision:

    Resize(256) -> CenterCrop(224) -> ToTensor() -> Normalize(ImageNet mean, std)

torchvision applies these to PIL images with PIL's own bilinear resize, so the
same arithmetic is reproduced here with PIL and NumPy only. That keeps PyTorch
out of the deployed app. scripts/export_assets.py checks this function against
the torchvision pipeline on real images and fails if they disagree.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resize_shorter_side(image: Image.Image, size: int) -> Image.Image:
    """torchvision Resize(int): the shorter side becomes `size`, aspect ratio kept."""
    width, height = image.size
    if width <= height:
        new_width, new_height = size, int(size * height / width)
    else:
        new_width, new_height = int(size * width / height), size
    return image.resize((new_width, new_height), Image.BILINEAR)


def center_crop(image: Image.Image, size: int) -> Image.Image:
    """torchvision CenterCrop(int) for images at least `size` on both sides."""
    width, height = image.size
    top = int(round((height - size) / 2.0))
    left = int(round((width - size) / 2.0))
    return image.crop((left, top, left + size, top + size))


def to_model_input(
    image: Image.Image,
    resize: int = 256,
    crop: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Return a float32 array shaped (1, 3, crop, crop)."""
    image = image.convert("RGB")
    image = center_crop(resize_shorter_side(image, resize), crop)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None, ...])


def open_upload(data: bytes) -> Image.Image:
    """Open uploaded bytes, applying the camera's EXIF rotation so phone photos stand upright."""
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as error:  # PIL raises several types for bad files
        raise ValueError("The file is not an image this app can read. Use a JPEG, PNG or WebP photo.") from error
    return ImageOps.exif_transpose(image).convert("RGB")
