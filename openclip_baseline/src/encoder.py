import torch
import open_clip
from PIL import Image

from src.config import EMBEDDING_DIM, MODEL_NAME, PRETRAINED


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_encoder(device: torch.device | None = None):
    if device is None:
        device = get_device()
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED
    )
    model = model.to(device)
    model.eval()
    return model, preprocess, device


def encode_images(model, preprocess, images: list[Image.Image], device: torch.device) -> torch.Tensor:
    batch = torch.stack([preprocess(image) for image in images]).to(device)
    with torch.inference_mode():
        features = model.encode_image(batch)
        features = features / features.norm(dim=-1, keepdim=True)
    return features


def encode_pil(model, preprocess, image: Image.Image, device: torch.device) -> torch.Tensor:
    return encode_images(model, preprocess, [image.convert("RGB")], device)[0]


def assert_embedding_dim(model, device: torch.device) -> int:
    dummy = torch.zeros(1, 3, 224, 224, device=device)
    with torch.inference_mode():
        features = model.encode_image(dummy)
    dim = int(features.shape[-1])
    if dim != EMBEDDING_DIM:
        raise RuntimeError(f"Expected embedding dim {EMBEDDING_DIM}, got {dim}")
    return dim
