"""Names and descriptions shared by the export scripts. Values match the team's report."""

TEACHERS = {
    "siglip": {
        "title": "SigLIP",
        "checkpoint": "google/siglip-base-patch16-224",
        "objective": "Trained to match images with text",
    },
    "dinov3": {
        "title": "DINOv3",
        "checkpoint": "facebook/dinov3-vitb16-pretrain-lvd1689m",
        "objective": "Self-supervised on images only",
    },
    "mae": {
        "title": "MAE",
        "checkpoint": "facebook/vit-mae-base",
        "objective": "Trained to reconstruct masked patches",
    },
}

SIZES = {
    "tiny": {"title": "ViT-Tiny", "arch": "vit_tiny_patch16_224", "dim": 192},
    "small": {"title": "ViT-Small", "arch": "vit_small_patch16_224", "dim": 384},
    "base": {"title": "ViT-Base", "arch": "vit_base_patch16_224", "dim": 768},
}

DATASETS = {
    "sop": {
        "title": "Stanford Online Products",
        "short": "Products",
        "role": "Students were distilled on the SOP training split. This gallery comes from the test split, so every product here is new to them.",
    },
    "cub": {
        "title": "CUB-200-2011",
        "short": "Birds",
        "role": "Zero-shot: no student or PCA ever saw these birds during training.",
    },
    "cars": {
        "title": "Cars-196",
        "short": "Cars",
        "role": "Zero-shot: no student or PCA ever saw these cars during training.",
    },
}

PREPROCESS = {
    "resize": 256,
    "crop": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}

ONNX_INPUT = "pixel_values"
ONNX_OUTPUT = "embedding"
