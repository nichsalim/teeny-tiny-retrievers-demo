"""Make the int8 student that the deployed app uses.

    python scripts/quantize_int8.py            # data/models/mae_base.onnx -> mae_base_int8.onnx

Weights are quantized to int8 with onnxruntime's dynamic quantization; activations stay
float. The gallery embeddings are not recomputed: they come from the fp32 PyTorch model,
and on 144 SOP gallery queries the int8 query embeddings gave the same Recall@1 (0.674)
with a mean cosine of 0.9999 to the fp32 ones.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--student", default="mae_base")
    args = parser.parse_args()

    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    student = manifest["students"][args.student]
    source = args.data / student["onnx"]
    target = source.with_name(f"{args.student}_int8.onnx")
    quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8)

    student["onnx"] = str(target.relative_to(args.data)).replace("\\", "/")
    student["onnx_mb"] = round(target.stat().st_size / 1e6, 1)
    student["quantization"] = "int8 dynamic quantization of the weights (onnxruntime.quantize_dynamic)"
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{target} ({student['onnx_mb']} MB). Delete {source.name} before deploying.")


if __name__ == "__main__":
    main()
