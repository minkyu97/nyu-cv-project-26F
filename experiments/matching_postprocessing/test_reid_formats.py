"""Opt-in parity check of the published ONNX and PyTorch model files."""

import json
import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch

from embed import build_embedder


@unittest.skipUnless(os.environ.get("CITYFLOW_REID_CROPS"), "set CITYFLOW_REID_CROPS for checkpoint parity")
class CheckpointParityTest(unittest.TestCase):
    def test_pytorch_matches_onnx_on_mixed_aspect_ratios(self):
        count = 32
        crops = Path(os.environ["CITYFLOW_REID_CROPS"])
        rows = json.loads((crops / "index_S02.json").read_text())
        images = []
        for row in rows[::max(1, len(rows) // count)][:count]:
            with Image.open(crops / row["path"]) as image:
                images.append(image.convert("RGB"))
        self.assertEqual(len(images), count)
        self.assertGreater(len({im.size for im in images}), 1)

        def encode(model, device, dtype):
            return build_embedder(model, device, dtype, Path("cache/weights"))(images)

        onnx = encode("siglip2_reid", "cpu", torch.float32)
        native = encode("siglip2_reid_torch", "cpu", torch.float32)
        self.assertEqual(onnx.shape, (len(images), 512))
        np.testing.assert_allclose(native, onnx, atol=2e-5, rtol=0)
        print(f"CPU FP32 max absolute error: {np.abs(native - onnx).max():.8f}")
        if torch.backends.mps.is_available():
            mps = encode("siglip2_reid_torch", "mps", torch.float16)
            minimum_cosine = float(np.einsum("ij,ij->i", mps, onnx).min())
            self.assertGreater(minimum_cosine, 0.9995)
            print(f"MPS FP16 minimum cosine: {minimum_cosine:.8f}")

if __name__ == "__main__":
    unittest.main()
