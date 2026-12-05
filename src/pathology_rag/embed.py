import hashlib
import re

import numpy as np
from PIL import Image


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class FakeEmbedder:
    """Offline stand in for PLIP, used by the tests.

    Images: a 16x16 RGB thumbnail through a fixed random projection, so similar
    pictures get similar vectors. Text: hashed bag of words through another fixed
    projection. Both land in the same space size, like PLIP.
    """

    name = "fake"

    def __init__(self, dim=512, seed=42):
        self.dim = dim
        rng = np.random.default_rng(seed)
        self.img_proj = rng.standard_normal((16 * 16 * 3, dim)).astype(np.float32)
        self.vocab_size = 4096
        self.txt_proj = rng.standard_normal((self.vocab_size, dim)).astype(np.float32)

    def embed_images(self, images):
        rows = []
        for img in images:
            if not isinstance(img, Image.Image):
                img = Image.open(img)
            a = np.asarray(img.convert("RGB").resize((16, 16)), dtype=np.float32) / 255.0
            rows.append(a.reshape(-1) - 0.5)
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize(np.stack(rows) @ self.img_proj)

    def embed_texts(self, texts):
        bags = np.zeros((len(texts), self.vocab_size), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.vocab_size
                bags[i, h] += 1.0
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize(bags @ self.txt_proj + 1e-6)
