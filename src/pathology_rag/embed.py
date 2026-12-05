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


class PlipEmbedder:
    name = "vinid/plip"

    def __init__(self, model_name="vinid/plip", device="cpu", batch_size=64):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.name = model_name
        self.device = device
        self.batch_size = batch_size
        self.model = CLIPModel.from_pretrained(model_name).eval().to(device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.dim = self.model.config.projection_dim

    def _features(self, out):
        # transformers 5.x returns an output object here, older versions a tensor
        if not isinstance(out, self.torch.Tensor):
            out = out.pooler_output
        return out.float().cpu().numpy()

    def embed_images(self, images):
        vecs = []
        for i in range(0, len(images), self.batch_size):
            batch = [img if isinstance(img, Image.Image) else Image.open(img) for img in images[i:i + self.batch_size]]
            batch = [img.convert("RGB") for img in batch]
            inp = self.processor(images=batch, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                vecs.append(self._features(self.model.get_image_features(**inp)))
        if not vecs:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize(np.concatenate(vecs))

    def embed_texts(self, texts):
        vecs = []
        for i in range(0, len(texts), self.batch_size * 4):
            inp = self.processor(text=list(texts[i:i + self.batch_size * 4]), return_tensors="pt",
                                 padding=True, truncation=True, max_length=77).to(self.device)
            with self.torch.no_grad():
                vecs.append(self._features(self.model.get_text_features(**inp)))
        if not vecs:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize(np.concatenate(vecs))


def get_embedder(cfg, fake=False):
    if fake or cfg["embedding"]["model"] == "fake":
        return FakeEmbedder(dim=cfg["embedding"]["dim"], seed=cfg["seed"])
    from .config import pick_device
    return PlipEmbedder(cfg["embedding"]["model"], pick_device(cfg["embedding"]["device"]),
                        cfg["embedding"]["batch_size"])


def qa_text(q, a):
    return f"question: {q} answer: {a}"


def embed_all(cfg, records, embedder, root):
    """Embed every image, every QA pair and every question. Saves .npy plus id lists."""
    import json
    import time
    from pathlib import Path
    out = Path(cfg["paths"]["embeddings"])
    out.mkdir(parents=True, exist_ok=True)
    log = {}

    t = time.time()
    img_vecs = embedder.embed_images([Path(root) / r["path"] for r in records])
    log["images"] = {"n": len(records), "seconds": round(time.time() - t, 1)}
    np.save(out / "images.npy", img_vecs)
    with open(out / "images_ids.json", "w") as f:
        json.dump([[r["split"], r["id"]] for r in records], f)

    qa_ids, qa_texts, questions = [], [], []
    for r in records:
        for j, qa in enumerate(r["qa"]):
            qa_ids.append([r["split"], r["id"], j])
            qa_texts.append(qa_text(qa["q"], qa["a"]))
            questions.append(qa["q"])
    t = time.time()
    np.save(out / "qa.npy", embedder.embed_texts(qa_texts))
    log["qa"] = {"n": len(qa_texts), "seconds": round(time.time() - t, 1)}
    t = time.time()
    np.save(out / "questions.npy", embedder.embed_texts(questions))
    log["questions"] = {"n": len(questions), "seconds": round(time.time() - t, 1)}
    with open(out / "qa_ids.json", "w") as f:
        json.dump(qa_ids, f)
    for k, v in log.items():
        v["per_second"] = round(v["n"] / max(v["seconds"], 1e-6), 1)
    log["model"] = embedder.name
    log["dim"] = int(img_vecs.shape[1])
    return log
