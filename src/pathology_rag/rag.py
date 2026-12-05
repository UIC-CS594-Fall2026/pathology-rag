import json
import re
import time
from pathlib import Path

from PIL import Image

from .data import load_records
from .embed import get_embedder
from .generate import get_generator
from .retrieve import Retriever, confidence
from .store import VectorStore

DISCLAIMER = "Research and teaching use only. This is not a diagnosis."


class Pipeline:
    """Loads the embedder, the train collections and a generator once, then answers requests."""

    def __init__(self, cfg, fake=False, backend=None, model=None, index_dir=None):
        self.cfg = cfg
        self.records = load_records(cfg["paths"]["records"])
        self.by_key = {(r["split"], r["id"]): r for r in self.records}
        self.embedder = get_embedder(cfg, fake)
        index_dir = Path(index_dir or cfg["paths"]["indexes"])
        self.images = VectorStore.load(index_dir / "images")
        self.qa = VectorStore.load(index_dir / "qa")
        self.retriever = Retriever.from_disk(cfg, self.records, self.images, self.qa)
        self.generator = get_generator(cfg, backend, model)
        self.threshold = load_threshold(cfg)

    def set_generator(self, backend=None, model=None):
        self.generator = get_generator(self.cfg, backend, model)

    def embed_image(self, image):
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        return self.embedder.embed_images([image.convert("RGB")])

    def retrieve(self, image, k=None, filters=None):
        k = k or self.cfg["retrieval"]["k_images"]
        timings = {}
        t = time.time()
        vec = self.embed_image(image)
        timings["embed"] = time.time() - t
        t = time.time()
        neighbors = self.retriever.image_neighbors(vec, k, filters)
        timings["search"] = time.time() - t
        return vec, neighbors, timings

    def describe(self, image, k=None, filters=None, allow_abstain=True):
        vec, neighbors, timings = self.retrieve(image, k, filters)
        conf = confidence(neighbors)
        abstain = allow_abstain and self.should_abstain(conf)
        text = None
        if not abstain:
            t = time.time()
            text = self.generator.describe(neighbors)
            timings["generate"] = time.time() - t
        return {"neighbors": neighbors, "confidence": conf, "abstain": abstain, "text": text,
                "sentences": split_citations(text, neighbors) if text else [], "timings": timings}

    def ask(self, image, question, k=None, filters=None):
        rc = self.cfg["retrieval"]
        vec, neighbors, timings = self.retrieve(image, k, filters)
        t = time.time()
        qvec = self.embedder.embed_texts([question])[0]
        evidence = self.retriever.question_context(neighbors, qvec, rc["n_qa"], rc["question_weight"])
        timings["context"] = time.time() - t
        t = time.time()
        answer = self.generator.answer(question, evidence)
        timings["generate"] = time.time() - t
        return {"answer": answer, "evidence": evidence, "neighbors": neighbors,
                "confidence": confidence(neighbors), "timings": timings}

    def search_text(self, text, k=10, filters=None):
        t = time.time()
        vec = self.embedder.embed_texts([text])
        hits = self.retriever.text_to_image(vec, k, filters)
        return hits, time.time() - t

    def should_abstain(self, conf):
        if not self.threshold:
            return False
        return conf[self.threshold["signal"]] < self.threshold["value"]


def load_threshold(cfg):
    if cfg["abstain"].get("threshold") is not None:
        return {"signal": "top1", "value": cfg["abstain"]["threshold"]}
    f = Path(cfg["paths"]["results"]) / "abstain" / "threshold.json"
    if f.exists():
        return json.loads(f.read_text())
    return None


def split_citations(text, neighbors):
    """Split a description into sentences with the reference numbers each one cites."""
    body = text.split("\nEvidence:")[0]
    out = []
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])|(?<=\])\s+(?=[A-Z])", body.strip()):
        if not s.strip():
            continue
        # models write [1], [1][2], [2, 5] or [1-5]
        nums = set()
        for group in re.findall(r"\[([\d,\s\-]+)\]", s):
            for a, b in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", group):
                nums.update(range(int(a), int(b or a) + 1))
        refs = sorted(n for n in nums if 1 <= n <= len(neighbors))
        out.append({"text": s.strip(), "refs": refs})
    return out


def parse_confidence(text):
    m = re.search(r"confidence:\s*(low|medium|high)", text or "", re.I)
    return m.group(1).lower() if m else None
