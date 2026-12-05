import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from .data import normalize_answer


class Retriever:
    """Image to image, text to image and question aware retrieval over the train collections."""

    def __init__(self, images, qa, records, question_vecs=None, question_ids=None, seed=42):
        self.images = images
        self.qa = qa
        self.records = {r["id"]: r for r in records if r["split"] == "train"}
        self.train_ids = sorted(self.records)
        self.rng = random.Random(seed)
        # question embeddings of train QA pairs, keyed by (image id, qa index)
        self.qvec = {}
        if question_vecs is not None:
            for v, (split, iid, j) in zip(question_vecs, question_ids):
                if split == "train":
                    self.qvec[(iid, j)] = v

    @classmethod
    def from_disk(cls, cfg, records, images, qa):
        emb = Path(cfg["paths"]["embeddings"])
        qv = np.load(emb / "questions.npy")
        qids = json.load(open(emb / "qa_ids.json"))
        return cls(images, qa, records, qv, qids, cfg["seed"])

    def _neighbor(self, score, meta):
        rec = self.records.get(meta["image_id"], {})
        return {"score": score, "id": meta["image_id"], "path": rec.get("path", meta.get("path")),
                "organs": meta.get("organs", []), "qa": rec.get("qa", [])}

    def image_neighbors(self, image_vec, k=5, filters=None):
        hits = self.images.search(image_vec, k, filters)[0]
        return [self._neighbor(s, m) for s, m in hits]

    def text_to_image(self, text_vec, k=5, filters=None):
        return self.image_neighbors(text_vec, k, filters)

    def random_neighbors(self, k=5, rng=None):
        rng = rng or self.rng
        ids = rng.sample(self.train_ids, k)
        metas = {m["image_id"]: m for m in self.images.get(ids)}
        return [self._neighbor(0.0, metas[i]) for i in ids]

    def question_context(self, neighbors, question_vec=None, n=12, weight=0.5):
        """Score every QA pair of the neighbor images by image similarity plus
        weight times question similarity, and keep the best n distinct pairs."""
        cands = []
        for rank, nb in enumerate(neighbors):
            for j, qa in enumerate(nb["qa"]):
                qsim = 0.0
                if question_vec is not None and (nb["id"], j) in self.qvec:
                    qsim = float(self.qvec[(nb["id"], j)] @ question_vec)
                cands.append({"score": nb["score"] + weight * qsim, "image_sim": nb["score"], "q_sim": qsim,
                              "ref": rank + 1, "image_id": nb["id"], "q": qa["q"], "a": qa["a"],
                              "type": qa["type"]})
        cands.sort(key=lambda c: -c["score"])
        out, seen = [], set()
        for c in cands:
            key = (c["q"].lower(), c["a"].lower())
            if key not in seen:
                seen.add(key)
                out.append(c)
            if len(out) == n:
                break
        return out

    def text_only_context(self, question_vec, n=12):
        """Baseline: the question against the qa collection, ignoring the image."""
        # many train QA pairs are word for word the same, so fetch extra and keep n distinct ones
        hits = self.qa.search(question_vec, n * 20)[0]
        out, seen = [], set()
        for s, m in hits:
            key = (m["q"].lower(), m["a"].lower())
            if key in seen:
                continue
            seen.add(key)
            out.append({"score": s, "image_sim": 0.0, "q_sim": s, "ref": len(out) + 1, "image_id": m["image_id"],
                        "q": m["q"], "a": m["a"], "type": m["type"]})
            if len(out) == n:
                break
        return out


def confidence(neighbors):
    """Signals for deciding whether to answer at all."""
    if not neighbors:
        return {"top1": 0.0, "gap": 0.0, "organ_agreement": 0.0, "answer_agreement": 0.0}
    scores = [n["score"] for n in neighbors]
    w = np.maximum(np.array(scores), 0) + 1e-6
    organ_votes = Counter()
    for nb, wi in zip(neighbors, w):
        for o in set(nb["organs"]):
            organ_votes[o] += wi
    organ_agree = organ_votes.most_common(1)[0][1] / w.sum() if organ_votes else 0.0
    # how much the neighbors agree on what the image shows: share of weight behind
    # the most common open answer to "what does this image show" style questions
    ans_votes = Counter()
    for nb, wi in zip(neighbors, w):
        seen = {normalize_answer(q["a"]) for q in nb["qa"] if q["type"] == "open"}
        for a in seen:
            ans_votes[a] += wi
    ans_agree = ans_votes.most_common(1)[0][1] / w.sum() if ans_votes else 0.0
    return {"top1": float(scores[0]), "gap": float(scores[0] - scores[-1]),
            "organ_agreement": float(organ_agree), "answer_agreement": float(ans_agree)}
