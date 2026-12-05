import json

import numpy as np
from PIL import Image

from pathology_rag.config import load_config
from pathology_rag.embed import FakeEmbedder, embed_all
from pathology_rag.generate import DiskCache, ExtractiveGenerator, clean_answer, is_yesno_question
from pathology_rag.rag import Pipeline, split_citations
from pathology_rag.store import build_collections

COLORS = {"respiratory": (200, 60, 60), "urinary": (60, 60, 200), "hepatobiliary": (60, 180, 60)}
ORGAN_WORD = {"respiratory": "lung", "urinary": "kidney", "hepatobiliary": "liver"}


def make_dataset(tmp_path):
    """A tiny fake PathVQA: each organ has its own image color and its own answers."""
    img_dir = tmp_path / "data" / "images"
    img_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    records = []
    for split, n in [("train", 6), ("test", 2)]:
        for organ, color in COLORS.items():
            for i in range(n):
                iid = f"{split}_{organ}_{i}"
                noise = rng.integers(-15, 15, (32, 32, 3))
                arr = np.clip(np.array(color) + noise, 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(img_dir / f"{iid}.jpg")
                word = ORGAN_WORD[organ]
                records.append({"id": iid, "split": split, "path": f"data/images/{iid}.jpg", "organs": [organ],
                                "qa": [{"q": "what does this image show?", "a": word, "type": "open"},
                                       {"q": f"does this image show {word}?", "a": "yes", "type": "yesno"},
                                       {"q": "is this normal?", "a": "no", "type": "yesno"}]})
    with open(tmp_path / "data" / "records.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return records


def test_end_to_end_offline(tmp_path, monkeypatch):
    records = make_dataset(tmp_path)
    cfg = load_config(overrides={"embedding.model": "fake", "embedding.dim": 64})
    for k in ["data", "images", "records", "embeddings", "indexes", "cache", "results"]:
        cfg["paths"][k] = str(tmp_path / {"images": "data/images", "records": "data/records.jsonl",
                                          "embeddings": "data/embeddings"}.get(k, k))
    monkeypatch.chdir(tmp_path)

    embed_all(cfg, records, FakeEmbedder(dim=64), tmp_path)
    images, qa = build_collections(cfg, records, cfg["paths"]["embeddings"], "flat")
    assert len(images) == 18 and len(qa) == 54  # train only
    images.save(tmp_path / "indexes" / "images")
    qa.save(tmp_path / "indexes" / "qa")

    pipe = Pipeline(cfg, fake=True, backend="extractive")
    test_img = tmp_path / "data" / "images" / "test_urinary_0.jpg"
    res = pipe.describe(test_img, k=3)
    assert all(nb["organs"] == ["urinary"] for nb in res["neighbors"])
    assert "urinary" in res["text"] and "kidney" in res["text"]
    assert res["sentences"] and res["sentences"][0]["refs"]

    ans = pipe.ask(test_img, "what does this image show?", k=3)
    assert ans["answer"] == "kidney"
    assert pipe.ask(test_img, "is this normal?", k=3)["answer"] == "no"

    hits = pipe.retriever.image_neighbors(pipe.embed_image(test_img), k=5, filters={"organ": "respiratory"})
    assert hits and all(h["organs"] == ["respiratory"] for h in hits)


def test_answer_helpers(tmp_path):
    assert is_yesno_question("Does this image show lung?")
    assert not is_yesno_question("what does this image show?")
    assert clean_answer("Yes, it does.", "is this lung?") == "yes"
    assert clean_answer("Answer: kidney.", "what organ?") == "kidney"

    cache = DiskCache(tmp_path / "c")
    key = cache.key(model="m", prompt="p")
    assert cache.get(key) is None
    cache.put(key, "hello")
    assert cache.get(key) == "hello"

    gen = ExtractiveGenerator()
    ev = [{"a": "yes", "score": 0.9}, {"a": "no", "score": 0.5}, {"a": "liver", "score": 0.9}]
    assert gen.answer("is it liver?", ev) == "yes"
    assert gen.answer("what organ?", ev) == "liver"

    nbs = [{"score": 0.9}, {"score": 0.8}]
    s = split_citations("The tissue is lung [1]. Findings include fibrosis [1][2].\nEvidence: [1][2]", nbs)
    assert [x["refs"] for x in s] == [[1], [1, 2]]
    s = split_citations("Duct loss is seen [2, 1]. Also fibrosis [9].", nbs)
    assert [x["refs"] for x in s] == [[1, 2], []]
    assert split_citations("Lung tissue [1-2].", nbs)[0]["refs"] == [1, 2]
