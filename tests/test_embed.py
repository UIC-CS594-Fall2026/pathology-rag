import numpy as np
from PIL import Image

from pathology_rag.embed import FakeEmbedder


def test_fake_embedder_shapes_and_norms():
    emb = FakeEmbedder(dim=64)
    imgs = [Image.new("RGB", (40, 30), c) for c in [(255, 0, 0), (250, 5, 5), (0, 0, 255)]]
    v = emb.embed_images(imgs)
    assert v.shape == (3, 64)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    # two near identical reds should be closer to each other than to blue
    assert v[0] @ v[1] > v[0] @ v[2]

    t = emb.embed_texts(["liver cirrhosis", "cirrhosis of the liver", "lung tumor"])
    assert t.shape == (3, 64)
    assert t[0] @ t[1] > t[0] @ t[2]


def test_fake_embedder_is_deterministic():
    a = FakeEmbedder(dim=32).embed_texts(["kidney"])
    b = FakeEmbedder(dim=32).embed_texts(["kidney"])
    assert np.array_equal(a, b)
