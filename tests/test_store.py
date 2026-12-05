import numpy as np
import pytest

from pathology_rag.embed import normalize
from pathology_rag.store import INDEX_TYPES, VectorStore

ORGANS = ["respiratory", "urinary", "hepatobiliary", "nervous"]


def make_store(index_type="flat", n=600, dim=32, prefilter_max_rows=50):
    rng = np.random.default_rng(0)
    vecs = normalize(rng.standard_normal((n, dim)))
    metas = []
    for i in range(n):
        # organ "nervous" is rare (5 rows), "respiratory" is common
        organ = "nervous" if i < 5 else ORGANS[i % 3]
        metas.append({"item_id": f"img{i}", "image_id": f"img{i}", "split": "train", "organs": [organ],
                      "text": f"item {i}"})
    params = {"prefilter_max_rows": prefilter_max_rows, "ivf_nlist": 16, "ivf_nprobe": 16, "pq_m": 8,
              "hnsw_ef_search": 128}
    store = VectorStore(dim, index_type, params, "fake")
    store.add(vecs, metas)
    return store, vecs, metas


@pytest.mark.parametrize("index_type", INDEX_TYPES)
def test_search_finds_itself(index_type):
    store, vecs, _ = make_store(index_type)
    res = store.search(vecs[:20], k=5)
    hits = sum(r[0][1]["item_id"] == f"img{i}" for i, r in enumerate(res))
    # exact for flat, near exact for the approximate ones at these settings
    assert hits >= (20 if index_type == "flat" else 16)
    assert all(len(r) == 5 for r in res)


def test_prefilter_path_for_rare_organ():
    store, vecs, _ = make_store()
    res = store.search(vecs[100], k=10, filters={"organ": "nervous"})[0]
    assert store.last_path == "prefilter"
    assert len(res) == 5  # only 5 rows have this organ
    assert all("nervous" in m["organs"] for _, m in res)


def test_postfilter_path_matches_exact_filtered_search():
    store, vecs, metas = make_store(prefilter_max_rows=50)
    q = vecs[7]
    res = store.search(q, k=10, filters={"organ": "urinary"})[0]
    assert store.last_path == "postfilter"
    assert len(res) == 10 and all("urinary" in m["organs"] for _, m in res)
    rows = [i for i, m in enumerate(metas) if m["organs"] == ["urinary"]]
    exact = sorted(rows, key=lambda i: -float(vecs[i] @ q))[:10]
    assert [m["item_id"] for _, m in res] == [f"img{i}" for i in exact]


def test_exclude_filter_and_get():
    store, vecs, _ = make_store()
    res = store.search(vecs[3], k=3, filters={"exclude_image_ids": ["img3"]})[0]
    assert all(m["item_id"] != "img3" for _, m in res)
    got = store.get(["img10", "img11"])
    assert {g["item_id"] for g in got} == {"img10", "img11"}


@pytest.mark.parametrize("index_type", ["hnsw", "ivf_pq"])
def test_save_and_load(tmp_path, index_type):
    store, vecs, _ = make_store(index_type)
    before = store.search(vecs[:5], k=5)
    store.save(tmp_path / "col")
    loaded = VectorStore.load(tmp_path / "col")
    after = loaded.search(vecs[:5], k=5)
    assert [[m["item_id"] for _, m in r] for r in before] == [[m["item_id"] for _, m in r] for r in after]
    assert loaded.get(["img0"])[0]["organs"] == ["nervous"]


def test_tie_aware_recall_counts_duplicate_vectors():
    from pathology_rag.bench import ground_truth, recall_at_k
    base = normalize(np.vstack([np.ones((15, 8)), np.random.default_rng(1).standard_normal((50, 8))]))
    q = base[:1]
    kth = ground_truth(base, q, k=10)
    # rows 0..14 are identical, so any 10 of them are a correct answer
    assert recall_at_k(np.array([list(range(5, 15))]), kth, base, q) == 1.0
    assert recall_at_k(np.array([list(range(20, 30))]), kth, base, q) < 0.5
