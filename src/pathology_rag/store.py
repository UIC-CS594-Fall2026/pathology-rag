import json
import logging
import math
import sqlite3
import time
from pathlib import Path

import faiss
import numpy as np

log = logging.getLogger(__name__)

INDEX_TYPES = ["flat", "hnsw", "ivf_flat", "ivf_pq"]


def build_index(vectors, index_type, params):
    """Build a FAISS index over L2 normalized vectors, scored by inner product (= cosine)."""
    n, dim = vectors.shape
    ip = faiss.METRIC_INNER_PRODUCT
    if index_type == "flat":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, params.get("hnsw_m", 32), ip)
        index.hnsw.efConstruction = params.get("hnsw_ef_construction", 200)
    elif index_type in ("ivf_flat", "ivf_pq"):
        nlist = params.get("ivf_nlist") or max(1, int(4 * math.sqrt(n)))
        nlist = min(nlist, n)
        quantizer = faiss.IndexFlatIP(dim)
        if index_type == "ivf_flat":
            index = faiss.IndexIVFFlat(quantizer, dim, nlist, ip)
        else:
            index = faiss.IndexIVFPQ(quantizer, dim, nlist, params.get("pq_m", 16), params.get("pq_bits", 8), ip)
        index.train(vectors)
    else:
        raise ValueError(f"unknown index type {index_type}")
    index.add(vectors)
    return index


def set_search_params(index, ef_search=None, nprobe=None):
    if ef_search is not None and hasattr(index, "hnsw"):
        index.hnsw.efSearch = ef_search
    if nprobe is not None and hasattr(index, "nprobe"):
        index.nprobe = nprobe


class VectorStore:
    """One collection: a FAISS index plus a SQLite table with the metadata of each row.

    Row i of the SQLite table is vector i in FAISS. It also keeps the raw vectors so
    filtered queries that keep few rows can run exact search on just those rows.
    """

    def __init__(self, dim, index_type="hnsw", params=None, embedding_model=""):
        self.dim = dim
        self.index_type = index_type
        self.params = dict(params or {})
        self.embedding_model = embedding_model
        self.index = None
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self._create_tables()
        self.build_seconds = 0.0
        self.last_path = None  # which filter strategy ran last, for logging and tests

    def _create_tables(self):
        self.db.execute("""CREATE TABLE IF NOT EXISTS items (
            row INTEGER PRIMARY KEY, item_id TEXT, image_id TEXT, split TEXT, text TEXT, extra TEXT)""")
        self.db.execute("CREATE TABLE IF NOT EXISTS organs (row INTEGER, organ TEXT)")
        self.db.execute("CREATE INDEX IF NOT EXISTS organ_idx ON organs(organ)")
        self.db.execute("CREATE INDEX IF NOT EXISTS item_idx ON items(item_id)")

    def __len__(self):
        return len(self.vectors)

    def add(self, vectors, metas):
        """metas: dicts with item_id, image_id, split, organs (list), text, and anything else."""
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        assert vectors.shape[1] == self.dim and len(vectors) == len(metas)
        start = len(self.vectors)
        for i, m in enumerate(metas):
            row = start + i
            extra = {k: v for k, v in m.items() if k not in ("item_id", "image_id", "split", "text", "organs")}
            self.db.execute("INSERT INTO items VALUES (?,?,?,?,?,?)",
                            (row, m["item_id"], m.get("image_id"), m.get("split"), m.get("text", ""),
                             json.dumps(extra)))
            self.db.executemany("INSERT INTO organs VALUES (?,?)", [(row, o) for o in m.get("organs", [])])
        self.db.commit()
        self.vectors = np.concatenate([self.vectors, vectors])
        # rebuild rather than append so IVF centroids fit the whole collection
        t = time.time()
        self.index = build_index(self.vectors, self.index_type, self.params)
        self.build_seconds = time.time() - t
        self.configure()

    def configure(self, ef_search=None, nprobe=None):
        set_search_params(self.index, ef_search or self.params.get("hnsw_ef_search", 64),
                          nprobe or self.params.get("ivf_nprobe", 8))

    def _rows_to_meta(self, rows):
        if not rows:
            return {}
        q = f"SELECT row, item_id, image_id, split, text, extra FROM items WHERE row IN ({','.join('?' * len(rows))})"
        out = {}
        for row, item_id, image_id, split, text, extra in self.db.execute(q, [int(r) for r in rows]):
            out[row] = {"row": row, "item_id": item_id, "image_id": image_id, "split": split, "text": text,
                        **json.loads(extra)}
        for row, organ in self.db.execute(
                f"SELECT row, organ FROM organs WHERE row IN ({','.join('?' * len(rows))})", [int(r) for r in rows]):
            out[row].setdefault("organs", []).append(organ)
        for m in out.values():
            m.setdefault("organs", [])
        return out

    def get(self, item_ids):
        q = f"SELECT row FROM items WHERE item_id IN ({','.join('?' * len(item_ids))})"
        rows = [r for (r,) in self.db.execute(q, list(item_ids))]
        metas = self._rows_to_meta(rows)
        return [metas[r] for r in rows]

    def filter_rows(self, filters):
        """Rows that pass a filter like {"organ": "respiratory", "split": "train"}."""
        sql, args = "SELECT row FROM items WHERE 1=1", []
        if filters.get("organ"):
            sql += " AND row IN (SELECT row FROM organs WHERE organ = ?)"
            args.append(filters["organ"])
        if filters.get("split"):
            sql += " AND split = ?"
            args.append(filters["split"])
        if filters.get("exclude_image_ids"):
            ids = list(filters["exclude_image_ids"])
            sql += f" AND image_id NOT IN ({','.join('?' * len(ids))})"
            args.extend(ids)
        return np.array([r for (r,) in self.db.execute(sql, args)], dtype=np.int64)

    def search(self, queries, k=10, filters=None):
        """Returns one list per query of (score, meta) pairs, best first."""
        queries = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        k = min(k, len(self))
        if not filters:
            self.last_path = "ann"
            scores, rows = self.index.search(queries, k)
            return self._package(scores, rows)

        allowed = self.filter_rows(filters)
        if len(allowed) == 0:
            self.last_path = "empty"
            return [[] for _ in queries]
        if len(allowed) <= self.params.get("prefilter_max_rows", 2000):
            # selective filter: exact search over only the rows that pass
            self.last_path = "prefilter"
            sims = queries @ self.vectors[allowed].T
            kk = min(k, len(allowed))
            top = np.argsort(-sims, axis=1)[:, :kk]
            return self._package(np.take_along_axis(sims, top, 1), allowed[top])

        # broad filter: ANN search with over fetch, then drop rows that fail the filter
        self.last_path = "postfilter"
        allowed_set = set(allowed.tolist())
        results = []
        for q in queries:
            fetch = k * 4
            while True:
                fetch = min(fetch, len(self))
                scores, rows = self.index.search(q[None], fetch)
                keep = [(s, r) for s, r in zip(scores[0], rows[0]) if r in allowed_set]
                if len(keep) >= k or fetch >= len(self):
                    break
                fetch *= 2
            keep = keep[:k]
            results.append(self._package(np.array([[s for s, _ in keep]]), np.array([[r for _, r in keep]]))[0])
        return results

    def _package(self, scores, rows):
        metas = self._rows_to_meta([r for r in np.unique(rows) if r >= 0])
        return [[(float(s), metas[int(r)]) for s, r in zip(srow, rrow) if r >= 0]
                for srow, rrow in zip(scores, rows)]

    def index_bytes(self):
        return int(faiss.serialize_index(self.index).nbytes)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        np.save(path / "vectors.npy", self.vectors)
        disk = sqlite3.connect(path / "meta.sqlite")
        disk.execute("DROP TABLE IF EXISTS items")
        disk.execute("DROP TABLE IF EXISTS organs")
        disk.commit()
        self.db.backup(disk)
        disk.close()
        manifest = {"dim": self.dim, "metric": "inner_product", "index_type": self.index_type,
                    "params": self.params, "embedding_model": self.embedding_model, "count": len(self),
                    "build_seconds": round(self.build_seconds, 3), "index_bytes": self.index_bytes(),
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(path / "manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)

    @classmethod
    def load(cls, path):
        path = Path(path)
        with open(path / "manifest.json") as f:
            m = json.load(f)
        store = cls(m["dim"], m["index_type"], m["params"], m["embedding_model"])
        store.index = faiss.read_index(str(path / "index.faiss"))
        store.vectors = np.load(path / "vectors.npy")
        disk = sqlite3.connect(path / "meta.sqlite")
        disk.backup(store.db)
        disk.close()
        store.build_seconds = m.get("build_seconds", 0.0)
        store.configure()
        return store


def build_collections(cfg, records, emb_dir, index_type=None, splits=("train",), image_subset=None):
    """Build the `images` and `qa` collections from saved embeddings (train split by default)."""
    from .embed import qa_text
    emb_dir = Path(emb_dir)
    params = dict(cfg["index"])
    index_type = index_type or params.pop("type")
    params.pop("type", None)
    model = cfg["embedding"]["model"]
    rec_by_key = {(r["split"], r["id"]): r for r in records}

    img_vecs = np.load(emb_dir / "images.npy")
    img_ids = json.load(open(emb_dir / "images_ids.json"))
    keep = [i for i, (s, iid) in enumerate(img_ids)
            if s in splits and (image_subset is None or iid in image_subset)]
    images = VectorStore(img_vecs.shape[1], index_type, params, model)
    metas = []
    for i in keep:
        r = rec_by_key[tuple(img_ids[i])]
        metas.append({"item_id": r["id"], "image_id": r["id"], "split": r["split"], "organs": r["organs"],
                      "text": r["path"], "path": r["path"], "n_qa": len(r["qa"])})
    images.add(img_vecs[keep], metas)

    qa_vecs = np.load(emb_dir / "qa.npy")
    qa_ids = json.load(open(emb_dir / "qa_ids.json"))
    keep = [i for i, (s, iid, j) in enumerate(qa_ids)
            if s in splits and (image_subset is None or iid in image_subset)]
    qa = VectorStore(qa_vecs.shape[1], index_type, params, model)
    metas = []
    for i in keep:
        s, iid, j = qa_ids[i]
        r = rec_by_key[(s, iid)]
        pair = r["qa"][j]
        metas.append({"item_id": f"{iid}:{j}", "image_id": iid, "split": s, "organs": r["organs"],
                      "text": qa_text(pair["q"], pair["a"]), "q": pair["q"], "a": pair["a"], "type": pair["type"],
                      "qa_index": j})
    qa.add(qa_vecs[keep], metas)
    return images, qa
