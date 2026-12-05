"""D (index benchmark), E (end to end latency) and H (text queries against the image index)."""
import json
import tempfile
import time
from pathlib import Path

import faiss
import numpy as np

from .config import run_info, save_json
from .embed import normalize
from .store import build_index, set_search_params

EF_VALUES = [8, 16, 32, 64, 128, 256, 512]
NPROBE_VALUES = [1, 2, 4, 8, 16, 32, 64, 128]


def load_split_vectors(cfg, kind, split):
    emb = Path(cfg["paths"]["embeddings"])
    if kind == "images":
        vecs, ids = np.load(emb / "images.npy"), json.load(open(emb / "images_ids.json"))
    else:
        vecs, ids = np.load(emb / f"{kind}.npy"), json.load(open(emb / "qa_ids.json"))
    rows = [i for i, x in enumerate(ids) if x[0] == split]
    return np.ascontiguousarray(vecs[rows])


def synthetic(base, n, seed=42, noise=0.1):
    """n vectors made by mixing two random real vectors and adding a little noise.
    Mixing spreads the new points over the region the real data covers, instead of
    piling many near copies on each real vector."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, base.shape[1]), dtype=np.float32)
    for s in range(0, n, 50000):
        m = min(50000, n - s)
        i, j = rng.integers(0, len(base), m), rng.integers(0, len(base), m)
        a = rng.uniform(0, 1, (m, 1)).astype(np.float32)
        x = a * base[i] + (1 - a) * base[j]
        x = normalize(x)
        x += rng.standard_normal(x.shape).astype(np.float32) * (noise / np.sqrt(base.shape[1]))
        out[s:s + m] = normalize(x)
    return out


def ground_truth(base, queries, k=10):
    """Exact similarity of the k-th nearest neighbor for every query."""
    index = faiss.IndexFlatIP(base.shape[1])
    index.add(base)
    return index.search(queries, k)[0][:, -1]


def time_queries(index, queries, k=10):
    """One query at a time, single thread, like an interactive app would."""
    lat, found = [], []
    for q in queries:
        t = time.perf_counter()
        _, ids = index.search(q[None], k)
        lat.append(time.perf_counter() - t)
        found.append(ids[0])
    return np.array(found), np.array(lat) * 1000


def recall_at_k(found, kth_sim, base, queries):
    """Tie aware recall@k: a returned item counts if its true similarity is at least the
    exact k-th neighbor's. PathVQA has many identical QA texts, and plain id overlap
    would punish an index for returning a different copy of the same vector."""
    k = found.shape[1]
    hits = []
    for f, q, kth in zip(found, queries, kth_sim):
        f = f[f >= 0]
        sims = base[f] @ q
        hits.append(min(int((sims >= kth - 1e-5).sum()), k) / k)
    return float(np.mean(hits))


def sweep(base, query_sets, params, k=10, types=("flat", "hnsw", "ivf_flat", "ivf_pq")):
    """Build each index once, then sweep its search parameter for every query set."""
    rows = []
    truths = {name: ground_truth(base, q, k) for name, q in query_sets.items()}
    for index_type in types:
        variants = [dict(params)]
        if index_type == "ivf_pq":
            variants = [dict(params, pq_m=16), dict(params, pq_m=64)]
        for p in variants:
            t = time.time()
            index = build_index(base, index_type, p)
            build_s = time.time() - t
            size_mb = faiss.serialize_index(index).nbytes / 1e6
            if index_type == "flat":
                settings = [None]
            elif index_type == "hnsw":
                settings = EF_VALUES
            else:
                settings = NPROBE_VALUES
            label = index_type + (f"_m{p['pq_m']}" if index_type == "ivf_pq" else "")
            for s in settings:
                if index_type == "hnsw":
                    set_search_params(index, ef_search=s)
                elif s is not None:
                    set_search_params(index, nprobe=s)
                for qname, q in query_sets.items():
                    found, lat = time_queries(index, q, k)
                    rows.append({"index": label, "param": s, "queries": qname,
                                 "recall@10": round(recall_at_k(found, truths[qname], base, q), 4),
                                 "latency_mean_ms": round(float(lat.mean()), 4),
                                 "latency_p95_ms": round(float(np.percentile(lat, 95)), 4),
                                 "build_s": round(build_s, 2), "size_mb": round(size_mb, 2), "n": len(base)})
            print(f"  {label}: built in {build_s:.1f}s, {size_mb:.1f} MB", flush=True)
    return rows


def run_index_bench(cfg, n_synthetic=200_000, n_queries=1000):
    faiss.omp_set_num_threads(1)
    out_dir = Path(cfg["paths"]["results"])
    rng = np.random.default_rng(cfg["seed"])
    params = {k: v for k, v in cfg["index"].items() if k != "type"}

    qa_train = load_split_vectors(cfg, "qa", "train")
    qa_val = load_split_vectors(cfg, "qa", "validation")
    img_train = load_split_vectors(cfg, "images", "train")
    img_val = load_split_vectors(cfg, "images", "validation")
    qa_queries = qa_val[rng.choice(len(qa_val), n_queries, replace=False)]

    datasets = {
        "qa (real)": (qa_train, {"qa_val": qa_queries}),
        "images (real)": (img_train, {"image_val": img_val}),
        f"qa synthetic {n_synthetic // 1000}k": (synthetic(qa_train, n_synthetic, cfg["seed"]), {"qa_val": qa_queries}),
    }
    rows = []
    for name, (base, queries) in datasets.items():
        print(f"D: {name}, {len(base)} vectors", flush=True)
        for r in sweep(base, queries, params):
            rows.append({"dataset": name, **r})
    out = {"rows": rows, "params": params, "n_queries": n_queries, "run": run_info(cfg)}
    save_json(out, out_dir / "D_index_bench.json")
    write_bench_md(rows, out_dir / "D_index_bench.md")
    plot_recall_latency(rows, out_dir / "figures" / "D_recall_latency.png")
    return out


def write_bench_md(rows, path):
    lines = ["# D. Vector index benchmark", "",
             "Recall@10 against exact search (tie aware), single thread, one query at a time.", ""]
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        lines += [f"## {ds}", "", "| index | param | recall@10 | mean ms | p95 ms | build s | size MB |",
                  "|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["dataset"] == ds:
                lines.append(f"| {r['index']} | {r['param'] if r['param'] is not None else '-'} | "
                             f"{r['recall@10']:.4f} | {r['latency_mean_ms']:.3f} | {r['latency_p95_ms']:.3f} | "
                             f"{r['build_s']:.2f} | {r['size_mb']:.1f} |")
        lines.append("")
    Path(path).write_text("\n".join(lines))


def plot_recall_latency(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    sets = list(dict.fromkeys(r["dataset"] for r in rows))
    fig, axes = plt.subplots(1, len(sets), figsize=(5 * len(sets), 4))
    for ax, ds in zip(np.atleast_1d(axes), sets):
        for idx in dict.fromkeys(r["index"] for r in rows if r["dataset"] == ds):
            rs = [r for r in rows if r["dataset"] == ds and r["index"] == idx]
            ax.plot([r["latency_mean_ms"] for r in rs], [r["recall@10"] for r in rs], "o-", ms=3, label=idx)
        ax.set(xscale="log", xlabel="mean latency per query (ms)", ylabel="recall@10", title=ds, ylim=(0, 1.02))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------- H: text queries against the image index ----------

def run_crossmodal_bench(cfg, n_synthetic=200_000, n_queries=800):
    faiss.omp_set_num_threads(1)
    out_dir = Path(cfg["paths"]["results"])
    rng = np.random.default_rng(cfg["seed"])
    params = {k: v for k, v in cfg["index"].items() if k != "type"}
    img_train = load_split_vectors(cfg, "images", "train")
    img_val = load_split_vectors(cfg, "images", "validation")
    txt_val = load_split_vectors(cfg, "qa", "validation")
    img_q = img_val[rng.choice(len(img_val), min(n_queries, len(img_val)), replace=False)]
    txt_q = txt_val[rng.choice(len(txt_val), n_queries, replace=False)]
    queries = {"image queries": img_q, "text queries": txt_q}

    # how far apart the two modalities are: similarity to the nearest base vector
    gap = {}
    for name, q in queries.items():
        sims = (q @ img_train.T).max(1)
        gap[name] = {"top1_sim_mean": round(float(sims.mean()), 4)}
    centroid = normalize(img_train.mean(0, keepdims=True))[0]
    for name, q in queries.items():
        gap[name]["cos_to_image_centroid"] = round(float((q @ centroid).mean()), 4)

    rows = []
    for name, base in [("images (real)", img_train),
                       (f"images synthetic {n_synthetic // 1000}k", synthetic(img_train, n_synthetic, cfg["seed"]))]:
        print(f"H: {name}, {len(base)} vectors", flush=True)
        for r in sweep(base, queries, params, types=("hnsw", "ivf_flat")):
            rows.append({"dataset": name, **r})
    needed = {}
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        for idx in ["hnsw", "ivf_flat"]:
            for target in [0.9, 0.95, 0.99]:
                for qname in queries:
                    rs = [r for r in rows if r["dataset"] == ds and r["index"] == idx and r["queries"] == qname]
                    ok = [r["param"] for r in rs if r["recall@10"] >= target]
                    needed[f"{ds} | {idx} | recall {target} | {qname}"] = min(ok) if ok else None
    out = {"rows": rows, "modality_gap": gap, "param_needed": needed, "run": run_info(cfg)}
    save_json(out, out_dir / "H_crossmodal.json")
    lines = ["# H. Text queries against the image index", "",
             "| queries | mean top 1 similarity to a train image | mean cosine to image centroid |", "|---|---|---|"]
    for name, g in gap.items():
        lines.append(f"| {name} | {g['top1_sim_mean']:.3f} | {g['cos_to_image_centroid']:.3f} |")
    lines += ["", "Smallest efSearch (HNSW) or nprobe (IVF) that reaches the recall target:", "",
              "| dataset | index | target | image queries | text queries |", "|---|---|---|---|---|"]
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        for idx in ["hnsw", "ivf_flat"]:
            for target in [0.9, 0.95, 0.99]:
                a = needed[f"{ds} | {idx} | recall {target} | image queries"]
                b = needed[f"{ds} | {idx} | recall {target} | text queries"]
                lines.append(f"| {ds} | {idx} | {target} | {fmt_needed(a, idx)} | {fmt_needed(b, idx)} |")
    lines += ["", "Full sweep:", ""]
    lines += ["| dataset | index | param | queries | recall@10 | mean ms |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['index']} | {r['param']} | {r['queries']} | {r['recall@10']:.4f} | "
                     f"{r['latency_mean_ms']:.3f} |")
    (out_dir / "H_crossmodal.md").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sets = list(dict.fromkeys(r["dataset"] for r in rows))
    fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
    i = 0
    for ds in sets:
        for idx, xl in [("hnsw", "efSearch"), ("ivf_flat", "nprobe")]:
            ax = axes[i]
            i += 1
            for qname, style in [("image queries", "o-"), ("text queries", "s--")]:
                rs = [r for r in rows if r["dataset"] == ds and r["index"] == idx and r["queries"] == qname]
                ax.plot([r["param"] for r in rs], [r["recall@10"] for r in rs], style, ms=3, label=qname)
            ax.set(xscale="log", xlabel=xl, ylabel="recall@10", title=f"{ds}, {idx}", ylim=(0, 1.02))
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "figures" / "H_crossmodal.png", dpi=150)
    plt.close(fig)
    return out


def fmt_needed(v, idx):
    if v is None:
        return "not reached"
    smallest = EF_VALUES[0] if idx == "hnsw" else NPROBE_VALUES[0]
    return f"<= {v}" if v == smallest else str(v)


# ---------- E: end to end latency ----------

def run_latency_bench(cfg, n_images=20, models=None):
    from .data import load_records
    from .rag import Pipeline
    out_dir = Path(cfg["paths"]["results"])
    models = models or [cfg["generation"]["model"], cfg["generation"]["demo_model"]]
    test = [r for r in load_records(cfg["paths"]["records"]) if r["split"] == "test"]
    rng = np.random.default_rng(cfg["seed"])
    picks = [test[i] for i in rng.choice(len(test), n_images, replace=False)]
    results = {}
    pipe = Pipeline(cfg, backend="extractive")
    pipe.embed_image(picks[0]["path"])  # warm up MPS
    for model in models:
        # a fresh cache folder so every call really goes to the model
        cfg_local = json.loads(json.dumps(cfg))
        cfg_local["paths"]["cache"] = tempfile.mkdtemp()
        pipe.cfg = cfg_local
        pipe.set_generator("ollama", model)
        pipe.generator.generate("hi", max_tokens=1)  # load the model into memory first
        steps = {"embed": [], "search": [], "generate_description": [], "answer_total": []}
        for r in picks:
            res = pipe.describe(r["path"], allow_abstain=False)
            for s in ["embed", "search"]:
                steps[s].append(res["timings"][s])
            steps["generate_description"].append(res["timings"]["generate"])
            t = time.time()
            pipe.ask(r["path"], "what does this image show?")
            steps["answer_total"].append(time.time() - t)
        results[model] = {s: {"mean_s": round(float(np.mean(v)), 4), "p95_s": round(float(np.percentile(v, 95)), 4)}
                          for s, v in steps.items()}
        print(f"E: {model}: {results[model]}", flush=True)
    pipe.cfg = cfg
    out = {"n_images": n_images, "index": pipe.images.index_type, "results": results, "run": run_info(cfg)}
    save_json(out, out_dir / "E_latency.json")
    lines = [f"# E. End to end latency ({n_images} test images, {pipe.images.index_type} index)", "",
             "| model | embed | search | describe (LLM) | ask (total) |", "|---|---|---|---|---|"]
    for m, r in results.items():
        lines.append(f"| {m} | " + " | ".join(f"{r[s]['mean_s'] * 1000:.1f} ms (p95 {r[s]['p95_s'] * 1000:.1f})"
                                              if r[s]["mean_s"] < 1 else
                                              f"{r[s]['mean_s']:.2f} s (p95 {r[s]['p95_s']:.2f})"
                                              for s in ["embed", "search", "generate_description", "answer_total"])
                     + " |")
    (out_dir / "E_latency.md").write_text("\n".join(lines) + "\n")
    return out
