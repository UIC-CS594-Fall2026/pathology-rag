import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from pathology_rag.config import load_config, set_seed  # noqa: E402

COMMANDS = ["prepare", "embed", "index", "describe", "ask", "search", "app", "eval", "bench"]


def main():
    parser = argparse.ArgumentParser(description="Pathology image RAG over PathVQA")
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", default=None)
    args, rest = parser.parse_known_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    globals()["cmd_" + args.command](cfg, rest)


def cmd_prepare(cfg, rest):
    from pathology_rag.data import organ_spot_check, prepare
    p = argparse.ArgumentParser()
    p.add_argument("--max-per-split", type=int, default=None)
    a = p.parse_args(rest)
    records, stats = prepare(cfg, a.max_per_split)
    print("cross split duplicates:", stats["cross_split_exact_duplicates"])
    print("thumbnail matches:", stats["cross_split_thumbnail_matches"])
    for split, s in stats["splits"].items():
        print(f"{split}: organ tag coverage {s['organ_tag_coverage']}")
    print("\nspot check of organ tags:")
    for line in organ_spot_check(records):
        print(" ", line[:200])


def cmd_embed(cfg, rest):
    from pathology_rag.config import ROOT, run_info, save_json
    from pathology_rag.data import load_records
    from pathology_rag.embed import embed_all, get_embedder
    p = argparse.ArgumentParser()
    p.add_argument("--fake", action="store_true")
    a = p.parse_args(rest)
    records = load_records(cfg["paths"]["records"])
    log = embed_all(cfg, records, get_embedder(cfg, a.fake), ROOT)
    print(log)
    log["run"] = run_info(cfg)
    save_json(log, Path(cfg["paths"]["results"]) / "embedding_log.json")

    # leakage check: test and validation images that are the same photo as a train image
    import json
    import numpy as np
    from pathology_rag.data import find_near_duplicates
    emb = Path(cfg["paths"]["embeddings"])
    vecs, ids = np.load(emb / "images.npy"), json.load(open(emb / "images_ids.json"))
    leak = {s: find_near_duplicates(records, vecs, ids, s) for s in ["validation", "test"]}
    for s, found in leak.items():
        print(f"{s}: {len(found)} near duplicates of train images")
    leak["rule"] = "PLIP cosine >= 0.97 to a train image and mean 64x64 grayscale pixel diff < 10"
    leak["run"] = run_info(cfg)
    save_json(leak, Path(cfg["paths"]["results"]) / "leakage.json")


def cmd_index(cfg, rest):
    from pathology_rag.data import load_records
    from pathology_rag.store import build_collections
    p = argparse.ArgumentParser()
    p.add_argument("--type", default=None, help="flat, hnsw, ivf_flat or ivf_pq")
    a = p.parse_args(rest)
    records = load_records(cfg["paths"]["records"])
    images, qa = build_collections(cfg, records, cfg["paths"]["embeddings"], a.type)
    for name, store in [("images", images), ("qa", qa)]:
        store.save(Path(cfg["paths"]["indexes"]) / name)
        print(f"{name}: {len(store)} vectors, {store.index_type}, built in {store.build_seconds:.2f}s, "
              f"{store.index_bytes() / 1e6:.1f} MB")


def pipeline_args(rest, extra=()):
    p = argparse.ArgumentParser()
    p.add_argument("--image", help="path to an image, or the id of a dataset image")
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--organ", default=None)
    p.add_argument("--backend", default=None, help="ollama, openai or extractive")
    p.add_argument("--model", default=None)
    p.add_argument("--fake", action="store_true", help="fake embedder, for testing without PLIP")
    for name, kw in extra:
        p.add_argument(name, **kw)
    return p.parse_args(rest)


def resolve_image(pipe, image):
    if Path(image).exists():
        return image
    for (split, iid), r in pipe.by_key.items():
        if iid.startswith(image):
            return r["path"]
    raise SystemExit(f"no image file or dataset id matching {image}")


def print_neighbors(neighbors):
    for i, nb in enumerate(neighbors, 1):
        first = next((q for q in nb["qa"] if q["type"] == "open"), nb["qa"][0] if nb["qa"] else None)
        desc = f"{first['q']} -> {first['a']}" if first else ""
        print(f"  [{i}] {nb['id']}  sim {nb['score']:.3f}  {','.join(nb['organs']) or '-'}  {desc[:80]}")


def cmd_describe(cfg, rest):
    from pathology_rag.rag import DISCLAIMER, Pipeline
    a = pipeline_args(rest)
    pipe = Pipeline(cfg, a.fake, a.backend, a.model)
    res = pipe.describe(resolve_image(pipe, a.image), a.k, {"organ": a.organ} if a.organ else None)
    print("Neighbors:")
    print_neighbors(res["neighbors"])
    print("Confidence signals:", {k: round(v, 3) for k, v in res["confidence"].items()})
    if res["abstain"]:
        print("\nNot enough similar described images to describe this one.")
    else:
        print("\n" + res["text"])
    print("\nTimings (s):", {k: round(v, 3) for k, v in res["timings"].items()})
    print(DISCLAIMER)


def cmd_ask(cfg, rest):
    from pathology_rag.rag import DISCLAIMER, Pipeline
    a = pipeline_args(rest, [("--question", {"required": True})])
    pipe = Pipeline(cfg, a.fake, a.backend, a.model)
    res = pipe.ask(resolve_image(pipe, a.image), a.question, a.k, {"organ": a.organ} if a.organ else None)
    print("Evidence:")
    for e in res["evidence"]:
        print(f"  [{e['ref']}] {e['score']:.3f}  {e['q']} -> {e['a']}")
    print(f"\nAnswer: {res['answer']}")
    print("Timings (s):", {k: round(v, 3) for k, v in res["timings"].items()})
    print(DISCLAIMER)


def cmd_search(cfg, rest):
    from pathology_rag.rag import Pipeline
    a = pipeline_args(rest, [("--text", {"required": True})])
    pipe = Pipeline(cfg, a.fake, "extractive")
    hits, secs = pipe.search_text(a.text, a.k or 10, {"organ": a.organ} if a.organ else None)
    print_neighbors(hits)
    print(f"{secs:.3f}s")


def cmd_eval(cfg, rest):
    from pathology_rag import evaluate as ev
    p = argparse.ArgumentParser()
    p.add_argument("--part", default="all", help="A, B, C, F, G, failures or all (F needs B and C first)")
    p.add_argument("--n-per-type", type=int, default=1000, help="B: yes/no and open questions each")
    p.add_argument("--extra-model", default=None, help="B: also run closed book and RAG with this Ollama model")
    p.add_argument("--extra-only", action="store_true", help="B: keep saved predictions, only add --extra-model")
    a = p.parse_args(rest)
    parts = ["A", "B", "C", "F", "G", "FAILURES"] if a.part == "all" else a.part.upper().split(",")
    for part in parts:
        print(f"== {part} ==", flush=True)
        if part == "A":
            ev.run_retrieval_eval(cfg)
        elif part == "B":
            ev.run_qa_eval(cfg, a.n_per_type, a.extra_model, a.extra_only)
        elif part == "C":
            ev.run_description_eval(cfg)
        elif part == "F":
            ev.run_abstention_eval(cfg)
        elif part == "G":
            ev.run_kb_size_eval(cfg)
        elif part == "FAILURES":
            ev.run_failure_cases(cfg)


def cmd_bench(cfg, rest):
    from pathology_rag import bench
    p = argparse.ArgumentParser()
    p.add_argument("--part", default="all", help="D, E, H or all")
    p.add_argument("--n-synthetic", type=int, default=200_000)
    a = p.parse_args(rest)
    parts = ["D", "H", "E"] if a.part == "all" else a.part.upper().split(",")
    for part in parts:
        print(f"== {part} ==", flush=True)
        if part == "D":
            bench.run_index_bench(cfg, a.n_synthetic)
        elif part == "H":
            bench.run_crossmodal_bench(cfg, a.n_synthetic)
        elif part == "E":
            bench.run_latency_bench(cfg)


def cmd_app(cfg, rest):
    import subprocess
    app = Path(__file__).parent / "app" / "streamlit_app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app), *rest])


if __name__ == "__main__":
    main()
