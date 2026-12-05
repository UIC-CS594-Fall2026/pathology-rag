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


if __name__ == "__main__":
    main()
