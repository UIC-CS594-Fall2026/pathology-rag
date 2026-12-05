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


if __name__ == "__main__":
    main()
