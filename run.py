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
    print(f"{args.command}: not implemented yet")


if __name__ == "__main__":
    main()
