"""CLI: python -m simba.data --sources gutenberg_de,wikipedia_de --max-mb 20"""
from __future__ import annotations

import argparse

from . import AVAILABLE_SOURCES, prepare


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m simba.data", description="Trainingskorpus laden und säubern.")
    p.add_argument("--sources", default="sample", help=f"Komma-Liste aus {', '.join(AVAILABLE_SOURCES)}")
    p.add_argument("--max-mb", type=float, default=50)
    p.add_argument("--corpus-dir", default="data/corpus")
    p.add_argument("--val-fraction", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="auch bei vollständigem Korpus neu erzeugen")
    a = p.parse_args(argv)
    prepare({"corpus_dir": a.corpus_dir, "sources": a.sources, "max_mb": a.max_mb,
             "val_fraction": a.val_fraction, "seed": a.seed, "force": a.force})


if __name__ == "__main__":
    main()
