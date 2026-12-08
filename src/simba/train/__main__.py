"""CLI: python -m simba.train --config configs/model_s0.yaml"""
import argparse

import yaml

from .trainer import train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    with open(ap.parse_args().config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    _, _, info = train(cfg, on_progress=lambda e: print({k: v for k, v in e.items() if k != "sample"},
                                                        e.get("sample", "")))
    print(info)


if __name__ == "__main__":
    main()
