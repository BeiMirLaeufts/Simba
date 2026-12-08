"""Datenbeschaffung und -säuberung, erste einfache Version. Siehe docs/02, docs/03, docs/08 §5.

``prepare(cfg)`` schreibt ``corpus_dir/train.txt``, ``val.txt`` und ``manifest.json``.
Dokumente sind in train.txt/val.txt durch die exakte Zeichenkette ``<|endoftext|>``
getrennt (``SEPARATOR``); der Text selbst enthält diese Zeichenkette nie.
"""
from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .base import SEPARATOR, Source
from .clean import Cleaner
from .config import load_quality_config, load_sources_config
from .net import PoliteClient

__all__ = ["AVAILABLE_SOURCES", "SEPARATOR", "make_source", "prepare"]

AVAILABLE_SOURCES = ("sample", "gutenberg_de", "wikipedia_de")
MANIFEST_VERSION = 1


def make_source(name: str, client: PoliteClient) -> Source:
    if name == "sample":
        from .sample import SampleSource
        return SampleSource()
    if name == "gutenberg_de":
        from .gutenberg_de import GutenbergSource
        return GutenbergSource(client)
    if name == "wikipedia_de":
        from .wikipedia_de import WikipediaSource
        return WikipediaSource(client)
    raise ValueError(f"Unbekannte Quelle: {name} (verfügbar: {', '.join(AVAILABLE_SOURCES)})")


def _request_key(cfg: dict[str, Any]) -> dict[str, Any]:
    return {k: cfg[k] for k in ("sources", "max_mb", "val_fraction", "seed")}


def _is_complete(corpus_dir: Path, key: dict[str, Any]) -> bool:
    m = corpus_dir / "manifest.json"
    if not (m.is_file() and (corpus_dir / "train.txt").is_file() and (corpus_dir / "val.txt").is_file()):
        return False
    try:
        data = json.loads(m.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(data.get("complete")) and data.get("request") == key


def prepare(cfg: dict[str, Any]) -> Path:
    """Lädt und säubert Text, schreibt train.txt, val.txt, manifest.json; liefert corpus_dir."""
    cfg = {"corpus_dir": "data/corpus", "sources": ["sample"], "max_mb": 50,
           "val_fraction": 0.01, "seed": 42, **cfg}
    if isinstance(cfg["sources"], str):
        cfg["sources"] = [s.strip() for s in cfg["sources"].split(",") if s.strip()]
    corpus_dir = Path(cfg["corpus_dir"])
    key = _request_key(cfg)
    if _is_complete(corpus_dir, key) and not cfg.get("force"):
        print(f"Korpus in {corpus_dir} ist bereits vollständig – nichts zu tun.", flush=True)
        return corpus_dir

    src_cfg = load_sources_config()
    approved = {s.get("name"): s.get("freigegeben_von") for s in src_cfg["sources"] if isinstance(s, dict)}
    client = PoliteClient(src_cfg["user_agent"], float(src_cfg["rate_limit_per_host"]))
    cleaner = Cleaner(load_quality_config())

    budget = int(float(cfg["max_mb"]) * 1_000_000)
    per_source = budget // max(len(cfg["sources"]), 1)
    docs: list[str] = []
    stats: dict[str, dict[str, Any]] = {}
    total = 0
    for name in cfg["sources"]:
        if not approved.get(name):
            print(f"HINWEIS: Quelle '{name}' ist in configs/sources.yaml noch nicht von einem "
                  "Menschen freigegeben (freigegeben_von: null).", flush=True)
        print(f"Quelle '{name}': starte (Ziel ca. {per_source / 1e6:.1f} MB) …", flush=True)
        before = Counter(cleaner.rejected)
        n_docs = n_chars = n_bytes = 0
        try:
            source = make_source(name, client)
            for raw in source.iter_documents():
                doc = cleaner(raw)
                if doc is None:
                    continue
                docs.append(doc)
                b = len(doc.encode("utf-8"))
                n_docs, n_chars, n_bytes, total = n_docs + 1, n_chars + len(doc), n_bytes + b, total + b
                if n_bytes >= per_source or total >= budget:
                    break
        except Exception as e:  # noqa: BLE001 – Quelle überspringen, nie abstürzen
            print(f"WARNUNG: Quelle '{name}' abgebrochen: {e}", flush=True)
        rejected = dict(cleaner.rejected - before)
        stats[name] = {"documents": n_docs, "chars": n_chars, "bytes": n_bytes, "rejected": rejected}
        print(f"Quelle '{name}': {n_docs} Dokumente, {n_bytes / 1e6:.2f} MB, verworfen: {rejected or 'keine'}",
              flush=True)

    rng = random.Random(cfg["seed"])
    rng.shuffle(docs)
    n_val = round(len(docs) * float(cfg["val_fraction"]))
    if len(docs) >= 2:
        n_val = min(max(n_val, 1), len(docs) - 1)
    val, train = docs[:n_val], docs[n_val:]

    corpus_dir.mkdir(parents=True, exist_ok=True)
    (corpus_dir / "manifest.json").unlink(missing_ok=True)
    for fname, part in (("train.txt", train), ("val.txt", val)):
        (corpus_dir / fname).write_text(SEPARATOR.join(part), encoding="utf-8", newline="\n")
    manifest = {
        "version": MANIFEST_VERSION, "complete": True, "request": key,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "separator": SEPARATOR,
        "sources": stats, "rejected_total": dict(cleaner.rejected),
        "train": {"documents": len(train), "chars": sum(map(len, train))},
        "val": {"documents": len(val), "chars": sum(map(len, val))},
    }
    (corpus_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Fertig: {len(train)} Trainings- und {len(val)} Validierungsdokumente in {corpus_dir}", flush=True)
    return corpus_dir
