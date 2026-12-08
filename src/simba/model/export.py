"""Web-Export (Format simba-web-v1) nach docs/08_SCHNITTSTELLEN.md §3."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from ..tokenizer import BPETokenizer
from .simba import Simba, SimbaConfig


def _ordered_tensors(model: Simba) -> list[tuple[str, torch.Tensor]]:
    out = [("tok_emb", model.tok_emb.weight)]
    for i, L in enumerate(model.layers):
        for n in ["attn_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w2", "w3"]:
            out.append((f"layers.{i}.{n}", getattr(L, n).weight))
    out.append(("final_norm", model.final_norm.weight))
    return out


def export_web(model: Simba, tokenizer: BPETokenizer, out_dir: str | Path, meta: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    c = model.cfg
    meta = dict(meta or {})
    conf = {"format": "simba-web-v1", "vocab_size": c.vocab_size, "d_model": c.d_model,
            "n_layer": c.n_layer, "n_head": c.n_head, "context": c.context, "ffn_hidden": c.ffn_hidden,
            "run_id": meta.get("run_id", out.name), "user": meta.get("user", ""),
            "step": meta.get("step", 0), "val_loss": meta.get("val_loss"),
            "created_at": meta.get("created_at", datetime.now(UTC).isoformat(timespec="seconds"))}
    (out / "config.json").write_text(json.dumps(conf, indent=1), encoding="utf-8")
    tokenizer.save(out / "tokenizer.json")
    with open(out / "weights.bin", "wb") as f:
        f.writelines(t.detach().float().cpu().contiguous().numpy().astype("<f4").tobytes() for _, t in _ordered_tensors(model))
    return out


def load_web(path: str | Path) -> tuple[Simba, BPETokenizer, dict]:
    p = Path(path)
    conf = json.loads((p / "config.json").read_text(encoding="utf-8"))
    cfg = SimbaConfig(**{k: conf[k] for k in ["vocab_size", "d_model", "n_layer", "n_head", "context", "ffn_hidden"]})
    model = Simba(cfg)
    flat = np.fromfile(p / "weights.bin", dtype="<f4")
    off = 0
    with torch.no_grad():
        for _, t in _ordered_tensors(model):
            n = t.numel()
            t.copy_(torch.from_numpy(flat[off:off + n].copy()).view_as(t))
            off += n
    assert off == flat.size, "weights.bin hat falsche Größe"
    model.eval()
    return model, BPETokenizer.load(p / "tokenizer.json"), conf
