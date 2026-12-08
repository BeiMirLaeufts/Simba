"""train(cfg, on_progress) nach docs/08_SCHNITTSTELLEN.md §5."""
from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..model import Simba, SimbaConfig
from ..tokenizer import BPETokenizer

SAMPLE_PROMPT = "Es war einmal"


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _tokens(tok: BPETokenizer, path: Path) -> np.ndarray:
    cache = path.with_name(f"{path.stem}.{tok.fingerprint()}.npy")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return np.load(cache)
    arr = tok.encode_array(path.read_text(encoding="utf-8")).astype(np.uint16 if tok.vocab_size < 65536 else np.int32)
    np.save(cache, arr)
    return arr


def _lr(step: int, base: float, warmup: int, max_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def train(cfg: dict, on_progress: Callable[[dict], None] | None = None) -> tuple[Simba, BPETokenizer, dict[str, Any]]:
    mc, tc, dc = dict(cfg.get("model", {})), dict(cfg.get("train", {})), dict(cfg.get("data", {}))
    seed = int(tc.get("seed", cfg.get("seed", 42)))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = pick_device(tc.get("device", "auto"))
    out_dir = Path(cfg.get("out_dir", "runs/default"))
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = Path(dc.get("corpus_dir", "data/corpus"))
    vocab_size = int(dc.get("vocab_size", mc.get("vocab_size", 4096)))
    mc["vocab_size"] = vocab_size

    # Tokenizer
    tok_path = Path(dc["tokenizer_path"]) if dc.get("tokenizer_path") else out_dir / "tokenizer.json"
    if tok_path.exists():
        tok = BPETokenizer.load(tok_path)
        mc["vocab_size"] = tok.vocab_size
    else:
        tok = BPETokenizer.train((corpus / "train.txt").read_text(encoding="utf-8"), vocab_size)
        tok.save(tok_path)
    train_ids = _tokens(tok, corpus / "train.txt")
    val_ids = _tokens(tok, corpus / "val.txt")

    mcfg = SimbaConfig(**{k: mc[k] for k in ["vocab_size", "d_model", "n_layer", "n_head", "context", "ffn_hidden"] if k in mc})
    model = Simba(mcfg).to(device)
    T = mcfg.context
    bs = int(tc.get("batch_size", 32))
    base_lr = float(tc.get("lr", 3e-3))
    warmup = int(tc.get("warmup_steps", 100))
    max_steps = int(tc.get("max_steps", 2000))
    eval_every = int(tc.get("eval_every", 200))
    eval_iters = int(tc.get("eval_iters", 20))
    sample_every = int(tc.get("sample_every_evals", 3))
    max_minutes = tc.get("max_minutes")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=base_lr, betas=(0.9, 0.95), fused=(device == "cuda"))
    ckpt_path = out_dir / "ckpt.pt"
    step = 0
    if cfg.get("resume", True) and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = int(ck["step"])

    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else contextlib.nullcontext()

    def batch(data: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(data) - T - 1
        if n <= 0:
            raise ValueError("Korpus kürzer als context")
        ix = rng.integers(0, n, bs)
        x = torch.from_numpy(np.stack([data[i:i + T] for i in ix]).astype(np.int64))
        y = torch.from_numpy(np.stack([data[i + 1:i + 1 + T] for i in ix]).astype(np.int64))
        return x.to(device), y.to(device)

    @torch.no_grad()
    def evaluate() -> tuple[float, float]:
        model.eval()
        res = []
        for data in (train_ids, val_ids):
            ls = []
            for _ in range(eval_iters):
                x, y = batch(data)
                with amp:
                    ls.append(model(x, y)[1].item())
            res.append(float(np.mean(ls)))
        model.train()
        return res[0], res[1]

    def save() -> None:
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "cfg": cfg}, ckpt_path)

    t0 = time.time()
    val_loss = float("nan")
    n_evals = 0
    model.train()
    try:
        while step < max_steps:
            lr = _lr(step, base_lr, warmup, max_steps)
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = batch(train_ids)
            with amp:
                _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            timeout = max_minutes is not None and (time.time() - t0) / 60 >= float(max_minutes)
            if step % eval_every == 0 or step == max_steps or timeout:
                tr, val_loss = evaluate()
                n_evals += 1
                entry: dict[str, Any] = {"step": step, "train_loss": round(tr, 4), "val_loss": round(val_loss, 4),
                                         "lr": lr, "tokens_seen": step * bs * T, "time": _now()}
                if n_evals % sample_every == 1 or sample_every == 1 or step == max_steps:
                    model.eval()
                    idx = torch.tensor([tok.encode(SAMPLE_PROMPT)], device=device)
                    out = model.generate(idx, 80)[0].tolist()
                    model.train()
                    entry["sample"] = {"prompt": SAMPLE_PROMPT, "text": tok.decode(out)}
                save()
                if on_progress:
                    on_progress(entry)
            if timeout:
                break
    except KeyboardInterrupt:
        save()
    else:
        save()
    model.eval()
    return model, tok, {"params": model.num_params(), "step": step, "val_loss": val_loss, "device": device}
