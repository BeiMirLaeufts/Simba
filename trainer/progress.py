"""Schreibt progress/runs/<run_id>.json nach docs/08_SCHNITTSTELLEN.md §4."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")  # noqa: UP017 (Py3.10)


def make_run_id(user: str, stage: str, when: datetime | None = None) -> str:
    when = when or datetime.now()  # noqa: DTZ005 – lokale Uhrzeit gewollt
    return f"{when:%Y-%m-%d_%H%M}_{user}_{stage}"


class ProgressWriter:
    def __init__(self, repo: Path, run_id: str, user: str, machine: str, device: str,
                 model: dict[str, Any], max_steps: int) -> None:
        self.path = repo / "progress" / "runs" / f"{run_id}.json"
        t = now_iso()
        self.data: dict[str, Any] = {
            "run_id": run_id, "user": user, "machine": machine, "device": device,
            "model": dict(model), "status": "running", "started_at": t, "updated_at": t,
            "step": 0, "max_steps": int(max_steps), "tokens_seen": 0,
            "train_loss": None, "val_loss": None, "history": [], "samples": [],
        }
        self.write()

    def update(self, ev: dict[str, Any]) -> None:
        d = self.data
        step = int(ev.get("step", d["step"]))
        d["step"] = step
        for k in ("train_loss", "val_loss"):
            if ev.get(k) is not None:
                d[k] = float(ev[k])
        if ev.get("tokens_seen") is not None:
            d["tokens_seen"] = int(ev["tokens_seen"])
        if ev.get("max_steps") is not None:
            d["max_steps"] = int(ev["max_steps"])
        if ev.get("device"):
            d["device"] = ev["device"]
        if ev.get("params"):
            d["model"]["params"] = int(ev["params"])
        d["history"].append({"step": step, "train_loss": d["train_loss"], "val_loss": d["val_loss"],
                             "lr": ev.get("lr"), "time": now_iso()})
        s = ev.get("sample")
        if isinstance(s, dict) and s.get("text") is not None:
            d["samples"].append({"step": step, "prompt": s.get("prompt", ""), "text": s["text"]})
        elif isinstance(s, str):
            d["samples"].append({"step": step, "prompt": ev.get("prompt", ""), "text": s})
        self.write()

    def finish(self, status: str) -> None:
        self.data["status"] = status
        self.write()

    def write(self) -> None:
        self.data["updated_at"] = now_iso()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)
