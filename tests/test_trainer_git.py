"""Tests fuer trainer.gitsync und trainer.progress (docs/08_SCHNITTSTELLEN.md §4)."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trainer import gitsync
from trainer.progress import ProgressWriter, make_run_id


def git(cwd: Path, *a: str) -> str:
    return subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def two_clones(tmp_path: Path):
    bare = tmp_path / "remote.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    seed = tmp_path / "seed"
    git(tmp_path, "clone", str(bare), str(seed))
    for c in (seed,):
        git(c, "config", "user.email", "t@t"); git(c, "config", "user.name", "t")
    (seed / "README.md").write_text("x")
    git(seed, "add", "."); git(seed, "commit", "-m", "init"); git(seed, "push", "origin", "HEAD:main")
    clones = []
    for n in ("alex", "ben"):
        c = tmp_path / n
        git(tmp_path, "clone", str(bare), str(c))
        git(c, "config", "user.email", f"{n}@t"); git(c, "config", "user.name", n)
        clones.append(c)
    return bare, clones


def test_concurrent_push_both_land(two_clones):
    bare, (a, b) = two_clones
    for c, n in ((a, "alex"), (b, "ben")):
        (c / "progress" / "runs").mkdir(parents=True)
        (c / "progress" / "runs" / f"{n}.json").write_text("{}")
        (c / "unrelated.txt").write_text("darf nicht gestaged werden")
        assert gitsync.commit_paths(c, f"Fortschritt {n} step 1")
    results = {}
    ts = [threading.Thread(target=lambda c=c: results.__setitem__(c.name, gitsync.push_with_retry(c)))
          for c in (a, b)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert all(results.values()), results
    log = git(bare, "log", "--format=%s", "main")
    assert "Fortschritt alex step 1" in log and "Fortschritt ben step 1" in log
    files = git(bare, "ls-tree", "-r", "--name-only", "main")
    assert "progress/runs/alex.json" in files and "progress/runs/ben.json" in files
    assert "unrelated.txt" not in files


def test_sequential_conflict_retry(two_clones):
    _, (a, b) = two_clones
    for c, n in ((a, "alex"), (b, "ben")):
        (c / "models").mkdir(); (c / "models" / f"{n}.txt").write_text(n)
        gitsync.commit_paths(c, n)
    assert gitsync.push_with_retry(a)
    assert gitsync.push_with_retry(b)  # erst abgelehnt, dann rebase + push


def test_sync_never_raises_without_remote(tmp_path: Path):
    git(tmp_path, "init")
    git(tmp_path, "config", "user.email", "t@t"); git(tmp_path, "config", "user.name", "t")
    (tmp_path / "progress").mkdir(); (tmp_path / "progress" / "x.json").write_text("{}")
    assert gitsync.sync(tmp_path, "m", push=True, log=lambda *_: None) is False
    assert "m" in git(tmp_path, "log", "--format=%s")


def test_progress_schema(tmp_path: Path):
    rid = make_run_id("alex", "s0")
    assert rid.endswith("_alex_s0") and len(rid.split("_")[0]) == 10
    pw = ProgressWriter(tmp_path, rid, "alex", "Gaming-PC", "cuda",
                        {"n_layer": 4, "d_model": 128, "n_head": 4, "context": 256, "vocab_size": 4096}, 5000)
    pw.update({"step": 200, "train_loss": 5.1, "val_loss": 5.3, "lr": 0.003, "tokens_seen": 1000, "params": 1050000})
    pw.update({"step": 400, "train_loss": 4.0, "val_loss": 4.2, "lr": 0.003,
               "sample": {"prompt": "Es war einmal", "text": "Es war einmal ein"}})
    pw.finish("finished")
    d = json.loads((tmp_path / "progress" / "runs" / f"{rid}.json").read_text(encoding="utf-8"))
    for k in ("run_id", "user", "machine", "device", "model", "status", "started_at", "updated_at",
              "step", "max_steps", "tokens_seen", "train_loss", "val_loss", "history", "samples"):
        assert k in d
    assert d["status"] == "finished" and d["step"] == 400 and d["val_loss"] == 4.2
    assert d["model"]["params"] == 1050000
    assert [h["step"] for h in d["history"]] == [200, 400]
    assert set(d["history"][0]) == {"step", "train_loss", "val_loss", "lr", "time"}
    assert d["samples"] == [{"step": 400, "prompt": "Es war einmal", "text": "Es war einmal ein"}]


def test_dry_run_end_to_end(two_clones, monkeypatch):
    """Komplettlauf --dry-run in einem Klon: Progress + models + latest werden gepusht."""
    bare, (a, _) = two_clones
    import shutil
    shutil.copytree(Path(__file__).resolve().parent.parent / "trainer", a / "trainer",
                    ignore=shutil.ignore_patterns("config.local.json", "__pycache__"))
    (a / "configs").mkdir()
    (a / "configs" / "model_s0.yaml").write_text(
        "model: {n_layer: 1, d_model: 8, n_head: 1, context: 8, vocab_size: 300}\n"
        "train: {max_steps: 400, eval_every: 100, lr: 0.001}\n_dry_delay: 0\n")
    r = subprocess.run([sys.executable, "-m", "trainer", "--dry-run", "-y", "--user", "alex",
                        "--push-every", "0"], cwd=a, capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    files = git(bare, "ls-tree", "-r", "--name-only", "main")
    assert "models/latest.json" in files and "progress/runs/" in files
    assert "trainer/app.py" not in files  # nur progress/ und models/ gestaged
