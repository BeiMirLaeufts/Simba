"""Ablauf der Trainings-App (docs/08_SCHNITTSTELLEN.md §3–§5)."""
from __future__ import annotations

import argparse
import json
import math
import platform
import re
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import gitsync
from .progress import ProgressWriter, make_run_id, now_iso

REPO = Path(__file__).resolve().parent.parent
CONFIG_FILE = Path(__file__).resolve().parent / "config.local.json"
MAX_WEIGHTS_MB = 40
SITE = "https://beimirlaeufts.github.io/Simba/"


# ---------- Ersteinrichtung ----------
def load_local_config() -> dict[str, Any] | None:
    if CONFIG_FILE.exists():
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    return None


def setup_wizard(push: bool) -> dict[str, Any]:
    print("\n=== Ersteinrichtung ===")
    while True:
        name = input("Dein Name (kurz, nur Kleinbuchstaben a-z und Ziffern, z.B. alex): ").strip().lower()
        if re.fullmatch(r"[a-z0-9]{1,16}", name):
            break
        print("  Bitte nur a-z und 0-9, höchstens 16 Zeichen.")
    default_machine = platform.node() or "PC"
    machine = input(f"Name dieses Rechners [{default_machine}]: ").strip() or default_machine
    cfg = {"user": name, "machine": machine[:40]}
    CONFIG_FILE.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(f"  Gespeichert in {CONFIG_FILE.name}.")
    if push:
        check_push_access()
    return cfg


def check_push_access() -> bool:
    print("Prüfe Verbindung zu GitHub ...")
    ok, out = gitsync.can_reach_remote(REPO)
    if ok:
        print("  OK – GitHub ist erreichbar.")
        return True
    print("  ACHTUNG: GitHub ist nicht erreichbar oder du bist nicht angemeldet.\n"
          f"  Meldung: {out[-300:]}\n"
          "  So meldest du dich an:\n"
          "   - Windows: Git für Windows bringt den 'Git Credential Manager' mit. Führe in diesem\n"
          "     Ordner 'git push' aus – es öffnet sich ein Browserfenster zur GitHub-Anmeldung.\n"
          "   - Oder GitHub CLI installieren (https://cli.github.com) und 'gh auth login' ausführen.\n"
          "   - Dein GitHub-Konto braucht Schreibrechte auf das Simba-Repo (Einladung als Collaborator).\n"
          "  Training geht trotzdem; Ergebnisse werden dann nur lokal gespeichert.")
    return False


# ---------- Konfiguration ----------
def load_model_cfg(stage: str) -> dict[str, Any]:
    import yaml
    path = REPO / "configs" / f"model_{stage}.yaml"
    if not path.exists():
        sys.exit(f"Konfiguration {path} fehlt.")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def ask_menu(args: argparse.Namespace) -> None:
    print("\n=== Simba-Training ===")
    if args.stage is None:
        s = input("Modellgröße: [1] s0 klein/schnell  [2] s1 größer  (Enter = s0): ").strip()
        args.stage = "s1" if s in ("2", "s1") else "s0"
    if args.minutes is None:
        m = input("Maximale Laufzeit in Minuten (Enter = 60): ").strip()
        args.minutes = int(m) if m.isdigit() and int(m) > 0 else 60
    if args.sources is None:
        src = input("Datenquellen (Komma-getrennt, Enter = alle freigegebenen): ").strip()
        args.sources = src or None


# ---------- Fake-Training fuer --dry-run ----------
def fake_train(cfg: dict[str, Any], on_progress: Callable[[dict], None] | None):
    t = cfg.get("train", {})
    max_steps = int(t.get("max_steps", 2000))
    every = int(t.get("eval_every", 200))
    delay = float(cfg.get("_dry_delay", 0.2))
    deadline = time.time() + 60 * float(cfg.get("max_minutes", 1e9))
    step = 0
    for step in range(every, max_steps + 1, every):
        time.sleep(delay)
        loss = 2.5 + 6.0 * math.exp(-step / (max_steps / 3))
        ev = {"step": step, "train_loss": round(loss, 4), "val_loss": round(loss + 0.15, 4),
              "lr": t.get("lr", 3e-3), "tokens_seen": step * 32 * 256, "max_steps": max_steps,
              "device": "cpu", "params": 1_000_000}
        if step % (every * 2) == 0:
            ev["sample"] = {"prompt": "Es war einmal", "text": "Es war einmal ein Löwe namens Simba ..."}
        if on_progress:
            on_progress(ev)
        if time.time() > deadline:
            break
    return None, None, {"step": step, "val_loss": loss + 0.15, "device": "cpu", "dry_run": True}


def fake_export(model, tokenizer, out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({"format": "simba-web-v1", **meta}, indent=1), encoding="utf-8")
    (out_dir / "weights.bin").write_bytes(b"\0" * 16)
    (out_dir / "tokenizer.json").write_text('{"type":"simba-bpe-v1","merges":[]}', encoding="utf-8")


# ---------- Modell / latest ----------
def update_latest(run_id: str, val_loss: float | None) -> bool:
    if val_loss is None:
        return False
    latest = REPO / "models" / "latest.json"
    best = math.inf
    if latest.exists():
        try:
            info = json.loads(latest.read_text(encoding="utf-8"))
            cfg_path = REPO / info["path"] / "config.json"
            best = float(json.loads(cfg_path.read_text(encoding="utf-8")).get("val_loss", math.inf))
        except Exception:  # noqa: BLE001 – kaputtes latest -> ueberschreiben
            best = math.inf
    if val_loss < best:
        latest.parent.mkdir(parents=True, exist_ok=True)
        latest.write_text(json.dumps({"run_id": run_id, "path": f"models/{run_id}/"}, indent=1) + "\n",
                          encoding="utf-8")
        return True
    return False


# ---------- Hauptablauf ----------
def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m trainer", description="Simba lokal trainieren und Fortschritt hochladen.")
    p.add_argument("--stage", choices=["s0", "s1"], help="Modellgröße")
    p.add_argument("--minutes", type=int, help="maximale Laufzeit in Minuten")
    p.add_argument("--sources", help="Datenquellen, Komma-getrennt (Standard: alle freigegebenen)")
    p.add_argument("--push-every", type=float, default=10, help="höchstens alle N Minuten hochladen (Standard 10)")
    p.add_argument("--no-push", action="store_true", help="nichts pullen/pushen (Offline-Test)")
    p.add_argument("--dry-run", action="store_true", help="Fake-Training ohne torch (testet Git/Fortschritt)")
    p.add_argument("--yes", "-y", action="store_true", help="keine Rückfragen (Standardwerte)")
    p.add_argument("--user", help="Name überschreiben (sonst config.local.json)")
    p.add_argument("--machine", help="Rechnername überschreiben")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    push = not args.no_push
    sys.path.insert(0, str(REPO / "src"))

    local = load_local_config()
    if args.user:
        local = {"user": args.user, "machine": args.machine or platform.node() or "PC"}
    elif local is None:
        local = setup_wizard(push)
    user, machine = local["user"], args.machine or local.get("machine", "PC")

    if args.yes:
        args.stage = args.stage or "s0"
        args.minutes = args.minutes or 60
    else:
        ask_menu(args)

    if push:
        print("Hole neuesten Stand von GitHub (git pull) ...")
        ok, out = gitsync.pull(REPO)
        print("  OK" if ok else f"  Hinweis: pull fehlgeschlagen ({out[-200:]}). Mache trotzdem weiter.")

    cfg = load_model_cfg(args.stage)
    cfg["max_minutes"] = args.minutes
    cfg.setdefault("train", {})["max_minutes"] = args.minutes
    if args.sources:
        cfg["sources"] = [s.strip() for s in args.sources.split(",") if s.strip()]

    if args.dry_run:
        train_fn, export_fn = fake_train, fake_export
        print("TROCKENLAUF: kein echtes Training.")
    else:
        print("Bereite Trainingsdaten vor (kann beim ersten Mal dauern) ...")
        import simba.data
        simba.data.prepare(cfg)
        import simba.model
        import simba.train
        train_fn, export_fn = simba.train.train, simba.model.export_web

    run_id = make_run_id(user, args.stage)
    model_cfg = dict(cfg.get("model", {}))
    pw = ProgressWriter(REPO, run_id, user, machine, str(cfg.get("train", {}).get("device", "auto")),
                        model_cfg, int(cfg.get("train", {}).get("max_steps", 0)))
    print(f"\nLauf {run_id} gestartet. Fortschritt online: {SITE}")
    print("Zum Beenden: Strg+C drücken (Ergebnis wird trotzdem gespeichert).\n")

    last_push = [time.time()]
    push_every = args.push_every * 60

    def on_progress(ev: dict) -> None:
        try:
            pw.update(ev)
            d = pw.data
            vl = f"{d['val_loss']:.3f}" if d["val_loss"] is not None else "-"
            tl = f"{d['train_loss']:.3f}" if d["train_loss"] is not None else "-"
            print(f"  Schritt {d['step']}/{d['max_steps']}  Loss {tl}  Val {vl}")
            if d["samples"] and d["samples"][-1]["step"] == d["step"]:
                print(f"    Beispiel: {d['samples'][-1]['text'][:120]!r}")
            if time.time() - last_push[0] >= push_every:
                last_push[0] = time.time()
                print("  Lade Fortschritt hoch ...")
                gitsync.sync(REPO, f"Fortschritt {run_id} step {d['step']}", push=push)
        except Exception as e:  # noqa: BLE001 – Training nie abbrechen
            print(f"  (Fehler beim Fortschritt ignoriert: {e})")

    status, model, tok, info = "finished", None, None, {}
    interrupted = [False]

    def on_sigint(signum, frame):  # merkt Strg+C, auch wenn train() es selbst abfaengt
        interrupted[0] = True
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, on_sigint)
    try:
        model, tok, info = train_fn(cfg, on_progress)
        info = info or {}
    except KeyboardInterrupt:
        status = "stopped"
        print("\nGestoppt (Strg+C). Speichere Ergebnis ...")
    if interrupted[0]:
        status = "stopped"
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if info.get("device"):
        pw.data["device"] = info["device"]
    pw.finish(status)

    val_loss = info.get("val_loss", pw.data["val_loss"])
    if model is not None or args.dry_run:
        out_dir = REPO / "models" / run_id
        meta = {"run_id": run_id, "user": user, "step": pw.data["step"], "val_loss": val_loss,
                "created_at": now_iso()}
        try:
            export_fn(model, tok, out_dir, meta)
            wb = out_dir / "weights.bin"
            if wb.exists() and wb.stat().st_size > MAX_WEIGHTS_MB * 1024 * 1024:
                local_dir = REPO / "runs" / "export" / run_id
                local_dir.parent.mkdir(parents=True, exist_ok=True)
                out_dir.rename(local_dir)
                print(f"Modell ist größer als {MAX_WEIGHTS_MB} MB und bleibt nur lokal: {local_dir}")
            elif update_latest(run_id, val_loss):
                print("Neues bestes Modell! models/latest.json aktualisiert.")
        except Exception as e:  # noqa: BLE001
            print(f"Export fehlgeschlagen: {e}")
    else:
        print("Kein Modell zum Exportieren (Abbruch vor Trainingsende).")

    print("Lade Endstand hoch ..." if push else "Committe Endstand lokal (--no-push) ...")
    ok = gitsync.sync(REPO, f"Fortschritt {run_id} step {pw.data['step']} ({status})", push=push)
    print("Fertig." + (f" Ansehen: {SITE}" if push and ok else ""))
    return 0
