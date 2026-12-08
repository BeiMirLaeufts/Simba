"""Git-Synchronisation fuer den Trainer (siehe docs/08_SCHNITTSTELLEN.md §3/§4).

Netzfehler werden nie als Exception nach aussen gegeben: Funktionen liefern bool.
Es werden ausschliesslich die Pfade progress/ und models/ gestaged.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

STAGE_PATHS = ("progress", "models")


def run_git(repo: Path, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False,
                          timeout=timeout, encoding="utf-8", errors="replace")


def _safe(repo: Path, *args: str, timeout: int = 120) -> tuple[bool, str]:
    try:
        r = run_git(repo, *args, timeout=timeout)
        return r.returncode == 0, (r.stdout + r.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)


def can_reach_remote(repo: Path) -> tuple[bool, str]:
    return _safe(repo, "ls-remote", "--heads", "origin", timeout=60)


def pull(repo: Path) -> tuple[bool, str]:
    ok, out = _safe(repo, "pull", "--rebase", "--autostash")
    if not ok:
        _safe(repo, "rebase", "--abort")
    return ok, out


def commit_paths(repo: Path, message: str, paths: tuple[str, ...] = STAGE_PATHS) -> bool:
    """Staged nur `paths` und committet. True, wenn ein Commit entstand."""
    existing = [p for p in paths if (repo / p).exists()]
    if not existing:
        return False
    _safe(repo, "add", "--", *existing)
    ok, _ = _safe(repo, "diff", "--cached", "--quiet", "--", *existing)
    if ok:  # nichts zu committen
        return False
    ok, _ = _safe(repo, "commit", "-m", message, "--", *existing)
    return ok


def push_with_retry(repo: Path, retries: int = 3, log=print) -> bool:
    """Push; bei Ablehnung pull --rebase und bis zu `retries` Wiederholungen."""
    for attempt in range(retries + 1):
        ok, out = _safe(repo, "push", "origin", "HEAD")
        if ok:
            return True
        if attempt == retries:
            log(f"  (Hochladen fehlgeschlagen, versuche es später erneut: {out.splitlines()[-1] if out else '?'})")
            return False
        pok, _ = pull(repo)
        if not pok:
            log("  (git pull fehlgeschlagen – evtl. kein Netz. Training läuft weiter.)")
    return False


def sync(repo: Path, message: str, push: bool = True, log=print) -> bool:
    """Committet progress/+models/ und pusht (falls push). Wirft nie."""
    try:
        commit_paths(repo, message)
        if not push:
            return True
        return push_with_retry(repo, log=log)
    except Exception as e:  # noqa: BLE001 – Training darf nie abbrechen
        log(f"  (Git-Fehler ignoriert: {e})")
        return False
