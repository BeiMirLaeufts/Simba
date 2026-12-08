"""Gemeinsames Protokoll der Quellen-Adapter. Siehe docs/02 §Beschaffung."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

SEPARATOR = "<|endoftext|>"


class Source(Protocol):
    name: str

    def iter_documents(self) -> Iterator[str]:
        """Liefert Rohdokumente (ungesäubert). Netzwerkfehler werden intern abgefangen."""
        ...


def split_chunks(text: str, target_chars: int = 5000) -> list[str]:
    """Teilt lange Texte an Absatzgrenzen in Stücke von ca. target_chars Zeichen."""
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for para in text.split("\n\n"):
        cur.append(para)
        size += len(para) + 2
        if size >= target_chars:
            chunks.append("\n\n".join(cur))
            cur, size = [], 0
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks
