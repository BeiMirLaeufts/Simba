"""Quelle 'sample': mitgelieferter, selbst geschriebener deutscher Beispieltext (offline)."""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from .base import SEPARATOR

SAMPLE_PATH = Path(__file__).with_name("sample_de.txt")


class SampleSource:
    name = "sample"

    def __init__(self, path: Path = SAMPLE_PATH) -> None:
        self.path = path

    def iter_documents(self) -> Iterator[str]:
        text = self.path.read_text(encoding="utf-8")
        for doc in text.split(SEPARATOR):
            if doc.strip():
                yield doc.strip()
