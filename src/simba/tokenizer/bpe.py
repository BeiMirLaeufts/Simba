"""Byte-Level-BPE nach docs/08_SCHNITTSTELLEN.md §2 (ohne Regex-Vorzerlegung)."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

EOT = "<|endoftext|>"


def _merge_array(ids: np.ndarray, a: int, b: int, new: int) -> np.ndarray:
    """Ersetzt alle Vorkommen von (a,b) links-nach-rechts nicht überlappend durch new."""
    if ids.size < 2:
        return ids
    match = np.flatnonzero((ids[:-1] == a) & (ids[1:] == b))
    if match.size == 0:
        return ids
    if a == b and match.size > 1:
        keep = []
        last = -2
        for p in match.tolist():
            if p != last + 1:
                keep.append(p)
                last = p
        match = np.asarray(keep, dtype=np.int64)
    out = ids.copy()
    out[match] = new
    mask = np.ones(ids.size, dtype=bool)
    mask[match + 1] = False
    return out[mask]


class BPETokenizer:
    """Byte-Level-BPE: IDs 0-255 Bytes, Merge i -> ID 256+i, Spezialtoken am Ende."""

    def __init__(self, merges: list[tuple[int, int]] | None = None, vocab_size: int | None = None):
        self.merges: list[tuple[int, int]] = [tuple(m) for m in (merges or [])]  # type: ignore[misc]
        self.vocab_size = vocab_size if vocab_size is not None else 256 + len(self.merges) + 1
        self.special = {EOT: self.vocab_size - 1}
        self._build()

    def _build(self) -> None:
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]
        for s, i in self.special.items():
            self.vocab[i] = s.encode("utf-8")

    @property
    def eot_id(self) -> int:
        return self.special[EOT]

    # ---------------- Training ----------------
    @classmethod
    def train(cls, text: str, vocab_size: int, max_train_bytes: int = 2_000_000,
              verbose: bool = False) -> BPETokenizer:
        """Trainiert auf (einer Stichprobe von max_train_bytes aus) text."""
        n_merges = vocab_size - 256 - 1
        if n_merges < 0:
            raise ValueError("vocab_size muss >= 257 sein")
        data = text.encode("utf-8")
        if len(data) > max_train_bytes:  # gleichmäßig verteilte Stücke als Stichprobe
            n_chunks = 64
            step = len(data) // n_chunks
            size = max_train_bytes // n_chunks
            data = b"".join(data[i * step: i * step + size] for i in range(n_chunks))
        ids = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
        merges: list[tuple[int, int]] = []
        for i in range(n_merges):
            if ids.size < 2:
                break
            keys = ids[:-1] * vocab_size + ids[1:]
            uniq, counts = np.unique(keys, return_counts=True)
            j = int(np.argmax(counts))
            if counts[j] < 2:
                break
            a, b = divmod(int(uniq[j]), vocab_size)
            merges.append((a, b))
            ids = _merge_array(ids, a, b, 256 + i)
            if verbose and i % 500 == 0:
                print(f"merge {i}/{n_merges}: ({a},{b}) x{counts[j]}")
        # Fehlende Merges (zu wenig Text) -> Vokabular bleibt vocab_size; ungenutzte IDs
        return cls(merges, vocab_size)

    # ---------------- Encode/Decode ----------------
    def encode(self, text: str) -> list[int]:
        """Wiederholt das Paar mit kleinstem Merge-Index zusammenfassen (minbpe)."""
        ids = list(text.encode("utf-8"))
        if len(ids) > 2000:
            return self.encode_array(text).tolist()
        while len(ids) >= 2:
            pairs = set(itertools.pairwise(ids))
            pair = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            new = 256 + self.ranks[pair]
            out, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                    out.append(new)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode_array(self, text: str) -> np.ndarray:
        """Schnelles Encode für lange Texte: Merges in Reihenfolge anwenden (äquivalent)."""
        ids = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
        for i, (a, b) in enumerate(self.merges):
            ids = _merge_array(ids, a, b, 256 + i)
        return ids

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab.get(int(i), b"") for i in ids).decode("utf-8", errors="replace")

    # ---------------- IO ----------------
    def to_dict(self) -> dict:
        return {"type": "simba-bpe-v1", "vocab_size": self.vocab_size,
                "merges": [list(m) for m in self.merges], "special": dict(self.special)}

    def fingerprint(self) -> str:
        return hashlib.sha1(json.dumps(self.to_dict()).encode()).hexdigest()[:12]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        assert d.get("type") == "simba-bpe-v1"
        tok = cls([tuple(m) for m in d["merges"]], d["vocab_size"])
        tok.special = {k: int(v) for k, v in d["special"].items()}
        tok._build()
        return tok
