"""Säuberung (vereinfachte Version von docs/02): NFC, Whitespace, PII, Qualitätsfilter, exakte Duplikate."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Telefonnummern: optional +49/0049/0, dann Ziffernblöcke mit Trennern, insgesamt >= 7 Ziffern.
TEL_RE = re.compile(r"(?<![\w])(?:\+|00)?\d[\d \t/().-]{5,}\d(?![\w])")


def normalize(text: str) -> str:
    """Unicode NFC, Zeilenenden vereinheitlichen, Leerraum zusammenfassen, max. eine Leerzeile."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    text = re.sub(r"[ \t ]+", " ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _tel_sub(m: re.Match[str]) -> str:
    s = m.group(0)
    digits = sum(c.isdigit() for c in s)
    # Jahreszahlenbereiche wie "1749-1832" oder reine Zahlen ohne Trenner nicht ersetzen.
    if digits < 7 or re.fullmatch(r"\d{4}\s*[-–]\s*\d{4}", s) or s.isdigit():
        return s
    return "<TEL>"


def mask_pii(text: str) -> str:
    text = EMAIL_RE.sub("<EMAIL>", text)
    return TEL_RE.sub(_tel_sub, text)


def quality_reason(text: str, q: dict[str, float]) -> str | None:
    """Liefert den Verwerfungsgrund oder None, wenn das Dokument gut ist."""
    if len(text) < q["min_chars"]:
        return "zu_kurz"
    words = text.split()
    if len(words) < q["min_words"]:
        return "zu_wenig_woerter"
    if sum(len(w) for w in words) / len(words) > q["max_mean_word_len"]:
        return "wortlaenge"
    visible = [c for c in text if not c.isspace()]
    if sum(c.isalpha() for c in visible) / max(len(visible), 1) < q["min_alpha_ratio"]:
        return "buchstabenanteil"
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if lines:
        dup = sum(n - 1 for n in Counter(lines).values() if n > 1)
        if dup / len(lines) > q["max_duplicate_line_ratio"]:
            return "doppelte_zeilen"
    return None


class Cleaner:
    """Säubert Dokumente und zählt Verwerfungen je Grund."""

    def __init__(self, quality: dict[str, float]) -> None:
        self.quality = quality
        self.seen: set[str] = set()
        self.rejected: Counter[str] = Counter()

    def __call__(self, text: str) -> str | None:
        text = mask_pii(normalize(text))
        text = text.replace("<|endoftext|>", "")  # Trennzeichen darf nicht im Text vorkommen
        reason = quality_reason(text, self.quality)
        if reason is None:
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if h in self.seen:
                reason = "duplikat"
            else:
                self.seen.add(h)
                return text
        self.rejected[reason] += 1
        return None
