"""Offline-Tests für simba.data (nur Quelle 'sample' und Filter)."""
from __future__ import annotations

import json
from pathlib import Path

from simba.data import SEPARATOR, prepare
from simba.data.clean import Cleaner, mask_pii, normalize, quality_reason
from simba.data.config import DEFAULT_QUALITY
from simba.data.gutenberg_de import BOOKS, strip_gutenberg
from simba.data.sample import SampleSource

GOOD = ("Dies ist ein ganz normaler deutscher Satz mit vielen Wörtern und etwas Inhalt. " * 8).strip()


def test_normalize_nfc_and_whitespace() -> None:
    assert normalize("Café   und\t\tTee\r\n\n\n\n Ende ") == "Café und Tee\n\nEnde"


def test_mask_pii() -> None:
    out = mask_pii("Schreib an max.muster@example.de oder ruf +49 30 1234567 an. Goethe lebte 1749-1832.")
    assert "<EMAIL>" in out and "<TEL>" in out and "1749-1832" in out and "example" not in out


def test_quality_filters() -> None:
    q = dict(DEFAULT_QUALITY)
    assert quality_reason(GOOD, q) is None
    assert quality_reason("kurz", q) == "zu_kurz"
    assert quality_reason("1234 5678 9012 " * 30 + "a " * 50, q) == "buchstabenanteil"
    assert quality_reason("\n".join(["Gleiche Zeile mit Text drin hier"] * 20) + "\n" + GOOD, q) == "doppelte_zeilen"


def test_cleaner_dedup_and_counts() -> None:
    c = Cleaner(dict(DEFAULT_QUALITY))
    assert c(GOOD) is not None
    assert c(GOOD + "  ") is None  # nach Normalisierung identisch
    assert c("zu kurz") is None
    assert c.rejected == {"duplikat": 1, "zu_kurz": 1}
    assert SEPARATOR not in (c(GOOD + " " + SEPARATOR + " Schluss.") or "")


def test_strip_gutenberg() -> None:
    raw = "Kopf\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\nInhalt\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\nFuß"
    assert strip_gutenberg(raw) == "Inhalt"
    assert len(BOOKS) >= 30


def test_sample_source_has_documents() -> None:
    docs = list(SampleSource().iter_documents())
    assert len(docs) >= 20 and all(SEPARATOR not in d for d in docs)


def test_prepare_sample(tmp_path: Path, capsys) -> None:
    cfg = {"corpus_dir": str(tmp_path / "corpus"), "sources": ["sample"], "max_mb": 5,
           "val_fraction": 0.1, "seed": 1}
    out = prepare(cfg)
    train = (out / "train.txt").read_text(encoding="utf-8").split(SEPARATOR)
    val = (out / "val.txt").read_text(encoding="utf-8").split(SEPARATOR)
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["complete"] and m["sources"]["sample"]["documents"] == len(train) + len(val)
    assert len(val) >= 1 and not set(train) & set(val)
    # Zweiter Aufruf erkennt vollständigen Korpus und lädt nicht neu.
    capsys.readouterr()
    prepare(cfg)
    assert "bereits vollständig" in capsys.readouterr().out
