# 02 – Daten-Pipeline: von Quellen zu Trainingsdaten

## Stufe 1: Erfassen (`simba.crawl`)
Zwei Wege, **Dumps bevorzugt** (schneller, legal klarer, schont Server):

**A) Dump-Adapter** – laden fertige Archive: Wikipedia-Dumps, Project Gutenberg, Common Crawl (WET),
offene Datensätze (z. B. von Hugging Face mit passender Lizenz).

**B) Web-Crawler** – nur für gezielte, freigegebene Seiten:
- Frontier (Warteschlange) mit URL-Normalisierung und „schon gesehen“-Set
- `robots.txt` pro Host cachen und beachten, inkl. `Crawl-delay`
- Rate-Limit pro Host (Standard: 1 Anfrage/Sekunde), globales Parallel-Limit
- User-Agent: `SimbaBot/0.1 (+<Repo-URL>)`
- Wiederholung mit Backoff bei 429/5xx, Abbruch bei 4xx
- Max. Tiefe, max. Seiten pro Host, erlaubte Domains aus Konfiguration
- Fortsetzbar: Zustand regelmäßig auf Platte speichern

Jeder Adapter implementiert:
```python
class Source(Protocol):
    name: str
    def iter_documents(self) -> Iterator[RawDocument]: ...
```
Ausgabe: `data/raw/<quelle>/*.jsonl.zst` (Schema `RawDocument`).

## Stufe 2: Aufbereiten (`simba.process`)
Reihenfolge (jeder Schritt ein eigenes, testbares Modul):
1. **Extraktion** – HTML → Text (z. B. `trafilatura`), Menüs/Werbung/Boilerplate weg
2. **Normalisierung** – Unicode NFC, Whitespace, kaputte Zeichen reparieren
3. **Spracherkennung** – fastText `lid.176`; behalten: `de`, `en` (konfigurierbar), Konfidenz ≥ 0.65
4. **Qualitätsfilter** (Heuristiken à la Gopher/C4, Schwellen in `configs/pipeline.yaml`):
   Mindestlänge, Anteil Buchstaben, Wiederholungen, Wortlänge, Zeilen mit Satzzeichen-Ende,
   Sperrlisten-Wörter
5. **PII entfernen** – E-Mails, Telefonnummern, IPs durch Platzhalter ersetzen
6. **Deduplizierung** – exakt (SHA-256 des normalisierten Texts) und fast-gleich (MinHash + LSH, Jaccard ≥ 0.8)
7. **Giftigkeit/NSFW** – einfacher Klassifikator oder Wortlisten, Score speichern, Schwelle konfigurierbar
8. **Eval-Bereinigung** – Dokumente entfernen, die Testdaten aus `eval` enthalten (13-Gram-Überlappung)

Jeder Filter schreibt *warum* er ein Dokument verwirft → Statistik in `manifest.json`.
Ausgabe: `data/clean/*.jsonl.zst` (Schema `CleanDocument`).

## Stufe 3: Tokenisieren
Siehe `docs/05`. Ausgabe: `data/tokens/{train,val}_*.bin` (uint16/uint32-Arrays) + `manifest.json`.

## Mischung
`configs/pipeline.yaml` legt Anteile pro Quelle fest (z. B. Wiki 15 %, Bücher 10 %, Web 70 %, Code 5 %).

## Akzeptanz
- Gesamte Pipeline läuft auf `tests/fixtures/` (≈ 50 Dokumente) in < 1 min.
- Jeder Filter hat Tests mit „behalten“- und „verwerfen“-Beispielen.
