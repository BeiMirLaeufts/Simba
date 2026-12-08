# 06 – Roadmap

Jede Aufgabe: ID, Ziel, Akzeptanzkriterium. Eine KI bearbeitet **eine** Aufgabe pro PR. Abhaken per `[x]`.

## P0 – Fundament
- [x] P0-01 Spezifikation & Ordnerstruktur
- [ ] P0-02 `pyproject.toml`, `ruff`, `pytest`, GitHub-Action CI (Lint + Tests) – CI grün auf leerem Testlauf
- [ ] P0-03 Gemeinsame Helfer: Konfig laden (YAML→dataclass), `manifest.json` schreiben, jsonl.zst lesen/schreiben – mit Tests

## D – Daten
- [ ] D-01 `Source`-Protokoll + Dump-Adapter Wikipedia (kleiner Ausschnitt testbar)
- [ ] D-02 Dataset-Adapter Hugging Face (FineWeb-2 DE, Streaming, Limit N Dokumente)
- [ ] D-03 Web-Crawler: Frontier, robots.txt, Rate-Limit, Fortsetzen – Tests mit lokalem Testserver
- [ ] D-04 HTML-Extraktion + Normalisierung
- [ ] D-05 Spracherkennung
- [ ] D-06 Qualitätsfilter (Heuristiken, Schwellen aus Konfig)
- [ ] D-07 PII-Ersetzung
- [ ] D-08 Exakte + MinHash-Deduplizierung
- [ ] D-09 Pipeline-Runner `simba.process` + Statistik-Bericht
- [ ] D-10 Mini-Fixtures (`tests/fixtures/`, ~50 Dokumente, gemischt gut/schlecht)

## T – Tokenizer
- [ ] T-01 BPE trainieren + speichern/laden, Roundtrip-Test (encode→decode = Original)
- [ ] T-02 Encoder zu Token-Shards mit Train/Val-Split

## M – Modell & Training
- [ ] M-01 Transformer (RoPE, RMSNorm, SwiGLU) – Test: Form der Ausgaben, Kausalität
- [ ] M-02 Datenlader für Token-Shards
- [ ] M-03 Trainingsschleife + Checkpoints + Fortsetzen – Test: Overfit auf 1 Batch
- [ ] M-04 Generierung (Temperatur, Top-k, Top-p)
- [ ] M-05 **Meilenstein S0**: Ende-zu-Ende auf Laptop

## E – Evaluation
- [ ] E-01 Perplexity + feste Sample-Prompts
- [ ] E-02 Benchmark-Harness

## S – Skalieren & Chat
- [ ] S-01 Datenmenge für S1 sammeln (≈ 500 M Tokens)
- [ ] S-02 Training S1 auf GPU, Kostenplan
- [ ] S-03 SFT-Daten + Feintuning
- [ ] S-04 Chat-CLI
- [ ] S-05 S2/S3, DPO, Web-Oberfläche
