# 01 – Architektur

## Gesamtbild

```
 Quellen ──► crawl ──► process ──► tokenizer ──► train ──► eval ──► (chat)
 (Web,Dumps)  roh       sauber      Token-Shards  Checkpoints  Berichte
              data/raw  data/clean  data/tokens   runs/
```

Jede Stufe liest nur die Ausgabe der vorherigen Stufe von der Platte und schreibt ihre eigene.
Stufen können dadurch einzeln neu laufen, getestet und von verschiedenen KIs gebaut werden.

## Ordnerstruktur

```
Simba/
├── AGENTS.md            Regeln für KIs (verbindlich)
├── configs/             YAML: Quellen, Pipeline, Modellgrößen, Training
├── docs/                Spezifikation (diese Dateien), ADRs, Logbuch
├── src/simba/
│   ├── crawl/           Quellen-Adapter, Fetcher, robots.txt, Rate-Limit   → docs/02, 03
│   ├── process/         Extraktion, Säubern, Sprache, Dedup, Qualitätsfilter → docs/02
│   ├── tokenizer/       BPE-Tokenizer trainieren & anwenden                → docs/05
│   ├── model/           Transformer-Architektur                            → docs/05
│   ├── train/           Trainingsschleife, Checkpoints, Logging            → docs/05
│   └── eval/            Perplexity, Benchmarks, Beispieltexte              → docs/05
├── scripts/             CLI-Einstiegspunkte (dünn, Logik liegt in src/)
├── tests/               pytest, mit Mini-Fixtures
└── data/                LOKAL, nie committen
```

## CLI (Zielbild)
```
python -m simba.crawl     --config configs/sources.yaml --out data/raw
python -m simba.process   --config configs/pipeline.yaml --in data/raw --out data/clean
python -m simba.tokenizer train  --in data/clean --vocab 32000 --out data/tokenizer
python -m simba.tokenizer encode --in data/clean --out data/tokens
python -m simba.train     --config configs/model_s0.yaml
python -m simba.eval      --run runs/<name>
```

## Schnittstellen-Regeln
- Stufen tauschen nur **Dateien** im Format aus `docs/04_DATENFORMAT.md` aus.
- Jede Ausgabe bekommt eine `manifest.json` (Eingaben, Konfig-Hash, Git-Commit, Zählwerte).
- Abhängigkeiten zeigen nur nach „links“ (train darf tokenizer importieren, nicht umgekehrt).
