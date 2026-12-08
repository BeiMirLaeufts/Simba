# simba.data – Datenbeschaffung (erste Version)

```
python -m simba.data --sources sample,gutenberg_de,wikipedia_de --max-mb 20
```
oder `simba.data.prepare({"corpus_dir": "data/corpus", "sources": [...], "max_mb": 50, "val_fraction": 0.01, "seed": 42})`.

Ausgabe in `corpus_dir`: `train.txt`, `val.txt` (Dokumente getrennt durch die exakte Zeichenkette
`<|endoftext|>`, kein Zeilenumbruch drumherum) und `manifest.json` (Quellen, Dokumente, Zeichen,
Verwerfungen je Filtergrund). Ein vollständiger Korpus mit gleichen Parametern wird nicht neu geladen
(`--force` erzwingt es).

Quellen: `sample` (offline, mitgeliefert), `gutenberg_de` (30 gemeinfreie Bücher, 1 Anfrage/s, robots.txt),
`wikipedia_de` (MediaWiki-API, zufällige Artikel, `maxlag=5`, 1 Anfrage/s). Netzwerkfehler überspringen die
Quelle mit Warnung. Nur Standardbibliothek; PyYAML optional (sonst Standard-Schwellen).

**Freigabe:** Laut AGENTS.md dürfen nur Quellen mit gesetztem `freigegeben_von` in `configs/sources.yaml`
genutzt werden – das setzen ausschließlich Menschen. Der Code warnt derzeit nur bei fehlender Freigabe;
vor echtem Einsatz müssen Menschen `gutenberg_de`, `wikipedia_de` und `sample` freigeben.
