# 04 – Datenformate

Alle Textdaten: **JSON Lines, zstd-komprimiert** (`*.jsonl.zst`), UTF-8, max. ~500 MB pro Datei.

## RawDocument (Ausgabe crawl)
```json
{"id": "sha256 der url+fetched_at", "source": "wikipedia_de", "url": "https://…",
 "fetched_at": "2026-12-08T12:00:00Z", "license": "CC-BY-SA-4.0",
 "content_type": "text/html", "content": "<html>…", "meta": {"http_status": 200}}
```

## CleanDocument (Ausgabe process)
```json
{"id": "…", "source": "wikipedia_de", "url": "https://…", "license": "CC-BY-SA-4.0",
 "lang": "de", "lang_score": 0.98, "text": "Sauberer Fließtext …",
 "quality": {"score": 0.82, "toxicity": 0.01}, "n_chars": 5321, "dedup_cluster": null}
```

## Token-Shards (Ausgabe tokenizer)
- `train_00000.bin`, `val_00000.bin`: flaches Array (`uint16` wenn Vokabular < 65536, sonst `uint32`)
- Dokumente getrennt durch `<|endoftext|>`-Token
- Header in `manifest.json`: `dtype`, `n_tokens`, `vocab_size`, `tokenizer_hash`

## manifest.json (jede Stufe)
```json
{"stage": "process", "created_at": "…", "git_commit": "…", "config_hash": "…",
 "inputs": ["data/raw/…"], "counts": {"in": 1000, "out": 712,
 "dropped": {"lang": 120, "quality": 98, "dedup": 70}}}
```

## Chat-Daten (später, Feintuning)
```json
{"messages": [{"role": "system", "content": "…"}, {"role": "user", "content": "…"},
              {"role": "assistant", "content": "…"}], "source": "…", "license": "…"}
```
