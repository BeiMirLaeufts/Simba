# 08 – Schnittstellen (verbindlich für alle Module)

Gesamtsystem v0.1:
```
 [PC Freund A/B]  trainer/ ──► trainiert lokal ──► git push: progress/ + models/
                                                     │
 GitHub Actions (pages.yml) ── baut site/ aus web/ + progress/ + models/ ──► GitHub Pages
                                                     │
 Browser: Dashboard (Fortschritt) + Chat (Modell läuft per JavaScript im Browser)
```

## 1. Modellarchitektur (Python und JavaScript müssen bit-genau gleich rechnen)
Decoder-only Transformer, Konfig: `vocab_size, d_model, n_layer, n_head, context, ffn_hidden`.
- `head_dim = d_model / n_head`. `ffn_hidden` Standard: `int(8*d_model/3)` auf Vielfaches von 32 aufgerundet.
- x = tok_emb[ids]                                   (keine Positions-Embeddings, nur RoPE)
- pro Layer i:
  - h = rmsnorm(x, attn_norm)  ; q = h@Wq^T, k = h@Wk^T, v = h@Wv^T  (alle Linear OHNE Bias, Gewicht [out,in])
  - RoPE auf q,k pro Kopf, Variante „rotate half“: Paare (j, j+head_dim/2), Frequenz θ_j = 10000^(-2j/head_dim), Winkel = pos·θ_j
    q' [j] = q[j]·cos − q[j+h/2]·sin ;  q'[j+h/2] = q[j+h/2]·cos + q[j]·sin
  - kausale Softmax-Attention, Skalierung 1/sqrt(head_dim); o = concat(heads) @ Wo^T ; x = x + o
  - h = rmsnorm(x, ffn_norm) ; x = x + W2( silu(W1 h) * (W3 h) )
- x = rmsnorm(x, final_norm) ; logits = x @ tok_emb^T   (Gewichte geteilt)
- rmsnorm(x, w) = x / sqrt(mean(x²) + 1e-5) * w

## 2. Tokenizer: Byte-Level-BPE, Datei `tokenizer.json`
```json
{"type":"simba-bpe-v1","vocab_size":4096,
 "merges":[[101,32],[...]],          // Liste von [id_a,id_b]; Merge i erzeugt Token-ID 256+i
 "special":{"<|endoftext|>":4095}}   // Spezialtokens ganz am Ende des Vokabulars
```
- IDs 0–255 = Rohbytes (UTF-8). Encode: Text → UTF-8-Bytes → wiederholt das Paar mit dem **kleinsten Merge-Index** zusammenfassen bis keins mehr passt (wie GPT-2/minbpe, ohne Regex-Vorzerlegung).
- Decode: IDs → Bytes rekursiv ausklappen → UTF-8 dekodieren (Fehler ersetzen).

## 3. Export für den Browser: Ordner `models/<run_id>/`
- `config.json`: `{"format":"simba-web-v1","vocab_size","d_model","n_layer","n_head","context","ffn_hidden","run_id","user","step","val_loss","created_at"}`
- `tokenizer.json` (siehe 2)
- `weights.bin`: float32 little-endian, Tensoren lückenlos in **genau dieser Reihenfolge**:
  1. `tok_emb` [vocab_size, d_model]
  2. für i = 0..n_layer-1: `attn_norm` [d_model], `wq` [d_model,d_model], `wk`, `wv`, `wo` (je [d_model,d_model]), `ffn_norm` [d_model], `w1` [ffn_hidden,d_model], `w2` [d_model,ffn_hidden], `w3` [ffn_hidden,d_model]
  3. `final_norm` [d_model]
- Größenlimit für Git: weights.bin ≤ 40 MB (S0/S1-klein). Größere Modelle später als GitHub-Release.
- `models/latest.json`: `{"run_id": "...", "path": "models/<run_id>/"}` – zeigt auf das Modell mit dem besten val_loss.

## 4. Fortschritt: `progress/runs/<run_id>.json`
```json
{"run_id":"2026-12-08_1530_alex_s0","user":"alex","machine":"Gaming-PC","device":"cuda",
 "model":{"n_layer":4,"d_model":128,"n_head":4,"context":256,"vocab_size":4096,"params":1050000},
 "status":"running|finished|stopped","started_at":"ISO","updated_at":"ISO",
 "step":1200,"max_steps":5000,"tokens_seen":9830400,"train_loss":3.21,"val_loss":3.40,
 "history":[{"step":200,"train_loss":5.1,"val_loss":5.3,"lr":0.003,"time":"ISO"}],
 "samples":[{"step":1000,"prompt":"Es war einmal","text":"..."}]}
```
`run_id` = `JJJJ-MM-TT_HHMM_<user>_<stufe>`. `progress/index.json` wird von der Pages-Action erzeugt (Liste aller Runs, nur Kopfdaten).

## 5. Python-Paket-API (src/simba)
- `simba.tokenizer.BPETokenizer`: `train(text:str, vocab_size:int) -> BPETokenizer`, `encode(str)->list[int]`, `decode(list[int])->str`, `save(path)`, `load(path)`
- `simba.model.SimbaConfig` (dataclass, Felder wie oben), `simba.model.Simba(nn.Module)`: `forward(idx, targets=None) -> (logits, loss)`, `generate(idx, max_new_tokens, temperature=0.8, top_k=40)`
- `simba.model.export_web(model, tokenizer, out_dir, meta:dict)` schreibt Format 3.
- `simba.train.train(cfg: dict, on_progress: Callable[[dict],None]|None)` – ruft `on_progress` bei jeder Evaluation mit einem History-Eintrag + optional Sample auf; liefert Modell + Tokenizer.
- `simba.data.prepare(cfg) -> Path` – lädt/säubert Text und schreibt `data/corpus/train.txt`, `val.txt`.
  - `cfg`: `{"corpus_dir": "data/corpus", "sources": ["sample", "gutenberg_de", "wikipedia_de"], "max_mb": 50, "val_fraction": 0.01, "seed": 42}`; Rückgabe ist `corpus_dir`.
  - **Trenn-Konvention:** In `train.txt`/`val.txt` (UTF-8, `\n`-Zeilenenden) sind Dokumente durch die exakte Zeichenkette `<|endoftext|>` getrennt (`simba.data.SEPARATOR`), ohne zusätzliche Zeilenumbrüche. Die Zeichenkette kommt im Dokumenttext nie vor (wird beim Säubern entfernt). Tokenizer/Training splitten daran und setzen das Spezialtoken selbst.
  - Zusätzlich `manifest.json` (Quellen, Dokumente, Zeichen, Verwerfungen je Filtergrund, `complete`); ein vollständiger Korpus mit gleichen Parametern wird nicht neu geladen.
