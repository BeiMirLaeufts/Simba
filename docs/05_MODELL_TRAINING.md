# 05 – Modell & Training

## Tokenizer
- Byte-level **BPE**, eigenes Training (Bibliothek `tokenizers` erlaubt, später optional eigener Code zum Lernen)
- Vokabular: S0 = 4 096, ab S1 = 32 000
- Spezial-Token: `<|endoftext|>`, `<|pad|>`, `<|system|>`, `<|user|>`, `<|assistant|>`

## Modell (decoder-only Transformer, in reinem PyTorch selbst geschrieben)
Bausteine: Token-Embedding → N × Block(RMSNorm → Multi-Head-Attention mit **RoPE** und Kausal-Maske → Residual →
RMSNorm → **SwiGLU**-MLP → Residual) → RMSNorm → Ausgabe-Projektion (Gewichte mit Embedding geteilt).
Attention über `torch.nn.functional.scaled_dot_product_attention`.

| Konfig | Layer | d_model | Heads | Kontext | ≈ Parameter |
|---|---|---|---|---|---|
| `model_s0.yaml` | 4  | 128  | 4  | 256  | 1 M |
| `model_s1.yaml` | 8  | 512  | 8  | 512  | 25 M |
| `model_s2.yaml` | 12 | 768  | 12 | 1024 | 125 M |
| `model_s3.yaml` | 24 | 1024 | 16 | 2048 | 350 M |

## Training
- Ziel: nächstes Token vorhersagen (Cross-Entropy)
- AdamW (β = 0.9/0.95, weight decay 0.1), Warmup + Cosine-Decay, Gradient-Clipping 1.0
- bf16-Mixed-Precision auf GPU, Gradient-Accumulation, `torch.compile` optional
- Checkpoint alle N Schritte (Modell, Optimizer, Schritt, RNG, Konfig) → Training fortsetzbar
- Logging: Loss, Lernrate, Tokens/s, Val-Loss → Konsole + CSV (optional Weights & Biases)
- Faustregel Datenmenge: ≈ 20 Tokens pro Parameter (Chinchilla)

## Phasen nach dem Vortraining
1. **SFT** (überwachtes Feintuning) auf Chat-Daten → Simba antwortet als Assistent
2. **Präferenz-Training** (DPO) → hilfreichere, sicherere Antworten
3. **Chat-Oberfläche** (CLI, später Web)

## Evaluation
- Val-Perplexity pro Quelle
- Beispiel-Generierung mit festen Prompts nach jedem Checkpoint (Text in `runs/<name>/samples/`)
- Benchmarks ab S2: z. B. HellaSwag/ARC (EN), deutsche Pendants wo verfügbar

## Akzeptanz S0
`python -m simba.train --config configs/model_s0.yaml` läuft auf CPU, Val-Loss sinkt deutlich, Samples enthalten echte Wörter.
