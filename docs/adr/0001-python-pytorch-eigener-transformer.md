# ADR 0001 – Python, PyTorch, eigener Transformer

**Status:** angenommen (Vorschlag, von Menschen zu bestätigen)

**Kontext:** Ziel ist, ein LLM von Grund auf zu verstehen und zu bauen; KIs schreiben den Großteil des Codes.

**Entscheidung:** Python 3.11+, PyTorch, Modell selbst implementiert (kein `transformers`-Modell laden).
Hilfsbibliotheken für Daten (trafilatura, datasketch, fasttext, zstandard) und Tokenizer (`tokenizers`) erlaubt.

**Alternativen:** JAX (weniger verbreitet), fertiges Modell feintunen (verfehlt Lernziel).

**Folgen:** Größtes Ökosystem, KIs kennen den Stack gut; Skalierung über S2 erfordert später FSDP/DeepSpeed (neues ADR).
