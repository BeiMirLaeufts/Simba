# 00 – Vision

## Was ist Simba?
Ein eigenes Sprachmodell (Transformer, „GPT-artig“), das Deutsch (und Englisch) versteht und schreibt.
Ziel ist **Lernen und Selbermachen**: jede Stufe verstehen, nicht ein fertiges Modell herunterladen.

## Realistische Größenordnung
Ein Modell wie ChatGPT kostet Millionen. Wir arbeiten in Stufen, die mit eigener Hardware
oder günstiger Cloud-GPU machbar sind:

| Stufe | Parameter | Daten (Tokens) | Hardware | Ergebnis |
|-------|-----------|----------------|----------|----------|
| S0 „Baby“   | ~1 M   | ~10 M  | Laptop-CPU      | Pipeline funktioniert, Text klingt wie Sprache |
| S1 „Junges“ | ~25 M  | ~500 M | 1 Consumer-GPU  | grammatisch korrekte Sätze |
| S2 „Simba“  | ~125 M | ~3 Mrd | 1–2 Cloud-GPUs, Tage | einfache Fragen, zusammenhängende Texte |
| S3 „König“  | 350 M–1 Mrd | 10–20 Mrd | gemietete GPUs | brauchbarer Chat nach Feintuning |

## Prinzipien
1. **Daten zuerst** – Qualität der Daten bestimmt die Qualität des Modells.
2. **Klein anfangen** – jede Stufe erst mit S0 durchspielen, dann skalieren.
3. **Reproduzierbar** – jeder Lauf aus Konfiguration + Code + Datenversion nachbaubar.
4. **Sauber & legal** – nur erlaubte Daten, Herkunft jedes Dokuments nachverfolgbar.
5. **Lesbar für KIs** – Doku ist die Bauanleitung; Code folgt der Doku.

## Nicht-Ziele (vorerst)
Bilder/Audio, Echtzeit-Websuche, kommerzieller Betrieb.
