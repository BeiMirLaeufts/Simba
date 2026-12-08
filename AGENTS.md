# Regeln für KI-Assistenten (Claude, ChatGPT, Gemini, …)

Verbindlich. Vorrang: Anweisung des Menschen > AGENTS.md > restliche Doku.
Du hast kein Gedächtnis zwischen Sitzungen – das Repo ist dein Gedächtnis.

## Ablauf (immer in dieser Reihenfolge)
1. **Aufgabe wählen** – genau eine ID aus `docs/06_ROADMAP.md` oder ein Issue. Fertig, wenn die ID feststeht und `docs/LOGBUCH.md` (letzte Einträge) gelesen ist.
2. **Spezifikation lesen** – das zur ID gehörende Kapitel in `docs/02`–`05`. Fertig, wenn du jedes Akzeptanzkriterium der Aufgabe benennen kannst.
3. **Bauen** – Code in `src/simba/<modul>/`, Tests in `tests/`, Werte in `configs/*.yaml`. Weicht der Code bewusst von der Spezifikation ab, passe sie im selben PR an und begründe es.
4. **Prüfen** – `pytest` und `ruff check` laufen **grün**; jedes Akzeptanzkriterium ist durch einen Test belegt.
5. **Übergabe** – Roadmap-Haken setzen, Eintrag in `docs/LOGBUCH.md` (Datum, KI, ID, Ergebnis, nächster Schritt), Branch `<ki>/<ID>-kurz`, PR nach Vorlage. Berichte Grenzen und Fehlschläge wörtlich, Messwerte nur gemessen.

## Technik
- Python 3.11+, PyTorch. Neue große Abhängigkeit = vorher ADR in `docs/adr/`.
- Typ-Hinweise überall; Modul-Docstring verweist auf sein Doku-Kapitel.
- **Klein testbar**: Mini-Daten (`tests/fixtures/`), Mini-Modell, CPU, unter 2 Minuten.
- Pfade und Seeds aus der Konfiguration; Geheimnisse nur über Umgebungsvariablen.
- `data/`, `runs/`, Checkpoints bleiben lokal (`.gitignore`).

## Daten & Recht (harte Leitplanken)
- Nur Quellen aus `configs/sources.yaml` mit gesetztem `freigegeben_von` (setzen nur Menschen). Neue Quellen schlägst du per Issue vor.
- Crawler: `robots.txt` befolgen, Rate-Limit einhalten, User-Agent aus der Konfig.
- Nur öffentlich frei zugängliche Inhalte; PII-Filter bleibt aktiv. Details: `docs/03_DATENQUELLEN.md`.
