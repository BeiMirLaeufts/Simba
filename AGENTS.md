# Regeln für KI-Assistenten (Claude, ChatGPT, Copilot, Gemini, …)

Diese Datei ist **verbindlich**. Bei Widerspruch gilt: Anweisung des Menschen > AGENTS.md > restliche Doku.

## Vor jeder Arbeit
1. `README.md`, diese Datei und `docs/06_ROADMAP.md` lesen.
2. Genau **eine** Aufgabe aus der Roadmap (oder ein GitHub-Issue) bearbeiten. Ihre ID (z. B. `D-03`) im Branch, Commit und PR nennen.
3. Die zur Aufgabe gehörende Spezifikation lesen (`docs/02`–`05`). Code muss der Spezifikation folgen.
   Weicht er bewusst ab: Spezifikation im selben PR anpassen und begründen.

## Technik
- Sprache: **Python 3.11+**. ML: **PyTorch**. Keine weiteren großen Frameworks ohne ADR (`docs/adr/`).
- Code liegt in `src/simba/<modul>/`, Tests in `tests/` (pytest), Konfiguration in `configs/*.yaml`.
- Jede Funktion mit Typ-Hinweisen; jedes Modul mit kurzem Docstring, der auf das Doku-Kapitel verweist.
- Alles muss **klein lokal testbar** sein (Mini-Datensatz, Mini-Modell auf CPU in < 2 min).
- Keine festen Pfade, keine Geheimnisse (API-Keys, Tokens) im Code. Geheimnisse nur über Umgebungsvariablen.
- Daten (`data/`), Checkpoints und Logs **nie committen** (siehe `.gitignore`).
- Deterministisch: Zufall immer über einen `seed` aus der Konfiguration.

## Daten & Recht (nicht verhandelbar)
- Nur Quellen aus `configs/sources.yaml`, deren Lizenz das Training erlaubt (siehe `docs/03_DATENQUELLEN.md`).
- `robots.txt` beachten, Rate-Limit einhalten, eindeutigen User-Agent setzen.
- Keine Logins umgehen, keine Paywalls, keine privaten Daten, keine personenbezogenen Daten sammeln.

## Fertig heißt
- [ ] Tests geschrieben und grün (`pytest`)
- [ ] `ruff check` ohne Fehler
- [ ] Roadmap-Eintrag abgehakt, ggf. Doku aktualisiert
- [ ] PR-Beschreibung nach Vorlage: was, warum, wie getestet, offene Punkte
- [ ] Ehrlich berichten, was nicht funktioniert. Keine erfundenen Ergebnisse oder Messwerte.

## Übergabe
Am Ende jeder Sitzung einen Absatz in `docs/LOGBUCH.md` anhängen: Datum, KI/Modell, Aufgabe, Ergebnis, nächster Schritt.
Die nächste KI hat kein Gedächtnis – nur das Repo.
