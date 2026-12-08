# 07 – Zusammenarbeit (2 Menschen + mehrere KIs)

## Rollen
- **Menschen**: entscheiden (Ziele, Quellen-Freigaben, ADRs), prüfen und mergen PRs, bezahlen Rechenzeit.
- **KIs**: setzen Roadmap-Aufgaben um, schreiben Tests und Doku, schlagen Verbesserungen vor.

## Ablauf pro Aufgabe
1. Mensch erstellt/wählt Issue (Vorlage „Aufgabe“) mit Roadmap-ID, weist es zu (Name + welche KI).
2. KI arbeitet auf Branch `<ki>/<ID>-kurzbeschreibung`, z. B. `claude/D-03-crawler`.
3. PR nach Vorlage. CI muss grün sein.
4. **Der andere Mensch** (oder eine *andere* KI als Reviewer) prüft. Kein Merge der eigenen Arbeit ohne Review.
5. Merge per Squash in `main`. `main` ist immer lauffähig.

## Parallel arbeiten ohne Konflikte
- Aufgaben aus verschiedenen Modulen gleichzeitig vergeben (z. B. D-04 und M-01).
- Schnittstellen (docs/04) zuerst festlegen, dann parallel bauen.
- Änderungen an `AGENTS.md`, `docs/04` oder Konfig-Formaten nur in eigenen PRs.

## Entscheidungen
Größere Weichenstellungen (Framework, Datenformat, Modellarchitektur) als ADR in `docs/adr/NNNN-titel.md`:
Kontext, Entscheidung, Alternativen, Folgen.

## Prompt-Vorlage für eine KI
> Du arbeitest im Repo Simba. Lies AGENTS.md und befolge sie. Deine Aufgabe ist **<ID>** aus docs/06_ROADMAP.md.
> Lies die zugehörige Spezifikation, implementiere mit Tests, aktualisiere Roadmap und LOGBUCH, öffne einen PR.
