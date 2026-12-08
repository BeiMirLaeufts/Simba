# 03 – Datenquellen & Regeln

## Freigabe einer Quelle
Eine Quelle darf erst genutzt werden, wenn sie in `configs/sources.yaml` steht mit:
`name`, `typ` (dump|crawl|dataset), `url`, `lizenz`, `sprache`, `freigegeben_von` (Mensch), `notizen`.
**Nur Menschen setzen `freigegeben_von`.** KIs dürfen Quellen vorschlagen, nicht freigeben.

## Kandidaten (Start)
| Quelle | Typ | Lizenz | Bemerkung |
|---|---|---|---|
| Wikipedia DE/EN | dump | CC BY-SA | hohe Qualität, Basis |
| Wikibooks, Wikiquelle | dump | CC BY-SA | |
| Project Gutenberg | dump | gemeinfrei (US) | ältere Sprache |
| Common Crawl (WET) | dump | ToU von CC, Inhalte gemischt | stark filtern |
| FineWeb / FineWeb-2 (DE) | dataset | ODC-By | bereits gefiltertes Web, spart viel Arbeit |
| OSCAR / CulturaX | dataset | je nach Teil | Lizenz pro Datensatz prüfen |
| The Stack v2 (Code) | dataset | Opt-out beachten | nur permissive Lizenzen |
| Eigene Texte | manuell | unsere | |

## Harte Regeln
- `robots.txt` und Nutzungsbedingungen beachten; bei Verbot: Quelle nicht nutzen.
- Keine Login-/Paywall-Inhalte, keine sozialen Netzwerke mit Privatprofilen.
- Keine gezielte Sammlung personenbezogener Daten (DSGVO). PII-Filter immer an.
- Herkunft jedes Dokuments speichern (`source`, `url`, `fetched_at`, `license`).
- Löschwunsch eines Rechteinhabers: Dokumente per URL/Domain entfernbar halten (`configs/blocklist.txt`).
- Hinweis: Text- und Data-Mining ist in der EU (§ 44b UrhG) erlaubt, solange kein maschinenlesbarer Vorbehalt besteht – den respektieren wir.
