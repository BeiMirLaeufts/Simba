# Simba auf deinem PC trainieren – Schritt für Schritt

Du brauchst: einen PC (Windows, Mac oder Linux), Internet, ein GitHub-Konto mit
Schreibrecht auf das Simba-Repo (lass dich als „Collaborator“ einladen).

## 1. Python installieren (einmalig)
- **Windows:** https://www.python.org/downloads/windows/ → neueste Version laden.
  Beim Installieren unbedingt **„Add python.exe to PATH“** anhaken!
- **Mac:** https://www.python.org/downloads/macos/ → Installer ausführen.
- **Linux:** im Terminal `sudo apt install python3 python3-venv`.
Benötigt wird Python 3.10 oder neuer.

## 2. Git installieren (einmalig)
- **Windows:** https://git-scm.com/download/win → alle Voreinstellungen übernehmen
  (enthält den „Git Credential Manager“ für die GitHub-Anmeldung).
- **Mac:** Terminal öffnen, `xcode-select --install` eingeben.
- **Linux:** `sudo apt install git`.

## 3. Repo herunterladen (klonen)
Eingabeaufforderung (Windows) bzw. Terminal (Mac/Linux) öffnen und eingeben:
```
git clone https://github.com/beimirlaeufts/Simba.git
```
Es entsteht ein Ordner `Simba` (z. B. in deinem Benutzerordner).

## 4. Bei GitHub anmelden (einmalig)
Damit dein PC Ergebnisse hochladen darf:
- **Windows:** Beim ersten Hochladen öffnet sich automatisch ein Browserfenster –
  dort bei GitHub anmelden und „Authorize“ klicken.
- **Mac/Linux:** GitHub CLI installieren (https://cli.github.com) und `gh auth login`
  ausführen (GitHub.com → HTTPS → im Browser anmelden).
Die App prüft beim ersten Start, ob das klappt, und sagt dir sonst, was fehlt.

## 5. Training starten – Doppelklick
Im Ordner `Simba/trainer`:
- **Windows:** `Start-Training.cmd`
- **Mac:** `Start-Training.command` (beim ersten Mal: Rechtsklick → „Öffnen“)
- **Linux:** `start-training.sh` (oder im Terminal `bash trainer/start-training.sh`)

Beim **ersten Start** wird alles Nötige installiert (PyTorch, ca. 1–3 GB, dauert
einige Minuten). Hast du eine NVIDIA-Grafikkarte, wird automatisch die schnelle
GPU-Version genommen. Danach fragt die App:
1. deinen **Namen** (kurz, nur Kleinbuchstaben/Ziffern, z. B. `alex`) und den
   **Rechnernamen** – wird gemerkt;
2. die **Modellgröße**: `s0` (klein, schnell, zum Ausprobieren) oder `s1` (größer);
3. die **maximale Laufzeit** in Minuten;
4. die **Datenquellen** (Enter = alle freigegebenen).

## 6. Was du siehst
Zeilen wie `Schritt 400/2000  Loss 4.123  Val 4.310`. **Loss** ist der Fehler des
Modells – je kleiner, desto besser. Ab und zu erscheint ein **Beispiel**-Text, den
Simba gerade schreiben kann (anfangs Kauderwelsch, später immer besser).
Etwa alle 10 Minuten wird der Fortschritt automatisch zu GitHub hochgeladen.

## 7. Fortschritt online ansehen
**https://beimirlaeufts.github.io/Simba/** – dort erscheinen eure Läufe, Kurven und
(am Ende) das beste Modell zum Chatten im Browser. Die Seite aktualisiert sich
einige Minuten nach jedem Hochladen.

## 8. Stoppen
Einfach **Strg+C** im Fenster drücken. Das Modell wird gespeichert, der Lauf als
„gestoppt“ markiert und hochgeladen. Danach Fenster schließen. Ohne Internet
läuft das Training trotzdem weiter; hochgeladen wird beim nächsten Mal.

## 9. Strom & Laufzeit
- Training lastet Grafikkarte/Prozessor voll aus: PC wird warm und laut, ein
  Gaming-PC zieht ca. 200–500 Watt (1 Stunde ≈ 0,1–0,2 € Strom).
- Laptop ans Netzteil, Energiesparmodus/Ruhezustand während des Trainings aus.
- Lieber eine feste Laufzeit (z. B. 60–120 Minuten) einstellen als „endlos“.

## Für Fortgeschrittene
```
python -m trainer --stage s0 --minutes 30 -y      # ohne Rückfragen
python -m trainer --no-push                         # nichts hochladen
python -m trainer --dry-run --no-push -y            # Probelauf ohne echtes Training
```
Modelle mit `weights.bin` über 40 MB bleiben nur lokal (`runs/export/`).
