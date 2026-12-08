"""Quelle 'gutenberg_de': kuratierte gemeinfreie deutsche Bücher von Project Gutenberg."""
from __future__ import annotations

from collections.abc import Iterator

from .base import split_chunks
from .net import NetError, PoliteClient

# (ID, Titel) – alle mit "Language: German" geprüft.
BOOKS: list[tuple[int, str]] = [
    (2229, "Goethe: Faust I"), (2230, "Goethe: Faust II"),
    (2407, "Goethe: Werther 1"), (2408, "Goethe: Werther 2"),
    (2406, "Goethe: Die Geschwister"), (2403, "Goethe: Die Wahlverwandtschaften"),
    (2404, "Goethe: Italienische Reise 1"), (2405, "Goethe: Italienische Reise 2"),
    (2409, "Goethe: Wanderjahre 1"), (2410, "Goethe: Wanderjahre 2"), (2411, "Goethe: Wanderjahre 3"),
    (6498, "Schiller: Kabale und Liebe"), (6499, "Schiller: Fiesco"),
    (6503, "Schiller: Der Neffe als Onkel"), (6518, "Schiller: Wallensteins Lager"),
    (5323, "Fontane: Effi Briest"), (22367, "Kafka: Die Verwandlung"),
    (7205, "Nietzsche: Zarathustra"), (7206, "Nietzsche: Geburt der Tragödie"),
    (7202, "Nietzsche: Ecce homo"), (7203, "Nietzsche: Götzen-Dämmerung"),
    (7204, "Nietzsche: Jenseits von Gut und Böse"),
    (6079, "Heine: Deutschland. Ein Wintermärchen"), (22465, "Dickens (dt.): Der Weihnachtsabend"),
    (34811, "Mann: Buddenbrooks"), (12108, "Mann: Der Tod in Venedig"),
    (6343, "Kant: Kritik der reinen Vernunft"), (29376, "Hauptmann: Bahnwärter Thiel"),
    (6640, "Hauff: Märchen-Almanach 1828"), (6641, "Märchen und Sagen"),
]
URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"


def strip_gutenberg(text: str) -> str:
    """Entfernt Kopf und Fuß ('*** START OF' / '*** END OF')."""
    start = text.find("*** START OF")
    if start != -1:
        nl = text.find("\n", start)
        text = text[nl + 1:] if nl != -1 else ""
    end = text.find("*** END OF")
    if end != -1:
        text = text[:end]
    return text.strip()


class GutenbergSource:
    name = "gutenberg_de"

    def __init__(self, client: PoliteClient, books: list[tuple[int, str]] | None = None) -> None:
        self.client = client
        self.books = books or BOOKS

    def iter_documents(self) -> Iterator[str]:
        for i, (book_id, title) in enumerate(self.books, 1):
            print(f"  [gutenberg_de] {i}/{len(self.books)}: lade {title} …", flush=True)
            try:
                raw = self.client.get_text(URL.format(id=book_id))
            except NetError as e:
                print(f"  WARNUNG: {title} übersprungen ({e})", flush=True)
                continue
            yield from split_chunks(strip_gutenberg(raw).replace("\r\n", "\n"))
