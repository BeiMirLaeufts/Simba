"""Erzeugt tests/fixtures/tiny_model/ + golden.json als Referenz für die JS-Implementierung (docs/08)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from simba.model import Simba, SimbaConfig, export_web
from simba.tokenizer import BPETokenizer

TEXT = "Hallo Welt, schöne Grüße!"
CORPUS = ("Hallo Welt! Das ist ein kleiner Text für den Tokenizer. Schöne Grüße aus Berlin. "
          "Es war einmal ein Löwe namens Simba, der über die Welt lief. Grüße, Grüße, schöne Welt. ") * 20


def main() -> None:
    out = ROOT / "tests/fixtures/tiny_model"
    torch.manual_seed(0)
    tok = BPETokenizer.train(CORPUS, 300)
    model = Simba(SimbaConfig(vocab_size=300, d_model=32, n_layer=2, n_head=4, context=64)).eval()
    export_web(model, tok, out, {"run_id": "tiny_model", "user": "golden", "step": 0,
                                 "val_loss": None, "created_at": "2026-12-08T00:00:00+00:00"})
    ids = tok.encode(TEXT)
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids]))
    last = logits[0, -1].tolist()
    (out / "golden.json").write_text(json.dumps({"text": TEXT, "ids": ids, "logits_last": last,
                                                 "argmax_next": int(logits[0, -1].argmax())}), encoding="utf-8")
    print("ok", out, ids)


if __name__ == "__main__":
    main()
