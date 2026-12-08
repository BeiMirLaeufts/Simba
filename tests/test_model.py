import json
from pathlib import Path

import numpy as np
import torch

from simba.model import Simba, SimbaConfig, export_web, load_web
from simba.tokenizer import BPETokenizer

CFG = SimbaConfig(vocab_size=300, d_model=32, n_layer=2, n_head=4, context=32)


def test_causal():
    torch.manual_seed(0)
    m = Simba(CFG).eval()
    a = torch.randint(0, 300, (1, 16))
    b = a.clone()
    b[0, 10:] = torch.randint(0, 300, (6,))
    la, _ = m(a)
    lb, _ = m(b)
    assert torch.allclose(la[0, :10], lb[0, :10], atol=1e-5)
    assert not torch.allclose(la[0, 10:], lb[0, 10:])


def test_overfit_batch():
    torch.manual_seed(0)
    m = Simba(CFG)
    x = torch.randint(0, 300, (4, 32))
    y = torch.roll(x, -1, 1)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(150):
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5
    assert m.generate(x[:1, :4], 5).shape == (1, 9)


def test_export_size_and_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = Simba(CFG).eval()
    tok = BPETokenizer.train("hallo welt " * 50, 300)
    export_web(m, tok, tmp_path, {"run_id": "t"})
    n = sum(p.numel() for p in m.parameters())
    assert (tmp_path / "weights.bin").stat().st_size == 4 * n
    first = np.fromfile(tmp_path / "weights.bin", dtype="<f4")[: 300 * 32]
    assert np.allclose(first, m.tok_emb.weight.detach().numpy().ravel())
    conf = json.loads((tmp_path / "config.json").read_text())
    assert conf["format"] == "simba-web-v1" and conf["ffn_hidden"] == 96
    m2, _, _ = load_web(tmp_path)
    x = torch.randint(0, 300, (1, 8))
    assert torch.allclose(m(x)[0], m2(x)[0])


def test_golden_fixture():
    d = Path(__file__).parent / "fixtures/tiny_model"
    g = json.loads((d / "golden.json").read_text())
    m, tok, _ = load_web(d)
    assert tok.encode(g["text"]) == g["ids"]
    with torch.no_grad():
        logits = m(torch.tensor([g["ids"]]))[0][0, -1]
    assert np.allclose(logits.numpy(), g["logits_last"], atol=1e-4)
    assert int(logits.argmax()) == g["argmax_next"]
