import random

from simba.tokenizer import BPETokenizer

TEXT = "Der Löwe Simba läuft über die Straße. Grüße! 🦁 Ärger, Öl, ß. " * 30


def test_roundtrip_and_spec(tmp_path):
    tok = BPETokenizer.train(TEXT, 400)
    assert tok.special["<|endoftext|>"] == 399
    for s in [TEXT, "Grüße 🦁🦁 ÄÖÜäöüß", "", "x", "neue Wörter ✓ 漢字"]:
        assert tok.decode(tok.encode(s)) == s
    assert len(tok.encode(TEXT)) < len(TEXT.encode())
    tok.save(tmp_path / "t.json")
    tok2 = BPETokenizer.load(tmp_path / "t.json")
    assert tok2.encode(TEXT) == tok.encode(TEXT)
    assert all(m[0] < 256 + i and m[1] < 256 + i for i, m in enumerate(tok.merges))


def test_fast_encode_matches_minbpe():
    tok = BPETokenizer.train(TEXT, 350)
    rnd = random.Random(0)
    for _ in range(20):
        s = "".join(rnd.choice("aaab Lööwe ü🦁") for _ in range(rnd.randint(0, 200)))
        assert tok.encode(s) == tok.encode_array(s).tolist()
