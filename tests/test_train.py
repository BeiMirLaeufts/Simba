from simba.train import train

TEXT = "Es war einmal ein Löwe namens Simba. Er lief durch die Savanne und grüßte alle Tiere. " * 60


def test_train_tiny(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "train.txt").write_text(TEXT, encoding="utf-8")
    (corpus / "val.txt").write_text(TEXT[:2000], encoding="utf-8")
    events = []
    cfg = {"model": {"d_model": 32, "n_layer": 2, "n_head": 4, "context": 32},
           "train": {"batch_size": 8, "lr": 3e-3, "warmup_steps": 5, "max_steps": 60, "eval_every": 20,
                     "eval_iters": 2, "device": "cpu", "seed": 0},
           "data": {"corpus_dir": str(corpus), "vocab_size": 300}, "out_dir": str(tmp_path / "run")}
    _model, _tok, info = train(cfg, events.append)
    assert [e["step"] for e in events] == [20, 40, 60]
    assert events[-1]["val_loss"] < events[0]["val_loss"]
    assert "sample" in events[0] and events[0]["sample"]["prompt"] == "Es war einmal"
    assert (tmp_path / "run/ckpt.pt").exists() and info["step"] == 60
    cfg["train"]["max_steps"] = 80
    _, _, info2 = train(cfg, events.append)
    assert info2["step"] == 80 and events[-1]["step"] == 80
