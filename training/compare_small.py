"""Small-model stand-in for Wav2Vec2Processor (shared by compare.py and mine.py)."""
import numpy as np
import torch


class SmallProc:
    """Stands in for Wav2Vec2Processor for the small model: per-clip normalisation and its vocab."""

    def __init__(self, vocab):
        inv = {i: t for t, i in vocab.items()}
        self.tokenizer = type("Tok", (), {"get_vocab": lambda _s: vocab,
                                          "convert_ids_to_tokens": lambda _s, i: inv[i]})()

    def __call__(self, w, sampling_rate=16000, return_tensors="pt"):
        w = (w - w.mean()) / (w.std() + 1e-7)
        return type("In", (), {"input_values": torch.from_numpy(w.astype(np.float32))[None]})()
