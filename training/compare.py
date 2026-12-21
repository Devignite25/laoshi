"""Score tone models side by side on held-out speech they never trained on.

    python compare.py MODEL_DIR [MODEL_DIR ...] [--n 800]

Uses <data>/test.tsv (AISHELL-1 test + THCHS-30 test speakers). For each model: syllable error with tones,
syllable error ignoring tones, and tone accuracy on syllables whose sound it got right.
"""
from __future__ import annotations

import argparse
import os
import random
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

TONE_DIR = os.environ.get("LAOSHI_TONE", "laoshi-tone")  # where the datasets and runs live
ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--data", default=os.path.join(TONE_DIR, "data"))
ap.add_argument("--n", type=int, default=800)
args = ap.parse_args()

rows = [l.rstrip("\n").split("\t") for l in open(Path(args.data) / "test.tsv", encoding="utf-8")]
random.Random(1).shuffle(rows)
rows = rows[: args.n]
from score import align, sylls  # noqa: E402


class SmallProc:
    """Stands in for Wav2Vec2Processor for the small model: per-clip normalisation and its vocab."""

    def __init__(self, vocab):
        inv = {i: t for t, i in vocab.items()}
        self.tokenizer = type("Tok", (), {"get_vocab": lambda _s: vocab,
                                          "convert_ids_to_tokens": lambda _s, i: inv[i]})()

    def __call__(self, w, sampling_rate=16000, return_tensors="pt"):
        w = (w - w.mean()) / (w.std() + 1e-7)
        return type("In", (), {"input_values": torch.from_numpy(w.astype(np.float32))[None]})()


for md in args.models:
    if md.endswith(".onnx") and (Path(md).parent / "SMALL").exists():  # small Conformer from export_small.py
        import json
        import onnxruntime as ort
        proc = SmallProc(json.loads((Path(md).parent / "vocab.json").read_text()))
        sess = ort.InferenceSession(md, providers=["CPUExecutionProvider"])
        model = lambda x: torch.from_numpy(sess.run(None, {"audio": x.float().numpy()})[0])
    elif md.endswith(".onnx"):  # exported model: run it on the CPU with onnxruntime, as a phone would
        import onnxruntime as ort
        proc = Wav2Vec2Processor.from_pretrained(Path(md).parent)
        sess = ort.InferenceSession(md, providers=["CPUExecutionProvider"])
        model = lambda x: torch.from_numpy(sess.run(None, {"audio": x.float().numpy()})[0])
    else:
        proc = Wav2Vec2Processor.from_pretrained(md)
        net = Wav2Vec2ForCTC.from_pretrained(md).half().cuda().eval()
        model = lambda x: net(x.half().cuda()).logits.float().cpu()
    blank = proc.tokenizer.get_vocab()["<pad>"]
    e_t = e_b = n = tone_ok = tone_n = 0
    for path, _, ref in rows:
        w, _ = sf.read(path, dtype="float32")
        x = proc(w, sampling_rate=16000, return_tensors="pt").input_values
        with torch.no_grad():
            ids = model(x)[0].argmax(-1).numpy()
        toks = [proc.tokenizer.convert_ids_to_tokens(int(i)) for i, p in zip(ids, np.r_[-1, ids[:-1]])
                if i != p and i != blank]
        h, r = sylls(toks), sylls(ref.split())
        e_t += align([f"{s}{t}" for s, t in h], [f"{s}{t}" for s, t in r])[0]
        eb, pairs = align([s for s, _ in h], [s for s, _ in r])
        e_b += eb
        n += len(r)
        for i, j in pairs:
            if h[i][0] == r[j][0]:
                tone_n += 1
                tone_ok += h[i][1] == r[j][1]
    print(f"{md}\n  syllables wrong, counting tone: {e_t / n:.1%}\n  syllables wrong, ignoring tone: {e_b / n:.1%}"
          f"\n  tone right when the sound was right: {tone_ok / max(1, tone_n):.1%}  ({len(rows)} clips)", flush=True)
    model = net = sess = None
    torch.cuda.empty_cache()
