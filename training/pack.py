"""Pack a training manifest into one big int16 file, sorted by clip length, for fast reading off a hard drive.

    python pack.py <train.tsv> <out dir> [--max-seconds 15]

Writes <out>/audio.i16 (all clips back to back, 16 kHz int16) and <out>/index.npz (offset, samples, seconds,
token ids as a flat array + offsets) plus vocab.json. Clips are ordered by length with a little random jitter,
so a run of neighbouring clips is a ready-made batch: one sequential read instead of a hundred seeks.
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("tsv")
ap.add_argument("out")
ap.add_argument("--max-seconds", type=float, default=15.0)
ap.add_argument("--jitter", type=float, default=0.6)
args = ap.parse_args()

src = Path(args.tsv)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
vocab = json.loads((src.parent / "vocab.json").read_text())
shutil.copy(src.parent / "vocab.json", out / "vocab.json")
rows = []
for line in open(src, encoding="utf-8"):
    p, d, toks = line.rstrip("\n").split("\t")
    if float(d) <= args.max_seconds:
        rows.append((p, float(d), [vocab.get(t, vocab["<unk>"]) for t in toks.split()]))
rng = random.Random(0)
rows.sort(key=lambda r: r[1] + rng.random() * args.jitter)

offsets, samples, secs, tok_flat, tok_off = [], [], [], [], [0]
pos = 0
with open(out / "audio.i16", "wb") as f:
    for k, (p, d, toks) in enumerate(rows):
        w, sr = sf.read(p, dtype="int16")
        if w.ndim > 1:
            w = w.mean(1).astype(np.int16)
        assert sr == 16000, p
        f.write(w.tobytes())
        offsets.append(pos)
        samples.append(len(w))
        secs.append(len(w) / 16000)
        pos += len(w)
        tok_flat += toks
        tok_off.append(len(tok_flat))
        if k % 10000 == 0:
            print(f"{k}/{len(rows)}  {pos * 2 / 1e9:.1f} GB", flush=True, file=sys.stderr)
np.savez(out / "index.npz", offset=np.array(offsets, np.int64), samples=np.array(samples, np.int64),
         seconds=np.array(secs, np.float32), tokens=np.array(tok_flat, np.int32), tok_off=np.array(tok_off, np.int64))
print(f"packed {len(rows)} clips, {sum(secs) / 3600:.1f} h, {pos * 2 / 1e9:.1f} GB")
