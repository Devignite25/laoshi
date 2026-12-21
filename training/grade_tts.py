"""Grade TTS clips with the tone model: does what it hears match the text, syllable by syllable?

    python grade_tts.py <tone model dir> <list.tsv> [more list.tsv ...]

list.tsv lines: wav path, Chinese text. Expected syllables use the same labelling as training (sandhi
applied). Prints each clip's expected vs heard pinyin, then per voice: syllables wrong with tone, without
tone, and tone right when the sound was right.
"""
import sys
from collections import defaultdict
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from score import align, sylls
from prep import HAN, label

md = sys.argv[1]
proc = Wav2Vec2Processor.from_pretrained(md)
model = Wav2Vec2ForCTC.from_pretrained(md).half().cuda().eval()
blank = proc.tokenizer.get_vocab()["<pad>"]
stats = defaultdict(lambda: [0, 0, 0, 0, 0])  # err tone, err base, n, tone ok, tone n
for lst in sys.argv[2:]:
    for line in open(lst, encoding="utf-8"):
        path, text = line.rstrip("\n").split("\t")
        w, sr = sf.read(path, dtype="float32")
        if w.ndim > 1:
            w = w.mean(1)
        if sr != 16000:
            g = gcd(sr, 16000)
            w = resample_poly(w, 16000 // g, sr // g).astype(np.float32)
        x = proc(w, sampling_rate=16000, return_tensors="pt").input_values.half().cuda()
        with torch.no_grad():
            ids = model(x).logits[0].argmax(-1).cpu().numpy()
        toks = [proc.tokenizer.convert_ids_to_tokens(int(i)) for i, p in zip(ids, np.r_[-1, ids[:-1]])
                if i != p and i != blank]
        h, r = sylls(toks), sylls(label("".join(c for c in text if HAN.match(c))))
        voice = f"{Path(lst).parent.name}/{Path(path).stem.rsplit('-', 1)[0]}"
        s = stats[voice]
        et = align([f"{a}{b}" for a, b in h], [f"{a}{b}" for a, b in r])[0]
        eb, pairs = align([a for a, _ in h], [a for a, _ in r])
        s[0] += et; s[1] += eb; s[2] += len(r)
        for i, j in pairs:
            if h[i][0] == r[j][0]:
                s[4] += 1; s[3] += h[i][1] == r[j][1]
        mark = "  " if et == 0 else "**"
        print(f"{mark} {voice:22s} {text}\n     expected: {' '.join(a + str(b) for a, b in r)}\n     heard:    {' '.join(a + str(b) for a, b in h)}")
print()
for v, (et, eb, n, ok, tn) in stats.items():
    print(f"{v:22s} wrong with tone {et / n:5.1%}   sound only {eb / n:5.1%}   tone right when sound right {ok / max(1, tn):5.1%}")
