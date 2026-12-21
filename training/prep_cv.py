"""Common Voice zh-CN subsets (Mozilla Data Collective, CC0) -> manifests in the tone model's format.

    python prep_cv.py /run/media/silenthackz/disk2/laoshi-tone/cv

Reads every zh-CN-*/ folder (train/dev/test.tsv + clips/*.mp3), decodes each clip to 16 kHz mono wav in
<cv>/wav16/, labels the sentence with prep.label(), and writes <cv>/data/{train,dev,test}.tsv
(path, seconds, tokens). Sentences with digits or Latin letters are dropped: their reading is ambiguous.
The dataset's terms forbid re-sharing it: these files stay on this drive.
"""
from __future__ import annotations

import csv
import re
import sys
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from prep import label

HAN = re.compile(r"[\u4e00-\u9fff]")
csv.field_size_limit(1 << 24)


def main(cv: Path) -> None:
    wav16, out = cv / "wav16", cv / "data"
    wav16.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    rows = {"train": [], "dev": [], "test": []}
    speakers = {k: set() for k in rows}
    dropped = 0
    for sub in sorted(cv.glob("zh-CN-*/")):
        for split in rows:
            with open(sub / f"{split}.tsv", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                    text = r["sentence"]
                    if re.search(r"[0-9A-Za-z０-９Ａ-Ｚａ-ｚ]", text):
                        dropped += 1
                        continue
                    toks = label("".join(c for c in text if HAN.match(c)))
                    if toks is None:
                        dropped += 1
                        continue
                    dst = wav16 / (Path(r["path"]).stem + ".wav")
                    if not dst.exists():
                        w, sr = sf.read(sub / "clips" / r["path"], dtype="float32")
                        if w.ndim > 1:
                            w = w.mean(1)
                        g = gcd(sr, 16000)
                        w = resample_poly(w, 16000 // g, sr // g).astype(np.float32)
                        sf.write(dst, w, 16000, subtype="PCM_16")
                    rows[split].append((dst, sf.info(dst).duration, toks))
                    speakers[split].add(r["client_id"])
    for split, rs in rows.items():
        with open(out / f"{split}.tsv", "w", encoding="utf-8") as f:
            for p, d, toks in rs:
                f.write(f"{p}\t{d:.2f}\t{' '.join(toks)}\n")
        print(split, len(rs), "clips", f"{sum(d for _, d, _ in rs) / 3600:.1f} h", len(speakers[split]), "speakers")
    print("dropped", dropped)
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        print(f"speakers in both {a} and {b}:", len(speakers[a] & speakers[b]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
