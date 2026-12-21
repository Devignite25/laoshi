"""Run tone models on the user's saved practice clips, side by side.

    python mine.py MODEL_A MODEL_B

For each clip with a Chinese target: the target as toned pinyin (with tone changes), then what each model heard.
There's no ground truth for learner speech, so this is for reading, plus a rough "matches target" rate.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pypinyin import Style, pinyin
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from sandhi import expected_tones  # noqa: E402

REC = Path.home() / ".local/share/laoshi/recordings"
FIX = {"u:": "v", "u:e": "ve"}


def sylls(tokens):
    out, ini = [], ""
    for t in tokens:
        m = re.fullmatch(r"([a-z:]+?)([1-5])", t)
        if not m:
            if re.fullmatch(r"[a-z]+", t):
                ini = t
            continue
        fin = FIX.get(m.group(1), m.group(1))
        if ini in ("j", "q", "x") and fin.startswith("v"):
            fin = "u" + fin[1:]
        out.append(f"{ini}{fin}{m.group(2)}")
        ini = ""
    return out


def target_sylls(text):
    chars = [c for c in text if "\u4e00" <= c <= "\u9fff"]
    ps = [p[0] for p in pinyin("".join(chars), style=Style.TONE3, neutral_tone_with_five=True)]
    tones = expected_tones(chars, [int(p[-1]) % 5 for p in ps], text)
    return [p[:-1] + str(t or 5) for p, t in zip(ps, tones)]


def matched(h, r):
    """How many target syllables appear, in order, in what was heard (longest common subsequence)."""
    d = np.zeros((len(h) + 1, len(r) + 1), int)
    for i in range(1, len(h) + 1):
        for j in range(1, len(r) + 1):
            d[i, j] = d[i - 1, j - 1] + 1 if h[i - 1] == r[j - 1] else max(d[i - 1, j], d[i, j - 1])
    return int(d[-1, -1])


clips = [json.loads(l) for l in open(REC / "clips.jsonl")]
clips = [c for c in clips if re.search(r"[\u4e00-\u9fff]", c.get("target", ""))]
DEV, DT = ("cuda", torch.float16) if torch.cuda.is_available() else ("cpu", torch.float32)
models = []
for md in sys.argv[1:]:
    if md.endswith(".onnx"):  # exported model (big or small), on the CPU as on a phone
        import onnxruntime as ort
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        if (Path(md).parent / "SMALL").exists():
            from compare_small import SmallProc
            proc = SmallProc(json.loads((Path(md).parent / "vocab.json").read_text()))
        else:
            proc = Wav2Vec2Processor.from_pretrained(Path(md).parent)
        sess = ort.InferenceSession(md, providers=["CPUExecutionProvider"])
        net = lambda x, sess=sess: type("O", (), {"logits": torch.from_numpy(sess.run(None, {"audio": x.float().cpu().numpy()})[0])})()
        models.append((proc, net, proc.tokenizer.get_vocab()["<pad>"]))
        continue
    proc = Wav2Vec2Processor.from_pretrained(md)
    models.append((proc, Wav2Vec2ForCTC.from_pretrained(md).to(DEV, DT).eval(), proc.tokenizer.get_vocab()["<pad>"]))

tot = [[0, 0, 0, 0] for _ in models]  # toned hits, toneless hits, target syllables
for c in clips:
    w, sr = sf.read(REC / c["file"], dtype="float32")
    if w.ndim > 1:
        w = w.mean(1)
    tgt = target_sylls(c["target"])
    print(f"\n{c['file'][-17:]}  {c['target']}   target: {' '.join(tgt)}")
    for k, (proc, model, blank) in enumerate(models):
        x = proc(w, sampling_rate=16000, return_tensors="pt").input_values
        x = x if callable(model) and not isinstance(model, torch.nn.Module) else x.to(DEV, DT)
        with torch.no_grad():
            ids = model(x).logits[0].argmax(-1).cpu().numpy()
        toks = [proc.tokenizer.convert_ids_to_tokens(int(i)) for i, p in zip(ids, np.r_[-1, ids[:-1]])
                if i != p and i != blank]
        h = sylls(toks)
        tot[k][0] += matched(h, tgt)
        tot[k][1] += matched([s[:-1] for s in h], [s[:-1] for s in tgt])
        tot[k][2] += len(tgt)
        print(f"   {'ABCDEF'[k]}: {' '.join(h)}")
print()
for k, (a, b, n, _) in enumerate(tot):
    print(f"{'ABCDEF'[k]} {sys.argv[1 + k]}\n   matches target, with tone: {a / n:.0%}   sound only: {b / n:.0%}   ({len(clips)} clips)")
