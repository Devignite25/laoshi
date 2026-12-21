"""Generate Mandarin test sentences with Qwen3-TTS and time it.

    venv-tts/bin/python tts_gen.py <model dir> <out dir> [speaker ...]

Writes <out>/<speaker>-<n>.wav and <out>/list.tsv (wav path, text) for grade_tts.py.
"""
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

SENTENCES = [
    "你好，我叫乔治。",
    "这个多少钱？",
    "早上好，美女。",
    "我想学中文。",
    "一点儿都不难。",
    "我们去北京吧。",
    "展览馆在哪里？",
    "不是我的，是他的。",
    "妈妈骂马吗？",
    "你今天想练习什么词语或者句子？",
    "你的第三声说得很好，第二声再高一点。",
    "我很喜欢吃饺子和面条。",
]

model_dir, out = sys.argv[1], Path(sys.argv[2])
speakers = sys.argv[3:] or ["Vivian", "Serena", "Uncle_Fu"]
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
model = Qwen3TTSModel.from_pretrained(model_dir, device_map="cuda:0", dtype=torch.bfloat16)
print(f"load {time.time() - t0:.1f} s")
rows, gen_s, audio_s = [], 0.0, 0.0
for sp in speakers:
    for i, text in enumerate(SENTENCES):
        torch.cuda.synchronize()
        a = time.time()
        wavs, sr = model.generate_custom_voice(text=text, language="Chinese", speaker=sp)
        torch.cuda.synchronize()
        d = time.time() - a
        p = out / f"{sp}-{i:02d}.wav"
        sf.write(p, wavs[0], sr)
        if i:  # first call warms up
            gen_s += d
            audio_s += len(wavs[0]) / sr
        rows.append(f"{p}\t{text}")
        print(f"{sp} {i:2d} {len(wavs[0]) / sr:4.1f} s audio in {d:4.1f} s  {text}", flush=True)
(out / "list.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
print(f"speed: {audio_s / gen_s:.2f}x real time on the GPU; peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
