"""Tone check for a learner's try at a phrase.

A wav2vec2 model trained to hear Mandarin as pinyin initials + finals *with tones* (a1..a5, ai3, ...)
listens to the recording. We force-align it to the sounds the phrase should have, letting every final take
any tone, then read off which tone the model heard on each syllable. Its time alignment also gives each
syllable's pitch curve (pYIN) for the app to draw next to the target shape.

Model: snu-nia-12/wav2vec2-large-xlsr-53_nia12_phone-pinyin_chinese, converted to safetensors in
~/.local/share/laoshi/models/tone-w2v (the original is a fairseq pickle; it was read in weights-only mode).

Tone changes in connected speech are applied to what we expect (你好 = ní hǎo, 不是 = bú shì, 一个 = yí gè).
Lenient on purpose: an unclear result says nothing (ok = None) rather than calling a tone wrong.
"""
from __future__ import annotations

import re
from pathlib import Path

import librosa
import numpy as np
import torch
from pypinyin import lazy_pinyin

from sandhi import expected_tones, tone_of
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

MODEL_DIR = Path.home() / ".local/share/laoshi/models/tone-w2v"
SR = 16000

_proc = Wav2Vec2Processor.from_pretrained(MODEL_DIR)
_model = Wav2Vec2ForCTC.from_pretrained(MODEL_DIR).half().cuda().eval()
VOCAB = _proc.tokenizer.get_vocab()
BLANK = VOCAB["<pad>"]
# base unit -> {tone: id}; tone 0 = written without a number (rare), 5 = neutral
UNITS: dict[str, dict[int, int]] = {}
for tok, idx in VOCAB.items():
    m = re.fullmatch(r"([a-z:]+?)([1-5]?)", tok)
    if m:
        UNITS.setdefault(m.group(1), {})[int(m.group(2) or 0)] = idx

NAMES = {1: "high and flat", 2: "rising", 3: "low", 4: "falling", 5: "light"}
# Chao pitch shapes (1 = low, 5 = high) the app draws as the target.
SHAPES = {1: [5, 5], 2: [3, 5], 3: [2, 1, 4], 4: [5, 1], 0: []}
HALF_THIRD = [2, 1, 1]  # a 3rd tone before another syllable only dips; it doesn't rise again
INITIALS = ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s")


def units_for(syl: str) -> tuple[int | None, list[str]]:
    """Toneless pinyin -> (initial id or None, candidate final bases) in the model's spelling."""
    syl = syl.replace("ü", "v")
    if syl.startswith("y"):
        return None, [syl] if syl in UNITS else []
    if syl.startswith("w"):
        rest = syl[1:] or "u"
        return VOCAB.get("w"), [rest] if rest in UNITS else []
    ini = next((i for i in INITIALS if syl.startswith(i) and len(syl) > len(i)), "")
    fin = syl[len(ini):]
    cands = [fin]
    if "v" in fin:
        cands = [fin.replace("v", "u:"), fin.replace("v", "u")]
    elif ini in ("j", "q", "x") and fin.startswith("u"):
        cands = [fin, "u:" + fin[1:]]
    if fin == "r":  # erhua written alone
        cands = ["er"]
    return (VOCAB.get(ini) if ini else None), [c for c in cands if c in UNITS]


def _viterbi(logp: np.ndarray, states: list[np.ndarray]) -> list[int] | None:
    """CTC forced alignment. states = list of id-sets (each emits the log-sum of its ids). Returns, per frame,
    the index into states (or -1 for blank)."""
    T, K = logp.shape[0], len(states)
    if T < K:
        return None
    emit = np.stack([np.logaddexp.reduce(logp[:, ids], axis=1) for ids in states], axis=1)  # T x K
    S = 2 * K + 1
    em = np.full((T, S), -np.inf)
    em[:, 0::2] = logp[:, [BLANK]]
    em[:, 1::2] = emit
    dp = np.full((T, S), -np.inf)
    back = np.zeros((T, S), dtype=np.int8)
    dp[0, 0], dp[0, 1] = em[0, 0], em[0, 1]
    for t in range(1, T):
        stay = dp[t - 1]
        step = np.concatenate([[-np.inf], dp[t - 1, :-1]])
        skip = np.concatenate([[-np.inf, -np.inf], dp[t - 1, :-2]])
        skip[0::2] = -np.inf  # can't skip into a blank
        cand = np.stack([stay, step, skip])
        back[t] = np.argmax(cand, axis=0)
        dp[t] = cand[back[t], np.arange(S)] + em[t]
    s = S - 1 if dp[-1, S - 1] >= dp[-1, S - 2] else S - 2
    if not np.isfinite(dp[-1, s]):
        return None
    path = [0] * T
    for t in range(T - 1, -1, -1):
        path[t] = (s - 1) // 2 if s % 2 else -1
        s -= int(back[t, s])
    return path


@torch.inference_mode()
def _posteriors(samples: np.ndarray) -> np.ndarray:
    x = _proc(samples, sampling_rate=SR, return_tensors="pt").input_values.half().cuda()
    return _model(x).logits.float().log_softmax(-1)[0].cpu().numpy()  # 20 ms frames


def pitch(samples: np.ndarray) -> np.ndarray:
    """Semitones relative to the speaker's median pitch, NaN where unvoiced (10 ms frames)."""
    f0, voiced, _ = librosa.pyin(samples, fmin=70, fmax=500, sr=SR, frame_length=1024, hop_length=160)
    f0 = np.where(voiced, f0, np.nan)
    if np.count_nonzero(~np.isnan(f0)) < 5:
        return np.full_like(f0, np.nan)
    return 12 * np.log2(f0 / np.nanmedian(f0))


def check(samples: np.ndarray, text: str, pinyins: list[str], judge: list[bool], phrase: str = "") -> list[dict]:
    """Tone result for each character of text. judge[i] False = skip (its sound didn't come through)."""
    chars = [c for c in text if "\u4e00" <= c <= "\u9fff"]
    dict_tones = [tone_of(p) for p in pinyins]
    want = expected_tones(chars, dict_tones, phrase)
    toneless = lazy_pinyin("".join(chars))
    logp = _posteriors(samples)
    # One state for the initial (if any) and one for the final (any tone) per syllable.
    states, owner, final_of = [], [], {}
    for i, syl in enumerate(toneless):
        ini, fins = units_for(syl)
        if ini is not None:
            states.append(np.array([ini]))
            owner.append(i)
        ids = [idx for f in fins for idx in UNITS[f].values()]
        if ids:
            final_of[i] = len(states)
            states.append(np.array(ids))
            owner.append(i)
    path = _viterbi(logp, states) if states else None
    st = pitch(samples)
    # The model fires in short spikes, so a syllable runs from its first frame until the next syllable starts.
    starts = {}
    if path is not None:
        for f, s_ in enumerate(path):
            if s_ >= 0:
                starts.setdefault(owner[s_], f)
    voiced = np.flatnonzero(~np.isnan(st))
    end_all = (int(voiced[-1]) // 2 + 1) if len(voiced) else len(path or [])
    out = []
    for i, ch in enumerate(chars):
        t = want[i]
        shape = HALF_THIRD if t == 3 and i < len(chars) - 1 else SHAPES[t]
        res = {"zh": ch, "tone": t, "changed": t != dict_tones[i], "shape": shape, "curve": [], "heard": 0, "ok": None}
        if path is not None and i in final_of:
            ffr = [f for f, s in enumerate(path) if s == final_of[i]]
            if i in starts:
                nxt = min([v for k, v in starts.items() if k > i] or [max(end_all, starts[i] + 1)])
                seg = st[starts[i] * 2: nxt * 2]
                seg = seg[~np.isnan(seg)]
                if len(seg) >= 4:
                    res["curve"] = [round(float(v), 1) for v in np.interp(
                        np.linspace(0, len(seg) - 1, 12), np.arange(len(seg)), np.clip(seg, -9, 9))]
            if ffr and t and judge[i]:
                syl_units = {}
                for f in units_for(toneless[i])[1]:
                    for tone, idx in UNITS[f].items():
                        syl_units.setdefault(tone, []).append(idx)
                prob = {tone: float(np.exp(logp[ffr][:, ids]).sum()) for tone, ids in syl_units.items() if tone}
                total = sum(prob.values())
                if total > 0:
                    prob = {k: v / total for k, v in prob.items()}
                    heard = max(prob, key=prob.get)
                    res["heard"] = heard
                    p_want = prob.get(t, 0.0)
                    if p_want >= 0.35:
                        res["ok"] = True
                    elif prob[heard] >= 0.6:
                        res["ok"] = False
        out.append(res)
    return out


def describe(r: dict) -> str:
    """Short text for the tutor, e.g. 'tone✓' or 'tone✗ (should be falling, sounded rising)'."""
    if r["ok"] is None:
        return ""
    if r["ok"]:
        return "tone✓"
    return f"tone✗ (should be {NAMES[r['tone']]}, sounded {NAMES.get(r['heard'], 'unclear')})"


# ---------- hearing the sounds themselves ----------
_FINAL_FIX = {"u:": "v", "u:e": "ve"}


def heard_syllables(samples: np.ndarray, logp: np.ndarray | None = None) -> list[tuple[str, int]]:
    """What syllables the learner actually made, as (toneless pinyin, tone) pairs, e.g. [("wo", 3), ("jiao", 4)].

    Unlike a word recognizer this doesn't know any words, so it can't "correct" a learner's attempt into the
    nearest real word or decide it was English: it writes down the sounds it heard, mistakes included."""
    if logp is None:
        logp = _posteriors(samples)
    ids = logp.argmax(-1)
    tokens, prev = [], None
    for i in ids:
        if i != prev and i != BLANK:
            tokens.append(_proc.tokenizer.convert_ids_to_tokens(int(i)))
        prev = i
    out, initial = [], ""
    for tok in tokens:
        m = re.fullmatch(r"([a-z:]+?)([1-5]?)", tok)
        if not m:
            continue
        base, tone = m.group(1), int(m.group(2) or 0)
        if base in INITIALS or base == "w":
            initial = base  # an initial with no final after it is dropped
            continue
        fin = _FINAL_FIX.get(base, base)
        if initial in ("j", "q", "x") and fin.startswith("v"):
            fin = "u" + fin[1:]  # ju, que, xuan are written with u
        out.append((initial + fin, tone))
        initial = ""
    return out
