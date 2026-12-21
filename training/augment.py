"""Make clean studio clips sound like a learner's phone recording, randomly, for training.

Measured on the user's own clips: almost no energy above 4 kHz (phone mic + processing), louder, some room. AISHELL is
studio-clean with full bandwidth. Each effect fires with some probability so the model also keeps seeing clean audio.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

SR = 16000


def _colored_noise(n, rng, kind):
    white = rng.standard_normal(n)
    if kind == "white":
        return white
    f = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    freqs[0] = freqs[1]
    f /= freqs ** (0.5 if kind == "pink" else 1.0)  # pink 1/f, brown 1/f^2 power
    return np.fft.irfft(f, n)


def _room(rng):
    """Synthetic room echo: decaying noise tail, RT60 0.15–0.7 s."""
    rt60 = rng.uniform(0.15, 0.7)
    n = int(SR * rt60)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0 / rng.uniform(0.3, 1.0)  # direct sound vs reverb balance
    return ir / np.abs(ir).sum() * 4


def augment(w: np.ndarray, rng: np.random.Generator, babble: np.ndarray | None = None) -> np.ndarray:
    w = w.astype(np.float32)
    # Speaking speed (also shifts pitch slightly; tones are pitch *shapes*, so that's fine).
    if rng.random() < 0.4:
        up, down = (10, 9) if rng.random() < 0.5 else (9, 10)  # ~0.9x or ~1.1x speed
        w = resample_poly(w, up, down).astype(np.float32)
    # Room echo.
    if rng.random() < 0.3:
        w = fftconvolve(w, _room(rng))[: len(w)].astype(np.float32)
    # Phone mic: cut highs (the user's clips have almost nothing above 4 kHz) and some lows.
    if rng.random() < 0.6:
        hi = rng.uniform(3000, 6000)
        lo = rng.uniform(60, 300)
        w = sosfilt(butter(4, [lo, hi], btype="band", fs=SR, output="sos"), w).astype(np.float32)
    # Old-phone codec: down to 8 kHz and back.
    if rng.random() < 0.15:
        w = resample_poly(resample_poly(w, 1, 2), 2, 1)[: len(w)].astype(np.float32)
    # Background: hiss/hum noise, or faint other speech (babble), at 5–30 dB below the voice.
    sig = np.sqrt((w ** 2).mean()) + 1e-8
    if rng.random() < 0.5:
        if babble is not None and rng.random() < 0.3:
            nz = np.resize(babble, len(w)).astype(np.float32)
            snr = rng.uniform(12, 25)  # keep other voices well below, so labels stay true
        else:
            nz = _colored_noise(len(w), rng, rng.choice(["white", "pink", "brown"])).astype(np.float32)
            snr = rng.uniform(5, 30)
        nz *= sig / (np.sqrt((nz ** 2).mean()) + 1e-8) / (10 ** (snr / 20))
        w = w + nz
    # Loudness and the occasional clipped peak (phones with auto-gain clip).
    w = w * rng.uniform(0.3, 3.0)
    if rng.random() < 0.1:
        lim = np.quantile(np.abs(w), rng.uniform(0.97, 0.995))
        w = np.clip(w, -lim, lim)
    return w.astype(np.float32)
