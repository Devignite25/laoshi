"""Shared scoring: model tokens -> syllables, and edit-distance alignment."""
import re

import numpy as np

FIX = {"u:": "v", "u:e": "ve"}


def sylls(tokens):
    """Model tokens -> [(toneless syllable, tone)], spelled the way the server reads them."""
    out, ini = [], ""
    for t in tokens:
        m = re.fullmatch(r"([a-z:]+?)([1-5])", t)
        if not m:
            if re.fullmatch(r"[a-z]+", t):
                ini = t
            continue
        fin = FIX.get(m.group(1), m.group(1))
        out.append((ini + fin, int(m.group(2))))
        ini = ""
    return out


def align(h, r):
    """Edit-distance alignment; returns (edits, matched index pairs)."""
    n, m = len(h), len(r)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0, :] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (h[i - 1] != r[j - 1]))
    pairs, i, j = [], n, m
    while i and j:
        if d[i, j] == d[i - 1, j - 1] + (h[i - 1] != r[j - 1]):
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return int(d[n, m]), pairs
