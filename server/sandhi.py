"""Mandarin tone helpers with no model attached: tone marks and connected-speech tone changes (sandhi).
Shared by the server's tone check and the tone-model training labels."""
from __future__ import annotations

import unicodedata

TONE_MARKS = {"\u0304": 1, "\u0301": 2, "\u030c": 3, "\u0300": 4}


def tone_of(syllable: str) -> int:
    for ch in unicodedata.normalize("NFD", syllable):
        if ch in TONE_MARKS:
            return TONE_MARKS[ch]
    return 0  # neutral


def expected_tones(chars: list[str], tones: list[int], text: str = "") -> list[int]:
    """Apply Mandarin tone changes (sandhi) to the dictionary tones.

    3+3 -> 2+3 works word by word, the way people actually group speech: first inside each word, then between
    neighbouring words, left to right. Punctuation is a pause, so nothing changes across it
    (你好，我叫: ní hǎo, wǒ jiào)."""
    import jieba
    t = list(tones)
    for i in range(len(t) - 1):
        nxt = t[i + 1]
        if chars[i] == "不" and nxt == 4:
            t[i] = 2
        elif chars[i] == "一" and nxt:
            t[i] = 2 if nxt == 4 else 4
    # Clauses (split at punctuation) -> words, as index ranges into chars.
    clauses, cur = [], []
    for ch in (text or "".join(chars)):
        if "\u4e00" <= ch <= "\u9fff":
            cur.append(ch)
        elif cur and ch.strip() and not ch.isascii() or ch in ",.!?;:":
            clauses.append("".join(cur)); cur = []
    if cur:
        clauses.append("".join(cur))
    if sum(map(len, clauses)) != len(chars):  # text didn't line up: treat it as one clause
        clauses = ["".join(chars)]
    at = 0
    for clause in clauses:
        words = []
        for w in jieba.lcut(clause, HMM=False):
            words.append((at, at + len(w))); at += len(w)
        for s0, e0 in words:  # inside a word, right to left
            for i in range(e0 - 2, s0 - 1, -1):
                if t[i] == 3 and t[i + 1] == 3:
                    t[i] = 2
        for (s0, e0), (s1, e1) in zip(words, words[1:]):  # between words, left to right
            if t[e0 - 1] == 3 and t[s1] == 3:
                t[e0 - 1] = 2
    return t
