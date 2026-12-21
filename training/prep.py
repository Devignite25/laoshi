"""Unpack AISHELL-1 + THCHS-30 and write training manifests for Laoshi's tone model.

Each utterance becomes one line: wav path, seconds, and its label as the tone model's tokens. The spelling
matches the server's tone checker (server/tones.py): an initial token then a final-with-tone token
(zh + ong1), y- syllables whole (you3), w as an initial (w + o3), ü after l/n as "u:" (n + u:3).
Tones are the ones people actually say: the server's own sandhi rules are applied (你好 -> ni2 hao3).

    python prep.py /run/media/silenthackz/disk2/laoshi-tone

Writes <root>/data/{train,dev,test}.tsv and <root>/data/vocab.json.
"""
from __future__ import annotations

import json
import re
import sys
import tarfile
from pathlib import Path

import soundfile as sf
from pypinyin import Style, pinyin

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from sandhi import expected_tones  # noqa: E402

INITIALS = ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s")
SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]
HAN = re.compile(r"[\u4e00-\u9fff]")


def syllable_tokens(syl: str, tone: int) -> list[str] | None:
    """'zhong', 1 -> ['zh', 'ong1']. None for something that isn't a normal syllable (interjections like hm)."""
    t = str(tone or 5)
    if syl in ("r", "er"):
        return ["er" + t]
    if syl.startswith("y"):
        return [syl + t]
    if syl.startswith("w"):
        return ["w", (syl[1:] or "u") + t]
    ini = next((i for i in INITIALS if syl.startswith(i) and len(syl) > len(i)), "")
    fin = syl[len(ini):]
    if not re.fullmatch(r"[aeiouv]+(n|ng|r)?", fin):
        return None
    fin = fin.replace("v", "u:")
    return ([ini] if ini else []) + [fin + t]


def label(chars: str, given: list[str] | None = None) -> list[str] | None:
    """Chinese text (Han characters only) -> token list, or None if it can't be labelled cleanly.
    given: a corpus's own toned pinyin for the same characters (THCHS-30), used when it lines up."""
    if not chars or not all(HAN.match(c) for c in chars):
        return None
    if given and len(given) == len(chars):
        sylls = [g.lower() for g in given]
    else:
        sylls = [p[0] for p in pinyin(chars, style=Style.TONE3, neutral_tone_with_five=True, v_to_u=False)]
    bases, tones = [], []
    for s in sylls:
        m = re.fullmatch(r"([a-zü]+)([1-5])", s.replace("ü", "v"))
        if not m:
            return None
        bases.append(m.group(1))
        tones.append(int(m.group(2)) % 5)  # neutral = 0, the way the sandhi rules count it
    tones = expected_tones(list(chars), tones, chars)
    out = []
    for b, t in zip(bases, tones):
        toks = syllable_tokens(b, t)
        if toks is None:
            return None
        out += toks
    return out


def unpack(root: Path) -> None:
    raw, x = root / "raw", root / "extracted"
    x.mkdir(exist_ok=True)
    for name in ("data_aishell", "data_thchs30"):
        if not (x / name).exists():
            print("unpacking", name, flush=True)
            with tarfile.open(raw / f"{name}.tgz") as tf:
                tf.extractall(x, filter="data")
    wav = x / "data_aishell" / "wav"
    for inner in sorted(wav.glob("*.tar.gz")):  # AISHELL ships one archive per speaker
        with tarfile.open(inner) as tf:
            tf.extractall(wav, filter="data")
        inner.unlink()


def main(root: Path) -> None:
    unpack(root)
    x, out = root / "extracted", root / "data"
    out.mkdir(exist_ok=True)
    rows = {"train": [], "dev": [], "test": []}
    dropped = 0

    # AISHELL-1: one transcript for everything; the split is the folder the wav sits in.
    trans = {}
    for line in open(x / "data_aishell/transcript/aishell_transcript_v0.8.txt", encoding="utf-8"):
        uid, *words = line.split()
        trans[uid] = "".join(words)
    for w in sorted((x / "data_aishell/wav").glob("*/*/*.wav")):
        split = w.parent.parent.name
        toks = label(trans.get(w.stem, ""))
        if split not in rows or toks is None:
            dropped += 1
            continue
        rows[split].append((w, toks))

    # THCHS-30: each wav has a .trn with characters, then toned pinyin. Its dev set joins training.
    for split, dest in (("train", "train"), ("dev", "train"), ("test", "test")):
        for w in sorted((x / "data_thchs30" / split).glob("*.wav")):
            trn = (x / "data_thchs30/data" / (w.name + ".trn")).read_text(encoding="utf-8").splitlines()
            toks = label(trn[0].replace(" ", ""), trn[1].split())
            if toks is None:
                dropped += 1
                continue
            rows[dest].append((w.resolve(), toks))

    vocab_toks = set()
    for split, items in rows.items():
        with open(out / f"{split}.tsv", "w", encoding="utf-8") as f:
            for w, toks in items:
                info = sf.info(w)
                f.write(f"{w}\t{info.frames / info.samplerate:.2f}\t{' '.join(toks)}\n")
                if split == "train":
                    vocab_toks.update(toks)
        print(split, len(items), "utterances", flush=True)
    # Keep every token the current model has too, so nothing the checker looks up goes missing.
    old = Path.home() / ".local/share/laoshi/models/tone-w2v/vocab.json"
    if old.exists():
        vocab_toks.update(t for t in json.loads(old.read_text()) if t not in SPECIALS)
    vocab = {t: i for i, t in enumerate(SPECIALS + sorted(vocab_toks))}
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1))
    print("vocab", len(vocab), "tokens; dropped", dropped, "utterances")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
