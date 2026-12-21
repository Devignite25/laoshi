"""Laoshi PC server: hearing (Qwen3-ASR + SenseVoice), thinking and voice (Kokoro).

Thinking = the user's ChatGPT subscription through the Codex CLI (`codex login` on the PC), with every
Codex tool turned off, the same way Wok Coach does it. LAOSHI_BRAIN=local uses Bonsai on llama-server instead.

The phone app stays the frontend (avatar, subtitles, mic, speaker) and calls this over Tailscale.
Every request needs the bearer token from ~/.config/laoshi/token.
"""

import base64
import json
import subprocess
import tempfile
import threading
import uuid
import logging
import os
import re
import secrets
import time
from pathlib import Path

import httpx
import numpy as np
import sherpa_onnx
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel
import difflib
from pypinyin import Style, lazy_pinyin, pinyin

MODELS = Path(os.environ.get("LAOSHI_MODELS", Path.home() / ".local/share/laoshi/models"))
LLM_URL = os.environ.get("LAOSHI_LLM_URL", "http://127.0.0.1:8791")
TOKEN_FILE = Path.home() / ".config/laoshi/token"
BRAIN = os.environ.get("LAOSHI_BRAIN", "chatgpt")  # chatgpt | local
CODEX_MODEL = os.environ.get("LAOSHI_MODEL", "gpt-6-luna")
SPEAKER = 3  # the voice the user picked

log = logging.getLogger("laoshi")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_token() -> str:
    if not TOKEN_FILE.exists():
        TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        TOKEN_FILE.write_text(secrets.token_urlsafe(32))
        TOKEN_FILE.chmod(0o600)
    return TOKEN_FILE.read_text().strip()


TOKEN = load_token()


def check_token(authorization: str = Header(default="")) -> None:
    if not secrets.compare_digest(authorization, f"Bearer {TOKEN}"):
        raise HTTPException(status_code=401, detail="bad token")


# ---------- ears ----------
sv = MODELS / "sensevoice"
recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
    model=str(sv / "model.int8.onnx"),
    tokens=str(sv / "tokens.txt"),
    language="auto",
    use_itn=True,
    num_threads=4,
)


import torch  # noqa: E402
from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig  # noqa: E402

# Qwen3-ASR 1.7B: best open Mandarin recognizer we tested (handles mixed English/Chinese).
# 4-bit so it fits next to the tutor's brain on the 12 GB card (1.6 GB, ~0.25 s a clip).
ASR_ID = "Qwen/Qwen3-ASR-1.7B-hf"
asr_proc = AutoProcessor.from_pretrained(ASR_ID)
asr = AutoModelForMultimodalLM.from_pretrained(
    ASR_ID, dtype=torch.bfloat16, device_map="cuda",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["audio_tower", "lm_head"]),
)


@torch.inference_mode()
def transcribe(samples: np.ndarray, **kw) -> tuple[str, str]:
    """(language, text) from Qwen3-ASR. kw: language="Chinese", prompt=context to listen for."""
    inp = asr_proc.apply_transcription_request(audio=samples, **kw).to(asr.device, asr.dtype)
    out = asr.generate(**inp, max_new_tokens=160)
    r = asr_proc.decode(out[:, inp["input_ids"].shape[1]:], return_format="parsed")[0]
    return str(r.get("language", "")), str(r.get("transcription", "")).strip()


def syllables(text: str) -> list[str]:
    return [p for p in lazy_pinyin(HAN_ONLY.sub("", text)) if p.strip()]


def _split(syl: str) -> tuple[str, str]:
    for ini in ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x",
                "r", "z", "c", "s", "y", "w"):
        if syl.startswith(ini) and len(syl) > len(ini):
            return ini, syl[len(ini):]
    return "", syl


def _nasal(final: str) -> str:
    return final[:-1] if final.endswith("ng") else final


def similarity(want: str, got: str) -> float:
    """1 = same syllable, 0.5 = almost (same ending, or same start with a close ending), 0 = different."""
    if want == got:
        return 1.0
    (wi, wf), (gi, gf) = _split(want), _split(got)
    if wf == gf or (wi == gi and _nasal(wf) == _nasal(gf)):
        return 0.5
    return 0.0


def neutral_like(want: str, got: str) -> bool:
    """A neutral-tone syllable is said quickly and its vowel goes vague (早上 zǎo shang ~ zǎo sheng):
    the same start counts as said."""
    return _split(want)[0] == _split(got)[0] and bool(_split(want)[0])


def syllable_check(target: str, heard: str | list[str], toned: list[str] | None = None) -> list[dict]:
    """Per character of the phrase: did its sound come through (ok), almost (near), or not (miss).
    heard = text (turned into pinyin) or a list of toneless pinyin syllables from the phonetic listener.
    Aligns the two syllable lists so one extra or missing syllable doesn't shift everything. Tones aren't judged."""
    chars = [c for c in target if HAN.match(c)]
    want = lazy_pinyin("".join(chars))
    got = syllables(heard) if isinstance(heard, str) else heard
    tones = toned if toned and len(toned) == len(chars) else [t[0] for t in pinyin("".join(chars), style=Style.TONE)]
    neutral = [not any(ch in t for ch in "āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ") for t in tones]

    def similarity_at(i: int, g: str) -> float:
        sim = similarity(want[i], g)
        return 1.0 if not sim and neutral[i] and neutral_like(want[i], g) else sim

    n, m = len(want), len(got)
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best[i][j] = max(best[i - 1][j], best[i][j - 1], best[i - 1][j - 1] + similarity_at(i - 1, got[j - 1]))
    marks = [0.0] * n
    i, j = n, m
    while i and j:
        sim = similarity_at(i - 1, got[j - 1])
        if sim and best[i][j] == best[i - 1][j - 1] + sim:
            marks[i - 1] = sim
            i, j = i - 1, j - 1
        elif best[i][j] == best[i - 1][j]:
            i -= 1
        else:
            j -= 1
    return [{"zh": c, "pinyin": t, "level": "ok" if k == 1 else "near" if k else "miss", "ok": k == 1}
            for c, t, k in zip(chars, tones, marks)]


def score(check: list[dict]) -> float:
    return sum({"ok": 1, "near": 0.5}.get(c["level"], 0) for c in check) / len(check) if check else 0.0


import tones  # noqa: E402  (loads its model on the GPU)

RECORDINGS = Path(os.environ.get("LAOSHI_RECORDINGS", Path.home() / ".local/share/laoshi/recordings"))


def keep_recording(samples: np.ndarray, info: dict) -> None:
    """Every clip the learner speaks, kept on this PC with what each listener heard, to tune hearing on their
    real voice. recordings/YYYY-MM-DD/HHMMSS-<id>.wav + one line per clip in recordings/clips.jsonl."""
    try:
        import wave
        day = RECORDINGS / time.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        name = f"{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}.wav"
        with wave.open(str(day / name), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
        with open(RECORDINGS / "clips.jsonl", "a") as f:
            f.write(json.dumps({"file": f"{day.name}/{name}", "ts": time.time(), **info}, ensure_ascii=False) + "\n")
    except OSError as e:
        log.warning("couldn't keep recording: %s", e)


def phrase_pinyin(text: str, phrase: dict | None) -> list[str] | None:
    """The phrase's own toned pinyin (from ChatGPT, real neutral tones) for the characters of text, if it's in it."""
    if not phrase:
        return None
    hz = "".join(c["zh"] for c in phrase["chars"])
    want = "".join(c for c in text if HAN.match(c))
    at = hz.find(want)
    return [c["pinyin"] for c in phrase["chars"][at:at + len(want)]] if want and at >= 0 else None


def merge_checks(checks: list[list[dict]]) -> list[dict]:
    """Per character, the best any honest listener heard (ok > near > miss)."""
    rank = {"ok": 2, "near": 1, "miss": 0}
    out = [dict(c) for c in checks[0]]
    for other in checks[1:]:
        for c, o in zip(out, other):
            if rank[o["level"]] > rank[c["level"]]:
                c["level"], c["ok"] = o["level"], o["ok"]
    return out


def hear(samples: np.ndarray, target: str = "", phrase: dict | None = None) -> tuple[str, list[dict], bool]:
    """Transcribe the learner. With a practice phrase, judge the try by the sounds actually made.

    Word recognizers (Qwen, SenseVoice) are built for native speech: they turn a learner's imperfect try into
    the nearest real words (我叫乔治 -> 雾切消气) or decide it was English. So while practising, a phonetic
    listener that only knows syllables decides what came through; the word recognizers can only add credit."""
    lang, plain = transcribe(samples)
    if not target:
        keep_recording(samples, {"target": "", "qwen": plain, "lang": lang})
        return plain, [], False
    phon = [syl for syl, _ in tones.heard_syllables(samples)]
    toned = phrase_pinyin(target, phrase)
    ph_check = syllable_check(target, phon, toned)

    def sounds_like(text: str, toned_: list[str] | None) -> bool:
        c = syllable_check(text, phon, toned_)
        recall = score(c)
        precision = recall * len(c) / len(phon) if phon else 0.0
        return recall >= 0.5 and precision >= 0.35
    # Practising a chunk, the learner may still say the whole phrase: that's a try too.
    sounds_like_try = sounds_like(target, toned) or bool(phrase and phrase["zh"] != target
                                                         and sounds_like(phrase["zh"], phrase_pinyin(phrase["zh"], phrase)))
    # A real English question ("wait, why 杯?") goes to her. But if the sounds match the phrase,
    # it was a try that a word recognizer mistook for English ("Ni how was you, Jorge?").
    if lang == "English" and not HAN.search(plain) and len(plain.split()) >= 4 and not sounds_like_try:
        keep_recording(samples, {"target": target, "qwen": plain, "lang": lang, "phonetic": " ".join(phon),
                                 "used": "english"})
        return plain, [], False
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, samples)
    recognizer.decode_stream(stream)
    sv_text = stream.result.text.strip()
    # Only listeners that weren't told the answer count. (A recognizer told the phrase writes the phrase even
    # for a poor try: on the learner's real clips it called 'zhen ge zhu qiao xing' a perfect 这个多少钱.)
    honest = [ph_check] + [syllable_check(target, t, toned) for t in (plain, sv_text) if t]
    check = merge_checks(honest)
    # A clip with well under half the phrase's syllables was most likely cut off (button let go early).
    n = len(ph_check)
    cut = n >= 2 and len(phon) < (n + 1) // 2 and len(syllables(plain)) < (n + 1) // 2
    heard = " ".join(phon) or plain
    log.info("hear: target=%s phonetic=%r qwen=%r sensevoice=%r -> %.0f%%%s",
             target, heard, plain, sv_text, 100 * score(check), " (cut off?)" if cut else "")
    keep_recording(samples, {"target": target, "qwen": plain, "lang": lang, "phonetic": heard,
                             "sensevoice": sv_text, "levels": [c["level"] for c in check], "cut": cut,
                             "score": round(score(check), 2)})
    return heard, check, cut


# ---------- tones ----------


def add_tones(samples: np.ndarray, target: str, check: list[dict], phrase: dict | None) -> None:
    """Adds each syllable's tone result (and pitch curve for the app) to the sound check, in place."""
    chars = [c["zh"] for c in check]
    pys = [c["pinyin"] for c in check]
    try:
        res = tones.check(samples, "".join(chars), pys, [c["level"] != "miss" for c in check], target)
    except Exception as e:  # noqa: BLE001 - tones are extra; never fail the turn over them
        log.warning("tone check failed: %s", e)
        return
    for c, r in zip(check, res):
        c.update({"tone": r["tone"], "tone_ok": r["ok"], "tone_heard": r["heard"], "tone_changed": r["changed"],
                  "shape": r["shape"], "curve": r["curve"]})


def mark(c: dict) -> str:
    """One character's result for the tutor, e.g. '想(xiǎng) sound✓ tone✗ should be low, sounded rising'."""
    m = f"{c['zh']}({c['pinyin']}) sound" + {"ok": "✓", "near": "~"}.get(c["level"], "✗")
    if c.get("tone_ok") is True:
        m += " tone✓"
    elif c.get("tone_ok") is False:
        m += f" tone✗ should be {tones.NAMES[c['tone']]}, sounded {tones.NAMES.get(c['tone_heard'], 'unclear')}"
    if c.get("tone_changed"):
        m += f" (tone changes to {tones.NAMES[c['tone']]} here)"
    return m


def full_score(check: list[dict]) -> float:
    """Sounds plus tones: a right sound with a wrong tone counts 3/4."""
    if not check:
        return 0.0
    pts = 0.0
    for c in check:
        base = {"ok": 1.0, "near": 0.5}.get(c["level"], 0.0)
        pts += base * (0.75 if c.get("tone_ok") is False else 1.0)
    return pts / len(check)


# ---------- voice ----------
k = MODELS / "kokoro"
tts = sherpa_onnx.OfflineTts(
    sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                # Full-precision model: ~4x faster than int8 on a desktop CPU.
                model=str(k / "model.onnx" if (k / "model.onnx").exists() else k / "model.int8.onnx"),
                voices=str(k / "voices.bin"),
                tokens=str(k / "tokens.txt"),
                data_dir=str(k / "espeak-ng-data"),
                lexicon=f"{k / 'lexicon-us-en.txt'},{k / 'lexicon-zh.txt'}",
                dict_dir=str(k / "dict"),
            ),
            num_threads=8,
        ),
        rule_fsts=",".join(str(k / f) for f in ("date-zh.fst", "phone-zh.fst", "number-zh.fst")),
    )
)


def speak(text: str, speed: float = 1.0) -> tuple[bytes, int]:
    audio = tts.generate(text, sid=SPEAKER, speed=speed)
    pcm = (np.clip(np.asarray(audio.samples), -1, 1) * 32767).astype("<i2").tobytes()
    return pcm, audio.sample_rate


# ---------- brain ----------
# One prompt for both the PC and the phone fallback (the app ships the same file).
SYSTEM = (Path(__file__).resolve().parent.parent / "app/src/main/assets/tutor_prompt.txt").read_text()

THINK = "<think>\n\n</think>\n\n"


def build_prompt(name: str, history: list[dict], learner: str) -> str:
    parts = [f"<|im_start|>system\n{SYSTEM.replace('{name}', name)}<|im_end|>\n"]
    for turn in history[-40:]:
        if turn.get("learner"):
            parts.append(f"<|im_start|>user\n{turn['text']}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>assistant\n{THINK}{turn['text']}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{learner}<|im_end|>\n<|im_start|>assistant\n{THINK}")
    return "".join(parts)


llm = httpx.Client(base_url=LLM_URL, timeout=60)

_PART = {"type": "object", "additionalProperties": False, "required": ["zh", "en"],
         "properties": {"zh": {"type": "string"}, "en": {"type": "string"}}}
REPLY_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["say", "phrase", "focus", "verdict"],
    "properties": {
        "say": {"type": "string"},
        "phrase": {"anyOf": [{"type": "null"}, {
            "type": "object", "additionalProperties": False, "required": ["zh", "en", "pinyin", "parts"],
            "properties": {"zh": {"type": "string"}, "en": {"type": "string"}, "pinyin": {"type": "string"},
                           "parts": {"type": "array", "items": _PART}}}]},
        "focus": {"type": "string"},
        "verdict": {"type": "string", "enum": ["correct", "close", "wrong", ""]},
    },
}


def codex_prompt(name: str, history: list[dict], learner: str) -> str:
    lines = [SYSTEM.replace("{name}", name), "", "Conversation so far (your past replies are your JSON):"]
    for turn in history[-40:]:
        lines.append(("Learner: " if turn.get("learner") else "You: ") + turn["text"])
    lines += ["", "Learner (now): " + learner, "", "Reply with your JSON only."]
    return "\n".join(lines)


def think_chatgpt(name: str, history: list[dict], learner: str) -> str:
    """One Codex turn on the user's ChatGPT account. Tools are off: it can only write text back."""
    with tempfile.TemporaryDirectory(prefix="laoshi-") as tmp:
        t = Path(tmp)
        (t / "schema.json").write_text(json.dumps(REPLY_SCHEMA))
        # --ignore-user-config matters: the user's own Codex config is full-access.
        args = ["codex", "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral",
                "--skip-git-repo-check", "-C", tmp, "-s", "read-only",
                "-c", 'approval_policy="never"', "-m", CODEX_MODEL, "-c", 'model_reasoning_effort="low"',
                "--output-schema", str(t / "schema.json"), "-o", str(t / "out.txt")]
        for feature in ("shell_tool", "unified_exec", "apps", "plugins", "computer_use", "browser_use"):
            args += ["--disable", feature]
        p = subprocess.run(args + ["-"], input=codex_prompt(name, history, learner).encode(),
                           capture_output=True, timeout=60)
        out = t / "out.txt"
        if p.returncode != 0 or not out.exists():
            tail = (p.stdout + p.stderr).decode(errors="replace")[-400:]
            raise RuntimeError("codex failed (signed in? run: codex login): " + tail)
        return out.read_text().strip()


def think_local(name: str, history: list[dict], learner: str) -> str:
    r = llm.post("/completion", json={
        "prompt": build_prompt(name, history, learner),
        "n_predict": 400, "temperature": 0.6, "top_p": 0.9, "cache_prompt": True, "stop": ["<|im_end|>"],
    })
    r.raise_for_status()
    return r.json()["content"].strip()


def clean_phrase(p) -> dict | None:
    """Validate the model's phrase; pinyin must have one syllable per character or we make our own."""
    if not (isinstance(p, dict) and HAN.search(str(p.get("zh", "")))):
        return None
    zh = str(p["zh"]).strip()
    chars = [c for c in zh if HAN.match(c)]
    syl = str(p.get("pinyin", "")).replace(",", " ").split()
    if len(syl) != len(chars):
        syl = [s[0] for s in pinyin("".join(chars), style=Style.TONE)]
    parts = [{"zh": str(x.get("zh", "")).strip(), "en": str(x.get("en", "")).strip()}
             for x in (p.get("parts") or []) if isinstance(x, dict) and str(x.get("zh", "")).strip() in zh]
    return {"zh": zh, "en": str(p.get("en", "")).strip(), "pinyin": " ".join(syl),
            "chars": [{"zh": c, "pinyin": s} for c, s in zip(chars, syl)], "parts": parts}


def think(name: str, history: list[dict], learner: str) -> dict:
    try:
        raw = (think_chatgpt if BRAIN == "chatgpt" else think_local)(name, history, learner)
    except Exception as e:  # noqa: BLE001
        log.warning("brain failed: %s", e)
        raw = ""
    try:
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        data = {}
    say = str(data.get("say", "")).strip()
    if not say:
        return {"say": "Sorry, I didn't quite get that. Could you say it again?", "phrase": None, "focus": "",
                "verdict": "", "raw": ""}
    phrase = clean_phrase(data.get("phrase"))
    focus = str(data.get("focus", "")).strip()
    if not phrase or focus not in phrase["zh"] or not HAN.search(focus):
        focus = ""
    verdict = data.get("verdict") if data.get("verdict") in ("correct", "close", "wrong") else ""
    if not HAN.search(learner):
        verdict = ""  # verdicts only judge the learner's Mandarin
    return {"say": say, "phrase": phrase, "focus": focus, "verdict": verdict, "raw": raw}


# ---------- memory: conversation, current phrase, deck (survive restarts) ----------
STATE_DIR = Path(os.environ.get("LAOSHI_STATE", Path.home() / ".local/share/laoshi/state"))
STATE_FILE = STATE_DIR / "state.json"


def load_state() -> dict:
    st = {"history": [], "phrase": None, "focus": "", "misses": 0, "deck": [],
          "review": [], "hidden": False, "graded": "", "chat": []}
    if STATE_FILE.exists():
        st.update(json.loads(STATE_FILE.read_text()))
    for c in st["deck"]:
        c.setdefault("box", 0)
        c.setdefault("due", c.get("added", time.time()) + DAY)
    return st


def save_state() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATE, ensure_ascii=False, indent=1))
    tmp.replace(STATE_FILE)


DAY = 86400
INTERVALS = [1, 2, 4, 8, 16, 32]  # days until a card comes back, by box (a right recall moves it up a box)


def grade(card: dict, sc: float) -> None:
    if sc >= 0.85:
        card["box"] = min(card["box"] + 1, len(INTERVALS) - 1)
    elif sc < 0.5:
        card["box"] = 0
    card["due"] = time.time() + INTERVALS[card["box"]] * DAY


STATE = load_state()
_state_lock = threading.Lock()


def _backfill_chat() -> None:
    """Older state had no visible chat: rebuild it once from the model's history (notes in [...] stripped)."""
    if STATE["chat"] or not STATE["history"]:
        return
    for t in STATE["history"]:
        if t.get("learner"):
            text = re.sub(r"\s*\[[^\]]*\]", "", t["text"]).strip()
            STATE["chat"].append({"id": uuid.uuid4().hex[:10], "who": "me", "ts": 0, "text": text,
                                  "attempt": "[speech check" in t["text"], "check": [], "checked": ""})
        else:
            try:
                d = json.loads(t["text"][t["text"].index("{"): t["text"].rindex("}") + 1])
            except ValueError:
                continue
            STATE["chat"].append({"id": uuid.uuid4().hex[:10], "who": "tutor", "ts": 0, "text": d.get("say", ""),
                                  "phrase": clean_phrase(d.get("phrase")), "verdict": d.get("verdict", ""),
                                  "words": []})
    last = None
    for m in STATE["chat"]:  # a phrase card only where it first appears
        zh = (m.get("phrase") or {}).get("zh")
        if zh and zh == last:
            m["phrase"] = None
        elif zh:
            last = zh


def card_for(zh: str) -> dict | None:
    return next((c for c in STATE["deck"] if c["zh"] == zh), None)


def add_card(phrase: dict) -> dict:
    card = card_for(phrase["zh"])
    if card is None:
        card = {"id": uuid.uuid4().hex[:10], "zh": phrase["zh"], "en": phrase["en"], "pinyin": phrase["pinyin"],
                "chars": phrase["chars"], "parts": phrase["parts"], "added": time.time(),
                "best": 0.0, "tries": 0, "last": 0.0, "box": 0, "due": time.time() + DAY}
        STATE["deck"].append(card)
    return card


def remember(learner: str, reply_raw: str) -> None:
    STATE["history"] = (STATE["history"] + [{"learner": True, "text": learner},
                                            {"learner": False, "text": reply_raw}])[-60:]


HAN = re.compile(r"[\u4e00-\u9fff]+")
HAN_ONLY = re.compile(r"[^\u4e00-\u9fff]")
PAREN_PINYIN = re.compile(r"\(\s*[a-zü]*[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ][^()]*?\)", re.I)
TONED_WORD = re.compile(r"[a-zü]*[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ][a-zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü]*", re.I)


def strip_pinyin(text: str) -> str:
    """For the voice only: '杯 (bēi, cup)' -> '杯 (cup)', '(bēi)' -> ''. Loose pinyin is read without tone marks."""
    def fix(m: re.Match) -> str:
        inner = TONED_WORD.sub("", m.group(0)[1:-1]).strip(" ,;")
        return f"({inner})" if inner else ""
    text = PAREN_PINYIN.sub(fix, text)
    text = re.sub(r"\s{2,}", " ", text)
    return re.sub(r"\s+([!?.,;:])", r"\1", text).strip()


def chinese_bits(text: str) -> list[dict]:
    """The Mandarin pieces of a mixed sentence, each with pinyin, for the subtitle."""
    seen, out = set(), []
    for m in HAN.finditer(text):
        if m.group(0) not in seen:
            seen.add(m.group(0))
            out.append({"zh": m.group(0), "pinyin": to_pinyin(m.group(0))})
    return out


def to_pinyin(text: str) -> str:
    out = " ".join(s[0] for s in pinyin(text, style=Style.TONE, errors=lambda x: list(x)))
    return re.sub(r"\s+([，。！？、：,.!?:])", r"\1", out).strip()


# ---------- small ChatGPT jobs ----------

def codex_json(prompt: str, schema: dict) -> dict:
    """One tools-off Codex call that must answer with JSON matching schema."""
    with tempfile.TemporaryDirectory(prefix="laoshi-") as tmp:
        t = Path(tmp)
        (t / "schema.json").write_text(json.dumps(schema))
        args = ["codex", "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check",
                "-C", tmp, "-s", "read-only", "-c", 'approval_policy="never"', "-m", CODEX_MODEL,
                "-c", 'model_reasoning_effort="low"', "--output-schema", str(t / "schema.json"), "-o", str(t / "out.txt")]
        for feature in ("shell_tool", "unified_exec", "apps", "plugins", "computer_use", "browser_use"):
            args += ["--disable", feature]
        subprocess.run(args + ["-"], input=prompt.encode(), capture_output=True, timeout=60)
        try:
            return json.loads((t / "out.txt").read_text())
        except (OSError, ValueError):
            raise HTTPException(502, "ChatGPT didn't answer. Try again.")


# ---------- the chat the app shows (separate from the model's history) ----------
import logging as _logging  # noqa: E402
import jieba  # noqa: E402

jieba.setLogLevel(_logging.WARNING)


def words_of(text: str, phrase: dict | None = None) -> list[dict]:
    """Chinese words in a sentence, each with pinyin, so the app can offer every word on its own."""
    for c in STATE["deck"]:  # the learner's own phrases count as whole words
        jieba.add_word(c["zh"])
    seen, out = set(), []
    pz = "".join(c["zh"] for c in phrase["chars"]) if phrase else ""
    for run in HAN.findall(text):
        for w in jieba.lcut(run, HMM=False):
            if w in seen or not HAN.fullmatch(w):
                continue
            seen.add(w)
            at = pz.find(w) if pz else -1
            py = " ".join(c["pinyin"] for c in phrase["chars"][at:at + len(w)]) if at >= 0 else to_pinyin(w)
            out.append({"zh": w, "pinyin": py})
    return out


def add_msg(who: str, **kw) -> dict:
    """Append a message to the visible chat (lock held by the caller)."""
    m = {"id": uuid.uuid4().hex[:10], "who": who, "ts": time.time(), **kw}
    STATE["chat"] = (STATE["chat"] + [m])[-400:]
    return m


def tutor_msg(say: str, phrase: dict | None = None, show_phrase: bool = False, **kw) -> dict:
    return add_msg("tutor", text=say, phrase=phrase if show_phrase else None,
                   words=words_of(say, phrase), **kw)


_backfill_chat()
STATE["chat"] = [m for i, m in enumerate(STATE["chat"])
                 if not (m.get("greet") and i + 1 < len(STATE["chat"]) and STATE["chat"][i + 1].get("greet"))]
STATE["chat"] = [m for i, m in enumerate(STATE["chat"])
                 if not (i and m["who"] == "tutor" and STATE["chat"][i - 1]["who"] == "tutor"
                         and STATE["chat"][i - 1]["text"] == m["text"])]
for _m in STATE["chat"]:
    if _m["who"] == "tutor":
        _m["words"] = words_of(_m["text"], _m.get("phrase"))

# ---------- API ----------
app = FastAPI()


class TurnRequest(BaseModel):
    tutor: str
    text: str | None = None          # typed / already-recognized text
    audio_pcm16: str | None = None   # base64 16 kHz mono PCM16
    revealed: bool = False           # the learner tapped "Show me" on a review card


class SpeakRequest(BaseModel):
    text: str           # what the tutor says (English and/or Mandarin)
    speed: float = 1.0  # 0.6 = slow, for practising


class PhraseRequest(BaseModel):
    id: str             # a deck card to practise now


def voice_payload(text: str, speed: float = 1.0) -> dict:
    pcm, rate = speak(strip_pinyin(text), speed)
    return {"audio_pcm16": base64.b64encode(pcm).decode(), "sample_rate": rate}


def current() -> dict:
    return {"phrase": STATE["phrase"], "focus": STATE["focus"], "hidden": STATE["hidden"],
            "review_left": len(STATE["review"])}


def as_phrase(card: dict) -> dict:
    return {k: card[k] for k in ("zh", "en", "pinyin", "chars", "parts")}


def history_line(say: str, phrase: dict | None = None) -> None:
    STATE["history"] = (STATE["history"] + [{"learner": False, "text": json.dumps(
        {"say": say, "phrase": {k: phrase[k] for k in ("zh", "en", "pinyin", "parts")} if phrase else None,
         "focus": "", "verdict": ""}, ensure_ascii=False)}])[-60:]


def start_review(cards: list[dict], intro: str) -> str:
    """Recall practice: she gives the English, the learner says the Chinese from memory. Call with the lock held."""
    first, rest = cards[0], cards[1:]
    STATE["review"] = [c["id"] for c in rest]
    STATE["phrase"], STATE["focus"], STATE["misses"], STATE["hidden"], STATE["graded"] = \
        as_phrase(first), "", 0, True, ""
    n = len(cards)
    say = (f"{intro} Let's warm up with {'one phrase' if n == 1 else f'{n} phrases'} from your deck. "
           f"How do you say \"{first['en']}\" in Chinese?")
    history_line(say, as_phrase(first))
    return say


def due_cards(limit: int = 5) -> list[dict]:
    now = time.time()
    return sorted((c for c in STATE["deck"] if c["due"] <= now), key=lambda c: c["due"])[:limit]


@app.get("/v1/health")
def health(_: None = Depends(check_token)):
    return {"ok": True}


@app.post("/v1/speak")
def speak_api(req: SpeakRequest, _: None = Depends(check_token)):
    return {"bits": chinese_bits(req.text), **voice_payload(req.text, max(0.5, min(req.speed, 1.5)))}


@app.get("/v1/hello")
def hello_api(tutor: str, switch: bool = False, _: None = Depends(check_token)):
    """Her opening line when the app starts or the tutor is switched. No AI call: it has to be instant.

    Greetings never stack: if nothing was said since the last greeting, the new one replaces it. Switching tutor
    in the middle of a conversation is a short hello that keeps the current phrase going."""
    with _state_lock:
        chat = STATE["chat"]
        prev = chat[-1] if chat and chat[-1].get("greet") else None
        if prev:
            chat.pop()
            if STATE["history"] and not STATE["history"][-1].get("learner"):
                STATE["history"].pop()
        if switch and chat and (prev is None or prev["greet"] == "switch"):
            say = f"Hi, I'm {tutor}! I'll take it from here."
            history_line(say)
            msg = tutor_msg(say, greet="switch")
        else:
            due = due_cards()
            STATE["review"], STATE["hidden"] = [], False
            if due:
                say = start_review(due, "Welcome back!")
                msg = tutor_msg(say, STATE["phrase"], True, hidden=True, review_left=len(STATE["review"]),
                                greet="intro")
            else:
                recent = STATE["deck"][-1] if STATE["deck"] else None
                if recent:
                    say = (f"Welcome back! Last time you learned {recent['zh']}, {recent['en']}. "
                           "What would you like to learn today?")
                else:
                    say = (f"Hi, I'm {tutor}! What words or sentences would you like to learn today? "
                           "Just ask me in English, like: how do I say thank you?")
                STATE["phrase"], STATE["focus"], STATE["misses"] = None, "", 0
                history_line(say)
                msg = tutor_msg(say, greet="intro")
        save_state()
    return {"say": say, **current(), "verdict": "", "bits": chinese_bits(say) if not STATE["hidden"] else [],
            "messages": [msg], "replaced": prev["id"] if prev else "", **voice_payload(say)}


@app.post("/v1/review")
def review_api(_: None = Depends(check_token)):
    """Review on demand: the due cards, or else the five weakest."""
    with _state_lock:
        cards = due_cards() or sorted(STATE["deck"], key=lambda c: (c["best"], c["last"]))[:5]
        if not cards:
            raise HTTPException(404, "Your deck is empty.")
        say = start_review(cards, "Review time!")
        msg = tutor_msg(say, STATE["phrase"], True, hidden=True, review_left=len(STATE["review"]))
        save_state()
    return {"say": say, **current(), "verdict": "", "bits": [], "messages": [msg], **voice_payload(say)}


IDEAS_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["ideas"],
                "properties": {"ideas": {"type": "array", "items": {"type": "string"}}}}


@app.get("/v1/ideas")
def ideas_api(_: None = Depends(check_token)):
    """A few things the learner might want to learn next, built on what they already know."""
    with _state_lock:
        known = [c["en"] for c in STATE["deck"]][-30:]
        recent = [t["text"][:120] for t in STATE["history"] if t.get("learner")][-6:]
    prompt = (
        "A beginner is learning Mandarin by asking how to say things they actually need. Suggest 4 short, practical "
        "things they might want to learn next: everyday situations (food, shopping, travel, small talk, feelings). "
        "Build on what they already know with a natural next step, plus something new. Each idea is plain English, "
        "at most 6 words, written as the thing they'd say (e.g. \"No sugar, please\"). No Chinese.\n"
        f"They already know: {json.dumps(known, ensure_ascii=False)}\n"
        f"Their recent messages: {json.dumps(recent, ensure_ascii=False)}\n"
        "Reply with JSON only.")
    ideas = codex_json(prompt, IDEAS_SCHEMA).get("ideas", [])
    return {"ideas": [str(i).strip() for i in ideas if str(i).strip()][:4]}


@app.get("/v1/chat")
def chat_api(_: None = Depends(check_token)):
    return {"messages": STATE["chat"][-200:]}


class TextRequest(BaseModel):
    text: str


TRANSLATE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["translation"],
                    "properties": {"translation": {"type": "string"}}}
_translations: dict[str, str] = {}


@app.post("/v1/translate")
def translate_api(req: TextRequest, _: None = Depends(check_token)):
    """Chinese (or mixed) -> natural English; English -> simple everyday Mandarin."""
    text = req.text.strip()
    if text not in _translations:
        to = "natural English" if HAN.search(text) else "simple, natural everyday Mandarin (Chinese characters only)"
        _translations[text] = str(codex_json(
            f"Translate this into {to}. Keep it short and natural. Reply with JSON only.\n\n{text}",
            TRANSLATE_SCHEMA).get("translation", "")).strip()
    return {"translation": _translations[text]}


CARD_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["zh", "en", "pinyin", "parts"],
               "properties": {"zh": {"type": "string"}, "en": {"type": "string"}, "pinyin": {"type": "string"},
                              "parts": {"type": "array", "items": _PART}}}


@app.post("/v1/deck/add")
def deck_add(req: TextRequest, _: None = Depends(check_token)):
    """Save any Chinese word or sentence from the chat as a deck card (ChatGPT fills in meaning and pinyin)."""
    zh = "".join(HAN.findall(req.text)) if not HAN.fullmatch(req.text.strip()) else req.text.strip()
    if not zh:
        raise HTTPException(400, "There's no Chinese in that.")
    with _state_lock:
        if card_for(zh):
            return {"added": False, "deck": list(reversed(STATE["deck"]))}
    data = codex_json(
        "For a beginner's flashcard, give this Mandarin's meaning in short natural English (en), its pinyin with "
        "one toned syllable per Chinese character separated by spaces (real spoken tones, neutral where neutral), "
        "and 2-4 meaningful chunks with meanings (parts; empty list for one or two words). Keep zh exactly as given."
        f"\n\n{zh}\n\nReply with JSON only.", CARD_SCHEMA)
    data["zh"] = zh
    phrase = clean_phrase(data)
    if not phrase:
        raise HTTPException(502, "Couldn't make a card for that.")
    with _state_lock:
        add_card(phrase)
        save_state()
    return {"added": True, "deck": list(reversed(STATE["deck"]))}


@app.get("/v1/deck")
def deck_api(_: None = Depends(check_token)):
    return {"deck": list(reversed(STATE["deck"]))}


@app.delete("/v1/deck/{card_id}")
def deck_delete(card_id: str, _: None = Depends(check_token)):
    with _state_lock:
        STATE["deck"] = [c for c in STATE["deck"] if c["id"] != card_id]
        save_state()
    return {"deck": list(reversed(STATE["deck"]))}


@app.post("/v1/phrase")
def phrase_api(req: PhraseRequest, _: None = Depends(check_token)):
    """Practise a card from the deck: it becomes the current phrase, and she tells the tutor so."""
    with _state_lock:
        card = next((c for c in STATE["deck"] if c["id"] == req.id), None)
        if card is None:
            raise HTTPException(404, "no such card")
        phrase = as_phrase(card)
        say = f"Let's practise {card['zh']}, {card['en']}. Say it when you're ready!"
        STATE["phrase"], STATE["focus"], STATE["misses"] = phrase, "", 0
        STATE["review"], STATE["hidden"], STATE["graded"] = [], False, ""
        history_line(say, phrase)
        msg = tutor_msg(say, phrase, True)
        save_state()
    return {"say": say, **current(), "verdict": "", "bits": chinese_bits(say), "messages": [msg], **voice_payload(say)}


@app.post("/v1/turn")
def turn_api(req: TurnRequest, _: None = Depends(check_token)):
    t0 = time.perf_counter()
    with _state_lock:
        if req.revealed:
            STATE["hidden"] = False
        phrase, focus, hidden = STATE["phrase"], STATE["focus"], STATE["hidden"]
    target = focus or (phrase["zh"] if phrase else "")
    heard, check, cut = req.text or "", [], False
    if req.audio_pcm16:
        samples = np.frombuffer(base64.b64decode(req.audio_pcm16), dtype="<i2").astype(np.float32) / 32768
        heard, check, cut = hear(samples, target, phrase) if samples.size >= 16000 // 3 else ("", [], False)
    elif target and HAN.search(heard):
        check = syllable_check(target, heard)
    t1 = time.perf_counter()
    if not heard:
        return {"heard": ""}
    if check and phrase:  # show the phrase's own pinyin (real neutral tones) on the checked syllables
        hz = "".join(c["zh"] for c in phrase["chars"])
        at = hz.find("".join(c["zh"] for c in check))
        if at >= 0:
            for k, c in enumerate(check):
                c["pinyin"] = phrase["chars"][at + k]["pinyin"]
    if check and req.audio_pcm16:
        add_tones(samples, target, check, phrase)
    said, attempt_score = heard, None
    if check:
        attempt_score = score(check)
        with _state_lock:
            if not cut:  # a cut-off clip doesn't use up a try
                STATE["misses"] = 0 if attempt_score >= 0.85 else STATE["misses"] + 1
            misses = STATE["misses"]
        marks = " | ".join(mark(c) for c in check)
        said = f"{heard} [speech check against {target}: {marks}]"
        if cut:
            said += (" [the recording was very short, probably cut off: ask them to hold the button"
                     " until they've said the whole phrase; don't judge this try]")
        if misses >= 2:
            said += f" [attempt {misses + 1}]"
    # Review mode: tell her what the learner can see, and when to move to the next card.
    next_card = None
    with _state_lock:
        if hidden:
            said += f" [review: the learner only sees the English \"{phrase['en']}\" and is recalling the Chinese from memory]"
        if check and (STATE["review"] or hidden) and (attempt_score >= 0.85 or STATE["misses"] >= 2):
            while STATE["review"] and next_card is None:
                next_card = next((c for c in STATE["deck"] if c["id"] == STATE["review"][0]), None)
                STATE["review"].pop(0)
            if next_card:
                said += (" [review: give one or two sentences of feedback on this try and stop there: don't ask for "
                         "another try. The app asks the next review phrase right after you.]")
            elif hidden or phrase:
                said += " [review: that was the last review phrase. Congratulate briefly and ask what they want to learn today.]"
        history = list(STATE["history"])
    reply = think(req.tutor, history, said)
    t2 = time.perf_counter()
    if next_card:  # ask the next review phrase ourselves, so her words always match the card on screen
        reply["say"] = f"{reply['say'].rstrip()} Next one: how do you say \"{next_card['en']}\" in Chinese?"
        nxt = as_phrase(next_card)
        reply["raw"] = json.dumps({"say": reply["say"], "phrase": {k: nxt[k] for k in ("zh", "en", "pinyin", "parts")},
                                   "focus": "", "verdict": reply["verdict"]}, ensure_ascii=False)
    with _state_lock:
        remember(said, reply["raw"] or json.dumps({k: reply[k] for k in ("say", "verdict")}, ensure_ascii=False))
        if check and phrase and not focus:  # a full try at a deck phrase counts toward its best score
            card = card_for(phrase["zh"])
            if card:
                card["best"] = max(card["best"], full_score(check))
                card["tries"] += 1
                card["last"] = time.time()
                if STATE["graded"] != card["zh"]:  # the first try at a phrase decides when it comes back
                    grade(card, full_score(check))
                    STATE["graded"] = card["zh"]
        new_card = False
        if reply["phrase"]:
            if not phrase or reply["phrase"]["zh"] != phrase["zh"]:
                STATE["misses"] = 0
                new_card = card_for(reply["phrase"]["zh"]) is None
            add_card(reply["phrase"])
        elif reply["verdict"] == "correct" or not check:
            STATE["misses"] = 0
        STATE["phrase"], STATE["focus"] = reply["phrase"] or phrase, reply["focus"]  # last phrase stays up
        STATE["hidden"] = False
        if (STATE["phrase"] or {}).get("zh") != (phrase or {}).get("zh"):
            STATE["graded"] = ""
        if next_card:
            STATE["phrase"], STATE["focus"], STATE["misses"], STATE["hidden"], STATE["graded"] = \
                as_phrase(next_card), "", 0, True, ""
        me = add_msg("me", text=heard, attempt=bool(check), check=check, checked=target if check else "",
                     typed=bool(req.text))
        new_phrase = bool(STATE["phrase"]) and (STATE["phrase"]["zh"] != (phrase or {}).get("zh") or bool(next_card))
        tm = tutor_msg(reply["say"], STATE["phrase"], new_phrase or bool(STATE["focus"]), verdict=reply["verdict"],
                       focus=STATE["focus"], hidden=STATE["hidden"], review_left=len(STATE["review"]),
                       new_card=new_card)
        save_state()
    voice = voice_payload(reply["say"])
    t3 = time.perf_counter()
    log.info("turn: hear+tones %.2fs think %.2fs speak %.2fs | %s -> %s", t1 - t0, t2 - t1, t3 - t2, said, reply["raw"])
    return {
        "heard": heard, "attempt": bool(check), "check": check, "checked": target if check else "",
        "say": reply["say"], "verdict": reply["verdict"], **current(), "new_card": new_card, "messages": [me, tm],
        "bits": chinese_bits(reply["say"]), **voice,
    }
