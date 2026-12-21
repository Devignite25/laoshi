"""Train the small Conformer-CTC tone model (small_model.SmallTone) from scratch.

    python train_small.py --data <dir with train.tsv, vocab.json> --out <dir> [--steps 40000]

Data: the same manifests as train.py (path, seconds, tokens). Dev = 400 native dev clips (AISHELL/THCHS) +
400 Common Voice dev clips, scored separately. Augmentation: speed 0.9/1.1 (half the clips) + SpecAugment.
Resumable from <out>/last.pt; the best model by Common Voice syllable error goes to <out>/best.pt.
"""
from __future__ import annotations

import argparse
import os
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly

from score import align, sylls
from small_model import SmallTone, spec_augment

TONE_DIR = os.environ.get("LAOSHI_TONE", "laoshi-tone")  # where the datasets and runs live
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(TONE_DIR, "data-mix"))
ap.add_argument("--native-dev", default=os.path.join(TONE_DIR, "data/dev.tsv"))
ap.add_argument("--out", required=True)
ap.add_argument("--steps", type=int, default=40000)
ap.add_argument("--warmup", type=int, default=2500)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch-seconds", type=float, default=800.0)
ap.add_argument("--max-seconds", type=float, default=15.0)
ap.add_argument("--speed", type=float, default=0.5, help="share of clips sped up/slowed down")
ap.add_argument("--eval-every", type=int, default=2000)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--hours", type=float, default=12.0)
ap.add_argument("--packed", default="", help="dir from pack.py: read training audio from one sorted file")
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
log_f = open(out / "train.log", "a")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    log_f.write(s + "\n")
    log_f.flush()


data = Path(args.data)
vocab = json.loads((data / "vocab.json").read_text())
inv = {i: t for t, i in vocab.items()}
BLANK = vocab["<pad>"]


def read_tsv(path, max_s=args.max_seconds):
    rows = []
    for line in open(path, encoding="utf-8"):
        p, d, toks = line.rstrip("\n").split("\t")
        if float(d) <= max_s:
            rows.append((p, float(d), [vocab.get(t, vocab["<unk>"]) for t in toks.split()]))
    return rows


if args.packed:
    PK = dict(np.load(Path(args.packed) / "index.npz"))
    keep = PK["seconds"] <= args.max_seconds
    assert keep.all(), "pack with the same --max-seconds"
    train = [None] * len(PK["seconds"])
    train_hours = float(PK["seconds"].sum()) / 3600
else:
    train = read_tsv(data / "train.tsv")
    train_hours = sum(r[1] for r in train) / 3600
rng0 = random.Random(0)
cv_dev = read_tsv(data / "dev.tsv")
nat_dev = read_tsv(args.native_dev)
rng0.shuffle(cv_dev)
rng0.shuffle(nat_dev)
cv_dev, nat_dev = cv_dev[:400], nat_dev[:400]
log(f"train {len(train)} utts ({train_hours:.0f} h); dev {len(nat_dev)} native + {len(cv_dev)} CV")
(out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))


def batches(rows, seed):
    rng = random.Random(seed)
    idx = sorted(range(len(rows)), key=lambda i: rows[i][1] + rng.random())
    bl, cur, longest = [], [], 0.0
    for i in idx:
        d = rows[i][1] * 1.12  # room for slowed-down clips
        if cur and max(longest, d) * (len(cur) + 1) > args.batch_seconds:
            bl.append(cur)
            cur, longest = [], 0.0
        cur.append(i)
        longest = max(longest, d)
    if cur:
        bl.append(cur)
    rng.shuffle(bl)
    return bl


def load_cpu(rows, ids, rng=None):
    raw = []
    for i in ids:
        w, _ = sf.read(rows[i][0], dtype="float32")
        raw.append(w.mean(1) if w.ndim > 1 else w)
    return make_batch(raw, [rows[i][2] for i in ids], rng)


def make_batch(raw, labs, rng=None):
    waves = []
    for w in raw:
        if rng is not None and rng.random() < args.speed:
            up, down = (10, 9) if rng.random() < 0.5 else (9, 10)  # 0.9x or 1.1x speed
            w = resample_poly(w, up, down).astype(np.float32)
        waves.append((w - w.mean()) / (w.std() + 1e-7))
    n = max(len(w) for w in waves)
    x = np.zeros((len(waves), n), np.float32)
    lens = np.array([len(w) for w in waves], np.int64)
    for k, w in enumerate(waves):
        x[k, : len(w)] = w
    return (torch.from_numpy(x), torch.from_numpy(lens), torch.tensor([t for l in labs for t in l], dtype=torch.long),
            torch.tensor([len(l) for l in labs], dtype=torch.long))


class Batches(torch.utils.data.Dataset):
    def __init__(self, bl, seed):
        self.bl, self.seed = bl, seed
        self.mm = None

    def __len__(self):
        return len(self.bl)

    def __getitem__(self, k):
        rng = np.random.default_rng([self.seed, k])
        if not args.packed:
            return load_cpu(train, self.bl[k], rng)
        if self.mm is None:  # opened lazily, once per worker
            self.mm = np.memmap(Path(args.packed) / "audio.i16", dtype=np.int16, mode="r")
        i, j = self.bl[k]
        o0 = PK["offset"][i]
        blob = np.asarray(self.mm[o0: PK["offset"][j - 1] + PK["samples"][j - 1]], dtype=np.float32) / 32768.0
        raw = [blob[PK["offset"][n] - o0: PK["offset"][n] - o0 + PK["samples"][n]] for n in range(i, j)]
        labs = [PK["tokens"][PK["tok_off"][n]: PK["tok_off"][n + 1]].tolist() for n in range(i, j)]
        return make_batch(raw, labs, rng)


def packed_batches(seed):
    """Runs of neighbouring clips in the length-sorted file, each one sequential read; window start varies by epoch."""
    rng = random.Random(seed)
    secs = PK["seconds"]
    n = len(secs)
    bl, i = [], 0
    first = rng.randrange(1, 40)
    bl.append((0, first))
    i = first
    while i < n:
        j = i + 1
        while j < n and (j - i + 1) * secs[j] * 1.12 <= args.batch_seconds:
            j += 1
        bl.append((i, j))
        i = j
    rng.shuffle(bl)
    return bl


model = SmallTone(len(vocab)).cuda()
log(f"model {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters")
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-2)
state = {"step": 0, "best": 1e9, "epoch": 0}
if (out / "last.pt").exists():
    ck = torch.load(out / "last.pt", map_location="cuda", weights_only=True)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    state = json.loads((out / "state.json").read_text())
    log("resumed at step", state["step"])


def lr_at(step):
    if step < args.warmup:
        return args.lr * step / args.warmup
    t = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.lr * max(0.02, 0.5 * (1 + math.cos(math.pi * t)))


def decode(logits, n):
    ids = logits[:n].argmax(-1).tolist()
    toks, prev = [], -1
    for i in ids:
        if i != prev and i != BLANK:
            toks.append(inv[i])
        prev = i
    return toks


@torch.no_grad()
def evaluate(rows):
    model.eval()
    et = eb = n = ok = tn = 0
    for s in range(0, len(rows), 24):
        ids = list(range(s, min(s + 24, len(rows))))
        x, lens, _, _ = load_cpu(rows, ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x.cuda(), lens.cuda()).float()
        nf = SmallTone.out_frames(lens)
        for k, i in enumerate(ids):
            h = sylls(decode(lg[k], int(nf[k])))
            r = sylls([inv[t] for t in rows[i][2]])
            et += align([f"{a}{b}" for a, b in h], [f"{a}{b}" for a, b in r])[0]
            e, pairs = align([a for a, _ in h], [a for a, _ in r])
            eb += e
            n += len(r)
            for a, b in pairs:
                if h[a][0] == r[b][0]:
                    tn += 1
                    ok += h[a][1] == r[b][1]
    model.train()
    return et / n, eb / n, ok / max(1, tn)


def save(name):
    tmp = out / (name + ".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict()} if name == "last.pt" else model.state_dict(), tmp)
    tmp.rename(out / name)


t_start, t0, run_loss, run_n = time.time(), time.time(), 0.0, 0
model.train()
done = False
while not done:
    bl = packed_batches(state["epoch"] + 7) if args.packed else batches(train, state["epoch"] + 7)
    loader = torch.utils.data.DataLoader(Batches(bl, state["epoch"]), batch_size=None, shuffle=False,
                                         num_workers=args.workers, prefetch_factor=4, pin_memory=True,
                                         persistent_workers=False)
    skip = state.get("batch_in_epoch", 0)
    for b, (x, lens, ys, ylens) in enumerate(loader):
        if b < skip:
            continue
        x, lens = x.cuda(non_blocking=True), lens.cuda(non_blocking=True)
        for g in opt.param_groups:
            g["lr"] = lr_at(state["step"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x, lens, specaug=spec_augment)
        lp = lg.float().log_softmax(-1).transpose(0, 1)
        nf = SmallTone.out_frames(lens)
        loss = F.ctc_loss(lp, ys.cuda(), nf, ylens.cuda(), blank=BLANK, zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        state["step"] += 1
        state["batch_in_epoch"] = b + 1
        run_loss += loss.item()
        run_n += 1
        if state["step"] % 100 == 0:
            rate = run_n / (time.time() - t0) * 3600
            log(f"step {state['step']} ep {state['epoch']} loss {run_loss / run_n:.3f} lr {lr_at(state['step']):.2e} "
                f"{rate:.0f} steps/h mem {torch.cuda.max_memory_allocated() / 1e9:.1f}G")
            t0, run_loss, run_n = time.time(), 0.0, 0
        if state["step"] % args.eval_every == 0 or state["step"] >= args.steps:
            nt, nb, ntone = evaluate(nat_dev)
            ct, cb, ctone = evaluate(cv_dev)
            log(f"EVAL step {state['step']}: native {nt:.3f}/{nb:.3f}/tone {ntone:.3f}   CV {ct:.3f}/{cb:.3f}/tone {ctone:.3f}")
            if ct < state["best"]:
                state["best"] = ct
                save("best.pt")
                log("  new best saved")
            save("last.pt")
            (out / "state.json").write_text(json.dumps(state))
        if state["step"] >= args.steps or time.time() - t_start > args.hours * 3600:
            done = True
            break
    else:
        state["epoch"] += 1
        state["batch_in_epoch"] = 0
save("last.pt")
(out / "state.json").write_text(json.dumps(state))
log("finished at step", state["step"])
