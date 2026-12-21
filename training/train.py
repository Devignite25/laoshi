"""Fine-tune wav2vec2 into Laoshi's tone model (pinyin initials + finals with tones, CTC).

    python train.py --base $LAOSHI_TONE/base-a --out .../run-a --hours 9

--base: option A = a wav2vec2 already fine-tuned on Chinese (its head is replaced; the body keeps what it knows);
option B = facebook/wav2vec2-large-xlsr-53 (raw multilingual). Resumes from <out>/last if it exists.
Every --eval-every steps it scores the AISHELL dev subset and keeps the best as <out>/best (a Hugging Face
model folder the server can load as-is).
"""
from __future__ import annotations

import argparse
import os
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from augment import augment
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, Wav2Vec2Processor

TONE_DIR = os.environ.get("LAOSHI_TONE", "laoshi-tone")  # where the datasets and runs live
ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--data", default=os.path.join(TONE_DIR, "data"))
ap.add_argument("--out", required=True)
ap.add_argument("--hours", type=float, default=9.0, help="stop after this much training time (this run)")
ap.add_argument("--max-steps", type=int, default=0, help="stop after this many updates (0 = by time)")
ap.add_argument("--total-steps", type=int, default=20000, help="length of the learning-rate schedule")
ap.add_argument("--batch-seconds", type=float, default=90.0, help="audio per micro-batch")
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=5e-5, help="body learning rate")
ap.add_argument("--head-lr", type=float, default=5e-4)
ap.add_argument("--head-only-steps", type=int, default=400, help="train just the new head first (option A)")
ap.add_argument("--eval-every", type=int, default=1000)
ap.add_argument("--eval-n", type=int, default=600)
ap.add_argument("--max-seconds", type=float, default=15.0)
ap.add_argument("--augment", type=float, default=0.0, help="share of training clips made to sound like a phone (0..1)")
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--data-seed", type=int, default=0, help="change to see clips in a different order (e.g. a restart)")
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
PAD = vocab["<pad>"]


def read_tsv(name):
    rows = []
    for line in open(data / f"{name}.tsv", encoding="utf-8"):
        p, d, toks = line.rstrip("\n").split("\t")
        if float(d) <= args.max_seconds:
            rows.append((p, float(d), [vocab.get(t, vocab["<unk>"]) for t in toks.split()]))
    return rows


train = read_tsv("train")
dev = read_tsv("dev")
random.Random(0).shuffle(dev)
dev = dev[: args.eval_n]
log(f"train {len(train)} utts ({sum(r[1] for r in train) / 3600:.0f} h), dev subset {len(dev)}")

# Processor files, written once so <out>/best is a complete model folder.
proc_dir = out / "processor"
if not proc_dir.exists():
    proc_dir.mkdir()
    (proc_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    tok = Wav2Vec2CTCTokenizer(str(proc_dir / "vocab.json"), unk_token="<unk>", pad_token="<pad>",
                               bos_token="<s>", eos_token="</s>", word_delimiter_token="|")
    fe = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0,
                                  do_normalize=True, return_attention_mask=True)
    Wav2Vec2Processor(feature_extractor=fe, tokenizer=tok).save_pretrained(proc_dir)

resume = out / "last"
src = resume if (resume / "model.safetensors").exists() else Path(args.base)
model = Wav2Vec2ForCTC.from_pretrained(
    src, vocab_size=len(vocab), pad_token_id=PAD, ctc_loss_reduction="mean", ctc_zero_infinity=True,
    mask_time_prob=0.05, layerdrop=0.05, attention_dropout=0.05, hidden_dropout=0.05,
    feat_proj_dropout=0.05, final_dropout=0.05, ignore_mismatched_sizes=True,
)
model.freeze_feature_encoder()
model.gradient_checkpointing_enable()
model.cuda()

head = [p for n, p in model.named_parameters() if n.startswith("lm_head")]
body = [p for n, p in model.named_parameters() if not n.startswith("lm_head") and p.requires_grad]
opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.head_lr}], weight_decay=0.0)
state = {"step": 0, "best": 1e9, "epoch": 0}
if src == resume:
    opt.load_state_dict(torch.load(resume / "optim.pt", map_location="cuda", weights_only=True))
    state = json.loads((resume / "state.json").read_text())
    log("resumed at step", state["step"])
base_lrs = [args.lr, args.head_lr]


def lr_scale(step):
    warm = max(1, args.total_steps // 10)
    if step < warm:
        return step / warm
    return max(0.02, 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / (args.total_steps - warm)))))


def batches(rows, seed):
    """Group similar-length clips so little of each batch is padding; cap total audio per batch."""
    rng = random.Random(seed)
    idx = sorted(range(len(rows)), key=lambda i: rows[i][1] + rng.random())
    out_b, cur, longest = [], [], 0.0
    for i in idx:
        d = rows[i][1]
        if cur and max(longest, d) * (len(cur) + 1) > args.batch_seconds:
            out_b.append(cur)
            cur, longest = [], 0.0
        cur.append(i)
        longest = max(longest, d)
    if cur:
        out_b.append(cur)
    rng.shuffle(out_b)
    return out_b


def load_cpu(rows, ids, rng=None):
    """Read (and maybe augment) one batch. Returns CPU tensors: audio, mask, labels."""
    waves = []
    raw = []
    for i in ids:
        w, sr = sf.read(rows[i][0], dtype="float32")
        if w.ndim > 1:
            w = w.mean(1)
        raw.append(w)
    for k, w in enumerate(raw):
        if rng is not None and rng.random() < args.augment:
            other = raw[(k + 1) % len(raw)] if len(raw) > 1 else None  # faint babble from a batch-mate
            w = augment(w, rng, other)
        waves.append((w - w.mean()) / (w.std() + 1e-7))
    n = max(len(w) for w in waves)
    x = np.zeros((len(waves), n), np.float32)
    mask = np.zeros((len(waves), n), np.int64)
    for k, w in enumerate(waves):
        x[k, : len(w)] = w
        mask[k, : len(w)] = 1
    labs = [rows[i][2] for i in ids]
    L = max(len(l) for l in labs)
    y = np.full((len(labs), L), -100, np.int64)
    for k, l in enumerate(labs):
        y[k, : len(l)] = l
    return torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(y)


def load(rows, ids):
    return tuple(t.cuda() for t in load_cpu(rows, ids))


class Batches(torch.utils.data.Dataset):
    """Training batches, prepared in worker processes so the GPU never waits on reading/augmenting audio."""

    def __init__(self, bl, seed):
        self.bl, self.seed = bl, seed

    def __len__(self):
        return len(self.bl)

    def __getitem__(self, k):
        return load_cpu(train, self.bl[k], np.random.default_rng([self.seed, k]))


inv = {i: t for t, i in vocab.items()}


def to_sylls(ids):
    """Token ids -> list of (toned syllable). Initials attach to the next final."""
    out_s, ini = [], ""
    for i in ids:
        t = inv.get(int(i), "")
        if t in vocab and t[-1:].isdigit():
            out_s.append(ini + t)
            ini = ""
        elif t not in ("<pad>", "<s>", "</s>", "<unk>"):
            ini = t
    return out_s


def edits(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[-1]


@torch.no_grad()
def evaluate():
    model.eval()
    e_tok = e_syl = e_base = n_tok = n_syl = 0
    for b in batches(dev, 0):
        x, mask, y = load(dev, b)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, attention_mask=mask).logits
        for k, row in enumerate(logits.argmax(-1).cpu().numpy()):
            hyp = [int(t) for t, prev in zip(row, np.r_[-1, row[:-1]]) if t != prev and t != PAD]
            ref = [int(t) for t in y[k].cpu().numpy() if t != -100]
            e_tok += edits(hyp, ref)
            n_tok += len(ref)
            hs, rs = to_sylls(hyp), to_sylls(ref)
            e_syl += edits(hs, rs)
            e_base += edits([s.rstrip("12345") for s in hs], [s.rstrip("12345") for s in rs])
            n_syl += len(rs)
    model.train()
    return e_tok / n_tok, e_syl / n_syl, e_base / n_syl


def save(dest: Path, with_optim: bool):
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp, safe_serialization=True)
    for f in proc_dir.iterdir():
        shutil.copy(f, tmp / f.name)
    if with_optim:
        torch.save(opt.state_dict(), tmp / "optim.pt")
        (tmp / "state.json").write_text(json.dumps(state))
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)


model.train()
t0 = time.time()
deadline = t0 + args.hours * 3600
run_steps = 0
seen = loss_sum = 0.0
while True:
    seed = state["epoch"] + 1000 * args.data_seed
    bl = batches(train, seed)
    skip = state.get("batch_in_epoch", 0)
    loader = torch.utils.data.DataLoader(Batches(bl[skip:], seed * 100003 + skip), batch_size=None, shuffle=False,
                                         num_workers=args.workers, prefetch_factor=4, pin_memory=True,
                                         persistent_workers=False)
    for bi, (x, mask, y) in enumerate(loader, start=skip):
        x, mask, y = x.cuda(non_blocking=True), mask.cuda(non_blocking=True), y.cuda(non_blocking=True)
        frozen = state["step"] < args.head_only_steps
        for p in body:
            p.requires_grad_(not frozen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, attention_mask=mask, labels=y).loss / args.accum
        loss.backward()
        loss_sum += loss.item() * args.accum
        seen += 1
        state["batch_in_epoch"] = bi + 1
        if seen % args.accum:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g, base_lr in zip(opt.param_groups, base_lrs):
            g["lr"] = base_lr * lr_scale(state["step"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        state["step"] += 1
        run_steps += 1
        s = state["step"]
        if s % 50 == 0:
            el = time.time() - t0
            log(f"step {s} ep {state['epoch']} loss {loss_sum / seen:.3f} lr {opt.param_groups[0]['lr']:.2e} "
                f"{run_steps / el * 3600:.0f} steps/h mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
            seen = loss_sum = 0.0
        stop = (args.max_steps and run_steps >= args.max_steps) or time.time() > deadline
        if s % args.eval_every == 0 or stop:
            ter, ser, ber = evaluate()
            log(f"EVAL step {s}: token err {ter:.3f}  syllable err (with tone) {ser:.3f}  "
                f"syllable err (ignoring tone) {ber:.3f}")
            if ser < state["best"]:
                state["best"] = ser
                save(out / "best", False)
                log("  new best saved")
            save(out / "last", True)
        if stop:
            log("stopping:", "step limit" if args.max_steps and run_steps >= args.max_steps else "time limit")
            raise SystemExit(0)
    state["epoch"] += 1
    state["batch_in_epoch"] = 0
