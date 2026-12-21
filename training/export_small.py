"""Export the small Conformer tone model to ONNX (fp32) and an int8 copy for phones.

    python export_small.py <run dir with best.pt + vocab.json> <out dir>

Input: float32 [1, samples] at 16 kHz, normalised (zero mean, unit variance over the clip). The log-mel front end
is inside the model. Output: logits [1, frames, vocab] with the same tokens as the big model.
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

import small_model
from small_model import SmallTone


class ExportAttention(torch.nn.Module):
    """Same maths and weights as nn.MultiheadAttention (no padding mask, eval), written with reshapes that keep the
    time axis dynamic: the built-in one bakes the traced clip length into the ONNX graph."""

    def __init__(self, mha: torch.nn.MultiheadAttention):
        super().__init__()
        self.h, self.d = mha.num_heads, mha.embed_dim
        self.w, self.b = mha.in_proj_weight, mha.in_proj_bias
        self.out = mha.out_proj

    def forward(self, q, k, v, key_padding_mask=None, need_weights=False):
        b = q.shape[0]
        qkv = torch.nn.functional.linear(q, self.w, self.b).reshape(b, -1, 3, self.h, self.d // self.h)
        qq, kk, vv = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # (B, H, T, dh)
        a = torch.softmax(qq @ kk.transpose(-1, -2) / (self.d // self.h) ** 0.5, dim=-1)
        y = (a @ vv).transpose(1, 2).reshape(b, -1, self.d)
        return self.out(y), None

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
vocab = json.loads((src / "vocab.json").read_text())
model = SmallTone(len(vocab))
model.load_state_dict(torch.load(src / "best.pt", map_location="cpu", weights_only=True))
model.eval()
x = torch.randn(1, 16000 * 5)
with torch.no_grad():
    ref = model(x)
    for blk in model.blocks:
        blk.att = ExportAttention(blk.att)
    print(f"max difference after swapping attention: {(model(x) - ref).abs().max():.2e}")
print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters")
fp32 = out / "tone.onnx"
torch.onnx.export(model, (torch.randn(1, 16000 * 3),), fp32, input_names=["audio"], output_names=["logits"],
                  dynamic_axes={"audio": {1: "samples"}, "logits": {1: "frames"}}, opset_version=17, dynamo=False)
quantize_dynamic(fp32, out / "tone.int8.onnx", weight_type=QuantType.QInt8)
shutil.copy(src / "vocab.json", out / "vocab.json")
(out / "SMALL").write_text("small Conformer: normalise audio yourself, decode with vocab.json\n")
import numpy as np
import onnxruntime as ort
for name in ("tone.onnx", "tone.int8.onnx"):
    sess = ort.InferenceSession(str(out / name), providers=["CPUExecutionProvider"])
    for secs in (1.3, 7.9):
        x = torch.randn(1, int(16000 * secs))
        with torch.no_grad():
            ref = model(x).numpy()
        got = sess.run(None, {"audio": x.numpy()})[0]
        print(f"{name} on a {secs}s clip: {got.shape[1]} frames, max diff {np.abs(got - ref).max():.2e}, "
              f"same tokens {np.mean(got.argmax(-1) == ref.argmax(-1)):.1%}")
for f in sorted(out.iterdir()):
    print(f"{f.name:20s} {f.stat().st_size / 1e6:8.1f} MB")
