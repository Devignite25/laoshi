"""Export a trained tone model to ONNX (fp32) and an int8 copy for phones.

    python export.py <model dir> <out dir>

Writes <out>/tone.onnx (fp32), <out>/tone.int8.onnx (dynamic int8 weights), vocab.json and
preprocessor_config.json. Input: float32 [1, samples] at 16 kHz, already normalised (zero mean, unit
variance, as Wav2Vec2FeatureExtractor does). Output: logits [1, frames, vocab].
"""
import shutil
import sys
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import Wav2Vec2ForCTC

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
model = Wav2Vec2ForCTC.from_pretrained(src).eval()
dummy = torch.randn(1, 16000 * 3)
fp32 = out / "tone.onnx"
torch.onnx.export(model, (dummy,), fp32, input_names=["audio"], output_names=["logits"],
                  dynamic_axes={"audio": {1: "samples"}, "logits": {1: "frames"}}, opset_version=17, dynamo=False)
quantize_dynamic(fp32, out / "tone.int8.onnx", weight_type=QuantType.QInt8)
for f in ("vocab.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json"):
    if (src / f).exists():
        shutil.copy(src / f, out / f)
for f in sorted(out.iterdir()):
    print(f"{f.name:32s} {f.stat().st_size / 1e6:8.1f} MB")
