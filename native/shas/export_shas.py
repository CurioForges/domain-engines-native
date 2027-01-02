"""Offline exact production-weight SHAS conversion. No Python is used at inference."""
# SHAS classifier adapted from mt-upc/SHAS, MIT; see LICENSE.
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

HEAD_SHA = "3bbb8e8787e3772512c47002a5d03b2897c96d8cfd85198201c1b3f7322fe212"
BONE_SHA = "683ca455157e8c9da75a67eb0c7737768f3db9f0876e3ca1fec53320babdfe6b"
CONFIG_SHA = "0bffa0d0e98153e883b828d86491f3c6062cb563dc9d7a9cfd1790da30c286ac"
FEAT_SHA = "a2254a5b58f72cd4de3632f8eee64f3f098b7c1402128d2f419e7d00ae13e335"
WINDOW = 320000


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class Classifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(1024, nhead=8, activation="gelu", batch_first=True, norm_first=True),
            num_layers=2,
        )
        self.dropout = torch.nn.Dropout(p=0.1)
        self.layer_norm = torch.nn.LayerNorm(1024)
        self.classification_layer = torch.nn.Linear(1024, 1)

    def forward(self, features, attention_mask):
        features = self.dropout(features)
        features = self.transformer(features, src_key_padding_mask=~attention_mask.bool())
        return self.classification_layer(self.layer_norm(features)).squeeze(-1)


def load_model(args):
    for path, digest in [(args.checkpoint, HEAD_SHA), (args.backbone, BONE_SHA), (args.config, CONFIG_SHA), (args.feature_config, FEAT_SHA)]:
        if sha(path) != digest:
            raise ValueError(f"Unexpected production weight/config digest: {path}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    spec = checkpoint["args"]
    assert spec.model_name == "facebook/wav2vec2-xls-r-300m"
    assert spec.wav2vec_keep_layers == 15 and spec.classifier_n_transformer_layers == 2
    config = Wav2Vec2Config.from_json_file(args.config)
    config.num_hidden_layers = 15
    model = Wav2Vec2Model(config)
    keys = set(model.state_dict())
    found = {}
    with safe_open(args.backbone, framework="pt", device="cpu") as file:
        for key in file.keys():
            if key.startswith("wav2vec2."):
                name = key[9:]
                name = {
                    "encoder.pos_conv_embed.conv.weight_g": "encoder.pos_conv_embed.conv.parametrizations.weight.original0",
                    "encoder.pos_conv_embed.conv.weight_v": "encoder.pos_conv_embed.conv.parametrizations.weight.original1",
                }.get(name, name)
                if name in keys:
                    found[name] = file.get_tensor(key)
    model.load_state_dict(found, strict=True)
    del found
    model.encoder.layer_norm = torch.nn.Identity()
    classifier = Classifier()
    classifier.load_state_dict(checkpoint["state_dict"], strict=True)
    feat = Wav2Vec2FeatureExtractor(**json.loads(args.feature_config.read_text()))
    return model.eval().requires_grad_(False), classifier.eval().requires_grad_(False), feat


def model_args(parser):
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--feature-config", type=Path, required=True)


def inputs(samples):
    return (torch.from_numpy(samples).reshape(1, -1),)


class Graph(torch.nn.Module):
    def __init__(self, model, head):
        super().__init__()
        self.model = model
        self.head = head

    def forward(self, samples):
        # Production feature extractor normalization, single unpadded audio.
        centered = samples - samples.mean(dim=1, keepdim=True)
        values = centered / (centered.square().mean(dim=1, keepdim=True) + 1e-7).sqrt()
        hidden = self.model(values, attention_mask=None, return_dict=False)[0]
        mask = torch.ones(hidden.shape[:2], dtype=torch.long, device=hidden.device)
        return self.head(hidden, mask).sigmoid()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_args(parser)
    parser.add_argument("--iree-package", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True, help="16kHz mono WAV for independent conversion validation")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import soundfile as sf
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    model, head, feat = load_model(args)
    graph = Graph(model, head).eval()
    y, rate = sf.read(args.sample, dtype="float32")
    assert rate == 16000 and y.ndim == 1
    torch.backends.mha.set_fastpath_enabled(False)
    checks = {}
    with torch.inference_mode():
        for n in (8000, 48000, 131520, 160003, WINDOW):
            sample = np.resize(y, n)
            inp = feat(sample, sampling_rate=16000, return_tensors="pt")
            hidden = model(inp.input_values, attention_mask=inp.get("attention_mask")).last_hidden_state
            ref = head(hidden, torch.ones(hidden.shape[:2], dtype=torch.long)).sigmoid()
            actual = graph(*inputs(sample))
            torch.testing.assert_close(actual, ref, atol=1e-4, rtol=1e-4)
            checks[n] = ref.clone()
            print("REFERENCE", n, float((actual - ref).abs().max()), flush=True)
    with torch.no_grad():
        exported = torch.export.export(graph, inputs(np.resize(y, 131520)), dynamic_shapes=({1: torch.export.Dim.AUTO},), strict=False)
        decomposed = exported.run_decompositions()
    # The compiler understands the single-axis squeeze spelling. Torch FX
    # emitted the equivalent singleton-list spelling; normalize only that.
    for node in decomposed.graph_module.graph.nodes:
        if node.op == "call_function" and node.target == torch.ops.aten.squeeze.dims:
            dims = node.args[1]
            assert len(dims) == 1
            node.target = torch.ops.aten.squeeze.dim
            node.args = (node.args[0], dims[0])
    decomposed.graph_module.graph.lint()
    decomposed.graph_module.recompile()
    with torch.no_grad():
        runnable = decomposed.module()
        for n, ref in checks.items():
            actual = runnable(*inputs(np.resize(y, n)))
            torch.testing.assert_close(actual, ref, atol=1e-4, rtol=1e-4)
    sys.path.insert(0, str(args.iree_package.resolve()))
    from iree.compiler.version import REVISIONS
    from iree.compiler.extras.fx_importer import FxImporter
    assert REVISIONS["IREE"] == "e4a3b0405d7d23554da26403658d0e8c3c5ecf25"
    importer = FxImporter()
    importer.import_frozen_program(decomposed, func_name="main")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.parent / ("compile-" + output.stem)
    temp.mkdir(exist_ok=False)
    graph_path = temp / "shas.mlirbc"
    with graph_path.open("wb") as file:
        importer.module.operation.write_bytecode(file)
    compiler = args.iree_package.resolve() / "iree/compiler/_mlir_libs/iree-compile.exe"
    subprocess.run([str(compiler), str(graph_path), "--iree-input-type=torch", "--iree-hal-target-backends=llvm-cpu", "-o", str(output)], env=dict(os.environ,TEMP=str(temp),TMP=str(temp)),check=True)
    print("VMFB SHA256", sha(output))


if __name__ == "__main__":
    main()
