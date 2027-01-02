"""Offline conversion only; not imported or used by the Windows inference process."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--beats-source", type=Path, required=True)
    p.add_argument("--iree-package", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    checkpoint = args.checkpoint.resolve()
    expected = "e5815275a04b6885e7b8af63d120b29bffae2cd2225cf4915e1ec6d819d3022c"
    with checkpoint.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    sys.path.insert(0, str(args.beats_source.resolve()))
    sys.path.insert(0, str(args.iree_package.resolve()))
    import torch
    from BEATs import BEATs, BEATsConfig
    from iree.compiler.version import REVISIONS
    from iree.compiler.extras.fx_importer import FxImporter
    assert REVISIONS["IREE"] == "e4a3b0405d7d23554da26403658d0e8c3c5ecf25"
    torch.set_num_threads(4)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = BEATs(BEATsConfig(ck["cfg"])).eval()
    model.load_state_dict(ck["model"], strict=True)
    del ck
    with torch.no_grad():
        waveform = torch.zeros((1, 64000), dtype=torch.float32)
        features = model.preprocess(waveform)
        reference = model.extract_features(waveform, padding_mask=None)[0]
        # Export at the original preprocessing boundary; everything after it is unchanged.
        model.preprocess = lambda source, **kwargs: source
    class Graph(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, features):
            return self.model.extract_features(features, padding_mask=None)[0]
    graph = Graph(model).eval()
    with torch.no_grad():
        assert torch.equal(reference, graph(features))
    exported = torch.export.export(graph, (features,), dynamic_shapes=({1: torch.export.Dim.AUTO},), strict=False)
    with torch.no_grad():
        for frames in (98, 199, 398, 998):
            value = features[:,torch.arange(frames) % features.shape[1],:]
            torch.testing.assert_close(exported.module()(value), graph(value), rtol=0, atol=0)
    exported = exported.run_decompositions()
    importer = FxImporter()
    importer.import_frozen_program(exported, func_name="main")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.parent / ("compile-" + output.stem)
    tmp.mkdir(exist_ok=False)
    mlir = tmp / "beats.mlirbc"
    with mlir.open("wb") as file:
        importer.module.operation.write_bytecode(file)
    env = dict(os.environ, TEMP=str(tmp), TMP=str(tmp))
    compiler = args.iree_package.resolve() / "iree/compiler/_mlir_libs/iree-compile.exe"
    subprocess.run([str(compiler), str(mlir), "--iree-input-type=torch", "--iree-hal-target-device=vulkan",
                    "--iree-vulkan-target=ampere", "-o", str(output)], check=True, env=env)
    with output.open("rb") as stream:
        print("VMFB SHA256", hashlib.file_digest(stream, "sha256").hexdigest())

if __name__ == "__main__":
    main()
