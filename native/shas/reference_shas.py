"""Offline acceptance reference using the pinned original production algorithm."""
import argparse
import ast
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from export_shas import load_model, model_args, sha

SOURCE_SHA = "e50876faa92895d3531234372d0c17b27e50997b41aa3d3fe70b2874f2da8273"


def original_methods(path):
    if sha(path) != SOURCE_SHA:
        raise ValueError("Original production speech_segment.py digest differs")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"_Segment", "_trim", "_split_and_trim", "_pdac", "_build_classifier"}
    nodes = [n for n in tree.body if getattr(n, "name", None) in names]
    engine = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SpeechSegmentEngine")
    nodes += [n for n in engine.body if getattr(n, "name", None) == "_frame_probs"]
    module = ast.Module(body=nodes, type_ignores=[])
    ns = {"np": np, "dataclass": dataclass, "_FRAME_RATE": 49.95, "_INPUT_SR": 16000, "_WIN_SEC": 20.0}
    # Extract only the original algorithm, not its legacy domain runtime.
    exec(compile(module, str(path), "exec"), ns)
    return ns


def main():
    p = argparse.ArgumentParser(description=__doc__)
    model_args(p)
    p.add_argument("--original-source", type=Path, required=True)
    p.add_argument("--sample", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    model, _, feat = load_model(args)
    ns = original_methods(args.original_source)
    # Verify the independently extracted production head is loaded from the
    # exact same checkpoint, rather than using the converted model as oracle.
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    head = ns["_build_classifier"](torch, 1024, 2).eval()
    head.load_state_dict(ck["state_dict"], strict=True)
    instance = SimpleNamespace(device="cpu", model=model, sfc=head, feat=feat, _WIN_SEC=20.0)
    args.output.mkdir(parents=True, exist_ok=False)
    samples = []
    def add(name, y):
        path = args.output / (name + ".wav")
        sf.write(path, y, 16000, subtype="PCM_16")
        pcm, rate = sf.read(path, dtype="float32")
        assert rate == 16000 and pcm.ndim == 1
        if len(pcm) < 8000:
            intervals = []
        else:
            probs = ns["_frame_probs"](instance, pcm)
            intervals = [[round(s.start / 49.95, 3), round(s.end / 49.95, 3)]
                         for s in ns["_pdac"](probs, 26.0, .2, .5, True) if s.duration >= .2]
            np.save(args.output / (name + ".probs.npy"), probs)
        samples.append({"name": name, "path": str(path.resolve()), "duration": len(pcm)/rate,
                        "expected": {"segments": intervals}, "sha256": sha(path)})
        print(name, intervals, flush=True)

    for i, sample in enumerate(args.sample):
        y, rate = sf.read(sample, dtype="float32")
        assert rate == 16000 and y.ndim == 1
        add("real-" + str(i), y)
        if i == 0:
            add("sub-half-second", y[:4800])
            sf.write(args.output / "wrong-rate.wav", y, 8000, subtype="PCM_16")
    manifest = {"samples": samples, "wrong_rate": str((args.output / "wrong-rate.wav").resolve()),
                "original_source_sha256": SOURCE_SHA}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
