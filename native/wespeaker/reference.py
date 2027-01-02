"""Offline reference only: pinned production pyannote checkpoint, no engine runtime dependency."""
import argparse
import hashlib
import json
from pathlib import Path
import wave

import numpy as np
import torch
from pyannote.audio import Model
from pyannote.audio.core.task import Problem, Resolution, Specifications
from torch.torch_version import TorchVersion

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--sample", nargs=2, action="append", required=True, metavar=("NAME", "WAV"))
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
with args.checkpoint.open("rb") as checkpoint:
    assert hashlib.file_digest(checkpoint, "sha256").hexdigest() == "366edf44f4c80889a3eb7a9d7bdf02c4aede3127f7dd15e274dcdb826b143c56"
with torch.serialization.safe_globals([TorchVersion, Problem, Resolution, Specifications]):
    model = Model.from_pretrained(str(args.checkpoint)).eval().cpu()
torch.set_num_threads(4)
rows = []
for name, path in args.sample:
    with wave.open(path, "rb") as src:
        assert src.getframerate() == 16000 and src.getnchannels() == 1 and src.getsampwidth() == 2
        samples = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2").astype(np.float32) / 32768
    with torch.inference_mode():
        embedding = torch.nn.functional.normalize(model(torch.from_numpy(samples).reshape(1, 1, -1)), dim=-1).cpu().numpy().reshape(-1)
    rows.append({"name": name, "path": str(Path(path).resolve()), "reference": embedding.tolist()})
args.output.write_text(json.dumps({"samples": rows}), encoding="utf8")
