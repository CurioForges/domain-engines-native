"""Offline exact conversion of the fixed production Pyannote model, no Python at runtime."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

CHECKPOINT_SHA="da85c29829d4002daedd676e012936488234d9255e65e86dfab9bec6b1729298"

def load_model(checkpoint):
    with Path(checkpoint).open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==CHECKPOINT_SHA
    import pyannote.audio
    import torch
    from pyannote.audio import Model
    from pyannote.audio.core.task import Problem,Resolution,Specifications
    from torch.torch_version import TorchVersion
    assert pyannote.audio.__version__=="3.1.1"
    torch.set_num_threads(4)
    with torch.serialization.safe_globals([TorchVersion,Problem,Resolution,Specifications]):
        return Model.from_pretrained(str(checkpoint)).eval()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--iree-package",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    import onnx
    from onnx import AttributeProto,helper,numpy_helper
    import numpy as np
    import torch
    model=load_model(args.checkpoint)
    assert model.example_output.num_frames==589 and model.example_output.dimension==7
    output=args.output.resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.parent/("compile-"+output.stem)
    tmp.mkdir(exist_ok=False)
    onnx_model=tmp/"segmentation.onnx"
    torch.onnx.export(model,torch.zeros(1,1,160000),str(onnx_model),input_names=["waveform"],output_names=["scores"],opset_version=17,dynamo=False)
    graph=onnx.load(onnx_model)
    # Explicit ONNX TensorProto typed fields rather than raw_data: identical
    # values, but the pinned compiler can determine the static LSTM shape.
    def typed(tensor):
        if tensor.HasField("raw_data"):
            a=numpy_helper.to_array(tensor)
            tensor.CopyFrom(helper.make_tensor(tensor.name,tensor.data_type,a.shape,a.flatten().tolist(),raw=False))
            assert np.array_equal(a,numpy_helper.to_array(tensor))
    for tensor in graph.graph.initializer:
        typed(tensor)
    for node in graph.graph.node:
        for attr in node.attribute:
            if attr.type==AttributeProto.TENSOR:
                typed(attr.t)
    onnx.checker.check_model(graph)
    typed_onnx=tmp/"segmentation-typed.onnx"
    onnx.save(graph,typed_onnx)
    package=args.iree_package.resolve()
    sys.path.insert(0,str(package))
    from iree.compiler.version import REVISIONS
    assert REVISIONS["IREE"]=="e4a3b0405d7d23554da26403658d0e8c3c5ecf25"
    env=dict(os.environ,PYTHONPATH=str(package),TEMP=str(tmp),TMP=str(tmp))
    mlir=tmp/"segmentation.mlir"
    subprocess.run([sys.executable,"-m","iree.compiler.tools.import_onnx",str(typed_onnx),"-o",str(mlir)],env=env,check=True)
    subprocess.run([str(package/"iree/compiler/_mlir_libs/iree-compile.exe"),str(mlir),"--iree-input-type=onnx","--iree-hal-target-backends=llvm-cpu","--iree-llvmcpu-target-cpu=host","-o",str(output)],env=env,check=True)
    with output.open("rb") as f:
        print("VMFB SHA256",hashlib.file_digest(f,"sha256").hexdigest())

if __name__=="__main__":
    main()
