"""Independent exact-weight comparison; never imported in production."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import torch
from safetensors.torch import load_file

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--nemo",type=Path,required=True)
    p.add_argument("--native-converter",type=Path,required=True)
    p.add_argument("--hf-converter",type=Path,required=True)
    p.add_argument("--production-weights",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    with args.nemo.open("rb") as file:
        assert hashlib.file_digest(file,"sha256").hexdigest()=="867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d"
    with args.production_weights.open("rb") as file:
        assert hashlib.file_digest(file,"sha256").hexdigest()=="c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6"
    source=runpy.run_path(str(args.native_converter))
    converter=runpy.run_path(str(args.hf_converter))
    _,weights=source["load_checkpoint"](args.nemo)
    mapped=converter["convert_state_dict"](weights)
    actual=load_file(str(args.production_weights))
    differences=[]
    for key in sorted(set(mapped)&set(actual)):
        a=mapped[key].float();b=actual[key].float()
        if not torch.equal(a,b):
            differences.append({"name":key,"shape_a":list(a.shape),"shape_b":list(b.shape),"max_diff":float((a-b).abs().max()) if a.shape==b.shape else None})
    result={"mapped":len(mapped),"actual":len(actual),"missing":sorted(set(actual)-set(mapped)),"extra":sorted(set(mapped)-set(actual)),"differences":differences}
    args.output.write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)
    assert not differences and set(mapped)==set(actual) and len(actual)==417

if __name__=="__main__":
    main()
