"""Generate independent official-model reference values for the Kernel acceptance manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import wave

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--beats-source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--wrong-rate",type=Path,required=True)
    p.add_argument("--sample",nargs=2,action="append",required=True,metavar=("WAV","SAMPLES"))
    args=p.parse_args()
    with args.checkpoint.open("rb") as file:
        assert hashlib.file_digest(file,"sha256").hexdigest()=="e5815275a04b6885e7b8af63d120b29bffae2cd2225cf4915e1ec6d819d3022c"
    sys.path.insert(0,str(args.beats_source.resolve()))
    import numpy as np
    import torch
    from BEATs import BEATs,BEATsConfig
    torch.set_num_threads(4)
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    model=BEATs(BEATsConfig(ck["cfg"])).eval()
    model.load_state_dict(ck["model"],strict=True)
    del ck
    labels={"speech":20,"singing":49,"choir":290,"rapping":493,"music":2}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for source,n in args.sample:
        n=int(n)
        target=args.output.parent/f"beats-{n}.wav"
        with wave.open(source,"rb") as file,wave.open(str(target),"wb") as out:
            assert file.getframerate()==16000 and file.getnchannels()==1 and file.getsampwidth()==2
            raw=file.readframes(n)
            assert len(raw)==2*n
            out.setparams(file.getparams())
            out.writeframes(raw)
        audio=np.frombuffer(raw,dtype="<i2").astype(np.float32)/32768.
        if n<16000:
            audio=np.tile(audio,-(-16000//n))[:16000]
        if n>480000:
            start=(n-480000)//2
            audio=audio[start:start+480000]
        with torch.no_grad():
            probs=model.extract_features(torch.from_numpy(audio).unsqueeze(0),padding_mask=None)[0][0].numpy()
        rows.append({"name":target.name,"path":str(target.resolve()),"expected":{k:float(probs[i]) for k,i in labels.items()}})
    args.output.write_text(json.dumps({"samples":rows,"wrong_rate":str(args.wrong_rate.resolve())}),encoding="utf-8")

if __name__=="__main__":
    main()
