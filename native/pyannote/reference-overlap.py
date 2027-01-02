"""Independent reference using the original Pyannote OSD pipeline."""
import argparse
import json
from pathlib import Path
import runpy
import wave

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--wrong-rate",type=Path,required=True)
    p.add_argument("--sample",action="append",nargs=2,required=True,metavar=("NAME","WAV"))
    args=p.parse_args()
    import numpy as np
    import torch
    from pyannote.audio.pipelines import OverlappedSpeechDetection
    load_model=runpy.run_path(str(Path(__file__).with_name("export-overlap.py")))["load_model"]
    model=load_model(args.checkpoint)
    pipeline=OverlappedSpeechDetection(segmentation=model)
    pipeline.instantiate({"min_duration_on":0.0,"min_duration_off":0.0})
    rows=[]
    for name,path in args.sample:
        with wave.open(path,"rb") as file:
            assert (file.getframerate(),file.getnchannels(),file.getsampwidth())==(16000,1,2)
            audio=np.frombuffer(file.readframes(file.getnframes()),dtype="<i2").astype(np.float32)/32768
        timeline=pipeline({"waveform":torch.from_numpy(audio)[None],"sample_rate":16000}).get_timeline().support()
        rows.append({"name":name,"path":str(Path(path).resolve()),"expected":{"duration":len(audio)/16000,"overlaps":[[float(s.start),float(s.end)] for s in timeline]}})
    args.output.write_text(json.dumps({"samples":rows,"wrong_rate":str(args.wrong_rate.resolve())}),encoding="utf-8")

if __name__=="__main__":
    main()
