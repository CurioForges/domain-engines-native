"""Independent original Transformers inference for the pinned production checkpoint."""
import argparse,json,time,wave
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForAudioFrameClassification,AutoProcessor

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--production-model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--wrong-rate",type=Path,required=True)
    p.add_argument("--sample",action="append",nargs=2,required=True,metavar=("NAME","WAV"))
    args=p.parse_args()
    torch.set_num_threads(4)
    processor=AutoProcessor.from_pretrained(args.production_model,local_files_only=True)
    model=AutoModelForAudioFrameClassification.from_pretrained(args.production_model,local_files_only=True).eval()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    results=[]
    for name,path in args.sample:
        with wave.open(path,"rb") as f:
            assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,16000)
            y=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768.
        start=time.perf_counter()
        inputs=processor(y,sampling_rate=16000).to(model.device,dtype=model.dtype)
        with torch.inference_mode():
            logits=model(**inputs).logits
        probs=torch.sigmoid(logits[0].float()).cpu().numpy()
        segments=processor.extract_speaker_dict(logits,inputs.get("attention_mask"))[0]
        reference=args.output.parent/(name+".reference.npy")
        np.save(reference,probs)
        results.append({"name":name,"path":str(Path(path).resolve()),"frame_sec":0.01,"shape":list(probs.shape),
                        "segments":sorted((float(s["Start"]),float(s["End"]),int(s["Speaker"])) for s in segments),
                        "elapsed_s":time.perf_counter()-start,"reference":str(reference.resolve())})
    args.output.write_text(json.dumps({"samples":results,"wrong_rate":str(args.wrong_rate.resolve())}),encoding="utf8")

if __name__=="__main__":
    main()
