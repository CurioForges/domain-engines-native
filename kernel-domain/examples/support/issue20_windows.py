import argparse, json, os, shutil, subprocess, time, uuid, secrets
import numpy as np
from safetensors.numpy import load_file
from pathlib import Path
# Test-only orchestration: no Python runtime in the engine. Supply an isolated
# output parent and verified Kernel 0.1.2 release directory; weights are the pinned local fixtures.
parser=argparse.ArgumentParser()
parser.add_argument("--runtime",type=Path,required=True)
parser.add_argument("--output-parent",type=Path,required=True)
parser.add_argument("--model-dir",type=Path,required=True)
parser.add_argument("--libs",type=Path,required=True)

parser.add_argument("--manifest",type=Path,required=True)
args=parser.parse_args()
repo=Path.cwd().resolve()
runtime=args.runtime.resolve()
p=args.output_parent.resolve()/("Engine20-Nemotron-"+uuid.uuid4().hex[:8]); p.mkdir()
print("INSTANCE", p, flush=True)
bin=p/"bin"; bin.mkdir()
for name in ["atelier-kernel.exe","atelier_client.dll","winfsp-2.2.26323.msi"]:
 shutil.copy2(runtime/name,bin/name)
shutil.copy2(repo/"kernel-domain/target/release/atelier-engines-domain.exe",bin/"atelier-engines-domain.exe")
shutil.copy2(repo/"kernel-domain/target/release/examples/windows_acceptance.exe",bin/"windows_acceptance.exe")
config={"nemotron_3_diar_bf16":{"model_dir":str(args.model_dir.resolve()),"libs":str(args.libs.resolve())}}
(p/"engines.json").write_text(json.dumps(config),encoding="utf8")
db=p/"kernel.db"; root=p/"data"; root.mkdir()
tmp=p/"temp"; tmp.mkdir()
pipe="engine20-"+uuid.uuid4().hex[:12]
env=os.environ.copy(); env["ATELIER_CONTROL_TOKEN"]=secrets.token_hex(16); env["TEMP"]=env["TMP"]=str(tmp)
k=str(bin/"atelier-kernel.exe")
def cmd(name,*args, check=True):
 r=subprocess.run([k,*map(str,args)],cwd=p,env=env,capture_output=True,timeout=180,creationflags=subprocess.CREATE_NO_WINDOW)
 (p/(name+".stdout")).write_bytes(r.stdout); (p/(name+".stderr")).write_bytes(r.stderr)
 if check and r.returncode: raise RuntimeError(f"{name}: exit {r.returncode}, {r.stdout.decode('utf8','replace')[:500]}, {r.stderr.decode('utf8','replace')[:500]}")
 return r
def control(name,*args,check=True): return cmd(name,"control",*args,"--pipe",pipe,check=check)
def call(name,target,body,check=True): return cmd(name,"call",target,json.dumps(body,ensure_ascii=False),"--envelope","--db",db,check=check)
def wait_online(domain):
 for i in range(100):
  r=control("snapshot-"+domain,"snapshot",domain,check=False)
  if r.returncode==0:
   v=json.loads(r.stdout.decode("utf-8-sig"))
   # actual status is verified on handler discovery below
   if '"active"' in json.dumps(v).lower() or '"running"' in json.dumps(v).lower(): return
  time.sleep(.25)
 raise RuntimeError("not active "+domain)
cmd("init","--init",p/"demo")
with open(p/"kernel.stdout.log","wb") as out,open(p/"kernel.stderr.log","wb") as err:
 proc=subprocess.Popen([k,"--db",str(db),"--root",str(root),"--control-pipe",pipe,"--control-token",env["ATELIER_CONTROL_TOKEN"]],cwd=p,env=env,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
try:
 for _ in range(80):
  if control("ping","ping",check=False).returncode==0: break
  if proc.poll()!=None: raise RuntimeError("kernel exited")
  time.sleep(.25)
 else: raise RuntimeError("kernel not ready")
 control("attach-engines","attach","--domain-id","engines","--command",bin/"atelier-engines-domain.exe","--arg",p/"engines.json")
 wait_online("engines")
 control("attach-probe","attach","--domain-id","issue5_probe","--command",bin/"windows_acceptance.exe")
 wait_online("issue5_probe")
 control("handlers","handlers","--scope","business","--domain","engines","--view","full","--json")


 evidence=p/"probability-evidence";evidence.mkdir()
 manifest=json.loads(args.manifest.read_text(encoding="utf-8-sig"))
 manifest["evidence_dir"]=str(evidence)
 staged=p/"manifest.json";staged.write_text(json.dumps(manifest),encoding="utf8")
 body={"message_type":"Verify","data":{"waveform":"manifest","nemotron_manifest":str(staged)}}
 def verify(name,body):
  reply=json.loads(call(name,"issue5_probe.verify",body).stdout.decode("utf-8-sig"))
  assert reply.get("status")=="completed",reply
  result=reply["data"]
  for row,sample in zip(result["results"],manifest["samples"]):
   actual=load_file(row["evidence"])["speaker_probabilities"]
   ref=np.load(sample["reference"])
   assert actual.dtype==np.float32 and actual.shape==(ref.shape[0]-1,8)
   expected=ref[:actual.shape[0]]
   maxdiff=float(np.max(abs(actual-expected)));mean=float(np.mean(abs(actual-expected)))
   mismatch=int(np.count_nonzero((actual>.5)!=(expected>.5)))
   assert maxdiff<0.1 and mean<0.002 and mismatch<=4,(row["name"],maxdiff,mean,mismatch)
   print("PROBABILITIES",row["name"],actual.shape,maxdiff,mean,mismatch,flush=True)
  return result
 first=verify("nemotron-cuda",body)
 print("FIRST",[(r["name"],r["elapsed_ms"],r["max_boundary_delta_sec"]) for r in first["results"]],flush=True)
 control("restart-same-configuration","update","engines")
 second=verify("nemotron-after-restart",body)
 assert first["profiles"]["items"]==second["profiles"]["items"]
 assert len(first["profiles"]["items"])>=1
 assert all(r["params"]["permanent"] and r["data"]["bytes"]>0 for r in first["profiles"]["items"])
 print("RESTART",[(r["name"],r["elapsed_ms"],r["max_boundary_delta_sec"]) for r in second["results"]],flush=True)
finally:
 for domain in ["issue5_probe","engines"]:
  control("detach-"+domain,"detach",domain,check=False)
 control("domains-after","list",check=False)
 proc.terminate()
 try: proc.wait(10)
 except subprocess.TimeoutExpired: proc.kill(); proc.wait()
print("FINISHED",p,flush=True)