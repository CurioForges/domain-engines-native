import argparse, json, os, shutil, subprocess, time, uuid, secrets
from pathlib import Path
# Test-only orchestration: no Python runtime in the engine. Supply an isolated
# output parent, verified Kernel 0.1.2 release directory and model configuration.
parser=argparse.ArgumentParser()
parser.add_argument("--runtime",type=Path,required=True)
parser.add_argument("--deployment",type=Path,required=True)
parser.add_argument("--output-parent",type=Path,required=True)
args=parser.parse_args()
repo=Path.cwd().resolve()
runtime=args.runtime.resolve()
p=args.output_parent.resolve()/("Engine30-Logs-"+uuid.uuid4().hex[:8]); p.mkdir()
print("INSTANCE", p, flush=True)
bin=p/"bin"; bin.mkdir()
for name in ["atelier-kernel.exe","atelier_client.dll","winfsp-2.2.26323.msi"]:
 shutil.copy2(runtime/name,bin/name)
shutil.copy2(repo/"kernel-domain/target/release/atelier-engines-domain.exe",bin/"atelier-engines-domain.exe")
shutil.copy2(repo/"kernel-domain/target/release/examples/windows_acceptance.exe",bin/"windows_acceptance.exe")
config=json.loads(args.deployment.read_text(encoding="utf-8-sig"))
config["whisper_large_v3_q5_0"]=None
assert config["qwen"]["cuda_cards"]==1 and config["htdemucs_q8_0"]["device"] in ("cuda","vulkan")
(p/"engines.json").write_text(json.dumps(config),encoding="utf8")
db=p/"kernel.db"; root=p/"data"; root.mkdir()
tmp=p/"temp"; tmp.mkdir()
pipe="engine30-"+uuid.uuid4().hex[:12]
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
 body={"message_type":"Verify","data":{"waveform":str(repo/"target/upstream/whisper/samples/jfk.wav"),"native_log_stereo":str(repo/"target/fixtures/issue-13-stereo.wav")}}
 r=call("normal-concurrent","issue5_probe.verify",body)
 v=json.loads(r.stdout.decode("utf-8-sig")); print("verify",v.get("status"),str(v.get("data",{}))[:200],flush=True)
 # Query all records, not only the scoped successes.
 r=call("logs","kernel.logger",{"message_type":"QueryLogs","params":{"domain":"engines","limit":2000}})
 l=json.loads(r.stdout.decode("utf-8-sig"))["data"]
 print("logs",len(l["logs"]),"has_more",l["has_more"],flush=True)
 assert l["has_more"] is False
 from collections import Counter
 print(Counter((x.get("layer"),x.get("level")) for x in l["logs"]),flush=True)
 r=call("global-logs","kernel.logger",{"message_type":"QueryLogs","params":{"domain":"issue5_probe","keyword":"issue30-global-client-scope-check","limit":50}})
 global_records=json.loads(r.stdout.decode("utf-8-sig"))["data"]["logs"]
 assert len(global_records)==1 and not global_records[0].get("causal"),global_records
 print("GLOBAL client-scope ungrouped PASS",flush=True)
 assert v.get("status")=="completed",v
 expected={r["message_id"]:r["target"] for batch in v["data"].values() for r in batch}
 assert len(expected)==6
 for batch in v["data"].values():
  assert batch[0]["data"]["text"].strip()=="4"
  assert "ask not" in batch[1]["data"]["text"].lower()
  stems=batch[2]["data"]["result"]["stems"]
  assert len(stems)==4 and all(s["channels"]==2 and s["duration_ms"]==1000 and s["file"]["size"]==352856 for s in stems)
  groups=[]
  for receipt in batch:
   records=[x for x in l["logs"] if (x.get("causal") or {}).get("message_id")==receipt["message_id"]]
   group_ids={x["causal"].get("group_id") for x in records if x["causal"].get("group_id")}
   assert len(group_ids)==1,(receipt["message_id"],group_ids)
   groups.extend(group_ids)
  assert len(set(groups))==3
 assert not any(x["layer"]=="SUBPROCESS" for x in l["logs"])
 native=[x for x in l["logs"] if x["message"].startswith(("[llama.cpp","[whisper.cpp","[audio.cpp"))]
 assert native and all(x["level"]!="INFO" for x in native)
 assert all(x["level"] in ["DEBUG","WARN","ERROR"] for x in native)
 expected_route={"llama.cpp":"engines.text-ordinary-single","whisper.cpp":"engines.audio-ordinary-single","audio.cpp":"engines.inference-ordinary-single"}
 for r in native:
  if r.get("causal"):
   assert expected[r["causal"]["message_id"]]==expected_route[r["message"].split()[0][1:]],r
 assert all(any(x["message"]=="Native engine request settled" and (x.get("causal") or {}).get("message_id")==i for x in l["logs"]) for i in expected)
 assert any(x["level"]=="WARN" for x in native)
 # Require the concurrent requests to have overlapping real allocated-to-settled
 # intervals; record observation, not a performance threshold.
 intervals=[]
 for receipt in v["data"]["concurrent"]:
  scoped=[x for x in l["logs"] if (x.get("causal") or {}).get("message_id")==receipt["message_id"]]
  intervals.append(tuple(next(x["ts"] for x in scoped if x["message"]==marker) for marker in ("Native engine resources allocated","Native engine request settled")))
 assert any(a[0]<b[1] and b[0]<a[1] for i,a in enumerate(intervals) for b in intervals[i+1:]),intervals
 print("normal/concurrent raw checks PASS",flush=True)
 def update_config(name,cfg):
  f=p/(name+".json"); f.write_text(json.dumps(cfg),encoding="utf8")
  spec=p/(name+"-spec.json"); spec.write_text(json.dumps({"domain_id":"engines","command":str(bin/"atelier-engines-domain.exe"),"args":[str(f)],"env":{"CUDA_VISIBLE_DEVICES":"0"}}),encoding="utf8")
  control("update-"+name,"update","engines","--spec",spec)
 failure_config=json.loads(json.dumps(config))
 regression_config=json.loads(json.dumps(config))
 regression_config["htdemucs_q8_0"]=None
 update_config("normal-text-speech",regression_config)
 r=call("regression","issue5_probe.verify",{"message_type":"Verify","data":{"waveform":body["data"]["waveform"]}})
 reg=json.loads(r.stdout.decode("utf-8-sig")); print("REGRESSION",reg.get("status"),flush=True)
 assert reg.get("status")=="completed",reg
 # Use tiny intentionally invalid *isolated test* files, never touch real weights.
 bad=p/"invalid-model.gguf"; bad.write_bytes(b"invalid test fixture")
 bad_whisper=p/"invalid-whisper.bin"; bad_whisper.write_bytes(b"invalid test fixture")
 failure_config["htdemucs_q8_0"]=None
 failure_config["qwen"]["gguf"]=str(bad)
 failure_config["whisper_tiny_en"]=str(bad_whisper)
 update_config("invalid-models",failure_config)
 r=call("failure","issue5_probe.verify",{"message_type":"Verify","data":{"waveform":body["data"]["waveform"],"native_log_failures":True}})
 f=json.loads(r.stdout.decode("utf-8-sig")); assert f.get("status")=="completed",f
 for source in ["qwen","whisper"]:
  receipt=f["data"][source]["error"]; mid=receipt["message_id"]
  r=call("error-"+source,"kernel.logger",{"message_type":"QueryLogs","params":{"message_id":mid,"limit":2000}})
  records=json.loads(r.stdout.decode("utf-8-sig"))["data"]["logs"]
  errors=[x for x in records if x["message"].startswith(("[llama.cpp error]","[whisper.cpp error]")) and x["level"]=="ERROR"]
  assert errors,(source,records)
  print("REAL ERROR",source,len(errors),flush=True)
 print("failure paths PASS",flush=True)

finally:
 for domain in ["issue5_probe","engines"]:
  control("detach-"+domain,"detach",domain,check=False)
 control("domains-after","list",check=False)
 proc.terminate()
 try: proc.wait(10)
 except subprocess.TimeoutExpired: proc.kill(); proc.wait()
print("FINISHED",p,flush=True)
