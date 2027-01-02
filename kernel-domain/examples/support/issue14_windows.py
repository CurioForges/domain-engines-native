import argparse, json, os, shutil, subprocess, time, uuid, secrets
from pathlib import Path
# Test-only orchestration: no Python runtime in the engine. Supply an isolated
# output parent and verified Kernel 0.1.2 release directory; weights are the pinned local fixtures.
parser=argparse.ArgumentParser()
parser.add_argument("--runtime",type=Path,required=True)
parser.add_argument("--output-parent",type=Path,required=True)
args=parser.parse_args()
repo=Path.cwd().resolve()
runtime=args.runtime.resolve()
p=args.output_parent.resolve()/("Engine14-MossFormer2-"+uuid.uuid4().hex[:8]); p.mkdir()
print("INSTANCE", p, flush=True)
bin=p/"bin"; bin.mkdir()
for name in ["atelier-kernel.exe","atelier_client.dll","winfsp-2.2.26323.msi"]:
 shutil.copy2(runtime/name,bin/name)
shutil.copy2(repo/"kernel-domain/target/release/atelier-engines-domain.exe",bin/"atelier-engines-domain.exe")
shutil.copy2(repo/"kernel-domain/target/release/examples/windows_acceptance.exe",bin/"windows_acceptance.exe")
native_libs=str(repo/"target/audio-cpp-v0.9.9-cuda13.3/libs")
config={"htdemucs_q8_0":{"device":"cuda","gguf":str(repo/"target/fixtures/htdemucs-q8_0.gguf"),"libs":native_libs},"mossformer2_ss_16k_f32":{"device":"cuda","gguf":str(repo/"target/fixtures/mossformer2-ss-16k-f32.gguf"),"libs":native_libs}}
(p/"engines.json").write_text(json.dumps(config),encoding="utf8")
db=p/"kernel.db"; root=p/"data"; root.mkdir()
tmp=p/"temp"; tmp.mkdir()
pipe="engine14-"+uuid.uuid4().hex[:12]
env=os.environ.copy(); env["ATELIER_CONTROL_TOKEN"]=secrets.token_hex(16); env["TEMP"]=env["TMP"]=str(tmp); env["CUDA_VISIBLE_DEVICES"]="0"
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

 body={"message_type":"Verify","data":{"waveform":str(repo/"target/fixtures/issue-14-mix-mono.wav"),"mossformer_stereo":str(repo/"target/fixtures/issue-14-mix-stereo.wav"),"mossformer_wrong_rate":str(repo/"target/fixtures/issue-13-mono.wav")}}
 def verify(name,body):
  r=call(name,"issue5_probe.verify",body)
  reply=json.loads(r.stdout.decode("utf-8-sig"))
  assert reply.get("status")=="completed",reply
  return reply["data"]
 first=verify("mossformer-cuda",body)
 print("MOSS CUDA",[(k,v["elapsed_ms"],[(x["stem"],x["duration_ms"],x["file"]["size"]) for x in v["stems"]]) for k,v in first.items() if k in ("mono","stereo")],flush=True)
 demucs={"message_type":"Verify","data":{"waveform":str(repo/"target/fixtures/issue-13-stereo.wav"),"htdemucs_mono_waveform":str(repo/"target/fixtures/issue-13-mono.wav"),"htdemucs_test":"gpu_load_observation"}}
 full=json.loads(json.dumps(demucs))
 del full["data"]["htdemucs_test"]
 previous=verify("htdemucs-regression",full)
 assert previous["active_cancellation"] is False and previous["queued_cancelled"]
 print("HTDEMUCS",len(previous["stereo"]["stems"]),len(previous["mono"]["stems"]),"queued cancel passed",flush=True)
 profiles={"message_type":"Verify","data":{"waveform":body["data"]["waveform"],"htdemucs_mono_waveform":body["data"]["waveform"],"htdemucs_test":"gpu_load_records"}}
 saved=verify("profiles-before",profiles)
 assert saved["count"]==2
 by_model={x["data"]["key"]["model"]:x for x in saved["items"]}
 assert set(by_model)=={"htdemucs/955717e8-q8_0","mossformer2/ss-16k-f32"}
 assert len({x["data"]["profile"] for x in saved["items"]})==2
 assert all(x["data"]["bytes"]>0 and x["params"]["permanent"] for x in saved["items"])
 print("PROFILES BEFORE",str(saved)[:3000],flush=True)
 control("restart-same-configuration","update","engines")
 second=verify("mossformer-after-restart",body)
 after_demucs=verify("htdemucs-after-restart",demucs)
 assert after_demucs["checks"]["predicted_bytes"]==by_model["htdemucs/955717e8-q8_0"]["data"]["bytes"]
 saved2=verify("profiles-after",profiles)
 assert saved2["items"]==saved["items"], (saved, saved2)
 print("PROFILES AFTER",str(saved2)[:3000],flush=True)
 print("MOSS RESTART",[(k,v["elapsed_ms"]) for k,v in second.items() if k in ("mono","stereo")],flush=True)
 def gpu_check(result,key):
  return next(json.loads(x["message"].split("Native GPU load checked ",1)[1]) for x in result[key]["logs"]["logs"] if x["message"].startswith("Native GPU load checked "))
 assert gpu_check(first,"mono")["predicted_bytes"] is None
 observed=gpu_check(first,"mono")["observed_bytes"]
 assert observed==by_model["mossformer2/ss-16k-f32"]["data"]["bytes"]
 assert gpu_check(first,"stereo")["predicted_bytes"]==observed
 assert gpu_check(second,"mono")["predicted_bytes"]==observed
 for key in ("mono","stereo"):
  for r in first[key]["logs"]["logs"]:
   if r["message"].startswith("Native GPU load checked "): print("MOSS INITIAL",r["message"],flush=True)
  for r in second[key]["logs"]["logs"]:
   if r["message"].startswith("Native GPU load checked "): print("MOSS RESTORED",r["message"],flush=True)
 cpu=json.loads(json.dumps(config))
 cpu["htdemucs_q8_0"]=None
 cpu["mossformer2_ss_16k_f32"]["device"]="cpu"
 cfg=p/"cpu.json"; cfg.write_text(json.dumps(cpu),encoding="utf8")
 spec=p/"cpu-spec.json"; spec.write_text(json.dumps({"domain_id":"engines","command":str(bin/"atelier-engines-domain.exe"),"args":[str(cfg)]}),encoding="utf8")
 control("update-cpu","update","engines","--spec",spec)
 cpu_result=verify("mossformer-cpu",body)
 print("MOSS CPU",[(k,v["elapsed_ms"]) for k,v in cpu_result.items() if k in ("mono","stereo")],flush=True)
finally:
 for domain in ["issue5_probe","engines"]:
  control("detach-"+domain,"detach",domain,check=False)
 control("domains-after","list",check=False)
 proc.terminate()
 try: proc.wait(10)
 except subprocess.TimeoutExpired: proc.kill(); proc.wait()
print("FINISHED",p,flush=True)
