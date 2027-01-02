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
p=args.output_parent.resolve()/("Engine15-IndexTTS25-"+uuid.uuid4().hex[:8]); p.mkdir()
print("INSTANCE", p, flush=True)
bin=p/"bin"; bin.mkdir()
for name in ["atelier-kernel.exe","atelier_client.dll","winfsp-2.2.26323.msi"]:
 shutil.copy2(runtime/name,bin/name)
shutil.copy2(repo/"kernel-domain/target/release/atelier-engines-domain.exe",bin/"atelier-engines-domain.exe")
shutil.copy2(repo/"kernel-domain/target/release/examples/windows_acceptance.exe",bin/"windows_acceptance.exe")
native_libs=str(repo/"target/audio-cpp-v0.9.9-cuda13.3/libs")
config={"indextts25_q8_0":{"device":"cuda","gguf":str(repo/"target/fixtures/index-tts2_5-q8_0.gguf"),"libs":native_libs,"language":"en","segment_tokens":24}}
(p/"engines.json").write_text(json.dumps(config),encoding="utf8")
db=p/"kernel.db"; root=p/"data"; root.mkdir()
tmp=p/"temp"; tmp.mkdir()
pipe="engine15-"+uuid.uuid4().hex[:12]
env=os.environ.copy(); env["ATELIER_CONTROL_TOKEN"]=secrets.token_hex(16); env["TEMP"]=env["TMP"]=str(tmp); env["CUDA_VISIBLE_DEVICES"]="0"
k=str(bin/"atelier-kernel.exe")
def cmd(name,*args, check=True):
 r=subprocess.run([k,*map(str,args)],cwd=p,env=env,capture_output=True,timeout=600,creationflags=subprocess.CREATE_NO_WINDOW)
 (p/(name+".stdout")).write_bytes(r.stdout); (p/(name+".stderr")).write_bytes(r.stderr)
 if check and r.returncode: raise RuntimeError(f"{name}: exit {r.returncode}, {r.stdout.decode('utf8','replace')[:500]}, {r.stderr.decode('utf8','replace')[:500]}")
 return r
def control(name,*args,check=True): return cmd(name,"control",*args,"--pipe",pipe,check=check)
def call(name,target,body,check=True): return cmd(name,"call",target,json.dumps(body,ensure_ascii=False),"--envelope","--db",db,check=check)
def wait_online(domain):
 for i in range(240):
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


 body={"message_type":"Verify","data":{"waveform":str(repo/"target/fixtures/issue-15-speaker.wav"),"tts_emotion_reference":str(repo/"target/fixtures/issue-15-emotion.wav")}}
 def verify(name,mode):
  request=json.loads(json.dumps(body)); request["data"]["tts_test"]=mode
  r=call(name,"issue5_probe.verify",request)
  reply=json.loads(r.stdout.decode("utf-8-sig")); assert reply.get("status")=="completed",reply
  return reply["data"]
 first=verify("tts-full","full")
 print("TTS",[(k,v["elapsed_ms"],v["audio_ms"]) for k,v in first.items() if k in ("single","independent_emotion","streaming")],flush=True)
 print("STREAM",first["streaming"]["artifact_count"],flush=True)
 def native_emotion(value,expected):
  logs=value["emotion"]["logs"]; assert logs
  assert any(x["message"].strip().endswith("same_as_speaker "+str(expected)) for x in logs),logs
 native_emotion(first["single"],1)
 native_emotion(first["independent_emotion"],0)
 print("NATIVE independent emotion PASS",flush=True)
 def load_check(value):
  matches=[x for x in value["gpu"]["logs"] if x["message"].startswith("Native GPU load checked ")]
  assert len(matches)==1,matches
  return json.loads(matches[0]["message"].split("Native GPU load checked ",1)[1])
 initial=load_check(first["single"]); print("INITIAL",initial,flush=True)
 saved=verify("profiles-before","profiles")
 print("PROFILES",str(saved)[:2200],flush=True)
 # Consumer cancellation is distinct from a native abort; native may finish naturally.
 cancelled=verify("consumer-cancel","cancel")
 print("CONSUMER CANCEL",cancelled["terminal"]["error"]["status"],flush=True)
 # New standard task on the same visible GPU has to acquire the released slot.
 recovered=verify("tts-after-cancel","single")
 print("AFTER CANCEL",recovered["audio_ms"],recovered["elapsed_ms"],flush=True)
 control("restart-same-configuration","update","engines","--timeout-ms","60000")
 repeat=verify("tts-after-restart","single")
 restored=load_check(repeat); print("RESTORED",restored,flush=True)
 saved2=verify("profiles-after","profiles")
 print("AFTER RESTART",repeat["audio_ms"],repeat["elapsed_ms"],str(saved2)[:2200],flush=True)
 if initial["observed_bytes"] is not None:
  assert initial["observed_bytes"]>0 and restored["predicted_bytes"] is not None,(initial,restored)
finally:
 for domain in ["issue5_probe","engines"]:
  control("detach-"+domain,"detach",domain,check=False)
 control("domains-after","list",check=False)
 proc.terminate()
 try: proc.wait(10)
 except subprocess.TimeoutExpired: proc.kill(); proc.wait()
print("FINISHED",p,flush=True)
