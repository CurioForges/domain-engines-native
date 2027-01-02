import argparse, json, os, shutil, subprocess, time, uuid, secrets


from pathlib import Path
# Test-only orchestration: no Python runtime in the engine. Supply an isolated
# output parent and verified Kernel 0.1.2 release directory; weights are the pinned local fixtures.
parser=argparse.ArgumentParser()
parser.add_argument("--runtime",type=Path,required=True)
parser.add_argument("--output-parent",type=Path,required=True)
parser.add_argument("--gguf",type=Path,required=True)
parser.add_argument("--libs",type=Path,required=True)

parser.add_argument("--manifest",type=Path,required=True)
args=parser.parse_args()
repo=Path.cwd().resolve()
runtime=args.runtime.resolve()
p=args.output_parent.resolve()/("Engine21-WeSpeaker-"+uuid.uuid4().hex[:8]); p.mkdir()
print("INSTANCE", p, flush=True)
bin=p/"bin"; bin.mkdir()
for name in ["atelier-kernel.exe","atelier_client.dll","winfsp-2.2.26323.msi"]:
 shutil.copy2(runtime/name,bin/name)
shutil.copy2(repo/"kernel-domain/target/release/atelier-engines-domain.exe",bin/"atelier-engines-domain.exe")
shutil.copy2(repo/"kernel-domain/target/release/examples/windows_acceptance.exe",bin/"windows_acceptance.exe")
config={"wespeaker_f32":{"gguf":str(args.gguf.resolve()),"libs":str(args.libs.resolve())}}
(p/"engines.json").write_text(json.dumps(config),encoding="utf8")
db=p/"kernel.db"; root=p/"data"; root.mkdir()
tmp=p/"temp"; tmp.mkdir()
pipe="engine21-"+uuid.uuid4().hex[:12]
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


 manifest=json.loads(args.manifest.read_text(encoding="utf-8-sig"))
 staged=p/"manifest.json";staged.write_text(json.dumps(manifest),encoding="utf8")
 body={"message_type":"Verify","data":{"waveform":"manifest","wespeaker_manifest":str(staged)}}
 def verify(name):
  reply=json.loads(call(name,"issue5_probe.verify",body).stdout.decode("utf-8-sig"))
  assert reply.get("status")=="completed",reply
  return reply["data"]
 first=verify("wespeaker-cuda")
 print("FIRST",[(r["name"],r["elapsed_ms"],r["facts"]) for r in first["singles"]],"BATCH",first["batch_elapsed_ms"],flush=True)
 control("restart-same-configuration","update","engines")
 second=verify("wespeaker-after-restart")
 assert first["profiles"]["items"]==second["profiles"]["items"]
 assert len(first["profiles"]["items"])>=1
 assert all(r["params"]["permanent"] and r["data"]["bytes"]>0 for r in first["profiles"]["items"])
 print("RESTART",[(r["name"],r["elapsed_ms"],r["facts"]) for r in second["singles"]],"BATCH",second["batch_elapsed_ms"],flush=True)
finally:
 for domain in ["issue5_probe","engines"]:
  control("detach-"+domain,"detach",domain,check=False)
 control("domains-after","list",check=False)
 proc.terminate()
 try: proc.wait(10)
 except subprocess.TimeoutExpired: proc.kill(); proc.wait()
print("FINISHED",p,flush=True)