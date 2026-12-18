"""Sequential supplemental microbenchmark and verified persistent artifact archive."""
import argparse,json,os,subprocess,time,hashlib,tarfile,datetime
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int,required=True);a=p.parse_args()
root=Path('/workspace/pctree-20261217');out=root/'run/h100-graph-v2';state=out/'post-state.json'
deadline=datetime.datetime.fromisoformat('2026-12-18T13:00:00+00:00').timestamp()
s={'status':'waiting_for_main_queue','main_pid':a.wait_pid,'microbenchmark':'pending','archive':'pending'}
def save():
 tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps(s,indent=2));tmp.replace(state)
save()
while Path(f'/proc/{a.wait_pid}/stat').exists():
 if Path(f'/proc/{a.wait_pid}/stat').read_text().split()[2]=='Z':break
 if time.time()>deadline-300:s['status']='deadline_pending';save();raise SystemExit
 time.sleep(10)
# Never run supplemental measurement while an engine child survives a failure.
ps=subprocess.check_output(['ps','-eo','args'],text=True)
if any(('h100_sweep.py --execute' in l or 'VLLM::EngineCore' in l) for l in ps.splitlines()):
 s['status']='blocked_live_engine';save();raise SystemExit
if time.time()<deadline-1200:
 s['status']='microbenchmark';s['microbenchmark']='running';save()
 env=os.environ.copy();env.update(PYTHONPATH=str(root/'vllm')+':'+str(root/'src'),HF_HOME='/workspace/hf_cache',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='8',SLO_COMPONENT_PROFILE='0')
 cmd=['/workspace/slo-spark/.venv/bin/python','integrations/vllm/fixed_positions_cost.py','--execute','--output',str(out/'exp3b-fixed-positions.json')]
 try:
  with (out/'exp3b-fixed-positions.log').open('x') as f:r=subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=min(900,deadline-time.time()-600))
  s['microbenchmark']='complete' if r.returncode==0 else 'failed'
 except Exception as e:s['microbenchmark']='failed';s['error']=repr(e)
else:s['microbenchmark']='deadline_pending'
s['status']='archiving';save()
archives=root/'run/artifact-archives';archives.mkdir(exist_ok=True)
paths=[]
for folder in [out,root/'run/matched-h100-v1',root/'run/matched-rtx-v1',root/'integrations/vllm']:
 for f in folder.rglob('*'):
  if f.is_file() and '__pycache__' not in str(f) and not f.name.endswith(('.b64','.transfer-zlib')):paths.append(f)
manifest=[]
for f in paths:
 h=hashlib.sha256()
 with f.open('rb') as stream:
  for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
 manifest.append({'path':str(f.relative_to(root)),'bytes':f.stat().st_size,'sha256':h.hexdigest()})
manifest_path=archives/'formal-sha256.json';manifest_path.write_text(json.dumps(manifest,indent=2))
archive=archives/'formal-results-20261218.tar.gz'
if archive.exists():raise RuntimeError('refuse overwrite archive')
with tarfile.open(archive,'w:gz',compresslevel=1) as tf:
 for f in paths:tf.add(f,arcname=str(f.relative_to(root)),recursive=False)
 tf.add(manifest_path,arcname='formal-sha256.json',recursive=False)
# Read archive members back and validate contents, not just archive existence.
with tarfile.open(archive,'r:gz') as tf:
 for entry in manifest:
  stream=tf.extractfile(entry['path']);h=hashlib.sha256()
  for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
  if h.hexdigest()!=entry['sha256']:raise RuntimeError('archive checksum mismatch '+entry['path'])
h=hashlib.sha256()
with archive.open('rb') as f:
 for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
s.update(status='artifacts_ready_for_download_and_analysis',archive=str(archive),archive_sha256=h.hexdigest(),archive_bytes=archive.stat().st_size,files=len(manifest),limitations='Queue and microbenchmark completion do not establish profiling attribution or all research conclusions.');save();print(json.dumps(s),flush=True)
