"""Standalone paths and resumable stages; no dependency on the research archive."""
import os,sys,time,json,hashlib
from datetime import datetime,timezone
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=OUT=Path(__file__).resolve().parent
SEEDS=[22301,22302,22303]
def environment():
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'1')
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
def now():return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def js(path):return json.loads(Path(path).read_text())
def dump(name,value):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=False,default=str)+'\n')
def stage(name,inputs,outputs,work):
    state_path=OUT/'outputs/stages.json';state=js(state_path) if state_path.exists() else {};hashes={str(Path(p).relative_to(OUT)):sha(p) for p in inputs};old=state.get(name,{})
    names=outputs() if callable(outputs) else outputs
    if old.get('inputs')==hashes and old.get('outputs') and set(old['outputs'])==set(names) and all((OUT/n).exists() and sha(OUT/n)==h for n,h in old['outputs'].items()):
        print(name,'resumed with verified hashes',flush=True);return
    tick=time.monotonic();work();names=outputs() if callable(outputs) else outputs
    state[name]=dict(inputs=hashes,outputs={n:sha(OUT/n) for n in names},completed_UTC=now(),seconds=time.monotonic()-tick);dump('outputs/stages.json',state);print(name,'completed',flush=True)
