"""Run the six remaining fits serially. CPU scoring reads only completed checkpoints."""
import csv, json, os, subprocess as sp, hashlib, sys, time, importlib.metadata
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

BASE = Path.cwd()
CODE = BASE / 'code'
REF = json.loads((CODE/'reference.json').read_text())
RECIPE = [(d, a, int(seed)) for d, a, seed in csv.reader((CODE/'sweep.tsv').open(), delimiter='\t')]
PYTHON = sys.executable

def log(*args):
    print(time.strftime('%F %T UTC'), *args, flush=True)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def read(p):
    return json.loads(p.read_text())

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def environment(cuda):
    return dict(os.environ, CUDA_VISIBLE_DEVICES='0' if cuda else '',
                JAX_PLATFORMS='cuda' if cuda else 'cpu',
                JAX_COMPILATION_CACHE_DIR=str(BASE/'jax-cache'/('train' if cuda else 'cpu')))

def call(args, filename, cuda=False):
    with (BASE/'logs'/filename).open('a') as out:
        sp.run([PYTHON,'-u',*args], check=True, env=environment(cuda), cwd=CODE, stdout=out, stderr=sp.STDOUT)

def args_for(task, out):
    d,a,s=task
    return ['--dataset',d,'--arm',a,'--seed',str(s),'--data',str(BASE/'data'),'--out',str(out)]

def verify_config(root, i, smoke):
    cfg=read(root/'run.json')
    t=REF['tested'][i]
    d,a,s=RECIPE[i]
    require((cfg['dataset'],cfg['arm'],cfg['seed'])==(d,a,s) and cfg['smoke'] is smoke, 'incorrect seed or task')
    require(cfg['source_sha256']==REF['source'] and cfg['dataset_sha256']==REF['datasets'][d], 'source/data mismatch')
    require(cfg['parameter_counts']==t['parameters'] and cfg['source_config']==t['source_config'], 'architecture mismatch')
    require(cfg['steps']==(2 if smoke else 1_000_000) and cfg['config']['batch_size']==1024, 'wrong schedule')
    if not smoke:
        require(cfg['runtime']['platform']=='gpu' and '5090' in cfg['runtime']['device_kind'], 'unexpected device')
    return cfg

def smoke(i):
    d,a,s=RECIPE[i]
    data=BASE/'data'/(d+'.npz')
    until=time.monotonic()+1800
    while not data.exists():
        require(time.monotonic()<until,'data missing '+d)
        time.sleep(4)
    require(digest(data)==REF['datasets'][d], 'dataset identity '+d)
    out=BASE/'smoke'/d/a
    args=args_for(RECIPE[i],out)
    log('CPU preflight',i+2,d,a)
    call(['train.py',*args,'--smoke','--resume-test'],f'smoke-{i+2}.log')
    call(['evaluate.py',*args,'--smoke','--update','2'],f'smoke-{i+2}.log')
    verify_config(out,i,True)
    summary=read(out/'eval-2/summary.json')
    require(summary['roster_sha256']==REF['rosters'][d] and summary['n']==5, 'smoke roster changed')
    require(any(r.get('event')=='resume_test' and r.get('status')=='passed' for r in map(json.loads,(out/'train.jsonl').read_text().splitlines())), 'resume probe missing')
    log('CPU preflight passed',i+2,d,a)

def train(i):
    d,a,s=RECIPE[i]
    out=BASE/'runs'/d/a
    if not (out/'completion.json').exists():
        for _ in range(12):
            gpu=sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
            if not gpu: break
            time.sleep(3)
        require(not gpu, 'GPU already active')
        log('GPU training',i+2,d,a)
        call(['train.py',*args_for(RECIPE[i],out),'--prefetch-batches','16','--metric-check-interval','32'],f'train-{i+2}.log',True)
    verify_config(out,i,False)
    ck=read(out/'completion.json')
    require(ck['status']=='completed' and ck['step']==1000000 and digest(out/ck['checkpoint'])==ck['sha256'], 'incomplete fit')
    log('GPU complete',i+2,d,a)

def main():
    require(len(RECIPE)==6 and RECIPE==[(t['dataset'], t['arm'], t['seed']) for t in REF['tested']], 'roster mismatch')
    require(RECIPE==[(m+'-navigate-v0',a,4) for m in ('antmaze-giant','humanoidmaze-large','pointmaze-giant') for a in ('vanilla','high')], 'unexpected experiment')
    for line in (BASE/'requirements.txt').read_text().splitlines():
        name,version=line.split('==')
        require(importlib.metadata.version(name)==version, 'version mismatch '+name)
    log('Pinned runtime verified')
    with ThreadPoolExecutor(max_workers=1) as tests:
        preflight=[tests.submit(smoke,i) for i in range(len(RECIPE))]
        call(['-c',"import jax, jax.numpy as jnp, train; print(jax.devices(),train.source_signature()); assert len(jax.devices())==1 and jax.default_backend()=='gpu'; print((jnp.ones((512,512)) @ jnp.ones((512,512)))[0,0].block_until_ready())"],'gpu-test.log',True)
        log('CUDA test passed')
        with (BASE/'logs/gpu.csv').open('a') as dest:
            monitor=sp.Popen(['stdbuf','-oL','nvidia-smi','-i','0','--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader,nounits','--loop=5'],stdout=dest)
            try:
                for i, check in enumerate(preflight):
                    check.result()
                    train(i)
            finally:
                monitor.terminate()
                monitor.wait(timeout=15)
    (BASE/'training.ok').touch()
    log('All six trainings complete')

if __name__=='__main__':
    main()
