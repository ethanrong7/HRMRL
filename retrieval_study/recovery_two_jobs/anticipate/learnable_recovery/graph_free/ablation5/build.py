"""Call the pinned assembler then apply narrow, checked protocol changes to new stages."""
import ast
import json
import sys
import subprocess
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARMS = 'symmetric no_origin nearest cap_stall periodic random_time skip50 recheck ttgs'.split()

def patch(path, pairs):
    code=path.read_text()
    for old,new in pairs:
        assert code.count(old)==1,old
        code=code.replace(old,new)
    ast.parse(code)
    path.write_text(code)

def make(out,site,*args):
    assert __debug__ and not out.exists()
    subprocess.run([sys.executable,'-B',str(ROOT/'cluster/assemble.py'),str(out),'--site',site,
                    '--variant',*ARMS,'--extra',str(HERE/'ttgs/ttgs5.py'),'--extra',str(HERE/'ab5.py'),*args],check=True)
    manifest=out/'manifest.sha256'
    payload=[]
    for line in manifest.read_text().splitlines():
        pin,rel=line.split('  ')
        assert sha256((out/rel).read_bytes()).hexdigest()==pin
        payload.append(rel)
    patch(out/'worker.py', [
        ('import numpy as np','import numpy as np\nimport ab5\nimport ttgs5'),
        ('        self.events = [[] for _ in roster]', '''        ab5.change_schedule(self.policy,checked.selector.horizon)
        self.events = [[] for _ in roster]'''),
        ('''            if hasattr(checked.selector, "prepare"):
                for name in config["variants"]:
                    checked.selector.prepare(name)''','''            ab5.configure(checked.selector,int(ref["horizon"]))
            loaded["planner"] = ttgs5.Planner(dataset,raw,actor,case)
            if dataset.startswith("humanoidmaze-"):
                ab5.traces(ev)'''),
        ('                write(path, doc)','''                doc["ttgs_l2"]=loaded["planner"].metadata
                write(path, doc)'''),
        ('            assert name in config["variants"]','''            assert name in config["variants"]
            if name=="ttgs":
                return loaded["planner"].adapter(timing,loaded["checked"].support,seeds)''')
    ])
    patch(out/'validate.py',[
        ('''                for k in ("first_intervention", "prefix_observations_sha256", "prefix_actions_sha256"):
                    assert x[k] == ref_arm[k], (i, arm, k)''','''                if arm not in ("periodic","random_time","skip50"):
                    for k in ("first_intervention", "prefix_observations_sha256", "prefix_actions_sha256"):
                        assert x[k] == ref_arm[k], (i, arm, k)
                if arm in ("periodic","random_time","cap_stall"):
                    assert x["recovery_steps"] <= 2*doc["horizon"]//5
                if arm=="skip50":
                    assert all(e["t"]>50 for e in events)
                if arm=="ttgs":
                    assert sum(e["diagnostics"]["changed_steps"] for e in events)==x["goal_changed_steps"]
                if doc["dataset"].startswith("humanoidmaze-") and arm in ("symmetric","skip50","nearest","no_origin","ttgs"):
                    assert len(x["trace50"])==x["steps"]//50+1 and x["native_xy"]==v["native_xy"]
                    assert len(v["trace50"])==v["steps"]//50+1'''),
        ('''                    assert e["duration"] == 50 and 0 <= d["support_count"] <= 16''','''                    assert e["duration"]==50 and e["t"]%50==0
                    assert e["exposed_steps"]==min(50,x["steps"]-e["t"])
                    if arm=="periodic" and e["stage"]==1:
                        assert e["t"]%250==100
                    if arm=="random_time" and e["stage"]==1:
                        assert e["t"]%250 in (50,100,150)
                    if arm=="recheck" and e["stage"]==2:
                        assert e["previous_motion"]<1. and e["goal_progress"]<.5
                    if arm=="ttgs":
                        assert d["graph_steps"]+d["native_steps"]==e["exposed_steps"]
                        assert 0<=d["changed_steps"]<=d["graph_steps"]
                        continue
                    assert 0 <= d["support_count"] <= 16
                    if arm=="nearest" and d["support_count"]:
                        assert d["chosen"]==0''')
    ])
    for file in ['PROTOCOL.md','build.py']:
        (out/file).write_bytes((HERE/file).read_bytes())
        payload.append(file)
    manifest.write_text(''.join(sha256((out/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in sorted(payload)))
    print('ablation5',out.name,sha256(manifest.read_bytes()).hexdigest())

if __name__=='__main__':
    make(Path(sys.argv[1]).resolve(),*sys.argv[2:])
