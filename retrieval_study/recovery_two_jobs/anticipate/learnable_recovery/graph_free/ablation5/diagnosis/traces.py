"""Audit 50-step boundary traces for paired HumanoidMaze runs. Evaluation only."""
import argparse
import ast
import csv
import json
import struct
from collections import Counter, defaultdict, deque
from functools import lru_cache
from hashlib import sha256
from itertools import zip_longest
from math import dist, isfinite
from pathlib import Path

from archive import ROOT, OUT, write
import paired_intervals

if not __debug__:
    raise RuntimeError("Keep audit assertions enabled")
PUBLIC = ROOT.parents[4] / "HRP/ogbench/locomaze"
PIN = {"maze.py":"65f6aad962e3d8eafba0381137983cf9aa4c8ef7e0f9a33015ee2bfd16dafaa7",
       "humanoid.py":"656643255db15062d629e9708695d55d77bce7418b9b9e14399938e50fcd17e8"}
# Both hashes also checked against archived selective-sweep and CCCL source snapshots.
for name, pin in PIN.items():
    assert sha256((PUBLIC/name).read_bytes()).hexdigest() == pin
LAGS=(50,100,150,300,500)
OTHERS=("vanilla","skip50","recheck","no_origin","nearest","ttgs")
CELL_SHARDS=Counter()
AUDIT=Counter()
FILES={}


def csv_rows(path):
    with path.open() as src:
        return list(csv.DictReader(src))


def cell(xy):
    # From pinned maze.py xy_to_ij, units 4 and offsets 4.
    return int((xy[1]+6)/4),int((xy[0]+6)/4)


@lru_cache(None)
def maps(size, goal):
    """Extract geometry as literal constants. No actor, env or simulator calls."""
    tree=ast.parse((PUBLIC/"maze.py").read_text())
    attrs = {}
    for node in ast.walk(tree):
        if isinstance(node,ast.If) and ast.unparse(node.test)==f"self._maze_type == '{size}'":
            x=node.body[0]
            if isinstance(x,ast.Assign) and ast.unparse(x.targets[0]) in ("tasks","maze_map"):
                attrs.setdefault(ast.unparse(x.targets[0]), ast.literal_eval(x.value))
    start,end=attrs["tasks"][goal-1]
    grid=attrs["maze_map"]
    assert grid[start[0]][start[1]] == grid[end[0]][end[1]] == 0
    hops={end:0}
    q=deque([end])
    while q:
        i,j=q.popleft()
        for r,c in ((i+1,j),(i-1,j),(i,j+1),(i,j-1)):
            if not grid[r][c] and (r,c) not in hops:
                hops[r,c]=hops[i,j]+1
                q.append((r,c))
    assert start in hops
    return start,end,hops


def read_docs(args):
    ref={(r["key"],int(r["goal"])):r for r in csv_rows(ROOT/"reference/maze_goals.csv")
         if r["dataset"].startswith("humanoidmaze-")}
    assert len(ref)==345
    CELL_SHARDS.update((r["dataset"],r["algorithm"]) for r in ref.values())
    assert len(CELL_SHARDS)==15
    paths=[ROOT/"work/gf241224-ab5test-uestc"] if args.smoke else (
        args.stage or [ROOT/f"work/gf241224-ab5-{site}" for site in ("uestc","cccl")])
    for base in paths:
        man=sha256((base/"manifest.sha256").read_bytes()).hexdigest()
        pins={}
        if (base/"snapshot.sha256").exists():
            for line in (base/"snapshot.sha256").read_text().splitlines():
                sig,path=line.split(maxsplit=1)
                pins[path]=sig
        for p in sorted(base.glob("results/*humanoidmaze-*/task*.json")):
            digest=sha256(p.read_bytes()).hexdigest()
            key=str(p.relative_to(base))
            if not args.preview or key in pins:
                assert pins[key]==digest
            d=json.loads(p.read_bytes())
            k=(d["key"],d["task"])
            expected=ref.pop(k)
            assert d["platform"]=="cpu" and d["complete"] and d["temperature"]==0
            assert d["graph_free"]["manifest_sha256"]==man
            assert d["checkpoint_sha256"]==expected["checkpoint"] and d["dataset"]==expected["dataset"]
            assert d["graph_free"]["historical_match"]== (not args.smoke)
            if not args.smoke:
                for field in ("horizon","step","seed","eval_seed"):
                    assert d[field]==int(expected[field]),(k,field)
                assert d["roster_sha256"]==expected["roster_sha256"] and d["n"]==int(expected["pairs"])
            assert len(d["rows"])==d["n"]
            FILES[key]=digest
            AUDIT["batches"]+=1
            yield d
    if not (args.preview or args.smoke):
        assert not ref and len(FILES)==345 and AUDIT["starts"]==6900
    assert FILES, "No HumanoidMaze receipts"


def audit_row(d,r,hops,start,end,smoke):
    arms=r["arms"]
    y=arms["vanilla"]["native_xy"]
    assert cell(y)==end and cell(arms["vanilla"]["trace50"][0])==start
    goal_hash=sha256(repr(((2,),'<f8')).encode()+struct.pack('<2d',*y)).hexdigest()
    assert r["native_goal_sha256"]==goal_hash
    AUDIT["verified_goals"]+=1
    for name in ("symmetric",*OTHERS):
        a=arms[name]
        if name=="recheck" and smoke:
            continue
        assert a["prefix_verified"] and a["complete"] and a["native_xy"]==y
        s=a["trace50"]
        assert len(s)==a["steps"]//50+1
        for state in s:
            assert len(state)==4 and all(isfinite(x) for x in state)
            assert abs(state[3])<=1
            AUDIT["xy_samples"]+=1
            if cell(state) not in hops:
                AUDIT["off_map_samples"]+=1
        for event in a["events"]:
            t=event["t"]
            if "origin_xy" in event:
                assert dist(s[t//50][:2],event["origin_xy"])<.00001
            if "goal_progress" in event:
                p=dist(s[t//50-1][:2],y)-dist(s[t//50][:2],y)
                assert abs(p-event["goal_progress"])<.00002
                AUDIT["verified_progress"]+=1
    return arms


def anchor(a,b,name):
    """First changed structural choice, or first granted decision for native/TTGS."""
    if name in ("vanilla","ttgs"):
        t=a["first_intervention"]
        return (t,"trigger") if t is not None else (None,"no_trigger")
    if name=="skip50":
        return (50,"initial") if a["first_intervention"]==50 else (None,"unchanged")
    for j,(e,f) in enumerate(zip_longest(a["events"], b["events"])):
        assert e
        if not f or e["t"]!=f["t"]:
            assert name=="recheck" and e["stage"]==2
            assert e["previous_motion"]>=1 or e["goal_progress"]>=.5
            return e["t"],"first_pair" if j==1 else "later_pair"
        assert e["stage"]==f["stage"] and e["origin_xy"]==f["origin_xy"]
        if e["target_xy"]!=f["target_xy"]:
            assert name in ("nearest","no_origin")
            return e["t"],"initial" if not j else "later"
    return None,"unchanged"


def decision_counter(a,b,v):
    return Counter(starts=1,native_wins=int(v),symmetric_wins=int(a["success"]),
                   comparator_wins=int(b["success"]),symmetric_only=int(a["success"] and not b["success"]),
                   comparator_only=int(b["success"] and not a["success"]),
                   symmetric_rescues=int(a["rescue"]),comparator_rescues=int(b["rescue"]),
                   symmetric_losses=int(a["harm"]),comparator_losses=int(b["harm"]),
                   symmetric_authority=a["recovery_steps"],comparator_authority=b["recovery_steps"])


def endpoint(arm,t,lag,hops):
    y=arm["native_xy"]
    trace=arm["trace50"]
    base=trace[t//50]
    slices=trace[t//50+1:(t+lag)//50+1]
    win=arm["success"] and arm["steps"]<=t+lag
    assert len(slices)==lag//50 or win
    # Low posture sampled through the window up to and including any recorded success.
    low=any(s[2]<1 for s in slices)
    lean=any(s[3]<.5 for s in slices)
    both=any(s[2]<1 and s[3]<.5 for s in slices)
    out=dict(win=int(win), low=int(low), lean=int(lean), both=int(both), checks=len(slices))
    x=None if win else slices[-1]
    d0=max(0,dist(base[:2],y)-.5)
    out["progress"]=d0 if win else d0-max(0,dist(x[:2],y)-.5)
    if cell(base) in hops and (win or cell(x) in hops):
        out["advance"]=hops[cell(base)]-(0 if win else hops[cell(x)])
    if not win:
        out["head"]=x[2]
        out["zz"]=x[3]
        out["motion"]=dist(base[:2],x[:2])
    if lag==50:
        out["cleared"]=int(win or out["motion"]>=1 or dist(base[:2],y)-dist(x[:2],y)>=.5)
    return out


def compare(a,b,t,lag,hops):
    p=endpoint(a,t,lag,hops)
    q=endpoint(b,t,lag,hops)
    row=Counter(n=1)
    for k in ("win","low","lean","both","checks","progress","cleared","advance","head","zz","motion"):
        if k not in p or k not in q:
            continue
        row[k+"_n"]=1
        row["a_"+k]=p[k]
        row["b_"+k]=q[k]
        if k!="checks":
            row[k+"_more"]=int(p[k]>q[k])
            row[k+"_less"]=int(p[k]<q[k])
    if "advance" in p and "advance" in q:
        row["a_detour"]=int(p["advance"]>0 and p["progress"]<=0)
        row["b_detour"]=int(q["advance"]>0 and q["progress"]<=0)
    return row


def analyze(d, decisions, metrics, smoke):
    layout=d["dataset"].split("-")[1]
    start,end,hops=maps(layout,d["task"])
    for r in d["rows"]:
        arms=audit_row(d,r,hops,start,end,smoke)
        AUDIT["starts"]+=1
        a=arms["symmetric"]
        v=arms["vanilla"]["success"]
        for name in OTHERS:
            if smoke and name=="recheck":
                continue
            b=arms[name]
            decisions[name,"whole_panel"].update(decision_counter(a,b,v))
            t,reason=anchor(a,b,name)
            if t is None:
                assert a["trace50"]==b["trace50"]
                assert all(a[k]==b[k] for k in ("steps","success","final_observation_sha256"))
                continue
            assert t%50==0 and t<min(a["steps"],b["steps"])
            assert a["trace50"][:t//50+1]==b["trace50"][:t//50+1]
            z=a["trace50"][t//50]
            first=a["first_intervention"]
            strata=["paired","anchor/"+reason, "first50" if first==50 else "later_start",
                    "native_win" if v else "native_fail",
                    "kept" if v and a["success"] else "lost" if v else "rescued" if a["success"] else "both_failed_native",
                    "both_succeed" if a["success"] and b["success"] else "sym_only" if a["success"]
                    else "alt_only" if b["success"] else "both_fail",
                    "low_at_anchor" if z[2]<1 or z[3]<.5 else "upright_at_anchor",
                    "algo/"+d["algo"],"task/"+d["dataset"]]
            if name=="vanilla":
                x=a["events"][0]
                strata.append("prior_positive" if x["goal_progress"]>0 else "prior_nonpositive")
            assert len(set(strata))==len(strata)
            stats=decision_counter(a,b,v)
            stats.update(head=z[2],zz=z[3],first=first,anchor=t,remaining=d["horizon"]-t,
                         initial_low=int(z[2]<1),initial_lean=int(z[3]<.5))
            for label in strata:
                decisions[name,label].update(stats)
            for lag in LAGS:
                if t+lag>d["horizon"]:
                    continue
                pair=compare(a,b,t,lag,hops)
                for label in strata:
                    metrics[name,label,lag].update(pair)
                    if not smoke:
                        paired_intervals.add(d,r,name,label,lag,pair,CELL_SHARDS[d["dataset"],d["algo"]])


def avg(value,n):
    return round(value/n,5) if n else ""


def tables(decisions,metrics):
    count=[]
    traces=[]
    for (name,label),c in sorted(decisions.items()):
        n=c["starts"]
        anchored=n if label!="whole_panel" else 0
        d=dict(comparator=name,cohort=label)
        for k in ("starts","native_wins","symmetric_wins","comparator_wins","symmetric_only",
                  "comparator_only","symmetric_rescues","comparator_rescues","symmetric_losses","comparator_losses"):
            d[k]=c[k]
        for k in ("symmetric_authority","comparator_authority"):
            d[k]=avg(c[k],n)
        for k in ("first","anchor","remaining","head","zz","initial_low","initial_lean"):
            d["mean_"+k]=avg(c[k],anchored)
        count.append(d)
    for (name,label,lag),m in sorted(metrics.items()):
        n=m["n"]
        d=dict(comparator=name,cohort=label,lag=lag,eligible=n,
               short_horizon=decisions[name,label]["starts"]-n,
               joint_active=m["head_n"],map_pairs=m["advance_n"])
        for k in ("win","low","lean","both","cleared","checks","progress","advance","head","zz","motion"):
            cnt=m[k+"_n"]
            if k in ("win","low","lean","both","cleared"):
                d["a_"+k]=m["a_"+k] if cnt else ""
                d["b_"+k]=m["b_"+k] if cnt else ""
            else:
                d["a_"+k]=avg(m["a_"+k],cnt)
                d["b_"+k]=avg(m["b_"+k],cnt)
            d[k+"_diff"]=avg(m["a_"+k]-m["b_"+k],cnt)
            if k!="checks":
                d[k+"_more"]=m[k+"_more"] if cnt else ""
                d[k+"_less"]=m[k+"_less"] if cnt else ""
        d["a_detour"]=m["a_detour"]
        d["b_detour"]=m["b_detour"]
        traces.append(d)
    return count,traces


def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true",help="Exercise the separate smoke file without publishing results")
    modes.add_argument("--preview",action="store_true",help="Check available partial receipts without writing files")
    parser.add_argument("--stage",action="append",type=Path,help="Specify each real result stage")
    args=parser.parse_args()
    decisions=defaultdict(Counter)
    metrics=defaultdict(Counter)
    for d in read_docs(args):
        analyze(d,decisions,metrics,args.smoke)
    counts,traces=tables(decisions,metrics)
    if args.smoke:
        assert counts and traces
        print("Smoke receipt check passed. No output files written.")
        return
    print("Preview only" if args.preview else "Complete Humanoid panel",dict(AUDIT))
    for x in counts:
        if x["cohort"]=="paired": print(x)
    if args.preview:
        return
    assert AUDIT["verified_goals"]==AUDIT["starts"]==6900
    assert decisions["vanilla","paired"]["starts"]==6575
    assert decisions["vanilla","paired"]["symmetric_rescues"]==1114
    assert decisions["vanilla","paired"]["symmetric_losses"]==504
    assert decisions["skip50","paired"]["starts"]==2079
    for arm in OTHERS:
        a,b=decisions[arm,"whole_panel"],decisions[arm,"paired"]
        assert a["symmetric_only"]==b["symmetric_only"] and a["comparator_only"]==b["comparator_only"]
    intervals=paired_intervals.rows()
    write("intervals.csv",intervals)
    write("anchors.csv",counts)
    write("traces.csv",traces)
    (OUT/"trace_audit.json").write_text(json.dumps(dict(counts=dict(AUDIT),code=PIN,
        run_receipts_sha256=sha256(json.dumps(FILES,sort_keys=True).encode()).hexdigest()),
        indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
