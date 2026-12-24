"""Read-only audit of archived synchronized rollouts. Python 3.10+ standard library."""
from collections import defaultdict
from hashlib import sha256
from math import dist
from pathlib import Path
from statistics import median
import csv
import json

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def load(panel, run):
    with (ROOT / panel / "profile.csv").open() as f:
        index = {r["receipt"]: r for r in csv.DictReader(f)}
    for p in sorted(ROOT.glob(f"work/gf241224-{run}-*/results/*/task*.json")):
        data = p.read_bytes()
        ref = index.pop(sha256(data).hexdigest())
        d = json.loads(data)
        assert d["complete"] and d["key"] == ref["key"] and d["task"] == int(ref["goal"])
        assert d["n"] == len(d["rows"]) == int(ref["n"])
        for r in d["rows"]:
            arms = r["arms"]
            v,a = arms["vanilla"], arms["symmetric"]
            e = a["events"]
            t = e[0]["t"] if e else None
            assert a["first_intervention"] == t and a["prefix_verified"]
            assert (a["rescue"],a["harm"]) == (a["success"] and not v["success"], v["success"] and not a["success"])
            if not e:
                assert a["final_observation_sha256"] == v["final_observation_sha256"] and v["success"] == a["success"]
            alts = ["static"] if run == "a" else ["visit","shortest","radial"]
            for k in alts:
                b = arms[k]
                assert b["first_intervention"] == t and b["prefix_verified"]
                assert all(a[i] == b[i] for i in ["prefix_observations_sha256","prefix_actions_sha256"])
            row = dict(panel=panel, family=d["dataset"].split("-")[0], algo=d["algo"],
                       dataset=d["dataset"], checkpoint=d["key"], goal=d["task"],
                       horizon=d["horizon"], vanilla=v["success"], native_steps=v["steps"],
                       success=a["success"], rescue=a["rescue"], loss=a["harm"],
                       t=t or 0, assisted=a["recovery_steps"], length=a["steps"],
                       stages=sum(x["stage"] == 1 for x in e),
                       n_alt_win=sum(arms[k]["success"] for k in alts), n_alt=len(alts))
            if e:
                x = e[0]
                row.update(motion=x["previous_motion"], progress=x["goal_progress"],
                           distance=dist(x["origin_xy"],x["target_xy"]), options=x["diagnostics"]["menu_size"])
                if len(e)>1 and e[1]["stage"] == 2:
                    y=e[1]
                    assert y["t"] == t+50 and x["origin_xy"] == y["previous_xy"]
                    row.update(after_motion=y["previous_motion"], after_progress=y["goal_progress"],
                               closer=dist(y["origin_xy"],x["target_xy"]) < row["distance"],
                               clears=y["previous_motion"] >= 1. or y["goal_progress"] >= .5)
            yield row
    assert not index


def pct(a,b):
    return round(100*a/b,2) if b else ""


def med(rows,k):
    seq=[r[k] for r in rows if k in r]
    return round(median(seq),4) if seq else ""


def summarize(g):
    on=[r for r in g if r["t"]]
    wins=sum(r["vanilla"] for r in g)
    tw=sum(r["vanilla"] for r in on)
    lost=sum(r["loss"] for r in g)
    rescued=sum(r["rescue"] for r in g)
    fol=[r for r in on if "clears" in r]
    return dict(starts=len(g),native_wins=wins,native_fails=len(g)-wins,
                touched_wins=tw,touched_fails=len(on)-tw,rescues=rescued,losses=lost,net=rescued-lost,
                assisted_per_start=round(sum(r["assisted"] for r in g)/len(g),2),
                lost_pct=pct(lost,wins),loss_per_touched_win_pct=pct(lost,tw),
                rescue_per_touched_fail_pct=pct(rescued,len(on)-tw),
                positive_progress=sum(r["progress"]>0 for r in on),
                all_16=sum(r["options"]==16 for r in on),
                median_prior_motion=med(on,"motion"),median_prior_progress=med(on,"progress"),
                median_target_distance=med(on,"distance"),second_windows=len(fol),
                closer_to_target=sum(r["closer"] for r in fol),clears_stall_test=sum(r["clears"] for r in fol),
                median_after_motion=med(fol,"after_motion"),median_after_progress=med(fol,"after_progress"),
                median_requests=med(on,"stages"),median_assisted=med(on,"assisted"),
                # Strict hindsight bounds over the tested same-schedule alternatives only.
                alt_keeps_lost=sum(r["loss"] and r["n_alt_win"]>0 for r in on),
                alt_also_rescues=sum(r["rescue"] and r["n_alt_win"]>0 for r in on),
                alt_count=g[0]["n_alt"])


def rates(g, cutoff):
    # Contrast within the exact same task, goal, trained weights and reset stream.
    by=defaultdict(lambda:[0,0,0,0])
    f=w=tf=tw=0
    for r in g:
        tr=0<r["t"]<=cutoff
        i=int(r["vanilla"])
        bucket=by[r["checkpoint"],r["goal"]]
        bucket[i]+=1
        bucket[i+2]+=tr
        f+=not i;w+=i;tf+=tr and not i;tw+=tr and i
    pairs=sum(a*b for a,b,_,_ in by.values())
    positive=sum(t*b for a,b,t,u in by.values())
    negative=sum(u*a for a,b,t,u in by.values())
    strat=[(a,b,t,u) for a,b,t,u in by.values() if a and b]
    return dict(first_by=cutoff,failures=f,wins=w,failures_touched=tf,wins_touched=tw,
                failure_pct=pct(tf,f),win_pct=pct(tw,w),
                unadjusted_gap_pp=pct(tf*w-tw*f,w*f),mixed_shards=len(strat),shards=len(by),
                cross_outcome_pairs=pairs,within_failure_pct=pct(positive,pairs),
                within_win_pct=pct(negative,pairs),within_gap_pp=pct(positive-negative,pairs),
                equal_shard_gap_pp=pct(sum(t/a-u/b for a,b,t,u in strat),len(strat)))


def slack(g):
    # Pair earlier versus later baseline wins, among touched native successes.
    by=defaultdict(lambda:[0,0,0,0])
    for r in g:
        if not (r["t"] and r["vanilla"]):
            continue
        i=int(r["native_steps"]>.75*r["horizon"])
        b=by[r["checkpoint"],r["goal"]]
        b[i]+=1
        b[i+2]+=r["loss"]
    pairs=sum(a*b for a,b,_,_ in by.values())
    early=sum(s*b for a,b,s,t in by.values())
    late=sum(t*a for a,b,s,t in by.values())
    return dict(mixed_shards=sum(a*b>0 for a,b,_,_ in by.values()), pairs=pairs,
                early_harm_pct=pct(early,pairs), late_harm_pct=pct(late,pairs),
                late_minus_early_pp=pct(late-early,pairs))


def split_gap(panel,algo,human,ant):
    # Symmetric product decomposition of a descriptive gap, not a causal effect.
    def rates(r):
        t=r["touched_wins"]
        return t/r["native_wins"], r["losses"]/t
    h,u=rates(human)
    a,v=rates(ant)
    delta=h*u-a*v
    exposure=(h-a)*(u+v)/2
    conditional=(u-v)*(h+a)/2
    assert abs(delta-exposure-conditional)<1.e-10
    return dict(panel=panel,algo=algo or "pooled",humanoid_pct=pct(h*u,1),ant_pct=pct(a*v,1),
                gap_pp=pct(delta,1),exposure_pp=pct(exposure,1),conditional_pp=pct(conditional,1),
                exposure_share_pct=pct(exposure,delta))


def main():
    totals=[]; timing=[]; patterns=[]; gaps=[]; slack_rows=[]
    for panel,run,n in [("matrix_a","a",27150),("confirmation","check",2250)]:
        groups=defaultdict(list)
        rows=list(load(panel,run))
        assert len(rows)==n
        for r in rows:
            f=r["family"]
            for label in [f,f+"/"+r["algo"],r["dataset"],r["dataset"]+"/"+r["algo"]]:
                groups[label].append(r)
            if r["t"]:
                tags=["first_50" if r["t"]==50 else "first_100_200" if r["t"]<=200 else "first_250_plus",
                      "loss" if r["loss"] else "preserved" if r["vanilla"] else "rescue" if r["success"] else "still_failed",
                      "prior_positive" if r["progress"]>0 else "prior_nonpositive"]
                if r["vanilla"]:
                    tags.append("win_last_quarter" if r["native_steps"]>.75*r["horizon"] else "win_before_last_quarter")
                for tag in tags:
                    groups[f+"|"+tag].append(r)
        for label,g in sorted(groups.items()):
            record=dict(panel=panel,group=label,**summarize(g))
            if "|" in label:
                patterns.append(record)
            else:
                totals.append(record)
                slack_rows.append(dict(panel=panel,group=label,**slack(g)))
                for cutoff in [50,100,200,400,800,4000]:
                    timing.append(dict(panel=panel,group=label,**rates(g,cutoff)))
        lookup={r["group"]:r for r in totals if r["panel"]==panel}
        for algo in ["","hiql","crl","saw"]:
            suffix="/"+algo if algo else ""
            gaps.append(split_gap(panel,algo,lookup["humanoidmaze"+suffix],lookup["antmaze"+suffix]))
    write("slack.csv",slack_rows)
    write("gap.csv",gaps)
    write("totals.csv",totals)
    write("timing.csv",timing)
    write("patterns.csv",patterns)


if __name__=="__main__":
    main()
