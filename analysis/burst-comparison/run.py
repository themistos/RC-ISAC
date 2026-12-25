"""Reproduce the six-AP burst-outage comparison in RC-ISAC.

Run with Python and NumPy 2.3.5. The script reuses the expanded-study
beam model, trains on separate delivery traces, and prints held-out results.
"""

import csv
import json
from collections import Counter
import heapq
import itertools
from pathlib import Path
import math
import runpy

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
study = runpy.run_path(str(ROOT / "analysis/revision-study/run.py"))
n = 6
edges = study["graph"](n,"chords")
src,dst=edges.T
edge_count=len(edges)
q=study["PROBABILITIES"]
h,starts=study["channels"](n)
seeds=list(study["SEEDS"])
groups=study["N_INIT"]
shares=(1/(1+np.bincount(src,minlength=n)))[None,:,None]
canonical=study["rooted_orders"](n,edges)
onehot=1<<np.arange(n)
all_nodes=np.bitwise_or.reduce(onehot)
link_axis=np.arange(edge_count)
bit_rate=10_000_000
sec_per_byte=8/bit_rate
deadline=1_500_000
tick_bytes=25
tick_time=tick_bytes*sec_per_byte
probe_count=3
report_count=24
plan_count=24
probe_bytes=16
report_bytes=31
plan_bytes=21
control_cost=edge_count*(probe_count*probe_bytes+report_count*report_bytes+plan_count*plan_bytes)
tree_bytes=96
rs_bytes=104
features=study["features"]
utility=study["MODEL"]["utility"]
gradient=study["gradient"]
project=study["project"]
metrics=study["metrics"]
rs_exchange=study["exchange"]


def trace(seed,mean_bad_ms,mode):
    """Stationary, independent per-edge good/bad CTMC, with common trial clocks."""
    rng=np.random.default_rng(seed)
    num_ticks=deadline//tick_bytes+1
    time=np.arange(num_ticks)*tick_time
    delivered=np.empty((num_ticks,edge_count),bool)
    good_floor=.10*q
    bad_fraction=(q-good_floor)/(1-good_floor)
    for e in range(edge_count):
        losses=rng.random(num_ticks)
        if mode=="chords" and e<n:
            delivered[:,e]=losses>=q[e]
            continue
        mean_bad=mean_bad_ms/1000
        mean_good=mean_bad*(1-bad_fraction[e])/bad_fraction[e]
        bad=rng.random()<bad_fraction[e]
        t=0.0
        begin=0
        state=np.empty(num_ticks,bool)
        while begin<num_ticks:
            t+=rng.exponential(mean_bad if bad else mean_good)
            end=time.searchsorted(t)
            state[begin:end]=bad
            begin=end
            bad=not bad
        delivered[:,e]=~state & (losses>=good_floor[e])
    return delivered


def send_masks(net,at,num_rounds,size):
    slots=at+np.arange(num_rounds*edge_count).reshape(num_rounds,edge_count)*size
    return net[slots//tick_bytes,link_axis]


def flood(masks,records):
    records=records.copy()
    for ok in masks:
        payload=records[src]
        for e in np.flatnonzero(ok):
            records[dst[e]] |= payload[e]
    return records


def path_tree(weights,reverse):
    arc_from,arc_to=(dst,src) if reverse else (src,dst)
    distances=np.full(n,np.inf)
    distance_order=[]
    distances[0]=0
    heap=[(0.,0,-1)]
    while heap:
        val,node,edge=heapq.heappop(heap)
        if val!=distances[node]:
            continue
        if edge>=0:
            distance_order.append(edge)
        for e in np.flatnonzero(arc_from==node):
            nxt=arc_to[e]
            score=val+weights[e]
            if score<distances[nxt]:
                distances[nxt]=score
                heapq.heappush(heap,(score,int(nxt),int(e)))
    assert len(distance_order)==n-1
    return distance_order


def reconstruct(topo_root,health,known_health,dynamic):
    if topo_root!=all_nodes:
        return None
    if not dynamic:
        return tuple(static_order)
    estimates=np.where(known_health,1-health/probe_count,q)
    weight=1+health_weight*estimates**2+.15*q
    return tuple(path_tree(weight,True)[::-1]+path_tree(weight,False))


def routing_cycle(net,at,topo_root,dynamic):
    probe=send_masks(net,at,probe_count,probe_bytes)
    at+=probe_count*probe_bytes*edge_count
    # Receivers own link-quality reports. All nominal outgoing neighbor lists
    # and current health reports from an AP are relayed together.
    report=send_masks(net,at,report_count,report_bytes)
    at+=report_count*report_bytes*edge_count
    root_reports=flood(report,onehot)[0]
    topo_root|=root_reports
    configured=reconstruct(topo_root,probe.sum(axis=0),((1<<dst)&root_reports)>0,dynamic)
    plan=send_masks(net,at,plan_count,plan_bytes)
    at+=plan_count*plan_bytes*edge_count
    reached=flood(plan,np.array([1,0,0,0,0,0],dtype=int)).astype(bool) if configured else np.zeros(n,bool)
    return at,topo_root,configured,reached


def tree_epochs(net,period_ms,repeat,dynamic):
    period=round((period_ms/1000)/sec_per_byte)
    topo_root=0
    static_reached=np.zeros(n,bool)
    control_blocks=0
    initial_control=0
    reroutes=0
    previous=None
    full_plan=0
    plan_counts=[]
    result=[]
    epoch_size=2*(n-1)*repeat*tree_bytes
    for at in range(0,deadline,period):
        block_end=min(at+period,deadline)
        if at+control_cost>block_end:
            break
        control_blocks+=1
        after,topo_root,order,reached=routing_cycle(net,at,topo_root,dynamic)
        if order is not None:
            if previous is not None and (
                set(order[:n-1]) != set(previous[:n-1])
                or set(order[n-1:]) != set(previous[n-1:])
            ):
                reroutes+=1
            previous=order
            if not dynamic:
                static_reached|=reached
                reached=static_reached.copy()
        plan_counts.append(reached.sum())
        full_plan+=reached.all()
        if not initial_control:
            initial_control=control_cost
        n_epochs=(block_end-after)//epoch_size
        if order is None or not n_epochs:
            continue
        ordered_edges=np.asarray(order)
        t0=after+np.arange(n_epochs)*epoch_size
        if retry_policy=="batch":
            attempts=t0[:,None,None]+np.arange(len(order)*repeat).reshape(1,len(order),repeat)*tree_bytes
            delivered=net[attempts//tick_bytes,ordered_edges[None,:,None]].any(axis=2)
            valid=np.broadcast_to(reached,(n_epochs,n)).copy()
            for phase,e in enumerate(ordered_edges):
                s,r=edges[e]
                ok=delivered[:,phase]&valid[:,s]&reached[r]
                if phase<n-1:
                    valid[:,r] &= ok
                else:
                    valid[:,r] = ok
        else:
            # One attempt per tree edge per pass. Receivers retain a valid
            # subtotal or total for this epoch, then relay it in later passes.
            slots=t0[:,None,None]+np.arange(len(order)*repeat).reshape(1,repeat,len(order))*tree_bytes
            delivered=net[slots//tick_bytes,ordered_edges[None,None,:]]
            stage=np.arange(repeat)[None,:]
            when=np.broadcast_to(np.where(reached,0,repeat),(n_epochs,n)).copy()
            for phase,e in enumerate(ordered_edges):
                s,r=edges[e]
                ok=delivered[:,:,phase] & (stage>=when[:,s,None]) & reached[r]
                first=np.where(ok.any(axis=1),ok.argmax(axis=1),repeat)
                if phase<n-1:
                    when[:,r]=np.maximum(first,when[:,r])
                else:
                    when[:,r]=first
            valid=when<repeat
        result.append((t0+epoch_size,valid))
    times=np.concatenate([x[0] for x in result]) if result else np.empty(0,int)
    valid=np.concatenate([x[1] for x in result]) if result else np.empty((0,n),bool)
    return times,valid,(
        initial_control,(control_blocks-1)*control_cost,reroutes,control_blocks,
        full_plan,float(np.mean(plan_counts)) if plan_counts else 0)


def rs_epochs(net,mode):
    at=0
    t=0
    records=[]
    times=[]
    while True:
        r=max(8,math.ceil(math.log(t+2)**2)) if mode=="growing" else int(mode)
        end=at+r*edge_count*rs_bytes
        if end>deadline:
            break
        records.append(send_masks(net,at,r,rs_bytes))
        at=end
        t+=1
        times.append(at)
    return np.asarray(times),records


def backtracking(w,h,phi,estimate,valid):
    remote=np.maximum(estimate-phi,0)
    local_value,price,_,_=utility(remote+phi)
    grad=gradient(w,h,price)
    result=w.copy()
    remaining=valid.copy()
    for k in range(10):
        if not remaining.any():
            break
        step=.20/(2**k)
        trial=project(w-step*grad)
        squared=(abs(trial-w)**2).sum(axis=(-2,-1))
        value=utility(remote+features(trial,h))[0]
        accepted=remaining&(squared<=.2**2)&(value<=local_value-.10*squared/step+1e-12)
        result[accepted]=trial[accepted]
        remaining &= ~accepted
    return result,int(remaining.sum())


def beam_tree(net,hh,ww,period,repeat,dynamic):
    time,availability,stats=tree_epochs(net,period,repeat,dynamic)
    record=[metrics(ww,hh)]
    failed_search=0
    for active in availability:
        phi=features(ww,hh)
        exact=np.broadcast_to(phi.sum(axis=1)[:,None,:],phi.shape)
        mask=np.broadcast_to(active[None,:],ww.shape[:2])
        ww,fails=backtracking(ww,hh,phi,exact,mask)
        failed_search+=fails
        record.append(metrics(ww,hh))
    return np.array(record),time,availability,stats,failed_search


def beam_rs(net,hh,ww,mode):
    time,masks=rs_epochs(net,mode)
    record=[metrics(ww,hh)]
    failed_search=0
    errors=[]
    for mask in masks:
        phi=features(ww,hh)
        batch=np.broadcast_to(mask,(len(ww),*mask.shape))
        estimate=rs_exchange(phi,batch,edges,shares,"rs32")
        total=phi.sum(axis=1)
        err=np.linalg.norm(estimate-total[:,None,:],axis=2).max(axis=1)/np.linalg.norm(total,axis=1)
        errors.append(err)
        ww,fails=backtracking(ww,hh,phi,estimate,np.ones(ww.shape[:2],bool))
        failed_search+=fails
        record.append(metrics(ww,hh))
    return np.array(record),time,None,None,failed_search


def score(params,pilots,dynamic):
    a=0
    for net in pilots:
        time,valid,stats=tree_epochs(net,*params,dynamic)
        a+=valid.sum()
    return int(a)


def summarize(rows,config,summary_row):
    final=np.concatenate([history[-1] for history,*_ in rows],axis=0)
    median=np.median(final,axis=0)
    result=dict(F=float(median[0]),R=float(median[1]),sum_rate=float(median[2]),
                min_rate=float(median[3]),Pd=float(median[5]),
                updates=float(np.median([len(t) for _,t,*_ in rows])),
                first_scheduled_ms=float(np.nanmedian([t[0]*sec_per_byte*1000 if len(t) else np.nan for _,t,*_ in rows])))
    if rows[0][2] is not None:
        stats=np.asarray([s for _,_,_,s,_ in rows])
        result.update(
            avg_AP_updates=float(np.median([valid.sum()/n for _,_,valid,_,_ in rows])),
            all_AP_updates=float(np.median([valid.all(axis=1).sum() for _,_,valid,_,_ in rows])),
            control_initial_ms=float(np.median(stats[:,0])*sec_per_byte*1000),
            control_reconvergence_ms=float(np.median(stats[:,1])*sec_per_byte*1000),
            reroute_events=float(np.median(stats[:,2])),
            refresh_attempts=float(np.median(stats[:,3])),
            full_plan_rounds=float(np.median(stats[:,4])),
            average_plan_APs=float(np.median(stats[:,5])),
        )
    result["search_stalls"]=int(sum(fails for *_,fails in rows))
    summary_row[config] = result
    print(config,result,flush=True)
    return final



static_order=tuple(canonical)
health_weight=6
retry_policy='batch'


def configure(control_rounds,weight=6,order=None,policy='batch'):
    global report_count,plan_count,control_cost,health_weight,static_order,retry_policy
    report_count=plan_count=control_rounds
    control_cost=edge_count*(probe_count*probe_bytes+report_count*report_bytes+plan_count*plan_bytes)
    health_weight=weight
    retry_policy=policy
    if order is not None:
        static_order=order


def choices(gather):
    trees=[]
    branch_sets=[[e for e,(i,j) in enumerate(edges) if (i if gather else j)==v]
                 for v in range(1,n)]
    for branches in itertools.product(*branch_sets):
        parent={v:int(edges[e][1 if gather else 0]) for v,e in enumerate(branches,1)}
        depth={}
        for v in parent:
            at=v
            d=0
            while at and d<n:
                at=parent[at]
                d+=1
            if at:
                break
            depth[v]=d
        if len(depth)==n-1:
            turn=sorted(depth,key=lambda v:((-depth[v] if gather else depth[v]),v))
            trees.append(tuple(branches[v-1] for v in turn))
    return trees


tree_orders=list({inner+outer for inner,outer in itertools.product(choices(True),choices(False))}
                 |{tuple(canonical)})
tree_orders.sort()


def warm_trace(seed,ms,mode,warm):
    net=trace(seed,ms,mode)
    if warm:
        ticks=round(.015/tick_time)
        net[:ticks]=np.random.default_rng(seed+70000).random((ticks,edge_count))>=q
    return net


def tune_static(pilots):
    triage=[]
    for order in tree_orders:
        for policy in ("batch","interleaved"):
            configure(12,order=order,policy=policy)
            priorities=[score(c,pilots,False) for c in ((30,1),(60,5),(120,20),(1200,5))]
            triage.append((max(priorities),order,policy))
    leaders=list(reversed(sorted(triage)))[:4]
    ranked=[]
    for _,order,policy in leaders:
        for control in (12,24):
            configure(control,order=order,policy=policy)
            for period,repeats in itertools.product((30,60,120,240,600,1200),(1,2,3,5,10,20,40,80)):
                ranked.append((score((period,repeats),pilots,False),(period,repeats,control,order,policy)))
    return sorted(ranked,reverse=True)


def tune_dynamic(pilots):
    ranked=[]
    for control,weight,policy in itertools.product((12,24,36),(2,6),("batch","interleaved")):
        configure(control,weight=weight,policy=policy)
        for period,repeats in itertools.product((30,60,120,240,600),(1,2,3,5,10,20,40,80)):
            ranked.append((score((period,repeats),pilots,True),(period,repeats,control,weight,policy)))
    return sorted(ranked,reverse=True)


def infer_cuts():
    # Report nominal arcs whose individual removal breaks strong connectivity.
    for e in range(edge_count):
        lengths=[]
        for start_ap in range(n):
            seen={start_ap}
            for _ in range(n-1):
                seen.update(j for f,(i,j) in enumerate(edges) if f!=e and i in seen)
            lengths.append(len(seen))
        if min(lengths)<n:
            print("strong bridge",tuple(edges[e]+1),flush=True)



def main():
    output = Path(__file__).resolve().parent
    records = []
    summary = []
    infer_cuts()
    for idx,(ms,mode,warm) in enumerate(((8,"all",False),(40,"all",False),
                                         (40,"chords",False),(40,"all",True))):
        print("REGIME",ms,mode,"warm 15 ms" if warm else "cold",flush=True)
        family=idx if not warm else 1
        train=[warm_trace(60000+family*1000+i,ms,mode,warm) for i in range(12)]
        fixed=tune_static(train)
        dynamic=tune_dynamic(train)
        print("fixed leaders",fixed[:3],flush=True)
        print("dynamic leaders",dynamic[:3],flush=True)
        fperiod,frepeats,fcontrol,order,fpolicy=fixed[0][1]
        dperiod,drepeats,dcontrol,weight,dpolicy=dynamic[0][1]
        summary.append(dict(case=idx,fixed=fixed[0],dynamic=dynamic[0],medians={},paired=[]))
        del train
        data=[warm_trace(210000+family*1000+i,ms,mode,warm) for i in seeds]
        outcomes={}
        for method in ("growing","32","tuned-static","tuned-rerouting","fixed-v3"):
            rows=[]
            if method=="tuned-static":
                configure(fcontrol,order=order,policy=fpolicy)
            elif method=="tuned-rerouting":
                configure(dcontrol,weight,policy=dpolicy)
            elif method=="fixed-v3":
                configure(24,order=tuple(canonical))
            for i,net in enumerate(data):
                channel=h[i*groups:(i+1)*groups]
                start=starts[i*groups:(i+1)*groups]
                if method in ("growing","32"):
                    rows.append(beam_rs(net,channel,start,method))
                elif method=="tuned-static":
                    rows.append(beam_tree(net,channel,start,fperiod,frepeats,False))
                elif method=="tuned-rerouting":
                    rows.append(beam_tree(net,channel,start,dperiod,drepeats,True))
                else:
                    rows.append(beam_tree(net,channel,start,120.,20,False))
            outcomes[method]=summarize(rows,method,summary[-1]["medians"])
            for k, row in enumerate(outcomes[method]):
                records.append(dict(case=idx, method=method, seed=seeds[k//groups], start=k%groups,
                                    **dict(zip(("F","R","sum_rate","min_rate","scnr_db","Pd"),row))))

        boot=np.random.default_rng(998+idx).integers(len(seeds),size=(4000,len(seeds)))
        for a,b in (("growing","tuned-rerouting"),("tuned-rerouting","tuned-static"),("32","tuned-rerouting")):
            d=outcomes[a]-outcomes[b]
            by_channel=d.reshape(len(seeds),groups,-1)
            paired=np.median(by_channel[boot],axis=(1,2))
            ci=np.quantile(paired,[.025,.975],axis=0)
            summary[-1]["paired"].append(dict(a=a,b=b,delta=np.median(d,axis=0).tolist(),ci=ci.T.tolist()))
            print("PAIRED",a,b,"F/R",np.median(d,axis=0)[:2].tolist(),"95pct",ci[:,:2].T.tolist(),flush=True)
        with (output/"runs.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        (output/"summary.json").write_text(json.dumps(summary,indent=2,default=lambda v:v.item(),allow_nan=False))
        print(flush=True)


if __name__ == "__main__":
    main()
