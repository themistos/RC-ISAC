"""Generate the expanded RC-ISAC experiments. Requires NumPy 2.3.5."""

import csv
from collections import deque
import json
import math
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import simulator

MODEL = vars(simulator)

SEEDS = range(1200, 1212)
K, Q, M = MODEL["K"], MODEL["Q"], MODEL["M"]
STEP = MODEL["STEP"]
UPDATES = 160
N_INIT = 2
PFA = 0.001
SNAPSHOTS = 4
ATTENUATION = 10 ** -1.5
PROBABILITIES = np.array([.15, .70, .25, .60, .35, .55, .65, .20, .75])
CORE = ("oracle", "rs8", "rs32", "raw32", "tree")
WIRE = ("rs32-float32", "rs32-float16", "rs32-p6", "rs-grow", "rs-grow-certified")


def graph(n, topology):
    edges = [(i, (i + 1) % n) for i in range(n)]
    if topology == "chords":
        edges.extend((i, (i + n // 3) % n) for i in range(0, n, 2))
    return np.array(edges)


def rooted_orders(n, edges):
    def parents(reverse):
        reached = {0}
        queue = deque([0])
        order = []
        while queue:
            node = queue.popleft()
            for edge, (sender, receiver) in enumerate(edges):
                parent, child = (receiver, sender) if reverse else (sender, receiver)
                if parent == node and child not in reached:
                    reached.add(child)
                    queue.append(child)
                    order.append(edge)
        assert len(order) == n - 1
        return order

    return [*reversed(parents(True)), *parents(False)]


def loss_masks(edges, scale, bounded):
    q = np.resize(PROBABILITIES, len(edges)) * scale
    rounds = max(32, math.ceil(math.log(UPDATES + 1)**2))
    outputs = []
    observed = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 50000)
        draws = rng.random((UPDATES, rounds, len(edges)))
        masks = draws >= q
        if bounded:
            streak = np.zeros((UPDATES, len(edges)), dtype=int)
            for r in range(rounds):
                masks[:, r] |= streak == 4
                streak = np.where(masks[:, r], 0, streak + 1)
        observed.append(np.mean(~masks[:, :32], axis=(0, 1)))
        outputs.extend([masks] * N_INIT)
    return np.stack(outputs), q, np.stack(observed)


def channels(n):
    samples = []
    starts = []
    cn = MODEL["cn"]
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        groups = [cn(rng, (n, d, M)) * np.sqrt(10**rng.uniform(a, b, (n, d, 1)))
                  for d, a, b in ((K, -1, 0), (Q, -.6, .2), (Q, -1.3, -.4))]
        h = np.concatenate(groups, axis=1)
        for _ in range(N_INIT):
            samples.append(h)
            starts.append(.7 * MODEL["proj"](cn(rng, (n, M, K + 1))))
    return np.stack(samples), np.stack(starts)


def features(w, h):
    responses = np.einsum("bnfm,bnmj->bnfj", h.conj(), w)
    power = np.abs(responses)**2
    desired = np.diagonal(power[:, :, :K, :K], axis1=-2, axis2=-1)
    return np.concatenate([desired, power[:, :, :K].sum(-1)-desired,
                           power[:, :, K:].sum(-1)], axis=-1)


def gradient(w, h, price):
    ds, di, st, cl = np.split(price, [K, 2*K, 2*K+Q], axis=-1)
    co = np.broadcast_to(np.concatenate([di, st, cl], axis=-1)[..., None],
                         (*w.shape[:2], K+2*Q, K+1)).copy()
    co[:, :, np.arange(K), np.arange(K)] = ds
    response = np.einsum("bnfm,bnmj->bnfj", h.conj(), w)
    return 2*np.einsum("bnfm,bnfj->bnmj", h, co*response)


def project(w):
    return w/np.maximum(1, np.linalg.norm(w, axis=(-2,-1), keepdims=True))


def quantize(x, method):
    if method.endswith("float32"):
        return x.astype(np.float32).astype(np.float64)
    if method.endswith("float16"):
        return x.astype(np.float16).astype(np.float64)
    if method.endswith("p6"):
        fraction, exponent = np.frexp(x)
        return np.ldexp(np.rint(fraction * 64) / 64, exponent)
    return x


def exchange(phi, masks, edges, shares, method):
    b, n, _ = phi.shape
    send, recv = edges.T
    z = np.concatenate([phi, np.ones((b, n, 1))], axis=-1)
    cumulative = np.zeros((b, n, z.shape[-1]))
    seen = np.zeros((b, len(edges), z.shape[-1]))
    ix = np.arange(b)[:, None]
    for r in range(masks.shape[1]):
        z = z * shares
        ok = masks[:, r, :, None]
        if method == "raw32":
            received = np.where(ok, z[:, send], 0.0)
        else:
            cumulative += z
            on_wire = quantize(cumulative, method)[:, send]
            received = np.where(ok, on_wire - seen, 0.0)
            seen = np.where(ok, on_wire, seen)
        np.add.at(z, (ix, recv), received)
    assert np.min(z[..., -1]) > 0
    return n*z[..., :-1]/z[..., -1:]


def tree_sum(phi, masks, edges, orders, repeats=5):
    b, n, _ = phi.shape
    transmitted = phi.copy()
    valid = np.ones((b, n), dtype=bool)
    cursor = np.zeros(len(edges), dtype=int)
    for count, e in enumerate(orders):
        send, recv = edges[e]
        first = cursor[e]
        cursor[e] += repeats
        ok = masks[:, first:first+repeats, e].any(axis=1) & valid[:, send]
        if count < n - 1:
            transmitted[:, recv] += np.where(ok[:, None], transmitted[:, send], 0)
            valid[:, recv] &= ok
        else:
            transmitted[:, recv] = transmitted[:, send]
            valid[:, recv] = ok
    return transmitted, valid


def upper_gamma_integer(x):
    return np.exp(-x) * sum(x**j / math.factorial(j) for j in range(SNAPSHOTS))


def detector_threshold():
    low, high = 0.0, 100.0
    for _ in range(70):
        middle = (low+high)/2
        if upper_gamma_integer(middle) > PFA:
            low = middle
        else:
            high = middle
    return (low+high)/2


THRESHOLD = detector_threshold()


def metrics(w, h):
    total = features(w, h).sum(1)
    f, price, rates, scnr = MODEL["utility"](total)
    g = gradient(w, h, np.broadcast_to(price[:, None, :], (*w.shape[:2], price.shape[-1])))
    projected = project(w-STEP*g)
    residual = np.linalg.norm(((w-projected)/STEP).reshape(len(w), -1), axis=1)
    pd = upper_gamma_integer(THRESHOLD/(1+ATTENUATION*scnr)).mean(1)
    return np.stack([f, residual, rates.sum(1), rates.min(1),
                     np.log10(scnr).mean(1)*10, pd], axis=1)


def smoothness_bound(h):
    norms = (abs(h)**2).sum(-1)
    powers = np.concatenate([norms[:, :, :K], norms], axis=-1)
    lipschitz = []
    marginal = []
    r_value = MODEL["FLOOR"]
    for k in range(K + Q):
        v = .2 if k < K else .1
        mu = MODEL["MU"] if k < K else 0
        weight = MODEL["WCOMM"] if k < K else MODEL["WSENS"]
        a = weight+mu*r_value
        lipschitz.append((3*a/math.log(2)+2*mu/math.log(2)**2)/v**2)
        marginal.append(a/(v*math.log(2)))
    pair_permutation = [*range(K), *range(K), *range(K,K+Q), *range(K,K+Q)]
    g_sq = 4*(powers**2).sum(1)
    return (g_sq*np.asarray(lipschitz)[pair_permutation] +
            2*powers.max(1)*np.asarray(marginal)[pair_permutation]).sum(1)


def solve(h, start, masks, edges, orders, method, repeats=5):
    w = start.copy()
    n = w.shape[1]
    shares = (1/(1+np.bincount(edges[:, 0], minlength=n)))[None,:,None]
    step = (1/smoothness_bound(h)[:,None,None,None]
            if method == "rs-grow-certified" else STEP)
    history = np.zeros((UPDATES+1, len(w), 6))
    error = np.zeros((UPDATES, len(w)))
    valid_fraction = np.ones_like(error)
    history[0] = metrics(w,h)
    attempts = [0]
    for t in range(UPDATES):
        phi = features(w,h)
        total = phi.sum(1)
        valid = np.ones(phi.shape[:2], dtype=bool)
        if method == "oracle":
            x = np.broadcast_to(total[:,None,:], phi.shape)
            cost = 0
        elif method == "tree":
            x, valid = tree_sum(phi, masks[:,t], edges, orders, repeats)
            cost = repeats*len(orders)
            valid_fraction[t] = valid.mean(1)
        else:
            rounds = (max(8, math.ceil(math.log(t+2)**2)) if method.startswith("rs-grow")
                      else 8 if method == "rs8" else 32)
            x = exchange(phi, masks[:,t,:rounds], edges, shares, method)
            cost = rounds*len(edges)
        norms = np.linalg.norm(x-total[:,None,:], axis=-1)
        error[t] = np.where(valid.all(1), norms.max(1)/np.linalg.norm(total,axis=1), np.nan)
        g = gradient(w,h,MODEL["utility"](x)[1])
        w = np.where(valid[...,None,None], project(w-step*g), w)
        history[t+1] = metrics(w,h)
        attempts.append(attempts[-1]+cost)
    return history, np.array(attempts), error, valid_fraction


def err_window(errors):
    result = []
    for x in errors[-20:].T:
        good = x[np.isfinite(x)]
        result.append(float(np.median(good)) if len(good) else "")
    return result


def summarize(rows, base):
    base_map = {(r["seed"], r["init"]): r for r in base}
    rng = np.random.default_rng(20261205)
    draws = rng.integers(len(SEEDS), size=(4000,len(SEEDS)))
    result = {}
    for key in ("objective","residual","pd","sum_rate","min_rate","scnr_db"):
        values = np.array([r[key] for r in rows]).reshape(len(SEEDS), N_INIT)
        delta = np.array([r[key]-base_map[r["seed"],r["init"]][key] for r in rows]).reshape(
            len(SEEDS),N_INIT)
        ci = np.quantile(np.median(delta[draws],axis=(1,2)),[.025,.975])
        qi = np.quantile(values,[.25,.5,.75])
        result[key] = {"median": qi[1], "q25": qi[0], "q75": qi[2],
                       "paired_median": np.median(delta), "ci95": ci.tolist()}
    result["median_err"] = float(np.median([r["error"] for r in rows if r["error"] != ""]))
    result["median_availability"] = float(np.median([r["availability"] for r in rows]))
    result["median_initialization_spread"] = float(np.median([
        abs(rows[j]["objective"]-rows[j+1]["objective"])
        for j in range(0,len(rows),2)]))
    return result


def validate():
    h,w = channels(6)
    orig = np.array([MODEL["record"](ww,hh) for hh,ww in zip(h,w)])
    np.testing.assert_allclose(metrics(w,h)[:,:5],orig,rtol=1e-12,atol=1e-12)
    edges = graph(6,"chords")
    masks,q,_ = loss_masks(edges,1.0,True)
    p = features(w,h)
    x,good = tree_sum(p,masks[:,0],edges,rooted_orders(6,edges))
    assert good.all()
    np.testing.assert_allclose(x,np.broadcast_to(p.sum(1)[:,None,:],p.shape),atol=1e-12)
    np.testing.assert_allclose(upper_gamma_integer(THRESHOLD),PFA,rtol=1e-12)
    assert np.all(q==PROBABILITIES)
    for kind in WIRE[:3]:
        wire = quantize(np.linspace(0,100,1001),kind)
        assert np.all(np.diff(wire)>=0)


def main():
    validate()
    result = {}
    raw = []
    netloss = []
    case_list = [(n,g,scale,True) for n in (6,12,24) for g in ("ring","chords")
                 for scale in (.55,1.0)] + [(6,"chords",1.0,False)]
    for n,g,scale,bound in case_list:
        name = f"{n}-{g}-{'mild' if scale<1 else 'severe'}-{'bounded' if bound else 'iid'}"
        h,w = channels(n)
        edges = graph(n,g)
        orders = rooted_orders(n,edges)
        masks,q,real = loss_masks(edges,scale,bound)
        methods = (*CORE,*WIRE) if name=="6-chords-severe-bounded" else CORE
        if not bound:
            methods = (*CORE, "rs-grow")
        is_main = name=="6-chords-severe-bounded"
        result[name] = {"edges":len(edges),"nominal_loss":float(q.mean()),
                        "realized_loss":float(real.mean()),"methods": {}}
        for index,(i,j) in enumerate(edges):
            netloss.append(dict(case=name,sender=i+1,receiver=j+1,nominal=q[index],
                                realized=real[:,index].mean()))
        for method in methods:
            run,attempts,err,availability = solve(h,w,masks,edges,orders,method)
            window=err_window(err)
            columns=("objective","residual","sum_rate","min_rate","scnr_db","pd")
            rows=[]
            for ind,(seed,init) in enumerate((s,i) for s in SEEDS for i in range(N_INIT)):
                rows.append(dict(case=name,method=method,seed=seed,init=init,
                                 attempts=int(attempts[-1]),
                                 error=window[ind],availability=availability[:,ind].mean(),
                                 **dict(zip(columns,run[-1,ind]))))
            if method == "oracle":
                base=rows
            for record,reference in zip(rows,base):
                assert (record["seed"],record["init"]) == (reference["seed"],reference["init"])
                for key in ("objective","residual","pd"):
                    record[f"paired_{key}_minus_oracle"] = record[key]-reference[key]
            score=summarize(rows,base)
            score["attempts"]=int(attempts[-1])
            if is_main:
                inds=np.arange(0,UPDATES+1,10)
                score["curve_attempts"]=attempts[inds].tolist()
                score["curve_median"]=np.median(run[inds],axis=1).tolist()
                score["median_paired_objective_change"] = float(np.median(run[-1,:,0]-run[0,:,0]))
                finite = np.isfinite(err)
                score["err_windows"]=[
                    float(np.median(err[a:b][finite[a:b]]))
                    for a,b in [(0,40),(120,160)]]
            result[name]["methods"][method]=score
            raw.extend(rows)
        print(name,flush=True)
    (HERE/"summary.json").write_text(json.dumps({
        "cases":result,"detector_threshold":THRESHOLD,
        "example_smoothness_bound_median":float(np.median(smoothness_bound(channels(6)[0]))),
    },indent=2))
    for filename, rows in (("runs.csv",raw),("realized-loss.csv",netloss)):
        with (HERE/filename).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    main()
