"""Six-AP running-sum reference simulation for Table 1."""
import csv
import json
from pathlib import Path
import numpy as np

N, K, Q, M, T, RMAX = 6, 3, 2, 4, 400, 32
WCOMM, WSENS, MU, FLOOR, STEP = 1/K, 0.6/Q, 2/K, 1.8, 0.035
SEND = np.array([0,1,2,3,4,5,0,2,4])
RECV = np.array([1,2,3,4,5,0,2,4,0])
LOSS = np.array([.15,.70,.25,.60,.35,.55,.65,.20,.75])
SHARE = 1/(1+np.bincount(SEND))

def cn(rng, shape):
    return (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2)

def features(W, H):
    response = np.einsum('nfm,nmj->nfj', H.conj(), W)
    power = abs(response)**2
    desired = np.diagonal(power[:, :K, :K], axis1=1, axis2=2)
    return np.concatenate([desired, power[:, :K].sum(-1)-desired,
                           power[:, K:].sum(-1)], axis=1)

def utility(x):
    ds, di, st, cl = np.split(x, [K, 2*K, 2*K+Q], axis=-1)
    rate = np.log2(1+ds/(.2+di))
    sens = np.log2(1+st/(.1+cl))
    gap = np.maximum(0, FLOOR-rate)
    f = -WCOMM*rate.sum(-1)-WSENS*sens.sum(-1)+MU*(gap**2).sum(-1)/2
    wr = (WCOMM+MU*gap)/np.log(2)
    ws = WSENS/np.log(2)
    gp = np.concatenate([-wr/(.2+di+ds), wr*ds/((.2+di)*(.2+di+ds)),
                         -ws/(.1+cl+st), ws*st/((.1+cl)*(.1+cl+st))], axis=-1)
    return f, gp, rate, st/(.1+cl)

def grad(W, H, price):
    ds, di, st, cl = np.split(price, [K, 2*K, 2*K+Q], axis=-1)
    co = np.broadcast_to(np.concatenate([di,st,cl],axis=-1)[...,None],
                         (N,K+2*Q,K+1)).copy()
    co[:,np.arange(K),np.arange(K)] = ds
    response = np.einsum('nfm,nmj->nfj', H.conj(), W)
    return 2*np.einsum('nfm,nfj->nmj', H, co*response)

def proj(W):
    return W/np.maximum(1,np.linalg.norm(W,axis=(1,2),keepdims=True))

def exchange(phi, masks, buffered, audit=False):
    z = np.column_stack((phi, np.ones(N)))
    sent = np.zeros((len(SEND),z.shape[1]))
    seen = sent.copy()
    for ok in masks:
        shares = z*SHARE[:,None]
        outgoing = shares[SEND]
        if buffered:
            sent += outgoing
            add = sent[ok]-seen[ok]
            seen[ok] = sent[ok]
        else:
            add = outgoing[ok]
        z = shares.copy()
        np.add.at(z, RECV[ok], add)
        if buffered:
            if audit: np.testing.assert_allclose(z.sum(0)+(sent-seen).sum(0),
                                       np.r_[phi.sum(0),N], atol=2e-10)
    return N*z[:,:-1]/z[:,-1:]

def masks_for(seed):
    rng = np.random.default_rng(seed)
    draws = rng.random((T,RMAX,len(SEND)))
    streak = np.zeros(len(SEND),int)
    masks = np.empty(draws.shape,bool)
    for t in range(T):
        for r in range(RMAX):
            ok = (draws[t,r] >= LOSS) | (streak==4)
            masks[t,r] = ok
            streak = np.where(ok,0,streak+1)
    return masks

def record(W,H):
    ph = features(W,H)
    totals = ph.sum(0)
    f,g,r,s = utility(totals)
    direction = grad(W,H,np.broadcast_to(g,(N,len(g))))
    residual = np.linalg.norm((W-proj(W-STEP*direction))/STEP)
    return f,residual,r.sum(),r.min(),10*np.log10(s).mean()

def channel_model(seed, rng=None):
    if rng is None:
        rng = np.random.default_rng(seed)
    H = cn(rng,(N,K,M))*np.sqrt(10**rng.uniform(-1.0,0,(N,K,1)))
    A = cn(rng,(N,Q,M))*np.sqrt(10**rng.uniform(-.6,.2,(N,Q,1)))
    C = cn(rng,(N,Q,M))*np.sqrt(10**rng.uniform(-1.3,-.4,(N,Q,1)))
    H = np.concatenate([H,A,C],axis=1)
    W0 = proj(cn(rng,(N,M,K+1)))*.7
    return H, W0


def run(seed):
    rng = np.random.default_rng(seed)
    H, W0 = channel_model(seed, rng)
    if seed == 1000:
        diff = cn(rng,(N,M,K+1))
        g = utility(features(W0,H).sum(0))[1]
        grad_exact = grad(W0,H,np.broadcast_to(g,(N,len(g))))
        h = 1e-6
        fd = (record(W0+h*diff,H)[0]-record(W0-h*diff,H)[0])/(2*h)
        np.testing.assert_allclose(np.vdot(grad_exact,diff).real,fd,rtol=1e-6)
    masks = masks_for(seed+10000)
    result = {}
    for method, rounds, buffered in [('oracle',0,False),('rs8',8,True),('rs32',32,True),
                                      ('raw8',8,False),('raw32',32,False)]:
        W = W0.copy()
        history = [record(W,H)]
        errors = []
        for t in range(T):
            phi = features(W,H)
            total = phi.sum(0)
            if rounds:
                estimate = exchange(phi,masks[t,:rounds],buffered,seed == 1000 and t < 2)
                errors.append(np.max(np.linalg.norm(estimate-total,axis=-1))/np.linalg.norm(total))
            else:
                estimate = np.broadcast_to(total,phi.shape)
            W = proj(W-STEP*grad(W,H,utility(estimate)[1]))
            history.append(record(W,H))
            assert np.max(np.linalg.norm(W,axis=(1,2))) < 1+2e-14
        result[method] = (history,errors)
    return result

if __name__ == '__main__':
    runs = [run(seed) for seed in range(1000,1024)]
    with Path(__file__).with_name('baseline-runs.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'method', 'F', 'residual', 'sum_rate', 'min_rate',
                         'scnr_db', 'last_40_error_median'])
        for seed, methods in enumerate(runs, 1000):
            for method, (history, errors) in methods.items():
                writer.writerow([seed, method, *history[-1], np.median(errors[-40:]) if errors else ''])
    results = {}
    for method in runs[0]:
        h = np.array([r[method][0] for r in runs])
        e = np.array([r[method][1] for r in runs])
        results[method] = {
            'mean_final': h[:,-1].mean(0).tolist(),
            'median_final': np.median(h[:,-1],axis=0).tolist(),
            'error_last40_median': float(np.median(e[:,-40:])) if e.size else 0,
            'curves': np.median(h,axis=0)[::20].tolist(),
            'counts': (h[:,-1,3]>=FLOOR).sum().item(),
        }
    np.set_printoptions(precision=5)
    print('f, residual, sumrate, minrate, sensing dB')
    for k,v in results.items():
        print(k,v['median_final'],v['error_last40_median'],v['counts'])
    Path(__file__).with_name('baseline.json').write_text(json.dumps(results))
