import sys, json, math, warnings
warnings.filterwarnings("ignore")
import numpy as np
np.seterr(all="ignore")
sys.path.insert(0, ".")
from fed2 import *
from mil_numpy import flat_instances, make_input

path, public, outp = sys.argv[1], sys.argv[2], sys.argv[3]
K = int(sys.argv[4]) if len(sys.argv) > 4 else 5
seeds = [int(s) for s in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0, 1, 2, 3, 4]
Z = np.load(path); P = np.load(public); y_all = Z["y"]; C = int(y_all.max() + 1); N = len(y_all)
Xp, _, _ = flat_instances(dict(X=P["X"], M=P["M"], y=P["y"]))
DELTA = 1e-5; SIGP = sigma_gauss(0.5, DELTA, 1.0); out = open(outp, "a")

def log(**kw):
    out.write(json.dumps(kw, default=float) + "\n"); out.flush()

for seed in seeds:
    rng = np.random.default_rng(seed)
    te_i = np.concatenate([rng.permutation(np.where(y_all == c)[0])[: int(0.25 * (y_all == c).sum())] for c in range(C)])
    tr_i = np.setdiff1d(np.arange(N), te_i); y = y_all[tr_i]
    site = np.zeros(len(tr_i), int)
    for c in range(C):
        idx = np.where(y == c)[0]
        site[idx] = rng.choice(K, len(idx), p=rng.dirichlet(5.0 * np.ones(K)))
    parts = [np.where(site == s)[0] for s in range(K)]
    parts = [p for p in parts if len(p) > 0]
    bag = lambda idx: dict(X=Z["X"][idx], M=Z["M"][idx], mod=Z["mod"][idx], y=Z["y"][idx])
    tr, te = bag(tr_i), bag(te_i)
    sel, _ = federated_selection2(tr, parts, 0.0, seed, B_total=max(2 * len(parts), 12))
    mu, sd = Xp[:, sel].mean(0), Xp[:, sel].std(0) + 1e-6
    f = lambda b: (make_input(b, sel, mu, sd, True), b["M"], b["y"])
    trd, ted = f(tr), f(te)
    base = dict(seed=seed, K=len(parts), ntrain=len(tr_i), ntest=len(te_i), sizes=[len(p) for p in parts])
    log(**base, method="Central", **score(central_net(trd, C, seed), ted, C))
    log(**base, method="Local only", **run_local(trd, parts, ted, C, seed))
    log(**base, method="FedAvg", **run_fedavg(trd, parts, ted, C, seed))
    log(**base, method="FedProx", **run_fedprox(trd, parts, ted, C, seed))
    q = min(0.1, 256.0 / len(tr_i)); steps = int(3 / q)
    nh = private_prior_g(y, parts, C, SIGP, np.random.default_rng(seed + 31))
    for eps in (8.0, 2.0):
        r = run_dpfed2(trd, parts, ted, C, seed, eps, steps=steps, q=q, secure=True, ret_net=True, expB=q * len(tr_i))
        net = r.pop("_net")
        r["f1_adj"] = adjusted_f1(net, ted, C, nh, 1.0)
        r["eps_total"] = joint_eps(q, r["sigma"], steps, DELTA, 0.0, SIGP)
        log(**base, method="DP-FedSGD eps=%g" % eps, **{k: v for k, v in r.items() if k != "skipped"})
    print("seed", seed, "done", flush=True)