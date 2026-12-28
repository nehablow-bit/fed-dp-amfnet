import sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
np.seterr(all="ignore")
sys.path.insert(0, ".")
from fed2 import *
from mil_numpy import flat_instances, make_input

def main(path, public, seed=0):
    Z = np.load(path); P = np.load(public)
    tr_i = np.where(Z["split"] == 0)[0]; te_i = np.where(Z["split"] == 1)[0]; C = int(Z["y"].max() + 1)
    bag = lambda idx: dict(X=Z["X"][idx], M=Z["M"][idx], mod=Z["mod"][idx], y=Z["y"][idx])
    tr, te = bag(tr_i), bag(te_i); sites = Z["site"][tr_i]
    parts = [np.where(sites == s)[0] for s in np.unique(sites)]
    print("train patients", len(tr_i), "test patients", len(te_i), "sites", [len(p) for p in parts], "classes", C, flush=True)
    sel, _ = federated_selection2(tr, parts, 0.0, seed, B_total=2 * len(parts))
    print("features selected:", len(sel), flush=True)
    Xp, _, _ = flat_instances(dict(X=P["X"], M=P["M"], y=P["y"]))
    mu, sd = Xp[:, sel].mean(0), Xp[:, sel].std(0) + 1e-6
    f = lambda b: (make_input(b, sel, mu, sd, True), b["M"], b["y"])
    trd, ted = f(tr), f(te)
    res = {}
    res["Central"] = score(central_net(trd, C, seed), ted, C)
    res["Local (mean of sites)"] = run_local(trd, parts, ted, C, seed)
    res["FedAvg"] = run_fedavg(trd, parts, ted, C, seed)
    q = 0.1
    r = run_dpfed2(trd, parts, ted, C, seed, 8.0, steps=200, q=q, secure=True, expB=q * len(tr_i))
    res["DP-FedSGD eps=8"] = {k: r[k] for k in ("acc", "f1", "auc", "sigma", "eps_real")}
    for k, v in res.items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a in ("acc", "f1", "auc", "sigma", "eps_real")}, flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)