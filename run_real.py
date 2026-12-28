"""Run the federated, patient-level DP pipeline on an embeddings .npz produced by extract_embeddings.py (or any file with the same fields).
Usage: python3 real_data/run_real.py embeddings.npz [seed]       (run from the folder that contains fed2.py)
Institutions are the real sites in `site`; the public reference set for standardisation must be passed separately as a second npz
(--public public.npz) that contains NO patient of the study, otherwise the privacy claim of Theorem 3 does not hold."""
import sys, json, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from fed2 import *
from mil_numpy import flat_instances, make_input
def run(path, public, seed=0, eps_train=8.0, eps_sel=10.0, eps_pr=0.5, delta=1e-5):
    Z = np.load(path); pub = np.load(public); N_MODS = int(max(Z["mod"].max(), pub["mod"].max()) + 1)
    tr_i = np.where(Z["split"] == 0)[0]; te_i = np.where(Z["split"] == 1)[0]; C = int(Z["y"].max() + 1)
    bag = lambda idx: dict(X=Z["X"][idx], M=Z["M"][idx], mod=Z["mod"][idx], y=Z["y"][idx])
    tr, te = bag(tr_i), bag(te_i); sites = Z["site"][tr_i]; parts = [np.where(sites == s)[0] for s in np.unique(sites)]
    sg_sel = sigma_gauss(eps_sel, delta, DELTA_K) if eps_sel else 0.0; sg_pr = sigma_gauss(eps_pr, delta, 1.0)
    sel, _ = federated_selection2(tr, parts, sg_sel, seed)
    Xp, _, _ = flat_instances(dict(X=pub["X"], M=pub["M"], y=pub["y"])); mu, sd = Xp[:, sel].mean(0), Xp[:, sel].std(0) + 1e-6
    f = lambda b: (make_input(b, sel, mu, sd, True), b["M"], b["y"]); trd, ted = f(tr), f(te)
    nh = private_prior_g(tr["y"], parts, C, sg_pr, np.random.default_rng(seed + 31))
    r = run_dpfed2(trd, parts, ted, C, seed, eps_train, secure=True, ret_net=True); net = r.pop("_net"); r["f1_adj"] = adjusted_f1(net, ted, C, nh, 1.0)
    r["eps_total"] = joint_eps(0.03, r["sigma"], 300, delta, sg_sel, sg_pr); return r
if __name__ == "__main__":
    a = sys.argv; print(json.dumps(run(a[1], a[a.index("--public") + 1], int(a[2]) if len(a) > 2 and a[2].isdigit() else 0), default=float, indent=1))
