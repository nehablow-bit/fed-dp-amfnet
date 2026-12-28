import sys, json, numpy as np
from scipy import stats
rows = [json.loads(l) for l in open(sys.argv[1])]
seeds = sorted({r["seed"] for r in rows})
ms = list(dict.fromkeys(r["method"] for r in rows))

def ci(a):
    a = np.array(a, float)
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else float("nan")
    return a.mean(), h

print("seeds:", len(seeds), "| train patients:", rows[0]["ntrain"], "| test patients:", rows[0]["ntest"])
print("%-22s %-18s %-18s %-18s %s" % ("method", "macro-F1", "AUC", "F1 + logit adj.", "total eps"))
for m in ms:
    R = [r for r in rows if r["method"] == m]
    g = lambda k: ci([r[k] for r in R if k in r]) if any(k in r for r in R) else None
    f = lambda t: "%.3f +- %.3f" % t if t else "-"
    print("%-22s %-18s %-18s %-18s %s" % (m, f(g("f1")), f(g("auc")), f(g("f1_adj")), ("%.2f" % R[0]["eps_total"]) if "eps_total" in R[0] else "-"))