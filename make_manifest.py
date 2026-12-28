import sys, numpy as np, pandas as pd
df = pd.read_csv(sys.argv[1])
K = int(sys.argv[4]) if len(sys.argv) > 4 else 2
rng = np.random.default_rng(0)
pat = df.groupby("patient_id").label.first().reset_index().sample(frac=1, random_state=0).reset_index(drop=True)
pub_n = min(30, len(pat) // 6)
public = pat.iloc[:pub_n]
rest = pat.iloc[pub_n:].reset_index(drop=True)
test_n = len(rest) // 4
rest["split"] = ["test"] * test_n + ["train"] * (len(rest) - test_n)
rest["site"] = 0
for c in rest.label.unique():
    idx = np.where((rest.label == c) & (rest.split == "train"))[0]
    p = rng.dirichlet(5.0 * np.ones(K))
    rest.loc[idx, "site"] = rng.choice(K, len(idx), p=p)
df.merge(rest[["patient_id", "split", "site"]], on="patient_id").to_csv(sys.argv[2], index=False)
df[df.patient_id.isin(public.patient_id)].assign(split="train", site=0).to_csv(sys.argv[3], index=False)
print("public", len(public), "| train", (rest.split == "train").sum(), "| test", test_n,
      "| patients per site:", rest[rest.split == "train"].site.value_counts().sort_index().tolist())