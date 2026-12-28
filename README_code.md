# Code and results for "Privacy-Preserving Federated Learning for Patient-Level Medical Image Set Classification"
All reported numbers come from a feature-level simulator (no patient data). Run: `python3 run_final.py Brain,Breast,Lung,Skin 0,1,2,3,4` (about 5 min per disease and seed on 2 cores), `python3 agg_final.py`, `python3 figs_final.py`.
- fed_lib.py, fed2.py: model, DP-FedSGD, secure-aggregation simulation, accountant, selection, baselines.
- final_*.jsonl, dev_*.jsonl: raw results (evaluation seeds 0-4; development cohort seed 900).
- real_data/extract_embeddings.py, real_data/run_real.py: loader and runner for real embeddings (BraTS-MGMT, CBIS-DDSM, LIDC-IDRI, ISIC 2020). NOT run on real data; only plumbing-tested on simulated bags. A public reference set with no study patients is required.
- figs/real_images/: slots for the four example input images (Fig. 4); replace with originals from TCIA/ISIC.
