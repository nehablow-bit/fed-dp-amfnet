"""Extract patient-level bags of frozen-CNN embeddings from images YOU have downloaded (BraTS-MGMT, CBIS-DDSM, LIDC-IDRI, ISIC 2020).
Input : a manifest CSV with columns  patient_id,image_path,label,site,modality,split   (split in {train,test}; site = institution/client id)
Output: an .npz with X (N,NMAX,D) float32, M (N,NMAX), mod (N,NMAX) int, y (N,), site (N,), split (N,)
Notes : (1) split by PATIENT, never by image. (2) For BraTS-MGMT use the sequences (T1, T1ce, T2, FLAIR) as modalities, 2-D slices as images;
        LIDC-IDRI: slices around each nodule; CBIS-DDSM: CC/MLO views; ISIC 2020: all images with the same patient_id (field patient_id).
        (3) Respect each dataset's licence/data-use agreement. (4) Not run on real data by the authors of this code at the time of writing.
Requires torch + torchvision + pillow (not available in the sandbox where the paper's experiments were run)."""
import sys, csv, collections, numpy as np
import torch, torchvision
from PIL import Image
NMAX = 24
def main(manifest, out, device="cpu"):
    net = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2); net.fc = torch.nn.Identity(); net.eval().to(device)
    tf = torchvision.models.ResNet50_Weights.IMAGENET1K_V2.transforms()
    P = collections.OrderedDict()
    for r in csv.DictReader(open(manifest)): P.setdefault(r["patient_id"], []).append(r)
    N = len(P); X = np.zeros((N, NMAX, 2048), np.float32); M = np.zeros((N, NMAX), np.float32); mod = np.zeros((N, NMAX), int)
    y = np.zeros(N, int); site = np.zeros(N, int); split = np.zeros(N, int); mods = {}
    for i, (pid, rs) in enumerate(P.items()):
        rs = rs[:NMAX]; y[i] = int(rs[0]["label"]); site[i] = int(rs[0]["site"]); split[i] = 1 if rs[0]["split"] == "test" else 0
        with torch.no_grad():
            for j, r in enumerate(rs):
                img = Image.open(r["image_path"]).convert("RGB"); X[i, j] = net(tf(img)[None].to(device)).cpu().numpy()[0]; M[i, j] = 1
                mod[i, j] = mods.setdefault(r.get("modality", "0"), len(mods))
    np.savez_compressed(out, X=X, M=M, mod=mod, y=y, site=site, split=split); print("patients", N, "modalities", mods)
if __name__ == "__main__": main(*sys.argv[1:3])
