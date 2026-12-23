"""strip_agreement.py STRIP.npy GTDIR OUT.json: agreement of the strip with the public letter boxes (complete letters), with mirrored and shifted controls."""
import json, sys
import numpy as np, tifffile, zarr
from scipy.stats import rankdata
S = np.load(sys.argv[1], mmap_mode="r"); g = sys.argv[2]; pre = "PHerc0841_z8500-15000"; op = lambda k: zarr.open_array(tifffile.imread(f"{g}/{pre}_{k}.tif", aszarr=True), mode="r"); ink, sup = op("complete_inklabels"), op("complete_supervision"); bx = [b for b in json.load(open(f"{g}/boxes.json"))["boxes"] if b["cls"] == "char"]
def auc(v, y): r = rankdata(v); a = y.sum(); return float((r[y].sum() - a * (a + 1) / 2) / (a * (~y).sum()))
R = []; V, L = [], []
for b in bx:
    x0, y0, x1, y1 = b["strip_box"]; x0 -= x0 % 2; y0 -= y0 % 2; y = np.asarray(ink[y0:y1, x0:x1])[::2, ::2] > 0; m = np.asarray(sup[y0:y1, x0:x1])[::2, ::2] > 0; h, w = y.shape; a, c = y0 // 2, x0 // 2; v = np.asarray(S[a:a + h, c:c + w]).astype(float); ok = m & (v > 0)
    if y[ok].sum() < 50 or (~y[ok]).sum() < 50: R.append(dict(id=b["id"], winding=b["winding"], auc=None)); continue
    f = v[:, ::-1]; k = m & (f > 0); sh = np.asarray(S[a:a + h, max(c - w, 0):max(c - w, 0) + w]).astype(float); q = m & (sh > 0) if sh.shape == m.shape else np.zeros_like(m)
    R.append(dict(id=b["id"], winding=b["winding"], auc=round(auc(v[ok], y[ok]), 4), mirrored=round(auc(f[k], y[k]), 4), shifted=round(auc(sh[q], y[q]), 4) if y[q].any() and (~y[q]).any() else None)); V.append(v[ok]); L.append(y[ok])
A = np.array([r["auc"] for r in R if r["auc"]]); md = lambda k: round(float(np.median([r[k] for r in R if r.get(k)])), 4)
o = dict(boxes=len(R), scored=len(A), median=md("auc"), p10=round(float(np.percentile(A, 10)), 4), min=float(A.min()), max=float(A.max()), pooled=round(auc(np.concatenate(V), np.concatenate(L)), 4), mirrored_median=md("mirrored"), shifted_median=md("shifted"), boxes_detail=R); json.dump(o, open(sys.argv[3], "w"), indent=1); print({k: x for k, x in o.items() if k != "boxes_detail"})
