"""lab846.py POINTS_DIR WINDOWS_DIR UMB.json OUT.json READER [READER ...]: test of the lift on ink labels of PHerc0846A, a scroll that was not used for any setting.
Plan, fixed on 23 December 2026 before any result was seen:
  - labels and meshes: HercUeNet (MIT). Points: the 28 tiles (7 sheets, 4 tiles each) that ToukoUrsin/ink3d chose with bench/clean/build_846a.py, unchanged.
  - method: the released settings of the lift, the umbilicus file from umb_from_ct.py. Nothing is changed for this scroll, and the script is run once.
  - reference: the same reader on the traced mesh, as in ablations/mesh_reader.py (tiles of 256 every 128); tiles of 384, as in the maps of the open data, are given as well.
  - scores: AUC per sheet and the mean of the sheets, at the surface and as the maximum over -4 to +4 voxels; share of blank papyrus called ink when 80 % of the ink is found.
READER = name=path of the checkpoint."""
import glob, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, zarr
import torch.nn.functional as F
import ink3d_lift as L
from surface_benchmark_0841 import auc
PD, WD, UMB, OUT = sys.argv[1:5]; p, dev, OFF = 256, "cuda", list(range(-4, 5))
KW = {"flip_w": True, "mirror": False, "rot180": True, "step": 4, "tile": 256, "anch": 0.03, "weigh": True, "smax": 96, "cg": 30, "fmad": True}      # as stored in the released volumes
vol = zarr.open_array("s3://vesuvius-challenge-open-data/PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr/0", mode="r", storage_options={"anon": True}); sh = vol.shape
cp = np.array(sorted((c["z"], c["x"], c["y"]) for c in json.load(open(UMB))["control_points"]))
g1 = lambda n, s: torch.exp(-0.5 * ((torch.arange(n, device=dev) - (n - 1) / 2) / (n * s)) ** 2)
g = g1(p, 0.1875); win = (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3); one = torch.ones((p,) * 3, device=dev); OT = torch.tensor(OFF, device=dev).float()
def read(st):
    sl = [slice(max(v, 0), min(v + p, sh[i])) for i, v in enumerate(st)]; c = np.zeros((p,) * 3, np.uint8); c[tuple(slice(s.start - v, s.stop - v) for s, v in zip(sl, st))] = vol[tuple(sl)]; return c
B = [(os.path.basename(f)[:-4], dict(np.load(f))) for f in sorted(glob.glob(PD + "/PHerc0846A_*.npz"))]; assert len(B) == 7, len(B)
job = [sorted({tuple(int(t) for t in (q - np.array(f)) * 128) for q in np.unique(np.floor(b["zyx"] / 128).astype(int), axis=0) for f in np.ndindex(2, 2, 2)}) for _, b in B]
allc = [s for s in sorted(set(sum(job, []))) if min(s) >= 0]; t0 = time.time(); ex = ThreadPoolExecutor(16); crops = dict(zip(allc, ex.map(read, allc))); print(len(allc), "crops", f"{time.time() - t0:.0f} s", flush=True)
def stats(f, y, t):
    """f (9, n) or (1, n)"""
    ok = np.isfinite(f).all(0); f, y, t = f[:, ok], y[ok], t[ok]; c = f[len(f) // 2]; th = np.quantile(c[y], 0.2); r = dict(points=int(len(y)), at_surface=round(auc(c[y], c[~y]), 4), blank_called_ink_at_80=round(float((c[~y] >= th).mean()), 4), tiles=[round(auc(c[(t == k) & y], c[(t == k) & ~y]), 3) for k in np.unique(t)])
    if len(f) > 1: r["maximum"] = round(auc(f.max(0)[y], f.max(0)[~y]), 4)
    return r
def mean(r): return {k: round(float(np.mean([v[k] for v in r.values()])), 4) for k in ("at_surface", "maximum", "blank_called_ink_at_80") if all(k in v for v in r.values())}
def on_mesh(net, b, w, T, ST):
    out = np.full(len(b["ink"]), np.nan, np.float32); gt = g1(T, 0.1875); wt = (gt[:, None] * gt[None]).clamp_min(1e-3); ks = np.arange(17) - 8
    for k in range(len(w["P"])):
        P, N, ok = w["P"][k], w["N"][k], w["ok"][k]; lo = np.maximum(np.floor(P[ok].min(0)).astype(int) - 12, 0); hi = np.minimum(np.ceil(P[ok].max(0)).astype(int) + 13, sh); c = torch.from_numpy(np.asarray(vol[tuple(slice(a, e) for a, e in zip(lo, hi))])).to(dev).float()[None, None]
        q = torch.from_numpy((P[None] + ks[:, None, None, None] * N[None] - lo).astype(np.float32)).to(dev); s = torch.tensor(hi - lo, device=dev).float(); V = F.grid_sample(c, ((q + 0.5) / (s / 2) - 1).flip(-1)[None], mode="bilinear", align_corners=False)[0, 0] * torch.from_numpy(ok).to(dev)
        acc = torch.zeros(V.shape[1:], device=dev); ws = torch.zeros_like(acc)
        for i in range(0, V.shape[1] - T + 1, ST):
            for j in range(0, V.shape[2] - T + 1, ST):
                x = V[None, :, i:i + T, j:j + T]; y = L.fast_mad(x, x > 0)[:, None]; pr = 0
                for f in ((), (3, 4)):
                    o = net(torch.flip(y, f) if f else y); o = o["ink"] if isinstance(o, dict) else o; o = o[0] if isinstance(o, (list, tuple)) else o; o = torch.sigmoid(o.float()).reshape(T, T); pr = pr + (torch.flip(o, (0, 1)) if f else o) / 2
                acc[i:i + T, j:j + T] += pr * wt; ws[i:i + T, j:j + T] += wt
        m = b["tile"] == k; r, cc = (b["grid_yx"][m] - w["win0"][k]).T; out[m] = (acc / ws.clamp_min(1e-9)).cpu().numpy()[r, cc]
    return out[None]
res = {}
with torch.inference_mode():
    for spec in sys.argv[5:]:
        tag, path = spec.split("=", 1); obj = L.Lift(path, m7="", **KW); r = {}
        for (nm, b), sts in zip(B, job):
            P, N = (torch.as_tensor(b[k], dtype=torch.float32, device=dev) for k in ("zyx", "n")); acc = torch.zeros((9, len(P)), device=dev); ws = torch.zeros_like(acc)
            for s in sts:
                if s not in crops or (crops[s] > 0).mean() < 0.05: continue
                z = s[0] + p / 2; d = np.array([0, s[1] + p / 2 - np.interp(z, cp[:, 0], cp[:, 2]), s[2] + p / 2 - np.interp(z, cp[:, 0], cp[:, 1])]); v = obj.one(crops[s], d / np.linalg.norm(d)); rel = P[None] + OT[:, None, None] * N[None] - torch.tensor(s, device=dev).float()
                ins = ((rel >= 0) & (rel <= p - 1)).all(-1); q = ((rel + 0.5) / (p / 2) - 1).flip(-1)[None, None]; sm = F.grid_sample(torch.stack([v, win, one if obj.valid is None else obj.valid])[None], q, mode="bilinear", align_corners=False)[0, :, 0]; w = sm[1] * ins; acc += sm[0] * w; ws += sm[2] * w
            f = acc / ws.clamp_min(1e-9); f[ws <= 1e-6] = float("nan"); r[nm] = stats(f.cpu().numpy(), b["ink"], b["tile"]); print(tag, "lift", nm, r[nm], flush=True)
        res[f"lift, {tag}"] = dict(mean=mean(r), sheets=r); print("MEAN lift", tag, res[f"lift, {tag}"]["mean"], flush=True)
        for T, ST in ((256, 128), (384, 384)):
            r = {nm: stats(on_mesh(obj.net, b, np.load(f"{WD}/{nm}.npz"), T, ST), b["ink"], b["tile"]) for nm, b in B}; k = f"reader on the mesh, {tag}, tiles of {T}"; res[k] = dict(mean=mean(r), sheets=r); print("MEAN", k, res[k]["mean"], [v["at_surface"] for v in r.values()], flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
print("LAB846DONE")
