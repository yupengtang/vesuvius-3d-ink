"""lift_eval.py VOLUME BOXES UMB OUT.json [--maxcrops N] [--overlap .5] VARIANT ...: fast AUC of crop-only lift settings on labelled
surface pixels (every 2nd pixel, crops with labels only, GPU sampling). VARIANT = name|key=val,... ; crops are read once and shared.
Extra keys handled here: overlap, margin. Prints per-box and pooled AUC at the surface (d0) and for the mean of -2..+2."""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, zarr
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
import ink3d_lift as L
from onmesh_lift import mesh_points
ap = argparse.ArgumentParser()
for k in ("volume", "boxes", "umb", "out"): ap.add_argument(k)
ap.add_argument("--reader", required=True); ap.add_argument("--m7", default=""); ap.add_argument("--only", default=""); ap.add_argument("--save", default=""); ap.add_argument("variants", nargs="+"); a = ap.parse_args()
vol = zarr.open_array(a.volume, mode="r", storage_options={"anon": True}); sh = vol.shape; dev = torch.device("cuda"); p = 256
cp = np.array(sorted((c["z"], c["x"], c["y"]) for c in json.load(open(a.umb))["control_points"]))
B = []
for i, l in enumerate(x for x in open(a.boxes) if x.strip()):
    if a.only and str(i) not in a.only.split(","): continue
    nm, seg, box = l.split()[:3]; r0, r1, c0, c1 = map(int, box.split(",")); P, n, ok = mesh_points(seg, [r0, r1, c0, c1])
    sup, ink = (np.asarray(zarr.open(f"{seg}/{nm}_{k}.zarr", mode="r")["0"][0, r0:r1, c0:c1]) > 0 for k in ("supervision_mask", "inklabels"))
    m = sup & ok; m[1::2] = False; m[:, 1::2] = False; B.append((f"{nm}_{i}", P[m][:, ::-1].copy(), n[m][:, ::-1].copy(), ink[m]))
cache, ex = {}, ThreadPoolExecutor(16)
def read(st):
    sl = [slice(max(v, 0), min(v + p, sh[i])) for i, v in enumerate(st)]; c = np.zeros((p,) * 3, np.uint8)
    if all(s.stop > s.start for s in sl): c[tuple(slice(s.start - v, s.stop - v) for s, v in zip(sl, st))] = vol[tuple(sl)]
    return c
def get(sts):
    new = [s for s in sts if s not in cache]
    for s, c in zip(new, ex.map(read, new)): cache[s] = c
def window(sig): g = torch.exp(-0.5 * ((torch.arange(p, device=dev) - (p - 1) / 2) / (p * sig)) ** 2); return (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3)
one = torch.ones((p,) * 3, device=dev)
res, objs, dflts = {}, {}, {}
OFL = np.array([-12, -10, -8, -6, -4, -2, -1, 0, 1, 2, 4, 6, 8, 10, 12]); OF = torch.as_tensor(OFL, device=dev).float(); C0 = 7
for v in a.variants:
    tag, _, o = v.partition("|"); kw = {k: json.loads(x) for k, x in (t.split("=") for t in o.split(",") if t)}; ov = kw.pop("overlap", 0.5); mg = kw.pop("margin", 0); win = window(kw.pop("sig", 0.125))
    ck = kw.pop("ck", 0)                                                 # index into --reader "a.pth;b.pth;a.pth,b.pth"
    if ck not in objs: objs[ck] = L.Lift(a.reader.split(";")[ck], m7=a.m7); dflts[ck] = dict(objs[ck].__dict__)
    obj, dflt = objs[ck], dflts[ck]
    obj.__dict__.update({k: dflt[k] for k in ("step", "tile", "grid", "batch", "smooth", "flip_w", "mirror", "rot180", "iters", "lam", "snap", "mix", "sharp", "sharp_win", "anch", "smax", "weigh", "cg", "fmad")}); obj.surf = dflt["surf"] if kw.pop("use_m7", 0) else None; obj.__dict__.update(kw)
    Y, S, secs, nc, r, PR, NN = [], [], 0.0, 0, {}, [], []
    for key, pts, nn, y in B:
        step = int(round(p * (1 - ov))); lo = np.floor(pts.min(0)).astype(int) - p // 2; cells = np.unique(((pts - lo) // step).astype(int), axis=0)
        R = range(-int(np.ceil(p / step)) + 1, 1)
        if ov >= 0.5: sts = sorted({tuple(int(t) for t in lo + (c + np.array([i, j, k])) * step) for c in cells for i in R for j in R for k in R})
        else:
            sts = set()                                                  # every crop of the grid that contains a labelled point
            for f in np.ndindex(2, 2, 2):
                q = np.unique((pts - lo) // step - np.array(f), axis=0).astype(int); o_ = (pts - lo) - 0
                for c in q: sts.add(tuple(int(t) for t in lo + c * step))
            sts = sorted(s for s in sts if ((pts >= np.array(s)) & (pts <= np.array(s) + p - 1)).all(1).any())
        get(sts); T = torch.as_tensor(pts, dtype=torch.float32, device=dev); N = torch.as_tensor(nn, dtype=torch.float32, device=dev)
        acc = torch.zeros((len(OF), len(pts)), device=dev); ws = torch.zeros_like(acc)
        for s in sts:
            c = cache[s]
            if (c > 0).mean() < 0.02: continue
            s0 = torch.tensor(s, device=dev).float(); k = ((T >= s0 - 13) & (T <= s0 + p + 12)).all(1).nonzero()[:, 0]
            if len(k) < 50: continue
            z = s[0] + p / 2; d = np.array([0, s[1] + p / 2 - np.interp(z, cp[:, 0], cp[:, 2]), s[2] + p / 2 - np.interp(z, cp[:, 0], cp[:, 1])])
            torch.cuda.synchronize(); t0 = time.time(); pr = obj.one(c, d / np.linalg.norm(d)); torch.cuda.synchronize(); secs += time.time() - t0; nc += 1
            rel = T[k][None] + OF[:, None, None] * N[k][None] - s0; ins = ((rel >= mg) & (rel <= p - 1 - mg)).all(-1); q = ((rel + 0.5) / (p / 2) - 1).flip(-1)[None, None]
            sm = F.grid_sample(torch.stack([pr, win, one if obj.valid is None else obj.valid])[None], q, mode="bilinear", align_corners=False)[0, :, 0]; w = sm[1] * ins; acc[:, k] += sm[0] * w; ws[:, k] += sm[2] * w
        f = acc / ws.clamp_min(1e-9); d0, mean = f[C0].cpu().numpy(), f[C0 - 2:C0 + 3].mean(0).cpu().numpy(); Y.append(y); S.append((d0, mean)); yt = torch.as_tensor(y, device=dev); PR.append(torch.stack([f[:, yt].sum(1), f[:, ~yt].sum(1)]).cpu().numpy()); NN.append((int(y.sum()), int((~y).sum())))
        r[key] = [round(float(roc_auc_score(y, t)), 4) for t in (d0, mean)]
        if a.save: np.savez_compressed(f"{a.save}_{tag}_{key}.npz", d0=d0, mean=mean, y=y)
    y = np.concatenate(Y); r["pooled"] = [round(float(roc_auc_score(y, np.concatenate([s[i] for s in S]))), 4) for i in (0, 1)]; r["ap"] = round(float(average_precision_score(y, np.concatenate([s[1] for s in S]))), 4)
    r["mean_box"] = round(float(np.mean([x[1] for k, x in r.items() if k not in ("pooled", "ap")])), 4); pr = np.sum(PR, 0) / np.array(NN).sum(0)[:, None]; near = np.abs(OFL) <= 2; far = np.abs(OFL) >= 8
    r["profile_ink"] = [round(float(v), 3) for v in pr[0]]; r["profile_bg"] = [round(float(v), 3) for v in pr[1]]; r["offsets"] = [int(v) for v in OFL]; r["loc"] = round(float(pr[0][near].mean() / max(pr[0][far].mean(), 1e-6)), 2); r["contrast_far"] = round(float(pr[0][far].mean() / max(pr[1][far].mean(), 1e-6)), 2); r["crops"] = nc; r["s_per_crop"] = round(secs / max(nc, 1), 2); res[tag] = r
    print(f"{tag:14s} pooled {r['pooled']} AP {r['ap']} meanbox {r['mean_box']} loc {r['loc']} far ink/bg {r['contrast_far']} {r['s_per_crop']} s/crop {nc} crops |", {k: x[1] for k, x in r.items() if k.startswith("p")and k[1].isdigit()}, "ink profile", r["profile_ink"], flush=True); json.dump(res, open(a.out, "w"), indent=1)
