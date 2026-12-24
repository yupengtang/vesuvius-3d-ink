"""letters500.py POINTS_DIR SCROLL VOLUME UMB.json OUT.json READER.pth: the lift on complete letters of GreenTomato5/herculaneum-strips.
Plan, fixed on 24 December 2026 (UTC) before any score was computed; the letters are chosen by prep500.py.
  - scrolls: PHerc0139, PHerc0814 and PHerc1451. None of them was used for a setting of the lift. The reader argus-v3 was trained with other labels of PHerc0139 and PHerc0814, so the question is
    how much of the reader is kept when it is run without a mesh, not how the reader does on a new scroll. PHerc1451 is in no training list of argus-v3.
  - method: the released settings and the umbilicus from umb_from_ct.py. Nothing is changed per scroll. The script is run once per scroll and the result is published whatever it is.
  - reference: the same reader on the surface of the label set, tiles of 256 every 128. The side of the surface is not stated, so the layers are read in both orders, plain and mirrored, and the best of the four counts.
  - scores: AUC of all pixels of a scroll, and the mean of the AUC of the letters, at the surface; the maximum over -4 to +4 voxels is also given. 95 % interval of the difference: 2,000 resamplings of the letters."""
import glob, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, zarr
import torch.nn.functional as F
import ink3d_lift as L
from surface_benchmark_0841 import auc
PD, S, VOL, UMB, OUT, READER = sys.argv[1:7]; p, dev = 256, "cuda"
KW = {"flip_w": True, "mirror": False, "rot180": True, "step": 4, "tile": 256, "anch": 0.03, "weigh": True, "smax": 96, "cg": 30, "fmad": True}      # as stored in the released volumes
vol = zarr.open_array(VOL, mode="r", storage_options={"anon": True}); sh = vol.shape
cp = np.array(sorted((c["z"], c["x"], c["y"]) for c in json.load(open(UMB))["control_points"]))
g1 = lambda n, s: torch.exp(-0.5 * ((torch.arange(n, device=dev) - (n - 1) / 2) / (n * s)) ** 2)
g = g1(p, 0.1875); win = (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3); one = torch.ones((p,) * 3, device=dev); OT = torch.arange(-4., 5., device=dev)
def box(lo, hi):
    c = np.zeros([b - a for a, b in zip(lo, hi)], np.uint8); s = [slice(max(a, 0), max(min(b, n), 0)) for a, b, n in zip(lo, hi, sh)]
    if all(v.stop > v.start for v in s): c[tuple(slice(v.start - a, v.stop - a) for v, a in zip(s, lo))] = vol[tuple(s)]
    return c
B = [dict(np.load(f, allow_pickle=True)) for f in sorted(glob.glob(f"{PD}/{S}_*.npz"))]; T0 = time.time(); obj = L.Lift(READER, m7="", **KW)
def surface(b):
    """position, normal and mask of every pixel of the window, from the node grid"""
    P = torch.from_numpy(b["P"]).to(dev).permute(2, 0, 1)[None]; c = torch.from_numpy(b["cell"]).to(dev); H, W = (4 * v for v in c.shape)
    q = F.interpolate(P, size=(H + 1, W + 1), mode="bilinear", align_corners=True)[0, :, :H, :W].permute(1, 2, 0); ok = c.repeat_interleave(4, 0).repeat_interleave(4, 1)
    s = lambda a, d: a.roll(-8, d) - a.roll(8, d); n = torch.linalg.cross(s(q, 0), s(q, 1)); er = -F.max_pool2d(-ok.float()[None, None], 25, 1, 12)[0, 0]; n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-6) * er[..., None]
    k = torch.ones(1, 1, 33, 33, device=dev); n = F.conv2d(n.permute(2, 0, 1)[:, None], k, padding=16)[:, 0].permute(1, 2, 0); m = n.norm(dim=-1); return q, n / m.clamp_min(1e-6)[..., None], ok & (m > 1e-3)
def on_mesh(b, q, n, ok):
    lo = (q[ok].amin(0).floor().long() - 12).tolist(); hi = (q[ok].amax(0).ceil().long() + 13).tolist(); c = torch.from_numpy(box(lo, hi)).to(dev).float()[None, None]; H, W = ok.shape; T = 256; gt = g1(T, 0.1875); wt = (gt[:, None] * gt[None]).clamp_min(1e-3); out = []
    size = torch.tensor([b_ - a for a, b_ in zip(lo, hi)], device=dev).float(); base = q - torch.tensor(lo, device=dev).float()
    for sign, mir in ((1, 0), (-1, 1), (1, 1), (-1, 0)):
        V = torch.stack([F.grid_sample(c, (((base + k * sign * n) + 0.5) / (size / 2) - 1).flip(-1)[None, None], mode="bilinear", align_corners=False)[0, 0, 0] for k in range(-8, 9)]) * ok; V = V.flip(2) if mir else V
        acc = torch.zeros((H, W), device=dev); ws = torch.zeros_like(acc)
        for i in range(0, H - T + 1, 128):
            for j in range(0, W - T + 1, 128):
                x = V[None, :, i:i + T, j:j + T]; y = L.fast_mad(x, x > 0)[:, None]; pr = 0
                for f in ((), (3, 4)):
                    o = obj.net(torch.flip(y, f) if f else y); o = o["ink"] if isinstance(o, dict) else o; o = o[0] if isinstance(o, (list, tuple)) else o; o = torch.sigmoid(o.float()).reshape(T, T); pr = pr + (torch.flip(o, (0, 1)) if f else o) / 2
                acc[i:i + T, j:j + T] += pr * wt; ws[i:i + T, j:j + T] += wt
        a = acc / ws.clamp_min(1e-9); a = a.flip(1) if mir else a; out.append(a[b["gyx"][:, 0], b["gyx"][:, 1]].cpu().numpy())
    return out
R = []; ex = ThreadPoolExecutor(12); cache = {}
starts = [sorted({tuple(int(t) for t in (c - np.array(f)) * 128) for c in np.unique(np.floor(b["zyx"] / 128).astype(int), axis=0) for f in np.ndindex(2, 2, 2)}) for b in B]; last = {s: i for i, st in enumerate(starts) for s in st}; print(S, len(B), "letters", len(last), "crops", flush=True)
get = lambda s: box(s, [v + p for v in s])
def want(i):
    for s in starts[i] if i < len(B) else ():
        if s not in cache: cache[s] = ex.submit(get, s)
pred = {}
with torch.inference_mode():
    for i, b in enumerate(B):
        want(i); want(i + 1); want(i + 2); q, n, ok = surface(b); P = torch.from_numpy(b["zyx"]).to(dev); N = n[b["gyx"][:, 0], b["gyx"][:, 1]]; acc = torch.zeros((9, len(P)), device=dev); ws = torch.zeros_like(acc); PO = P[None] + OT[:, None, None] * N[None]
        assert (q[b["gyx"][:, 0], b["gyx"][:, 1]] - P).norm(dim=-1).max() < 0.1
        for s in starts[i]:
            if s not in pred:
                c = cache[s].result()
                if (c > 0).mean() < 0.05: pred[s] = None
                else:
                    z = s[0] + p / 2; d = np.array([0, s[1] + p / 2 - np.interp(z, cp[:, 0], cp[:, 2]), s[2] + p / 2 - np.interp(z, cp[:, 0], cp[:, 1])]); v = obj.one(c, d / np.linalg.norm(d)); pred[s] = (v.half().cpu(), None if obj.valid is None else obj.valid.half().cpu())
                cache[s] = None
            if pred[s] is None: continue
            v, va = pred[s]; v = v.to(dev).float(); va = one if va is None else va.to(dev).float(); rel = PO - torch.tensor(s, device=dev).float(); ins = ((rel >= 0) & (rel <= p - 1)).all(-1); sm = F.grid_sample(torch.stack([v, win, va])[None], (((rel + 0.5) / (p / 2) - 1).flip(-1))[None, None], mode="bilinear", align_corners=False)[0, :, 0]; w = sm[1] * ins; acc += sm[0] * w; ws += sm[2] * w
        for s in [s for s in pred if last[s] <= i]: del pred[s]
        f = acc / ws.clamp_min(1e-9); f[ws <= 1e-6] = float("nan"); R.append((f.cpu().numpy(), *on_mesh(b, q, n, ok), b["ink"], np.full(len(P), i)))
        if i < 2 or i % 10 == 9: print(i + 1, "letters", f"{time.time() - T0:.0f} s", flush=True)
f = np.concatenate([r[0] for r in R], 1); m = [np.concatenate([r[k] for r in R]) for k in (1, 2, 3, 4)]; y, t = (np.concatenate([r[k] for r in R]) for k in (5, 6)); ok = np.isfinite(f).all(0); print("pixels without a value:", int((~ok).sum()), "of", len(ok)); f, m, y, t = f[:, ok], [v[ok] for v in m], y[ok], t[ok]
np.savez_compressed(OUT.replace(".json", ".npz"), lift=f.astype(np.float16), mesh=np.stack(m).astype(np.float16), ink=y, letter=t.astype(np.int16))
A = lambda v, k=slice(None): auc(v[k][y[k]], v[k][~y[k]]); side = int(np.argmax([A(v) for v in m])); X = {"lift, surface": f[4], "lift, maximum": f.max(0), "mesh": m[side], **{f"mesh view {i}": v for i, v in enumerate(m)}}; ids = np.unique(t); pl = {k: np.array([A(v, t == i) for i in ids]) for k, v in X.items()}
res = dict(scroll=S, letters=len(ids), pixels=int(len(y)), all_pixels={k: round(float(A(v)), 4) for k, v in X.items()}, mean_of_letters={k: round(float(v.mean()), 4) for k, v in pl.items()})
rng = np.random.default_rng(0); d = pl["lift, surface"] - pl["mesh"]; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]; res["mean_difference_lift_minus_mesh_95"] = [round(float(v), 4) for v in (d.mean(), *np.percentile(bs, (2.5, 97.5)))]
res["per_letter"] = [dict(id=int(B[i]["id"]), name=str(B[i]["name"]), winding=str(B[i]["winding"]), lift=round(float(a), 3), mesh=round(float(c), 3)) for i, a, c in zip(ids, pl["lift, surface"], pl["mesh"])]; json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False); print({k: v for k, v in res.items() if k != "per_letter"}); print("LETDONE", f"{time.time() - T0:.0f} s")
