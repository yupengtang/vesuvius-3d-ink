"""lift_view.py READER VOLUME TIFXYZ r0,r1,c0,c1 UMB OUT [OPTS] [--mesh]: the crop-only 3D ink of ink3d_lift sampled on a tifxyz mesh, here a public segment
(viewing only, the mesh never reaches the model): OUT_lift.png = mean of -2..+2 voxels along the normal, OUT_prof.json = mean
probability by offset -14..14 where the surface value is high. --mesh also writes OUT_mesh.png = the same reader run on the mesh."""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, zarr
import torch.nn.functional as F
from PIL import Image
import ink3d_lift as L
from onmesh_lift import mesh_points
ap = argparse.ArgumentParser()
for k in ("reader", "volume", "tifxyz", "box", "umb", "out"): ap.add_argument(k)
ap.add_argument("opts", nargs="?", default="flip_w=true,step=4,rot180=false,tile=256"); ap.add_argument("--m7", default=""); ap.add_argument("--mesh", action="store_true"); ap.add_argument("--overlap", type=float, default=0.5); ap.add_argument("--sig", type=float, default=0.125); a = ap.parse_args()
kw = {k: json.loads(x) for k, x in (t.split("=") for t in a.opts.split(",") if t)}; dev = torch.device("cuda"); p = 256
vol = zarr.open_array(a.volume, mode="r", storage_options={"anon": True}); sh = vol.shape
cp = np.array(sorted((c["z"], c["x"], c["y"]) for c in json.load(open(a.umb))["control_points"])); um = lambda z: np.array([np.interp(z, cp[:, 0], cp[:, 2]), np.interp(z, cp[:, 0], cp[:, 1])])
P, n, ok = mesh_points(a.tifxyz, [int(v) for v in a.box.split(",")]); H, W = ok.shape
c = np.stack([np.interp(P[..., 2], cp[:, 0], cp[:, 1]), np.interp(P[..., 2], cp[:, 0], cp[:, 2])], -1); dd = ((P[..., :2] - c) * n[..., :2]).sum(-1)[ok]; s = np.sign(np.median(dd)); n = n * s
lift = L.Lift(a.reader, m7=a.m7, **kw); print(f"mesh points {ok.sum()}, normals agree with the umbilicus on {np.mean(dd * s > 0):.3f}", flush=True)
def read(st):
    sl = [slice(max(v, 0), min(v + p, sh[i])) for i, v in enumerate(st)]; c = np.zeros((p,) * 3, np.uint8)
    if all(t.stop > t.start for t in sl): c[tuple(slice(t.start - v, t.stop - v) for t, v in zip(sl, st))] = vol[tuple(sl)]
    return st, c
def gray(m): return Image.fromarray(np.clip(m * 255, 0, 255).astype(np.uint8))
pts, nn = P[ok][:, ::-1].copy(), n[ok][:, ::-1].copy(); T = torch.as_tensor(pts, dtype=torch.float32, device=dev); N = torch.as_tensor(nn, dtype=torch.float32, device=dev)
if a.mesh:
    lay = np.zeros((17, H, W), np.uint8)
    for j, k in enumerate(range(8, -9, -1)):                              # layer 0 = deep side, as flip_w
        r = np.clip(np.rint(pts + k * nn).astype(int), 0, np.array(sh) - 1); lay[j][ok] = vol.vindex[r[:, 0], r[:, 1], r[:, 2]]
    sub = ok[::10, ::10]; G = P[::10, ::10]; m1, m2 = sub[:, 1:] & sub[:, :-1], sub[1:] & sub[:-1]
    hand = np.dot(np.cross(np.median((G[:, 1:] - G[:, :-1])[m1], 0), np.median((G[1:] - G[:-1])[m2], 0)), np.median(n[ok][::50], 0))
    t = torch.from_numpy(lay.copy()).float(); t = torch.flip(t, (2,)) if hand < 0 else t; q = 384; acc = torch.zeros(H, W); ws = torch.zeros(H, W); g = torch.from_numpy(np.outer(*(np.hanning(q + 2)[1:-1],) * 2).astype(np.float32)) + 1e-3; pad = F.pad(t, (q, q, q, q))
    for y in range(-q // 2, H, q // 2):
        for x in range(-q // 2, W, q // 2):
            w = pad[:, y + q:y + 2 * q, x + q:x + 2 * q][None].to(dev); v = w > 0
            if v.float().mean() < 0.05: continue
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                o = lift.net(L.robust_mad(w, v)[:, None]); o = o["ink"] if isinstance(o, dict) else o; o = o[0] if isinstance(o, (list, tuple)) else o
            o = torch.sigmoid(o.float()).reshape(q, q).cpu(); y0, y1, x0, x1 = max(y, 0), min(y + q, H), max(x, 0), min(x + q, W); b = np.s_[y0 - y:y1 - y, x0 - x:x1 - x]; acc[y0:y1, x0:x1] += (o * g)[b]; ws[y0:y1, x0:x1] += g[b]
    m = acc / ws.clamp_min(1e-6); m = torch.flip(m, (1,)) if hand < 0 else m; gray(m.numpy() * ok).save(f"{a.out}_mesh.png"); gray(lay[8] / 255.).save(f"{a.out}_ct.png"); print(f"mesh reading done, grid handedness {np.sign(hand):+.0f}", flush=True)
step = int(round(p * (1 - a.overlap))); lo = np.floor(pts.min(0)).astype(int) - p // 2; cells = np.unique(((pts - lo) // step).astype(int), axis=0)
sts = sorted({tuple(int(t) for t in lo + (c - np.array(f)) * step) for c in cells for f in np.ndindex(*(int(np.ceil(p / step)),) * 3)}) if a.overlap >= 0.5 else sorted({tuple(int(t) for t in lo + c * step) for c in cells})
OF = torch.arange(-14, 15, device=dev); acc = torch.zeros((len(OF), len(pts)), device=dev); ws = torch.zeros_like(acc); g = torch.exp(-0.5 * ((torch.arange(p, device=dev) - (p - 1) / 2) / (p * a.sig)) ** 2); win = (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3)
one = torch.ones((p,) * 3, device=dev); t0 = time.time(); print(len(sts), "crops", flush=True)
with ThreadPoolExecutor(12) as ex:
    for i0 in range(0, len(sts), 48):
        for s, c in ex.map(read, sts[i0:i0 + 48]):
            if (c > 0).mean() < 0.02: continue
            s0 = torch.tensor(s, device=dev).float(); k = ((T >= s0 - 14) & (T <= s0 + p + 13)).all(1).nonzero()[:, 0]
            if len(k) == 0: continue
            d = np.array([0, *(np.array(s[1:]) + p / 2 - um(s[0] + p / 2))]); pr = lift.one(c, d / np.linalg.norm(d))
            for kk in k.split(400000):
                rel = T[kk][None] + OF[:, None, None] * N[kk][None] - s0; ins = ((rel >= 0) & (rel <= p - 1)).all(-1); q = ((rel + 0.5) / (p / 2) - 1).flip(-1)[None, None]
                sm = F.grid_sample(torch.stack([pr, win, one if lift.valid is None else lift.valid])[None], q, mode="bilinear", align_corners=False)[0, :, 0]; w = sm[1] * ins; acc[:, kk] += sm[0] * w; ws[:, kk] += sm[2] * w
        print(f"  {i0 + 48}/{len(sts)} {time.time() - t0:.0f} s", flush=True)
f = acc / ws.clamp_min(1e-9); im = np.zeros((H, W), np.float32); im[ok] = f[12:17].mean(0).cpu().numpy(); gray(im).save(f"{a.out}_lift.png")
hi = f[14] >= 0.6; json.dump(dict(opts=kw, crops=len(sts), seconds=round(time.time() - t0), share_ge_05=round(float((f[14] >= 0.5).float().mean()), 4), profile={int(o): [round(float(f[j][hi].mean()), 3), round(float(f[j].mean()), 3)] for j, o in enumerate(OF)}), open(f"{a.out}_prof.json", "w"), indent=1); print("VIEWDONE", flush=True)
