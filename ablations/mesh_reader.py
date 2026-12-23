"""mesh_reader.py VOLUME BOXES OUT.json READER... : the usual route on the same labelled pixels as lift_eval.py: 17 CT layers sampled along the
normals of the labelled mesh (trilinear), read by a 2D reader on 256 pixel tiles every 128 pixels, normalised, averaged over 0 and 180 degrees
and blended (Gaussian, sd 48) as in the lift. Rows: reader/used order, reader/reversed order. READER = name=path. Runs on the CPU.
Environment: TILE and STRIDE change the tiles (the window scales with the tile), USED_ONLY=1 skips the reversed order."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, zarr
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import ink3d_lift as L
from onmesh_lift import mesh_points
vol = zarr.open_array(sys.argv[1], mode="r", storage_options={"anon": True}); sh = np.array(vol.shape); K = 17
T, ST = int(os.environ.get("TILE", 256)), int(os.environ.get("STRIDE", 128)); MG = T - ST
nets = {k: L.Lift(p, device="cpu").net for k, p in (r.split("=") for r in sys.argv[4:])}; ks = np.arange(K) - K // 2
g = torch.exp(-0.5 * ((torch.arange(T) - (T - 1) / 2) / (0.1875 * T)) ** 2); win = (g[:, None] * g[None]).clamp_min(1e-3)


def block(P, n, ok):
    """(17, h, w) CT at P + k n; the mesh normal n points to the umbilicus, so layer 0 is on the verso side, as in the lift with flip_w"""
    out = np.zeros((K, *ok.shape), np.float32)
    if not ok.any(): return out
    q = (P[ok][:, ::-1][None] + ks[:, None, None] * n[ok][:, ::-1][None]).astype(np.float32)                                    # K, N, zyx
    lo = np.maximum(np.floor(q.min((0, 1))).astype(int) - 1, 0); hi = np.minimum(np.ceil(q.max((0, 1))).astype(int) + 2, sh)
    if (hi <= lo).any(): return out
    c = torch.from_numpy(np.asarray(vol[tuple(slice(a, b) for a, b in zip(lo, hi))])).float()[None, None]; s = torch.tensor(hi - lo).float()
    r = ((torch.from_numpy(q - lo.astype(np.float32)) + 0.5) / (s / 2) - 1).flip(-1)[None, None]
    out[:, ok] = F.grid_sample(c, r, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0, 0].numpy(); return out


def predict(net, V):
    H, W = V.shape[1:]; acc = torch.zeros(H, W); ws = torch.zeros(H, W); jobs = [(i, j) for i in range(0, H - T + 1, ST) for j in range(0, W - T + 1, ST)]
    for b in range(0, len(jobs), 8):
        x = torch.stack([V[:, i:i + T, j:j + T] for i, j in jobs[b:b + 8]]); ok = x > 0; y = L.fast_mad(x, ok)[:, None]; p = 0
        for f in ((), (3, 4)):
            o = net(torch.flip(y, f) if f else y); o = o["ink"] if isinstance(o, dict) else o; o = o[0] if isinstance(o, (list, tuple)) else o
            o = torch.sigmoid(o.float()).reshape(-1, T, T); p = p + (torch.flip(o, (1, 2)) if f else o) / 2
        for (i, j), a in zip(jobs[b:b + 8], p): acc[i:i + T, j:j + T] += a * win; ws[i:i + T, j:j + T] += win
    return (acc / ws.clamp_min(1e-9)).numpy()


res, Y, S = {}, [], {}
with torch.inference_mode():
    for i, l in enumerate(x for x in open(sys.argv[2]) if x.strip()):
        t0 = time.time(); nm, seg, box = l.split()[:3]; r0, r1, c0, c1 = map(int, box.split(",")); _, _, ok0 = mesh_points(seg, [r0, r1, c0, c1])
        sup, ink = (np.asarray(zarr.open(f"{seg}/{nm}_{k}.zarr", mode="r")["0"][0, r0:r1, c0:c1]) > 0 for k in ("supervision_mask", "inklabels"))
        m = sup & ok0; m[1::2] = False; m[:, 1::2] = False; y = ink[m]; Y.append(y)
        h, w = (int(np.ceil((d + 2 * MG - T) / ST)) * ST + T for d in (r1 - r0, c1 - c0)); P, n, ok = mesh_points(seg, [r0 - MG, r0 - MG + h, c0 - MG, c0 - MG + w])
        bl = [(a, b) for a in range(0, h, T) for b in range(0, w, T)]; V = np.zeros((K, h, w), np.float32)
        with ThreadPoolExecutor(8) as ex:
            for (a, b), v in zip(bl, ex.map(lambda q: block(*(A[q[0]:q[0] + T, q[1]:q[1] + T] for A in (P, n, ok))), bl)): V[:, a:a + T, b:b + T] = v
        V = torch.from_numpy(V); print(nm, box, "rendered", tuple(V.shape), f"{time.time() - t0:.0f} s", flush=True)
        for k, net in nets.items():
            for o, X in (("used", V), ("reversed", V.flip(0)))[:1 if os.environ.get("USED_ONLY") else 2]:
                M = predict(net, X)[MG:MG + r1 - r0, MG:MG + c1 - c0]; s = M[m]; Image.fromarray((M * 255).astype(np.uint8)).save(sys.argv[3][:-5] + f"_{i}_{k}_{o}.png")
                S.setdefault(f"{k}/{o}", []).append(s)
                res.setdefault(f"{k}/{o}", {})[f"{nm}_{i}"] = round(float(roc_auc_score(y, s)), 4)
        print(nm, i, "pixels", len(y), {k: v[f"{nm}_{i}"] for k, v in res.items()}, f"{time.time() - t0:.0f} s", flush=True)
y = np.concatenate(Y)
for k, s in S.items(): s = np.concatenate(s); res[k].update(pooled=round(float(roc_auc_score(y, s)), 4), ap=round(float(average_precision_score(y, s)), 4), pixels=len(y)); print("POOLED", k, res[k], flush=True)
json.dump(res, open(sys.argv[3], "w"), indent=1); print("MESHDONE")
