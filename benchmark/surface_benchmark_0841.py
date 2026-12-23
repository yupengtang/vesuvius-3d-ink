"""surface_benchmark_0841.py MODE CACHE OUT.json ...: the PHerc0841 surface benchmark of ScrollPrize/villa PR #2877 (DeepakEz), 9.366 um side.
Points, tiles, canvas map, normals, offsets (-4..+4) and tie-aware AUC follow surface_benchmark.py of that PR; mean of three segments.
  released: read a released level-1 ink volume (zarr v3, mean 2x2x2) at the points. args: ARRAY_PATH
  full:     read a full-resolution ink volume at the points. args: ARRAY_PATH
  maps:     read the public 2D ink maps of the same mesh (open data, one 2D value for each point). args: TAG [TAG ...]
  lift:     run the crop-only lift on crops that cover the points. args: UMB OPTS SIG READER [READER ...] (READER = tag=path)"""
import json, os, sys, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, tifffile, zarr
U = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841"; S3 = "s3://vesuvius-challenge-open-data/PHerc0841"
SCAN = {"2.403um": "20260319124803", "9.366um": "20250821151531"}; LAB = "ink-labels/2.403um-volume-20260319124803/20260918"; T = 104
TILES = {"20260220213127-w00": [[312, 624], [416, 624], [520, 520]], "20260220214732-auto_grown_20260220144552896": [[520, 312], [156, 416]], "20260221022814-auto_grown_20260220174252405": [[208, 468]]}
WANT = [30905, 18750, 10558]; FR = []; OFF = list(range(-4, 5))
def mesh(seg, scan, cache):
    d = f"{cache}/{seg}/{scan}"; os.makedirs(d, exist_ok=True)
    for n in ("meta.json", "x.tif", "y.tif", "z.tif"):
        if not os.path.exists(f"{d}/{n}"): urllib.request.urlretrieve(f"{U}/segments/{seg}/mesh/{seg.split('-')[0]}-on-{SCAN[scan]}-{scan}.tifxyz/{n}", f"{d}/{n}")
    g = np.stack([tifffile.imread(f"{d}/{c}.tif").astype(np.float64) for c in "xyz"], -1); g[~((g[..., 2] > 0) & np.isfinite(g).all(-1))] = np.nan; return g, float(json.load(open(f"{d}/meta.json"))["scale"][0])
def bil(g, fy, fx):
    H, W = g.shape[:2]; y, x = np.floor(fy).astype(int), np.floor(fx).astype(int); ins = (y >= 0) & (x >= 0) & (y + 1 < H) & (x + 1 < W); y, x = np.clip(y, 0, H - 2), np.clip(x, 0, W - 2); a, b = (fy - y)[..., None], (fx - x)[..., None]
    o = g[y, x] * (1 - a) * (1 - b) + g[y + 1, x] * a * (1 - b) + g[y, x + 1] * (1 - a) * b + g[y + 1, x + 1] * a * b; o[~ins] = np.nan; return o
def auc(p, n):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([p, n]).astype(np.float64)); return float((r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))
def points(cache):
    out = []; FR.clear()
    for (seg, tiles), want in zip(TILES.items(), WANT):
        a, sa = mesh(seg, "2.403um", cache); b, sb = mesh(seg, "9.366um", cache); f = f"{cache}/{seg}/labels.npz"
        if not os.path.exists(f): np.savez_compressed(f, **{k: np.asarray(zarr.open_array(f"{S3}/segments/{seg}/{LAB}/{k}.zarr/0", mode="r", storage_options={"anon": True})[:]) > 0 for k in ("inklabels", "supervision", "validation")})
        L_ = np.load(f); lab = {k: np.squeeze(L_[k]) for k in L_}; Hc, Wc = lab["inklabels"].shape; H, W = a.shape[:2]; H9, W9 = b.shape[:2]; iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        cy, cx = np.clip(np.rint(iy / sa).astype(int), 0, Hc - 1), np.clip(np.rint(ix / sa).astype(int), 0, Wc - 1); P = bil(b, (iy + .5) * (H9 / H) - .5, (ix + .5) * (W9 / W) - .5)
        with np.errstate(invalid="ignore", divide="ignore"): n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        m = lab["supervision"][cy, cx] & lab["validation"][cy, cx] & np.isfinite(a).all(-1) & np.isfinite(P).all(-1); t = np.zeros((H, W), bool)
        for y, x in tiles: t[y:y + T, x:x + T] = True
        m &= t & np.isfinite(n).all(-1); y = lab["inklabels"][cy, cx][m]; print(f"{seg}: {m.sum()} points (PR: {want}), ink {y.mean():.3f}, z {np.nanmin(P[m][:, 2]):.0f} to {np.nanmax(P[m][:, 2]):.0f}", flush=True)
        FR.append(((iy[m] + .5) / H, (ix[m] + .5) / W)); out.append((seg, P[m][:, ::-1], n[m][:, ::-1], y))                # z, y, x
    return out
def score(B, preds):                                                     # preds: per segment (9, n), nan = no value
    r = {}
    for (seg, _, _, y), f in zip(B, preds):
        ok = np.isfinite(f).all(0); g = f[:, ok]; yy = y[ok]; A = lambda s: round(auc(s[yy], s[~yy]), 4)
        r[seg] = dict(points=int(ok.sum()), at_point=A(g[4]), band_max=A(g.max(0)), mean2=A(g[2:7].mean(0)), mean3=A(g[1:8].mean(0)), per_offset=[A(v) for v in g])
    r["mean_of_segments"] = {k: round(float(np.mean([r[b[0]][k] for b in B])), 4) for k in ("at_point", "band_max", "mean2", "mean3")}; r["mean_of_segments"]["points"] = sum(r[b[0]]["points"] for b in B); return r
if __name__ == "__main__":
    mode, cache, out = sys.argv[1:4]; B = points(cache); res = {}
    if mode in ("released", "full"):
        if "volcomp" in os.environ.get("CODEC", ""): import volcomp_zarr
        from scipy.ndimage import map_coordinates
        a = zarr.open_array(sys.argv[4], mode="r"); pr = []
        for seg, P, n, y in B:
            S = np.stack([(P + k * n - 0.5) / 2 if mode == "released" else P + k * n for k in OFF]); lo = np.floor(S.min((0, 1))).astype(int) - 1; hi = np.ceil(S.max((0, 1))).astype(int) + 2; v = np.asarray(a[tuple(slice(max(i, 0), j) for i, j in zip(lo, hi))]).astype(np.float32); print(seg, "block", v.shape, flush=True)
            f = np.stack([map_coordinates(v, (s - np.maximum(lo, 0)).T, order=1) for s in S]); f[:, (f <= 0).any(0) & (mode == "released")] = np.nan; pr.append(f)
        res[mode] = score(B, pr); print(json.dumps(res[mode]["mean_of_segments"]))
    elif mode == "maps":
        import io, re
        from scipy.ndimage import map_coordinates
        ls = {seg: re.findall(r"<Key>([^<]+)</Key>", urllib.request.urlopen(f"https://vesuvius-challenge-open-data.s3.amazonaws.com/?list-type=2&prefix=PHerc0841/segments/{seg}/ink-detection/&max-keys=500").read().decode()) for seg, *_ in B}
        for tag in sys.argv[4:]:
            r = {}
            for (seg, P, n, y), (fy, fx) in zip(B, FR):
                k = [q for q in ls[seg] if tag in q and "9.366um" in q and q.endswith(".tif")]; assert len(k) == 1, k
                im = np.squeeze(tifffile.imread(io.BytesIO(urllib.request.urlopen(U.replace("/PHerc0841", "/") + k[0]).read()))).astype(np.float32); v = map_coordinates(im, np.stack([fy * im.shape[0] - .5, fx * im.shape[1] - .5]), order=1); f = map_coordinates(im, np.stack([fy * im.shape[0] - .5, (1 - fx) * im.shape[1] - .5]), order=1)
                r[seg] = dict(file=k[0], map=list(im.shape), points=len(y), auc=round(auc(v[y], v[~y]), 4), mirrored=round(auc(f[y], f[~y]), 4))
            r["mean_of_segments"] = round(float(np.mean([r[b[0]]["auc"] for b in B])), 4); res[tag] = r; print(tag, r["mean_of_segments"], [(r[b[0]]["auc"], r[b[0]]["mirrored"], r[b[0]]["map"]) for b in B], flush=True)
    else:
        import torch, torch.nn.functional as F
        from concurrent.futures import ThreadPoolExecutor
        import ink3d_lift as L
        umb, opts, sig = sys.argv[4], sys.argv[5], float(sys.argv[6]); kw = {k: json.loads(x) for k, x in (t.split("=") for t in opts.split(",") if t)}; dev = "cuda"; p = 256
        vol = zarr.open_array(f"{S3}/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0", mode="r", storage_options={"anon": True}); sh = vol.shape; cp = np.array(sorted((c["z"], c["x"], c["y"]) for c in json.load(open(umb))["control_points"]))
        g = torch.exp(-0.5 * ((torch.arange(p, device=dev) - (p - 1) / 2) / (p * sig)) ** 2); win = (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3); one = torch.ones((p,) * 3, device=dev); OF = torch.tensor(OFF, device=dev).float()
        def read(st):
            sl = [slice(max(v, 0), min(v + p, sh[i])) for i, v in enumerate(st)]; c = np.zeros((p,) * 3, np.uint8); c[tuple(slice(s.start - v, s.stop - v) for s, v in zip(sl, st))] = vol[tuple(sl)]; return c
        job = []
        for seg, P, n, y in B:                                            # fixed 128-voxel grid of the volume run: no choice of crop position
            c = np.unique(np.floor(P / 128).astype(int), axis=0); job.append(sorted({tuple(int(t) for t in (q - np.array(f)) * 128) for q in c for f in np.ndindex(2, 2, 2)}))
        allc = sorted(set(sum(job, []))); allc = [s for s in allc if min(s) >= 0]; print(len(allc), "crops", flush=True); ex = ThreadPoolExecutor(16); crops = dict(zip(allc, ex.map(read, allc)))
        for spec in sys.argv[7:]:
            tag, path = spec.split("=", 1); obj = L.Lift(path, m7="", **kw); pr = []
            for (seg, P, n, y), sts in zip(B, job):
                Tt, N = (torch.as_tensor(v.copy(), dtype=torch.float32, device=dev) for v in (P, n)); acc = torch.zeros((9, len(P)), device=dev); ws = torch.zeros_like(acc)
                for s in sts:
                    if s not in crops or (crops[s] > 0).mean() < 0.05: continue
                    z = s[0] + p / 2; d = np.array([0, s[1] + p / 2 - np.interp(z, cp[:, 0], cp[:, 2]), s[2] + p / 2 - np.interp(z, cp[:, 0], cp[:, 1])]); v = obj.one(crops[s], d / np.linalg.norm(d)); s0 = torch.tensor(s, device=dev).float()
                    rel = Tt[None] + OF[:, None, None] * N[None] - s0; ins = ((rel >= 0) & (rel <= p - 1)).all(-1); q = ((rel + 0.5) / (p / 2) - 1).flip(-1)[None, None]
                    sm = F.grid_sample(torch.stack([v, win, one if obj.valid is None else obj.valid])[None], q, mode="bilinear", align_corners=False)[0, :, 0]; w = sm[1] * ins; acc += sm[0] * w; ws += sm[2] * w
                f = acc / ws.clamp_min(1e-9); f[ws <= 1e-6] = float("nan"); pr.append(f.cpu().numpy())
            res[tag] = score(B, pr); print(tag, json.dumps(res[tag]["mean_of_segments"]), {k[:14]: v["band_max"] for k, v in res[tag].items() if "-" in k}, flush=True); json.dump(res, open(out, "w"), indent=1); del obj; torch.cuda.empty_cache()
    json.dump(res, open(out, "w"), indent=1); print("BENCHDONE")
