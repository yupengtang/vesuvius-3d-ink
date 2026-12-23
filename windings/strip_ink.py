"""strip_ink.py INK_LEVEL1_ZARR TIFXYZ_DIR OUT.npy [WORKERS] [C0:C1]: reads a released ink volume on a flattened surface, no model.
Two pixels per mesh node (one per level-1 voxel when a node is 4 voxels). Value = mean over -2..+2 full-resolution voxels along the normal, 0 = no surface."""
import sys, time
from multiprocessing import Pool
import numpy as np, tifffile, zarr
from scipy.ndimage import map_coordinates
ink_p, tx, out = sys.argv[1:4]; NW = int(sys.argv[4]) if len(sys.argv) > 4 else 16; TC = 128; U = 2; B = 128
def init():
    global v, X, Y, Z
    v = zarr.open_array(ink_p, mode="r"); X, Y, Z = (np.load(f"{out}.{c}.npy", mmap_mode="r") for c in "xyz")
def tile(c0):
    H, W = Z.shape; a, b = max(c0 - 2, 0), min(c0 + TC + 3, W); G = np.stack([np.asarray(g[:, a:b], np.float64) for g in (Z, Y, X)], -1); ok = (G > 0).all(-1)
    res = np.zeros((H * U, min(TC, W - c0) * U), np.uint8)
    if not ok.any(): return c0, res, 0, 0
    r, c = np.meshgrid(np.arange(H * U) / U, c0 - a + np.arange(res.shape[1]) / U, indexing="ij"); i, j = np.minimum(r.astype(int), H - 2), np.minimum(c.astype(int), b - a - 2); m = ok[i, j] & ok[i + 1, j] & ok[i, j + 1] & ok[i + 1, j + 1]; i, j = i[m], j[m]; fr, fc = (r[m] - i)[:, None], (c[m] - j)[:, None]
    p00, p10, p01, p11 = G[i, j], G[i + 1, j], G[i, j + 1], G[i + 1, j + 1]; P = p00 * (1 - fr) * (1 - fc) + p10 * fr * (1 - fc) + p01 * (1 - fr) * fc + p11 * fr * fc
    n = np.cross((p10 - p00) * (1 - fc) + (p11 - p01) * fc, (p01 - p00) * (1 - fr) + (p11 - p10) * fr); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    Q = (P[None] + np.arange(-2, 3)[:, None, None] * n[None] - 0.5) / 2; val = np.zeros(len(P), np.float32); key = (P / 2 // B).astype(int); u, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel(); o = np.argsort(inv, kind="stable"); cut = np.searchsorted(inv[o], np.arange(len(u) + 1))
    for k in range(len(u)):
        s = o[cut[k]:cut[k + 1]]; lo = np.maximum(u[k] * B - 3, 0); hi = np.minimum(u[k] * B + B + 4, v.shape)
        if (hi <= lo).any(): continue
        q = np.asarray(v[tuple(slice(int(e), int(f)) for e, f in zip(lo, hi))], np.float32); val[s] = np.mean([map_coordinates(q, (Q[t][s] - lo).T, order=1, mode="nearest") for t in range(5)], 0)
    res[m] = np.clip(np.rint(val), 1, 255); return c0, res, int(m.sum()), int((val <= 0).sum())
if __name__ == "__main__":
    t0 = time.time()
    for c in "xyz": np.save(f"{out}.{c}.npy", tifffile.imread(f"{tx}/{c}.tif"))
    H, W = np.load(f"{out}.z.npy", mmap_mode="r").shape; lo, hi = (int(t) for t in sys.argv[5].split(":")) if len(sys.argv) > 5 else (0, W); A = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(H * U, W * U)); n = z = 0; todo = range(lo, hi, TC); print("mesh nodes", H, W, "tiles", len(todo), f"loaded in {time.time() - t0:.0f} s", flush=True)
    with Pool(NW, init) as pool:
        for q, (c0, res, a, b) in enumerate(pool.imap_unordered(tile, todo)):
            A[:, c0 * U:c0 * U + res.shape[1]] = res; n += a; z += b
            if q % 200 == 0: print(q, f"{time.time() - t0:.0f} s", flush=True)
    A.flush(); print(f"pixels {n}, without a value {z}, seconds {time.time() - t0:.0f}, workers {NW}", flush=True)
