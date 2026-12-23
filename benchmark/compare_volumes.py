"""compare_volumes.py OUTDIR NAME|SURFACE|OUR_MAP.tif|INK96_ARRAY|MAP_2D.tif ...
Puts three readings of one tifxyz surface on one pixel grid: OUR_MAP.tif as written by ink_on_surface.py, a full-resolution 3D ink array (local path or URL) read in the same way
(block means of 2 x 2 x 2 voxels, then the mean of -2..+2 CT voxels along the normal), and a 2D ink map of the open data. Needs volcomp_zarr for the ink96 volumes."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, tifffile, zarr, volcomp_zarr, ink_on_surface as I
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates
class Full:                                                                  # full-resolution array seen through the level-1 coordinates of sample(): block means, as in the released files
    def __init__(s, a): s.a = a; s.shape = tuple((n + 1) // 2 for n in a.shape)
    def __getitem__(s, k):
        v = np.asarray(s.a[tuple(slice(2 * q.start, min(2 * q.stop, n)) for q, n in zip(k, s.a.shape))]).astype(np.float32); v = np.pad(v, [(0, n % 2) for n in v.shape]); return v.reshape(v.shape[0] // 2, 2, v.shape[1] // 2, 2, v.shape[2] // 2, 2).mean((1, 3, 5))
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for j in sys.argv[2:]:
    n, mesh, l1, i96, argus = j.split("|"); g, ok, _ = I.grid(mesh); step = np.linalg.norm(np.diff(g, axis=1), axis=-1)[ok[:, 1:] & ok[:, :-1]]; up = float(np.median(step)) / 2; H, W = (int(round(k * up)) for k in ok.shape); T = 256
    jobs = [(r, min(r + T, H), c, min(c + T, W)) for r in range(0, H, T) for c in range(0, W, T)]
    for tag, a in (("ink96", Full(zarr.open_array(i96, mode="r"))),):
        o = np.zeros((H, W), np.uint8); k = 0
        with ThreadPoolExecutor(8) as ex:
            for (r0, r1, c0, c1), (t, x, y) in zip(jobs, ex.map(lambda q: I.sample(a, g, ok, up, *q), jobs)): o[r0:r1, c0:c1] = t; k += y
        tifffile.imwrite(f"{out}/{n}_{tag}.tif", o); print(n, tag, o.shape, k, flush=True)
    v = tifffile.imread(l1); assert v.shape == (H, W), (v.shape, H, W); tifffile.imwrite(f"{out}/{n}_ours.tif", v)      # written by ink_on_surface.py
    m = np.squeeze(tifffile.imread(argus)).astype(np.float32); m = m if m.ndim == 2 else m[..., 0]; s = m.shape[0] / ok.shape[0]; r, c = np.meshgrid(np.arange(H) / up * s, np.arange(W) / up * s, indexing="ij"); tifffile.imwrite(f"{out}/{n}_argus.tif", np.where(o >= 0, map_coordinates(m, (r, c), order=1), 0).astype(np.uint8)); print(n, "argus", m.shape, s)
