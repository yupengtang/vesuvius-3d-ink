"""ink_on_surface.py: reads the released 3D ink volumes on a traced surface. No model is run and no GPU is needed.

    python ink_on_surface.py SURFACE SCROLL OUT.tif

SURFACE  tifxyz folder (x.tif, y.tif, z.tif, meta.json), a local path or an https:// address, in voxels of the CT volume of the ink file
SCROLL   name in the dataset, for example PHerc0841, or the path of a local copy (.../PHerc0841.zarr)
OUT.tif  8-bit map, 0 where the surface has no point or lies outside the computed range

Only the parts of the ink volume that the surface touches are downloaded, into --cache. The value is the mean of the ink score over -2 to +2
CT voxels along the normal. Node (i, j) of the surface is at output pixel (i, j) x (output pixels per node), as in the ink maps of the open data. --scale sets output pixels per CT voxel (default 0.5, one pixel for one voxel of the half-resolution file)."""
import argparse, io, json, os, re, sys, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, tifffile, zarr
from scipy.ndimage import map_coordinates
REPO = "yupengtang/vesuvius-3d-ink"; SHARD = np.array([256, 1024, 1024]); BLOCK = 128
OLD_FRAME = "20250502180708 20250502180748 20250502182142 20250502182456 20250502183138 20250502183421 20250502184201 20250502184658 20250502184845 20250502185519 20250502205333".split()


def load(surface, name):
    if re.match(r"https?://", surface): return urllib.request.urlopen(f"{surface.rstrip('/')}/{name}").read()
    return open(os.path.join(surface, name), "rb").read()


def grid(surface):
    g = np.stack([tifffile.imread(io.BytesIO(load(surface, f"{c}.tif"))).astype(np.float32) for c in "zyx"], -1)
    try: meta = json.loads(load(surface, "meta.json"))
    except (OSError, ValueError): meta = {}                              # used only to check the CT volume
    return g, np.isfinite(g).all(-1) & (g > 0).all(-1), meta


def check_volume(surface, meta, volume, force):
    scan = re.search(r"/volumes/(\d{14})", volume); scan = scan.group(1) if scan else None; name = surface.rstrip("/").split("/")[-1]; on = re.search(r"-on-(\d{14})", name)
    said = on.group(1) if on else (re.search(r"/volumes/(\d{14})", str(meta.get("volume", ""))) or [None, None])[1]
    if said is None: print(f"note: the surface does not name its CT volume; the ink volume belongs to {volume}")
    elif said != scan and not force: sys.exit(f"the surface was made for scan {said}, but the ink volume belongs to scan {scan}. Use the surface of that scan, or --force if the two share one voxel frame.")
    if any(k in name for k in OLD_FRAME) and not meta.get("frame_note") and not force: sys.exit("this public PHerc1447 mesh is not in the frame of the volume it names (MESH_FRAME_PHerc1447.md). Correct it with tools/fix_mesh_frame.py first, or use --force if it is already corrected.")


def open_ink(scroll, need, cache):
    if os.path.isdir(scroll): return zarr.open_group(scroll, mode="r")
    from huggingface_hub import snapshot_download
    root = snapshot_download(REPO, repo_type="dataset", local_dir=cache, allow_patterns=[f"{scroll}.zarr/zarr.json", f"{scroll}.zarr/1/zarr.json"] + [f"{scroll}.zarr/1/c/{a}/{b}/{c}" for a, b, c in need])
    if not os.path.isdir(f"{root}/{scroll}.zarr"): sys.exit(f"{scroll} is not in {REPO}")
    return zarr.open_group(f"{root}/{scroll}.zarr", mode="r")


def sample(ink, g, ok, up, r0, r1, c0, c1):
    """output rows r0:r1, columns c0:c1; up = output pixels per grid step"""
    H, W = ok.shape; res = np.zeros((r1 - r0, c1 - c0), np.uint8); r, c = np.meshgrid(np.arange(r0, r1) / up, np.arange(c0, c1) / up, indexing="ij"); r, c = np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)
    i, j = np.minimum(r.astype(int), H - 2), np.minimum(c.astype(int), W - 2); m = ok[i, j] & ok[i + 1, j] & ok[i, j + 1] & ok[i + 1, j + 1]
    if not m.any(): return res, 0, 0
    i, j = i[m], j[m]; a, b = (r[m] - i)[:, None], (c[m] - j)[:, None]; p, q, s, t = (g[y, x].astype(np.float64) for y, x in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)))
    P = p * (1 - a) * (1 - b) + q * a * (1 - b) + s * (1 - a) * b + t * a * b; n = np.cross((q - p) * (1 - b) + (t - s) * b, (s - p) * (1 - a) + (t - q) * a); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    Q = (P[None] + np.arange(-2, 3)[:, None, None] * n[None] - .5) / 2; val = np.zeros(len(P), np.float32); key = (P / 2 // BLOCK).astype(int); u, inv = np.unique(key, axis=0, return_inverse=True); o = np.argsort(inv.ravel(), kind="stable"); cut = np.searchsorted(inv.ravel()[o], np.arange(len(u) + 1))
    for k, e in enumerate(u):
        w = o[cut[k]:cut[k + 1]]; lo = np.maximum(e * BLOCK - 3, 0); hi = np.minimum(e * BLOCK + BLOCK + 4, ink.shape)
        if (hi <= lo).any(): continue
        v = np.asarray(ink[tuple(slice(int(x), int(y)) for x, y in zip(lo, hi))], np.float32); val[w] = np.mean([map_coordinates(v, (d[w] - lo).T, order=1, mode="grid-constant") for d in Q], 0)
    res[m] = np.where(val > 0, np.clip(np.rint(val), 1, 255), 0); return res, int(m.sum()), int((val > 0).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("surface"); ap.add_argument("scroll"); ap.add_argument("out"); ap.add_argument("--scale", type=float, default=0.5); ap.add_argument("--cache", default="ink_cache"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--force", action="store_true", help="go on although the surface names another CT volume"); a = ap.parse_args()
    g, ok, meta = grid(a.surface); step = np.linalg.norm(np.diff(g, axis=1), axis=-1)[ok[:, 1:] & ok[:, :-1]]
    if not len(step): sys.exit("the surface has no valid points")
    step = float(np.median(step)); up = max(a.scale * step, 1e-6); H, W = (int(round(n * up)) for n in ok.shape); pts = g[ok]; q = (pts // 64).astype(np.int64); s = q.max(0) + 1; e = 32 * np.stack(np.unravel_index(np.unique((q[:, 0] * s[1] + q[:, 1]) * s[2] + q[:, 2]), s), 1)          # corners of the 32-voxel cells (level 1) that hold points
    if os.path.isdir(a.scroll): vol = zarr.open_group(a.scroll, mode="r").attrs
    else:
        try: vol = json.loads(urllib.request.urlopen(f"https://huggingface.co/datasets/{REPO}/raw/main/{a.scroll}.zarr/zarr.json").read())["attributes"]
        except urllib.error.HTTPError as x: sys.exit(f"{a.scroll} is not in {REPO} ({x.code})")
    check_volume(a.surface, meta, vol["volume"], a.force)
    pad = int(step / 2) + 6; need = np.unique(np.concatenate([(e + d) // SHARD for d in np.array(np.meshgrid(*[(-pad, 31 + pad)] * 3)).reshape(3, -1).T]), axis=0); need = need[(need >= 0).all(1)]
    ink = open_ink(a.scroll, need.tolist(), a.cache)["1"]; out = np.zeros((H, W), np.uint8); T = 512; jobs = [(r, min(r + T, H), c, min(c + T, W)) for r in range(0, H, T) for c in range(0, W, T)]; n = k = 0
    with ThreadPoolExecutor(a.threads) as ex:
        for (r0, r1, c0, c1), (t, x, y) in zip(jobs, ex.map(lambda q: sample(ink, g, ok, up, *q), jobs)): out[r0:r1, c0:c1] = t; n += x; k += y
    tifffile.imwrite(a.out, out, compression="deflate"); print(f"{a.out}: {H} x {W} pixels, z {pts[:, 0].min():.0f} to {pts[:, 0].max():.0f}, ink values on {100 * k / max(n, 1):.1f} % of the surface")
    if k < 0.98 * n: print("The rest lies outside the computed z range of this scroll or where the CT is empty; see the table in the dataset card.")


if __name__ == "__main__": main()
