"""umb_from_ct.py VOLUME OUT.json [--z a:b] [--every 400] [--level 2]: umbilicus of a scroll from the CT alone, in voxels of level 0.

VOLUME is the multiscale zarr (without the level). On one thin slab every `every` slices the in-plane sheet normals are taken from
the structure tensor of a 4x reduced slice. Every point of a 100-voxel grid inside the outline of the scroll is a candidate for the
centre and gets a cost with two parts:
  misalignment  mean sine of the angle between the sheet normals and the direction from the candidate, averaged over three scales
                (the whole slice, and Gaussian windows of 1500 and 700 voxels around the candidate): it is small where the sheets run around the candidate;
  imbalance     the number of sheets crossed on the way outwards is compared between opposite directions: the umbilicus has every
                winding on both sides. In flattened scrolls the normals alone would put the centre far outside the papyrus.
The chain of centres with the smallest sum of costs plus a penalty on steps from slice to slice is found by dynamic programming. The
first and the last centre are repeated at the ends of the z range. No segmentation, mesh, trained model or ink is used, and the
constants are the same for every scroll."""
import argparse, json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zarr
from scipy.ndimage import binary_closing, binary_fill_holes, gaussian_filter, label

CELL, GRID, POINTS, SECTORS = 16, 100, 6000, 24                       # outline cell and candidate spacing in voxels, normals used per slice, directions
SCALES, W_BALANCE, W_STEP = (None, 1500, 700), 0.3, 0.02             # windows of the misalignment, weight of the imbalance, cost of a step of 1000 voxels per 400 slices


def outline(im, f):
    """filled outline of the largest object on cells of 16 voxels"""
    k = CELL // f; h, w = (v // k * k for v in im.shape); m = im[:h, :w].reshape(h // k, k, w // k, k).max((1, 3)) > 0
    m = binary_fill_holes(binary_closing(np.pad(m, 12), iterations=8))[12:-12, 12:-12]; lb, n = label(m)
    return lb == 1 + np.argmax(np.bincount(lb.ravel())[1:]) if n else m


def normals(im, f):
    """points (y, x) in level-0 voxels, unit sheet normals and weights of one slice reduced f times"""
    ins = gaussian_filter((im > 0).astype(np.float32), 2) > 0.98; s = gaussian_filter(im, 0.7); gy, gx = np.gradient(s); gy, gx = gy * ins, gx * ins
    J = [gaussian_filter(a, 4)[::4, ::4] for a in (gy * gy, gx * gx, gy * gx)]; tr = J[0] + J[1]; d = np.sqrt((J[0] - J[1]) ** 2 + 4 * J[2] ** 2); i = ins[::4, ::4]
    if i.sum() < 2000: return None
    ok = i & (tr > 0.1 * np.median(tr[i])); t = 0.5 * np.arctan2(2 * J[2], J[0] - J[1])[ok]
    p, n, w = (np.argwhere(ok) * 4.0 + 0.5) * f - 0.5, np.stack([np.cos(t), np.sin(t)], -1), (d / (tr + 1e-6))[ok] ** 2
    if len(p) < 2000: return None
    k = np.random.default_rng(0).permutation(len(p))[:POINTS]; return p[k], n[k], w[k].astype(float)


def costs(im, f):
    """candidates (y, x) inside the outline and their costs"""
    v = normals(im, f)
    if v is None: return None
    p, n, w = v; m = outline(im, f); c = np.stack(np.meshgrid(*(np.arange(0, s * CELL, GRID) for s in m.shape), indexing="ij"), -1).reshape(-1, 2); c = c[m[c[:, 0] // CELL, c[:, 1] // CELL]]; J = np.zeros(len(c))
    for i in range(0, len(c), 64):
        r = p[None] - c[i:i + 64, None]; d = np.linalg.norm(r, axis=2) + 1e-6; e = np.abs((r * n[None]).sum(2)) / d; sine = np.sqrt(np.clip(1 - e * e, 0, 1))
        for s in SCALES: g = w * np.exp(-d * d / (2 * s * s)) if s else np.broadcast_to(w, d.shape); J[i:i + 64] += (g * sine).sum(1) / np.maximum(g.sum(1), 1e-3) / len(SCALES)
        k = ((np.arctan2(r[..., 0], r[..., 1]) + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS + SECTORS * np.arange(len(r))[:, None]      # sheets crossed per direction: sum of |cos| / distance
        N = np.bincount(k.ravel(), (e / np.maximum(d, 60)).ravel(), SECTORS * len(r)).reshape(len(r), SECTORS); h = SECTORS // 2; J[i:i + 64] += W_BALANCE * np.abs(N[:, :h] - N[:, h:]).sum(1) / N.sum(1)
    return c.astype(float), J


def chain(zs, R):
    """one candidate per slice: smallest sum of the costs and of the steps"""
    B, back = R[0][1], []
    for i in range(1, len(R)):
        d = np.linalg.norm(R[i][0][:, None] - R[i - 1][0][None], axis=2) * 400 / (zs[i] - zs[i - 1]); T = W_STEP * d / 1000 + B; k = T.argmin(1); back.append(k); B = R[i][1] + T[np.arange(len(k)), k]
    j = [int(B.argmin())]
    for k in back[::-1]: j.append(int(k[j[-1]]))
    return np.array([r[0][q] for r, q in zip(R, j[::-1])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("volume"); ap.add_argument("out")
    ap.add_argument("--z", default=""); ap.add_argument("--every", type=int, default=400); ap.add_argument("--level", type=int, default=2); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    so = {"storage_options": {"anon": True}} if a.volume.startswith("s3://") else {}; v = zarr.open_array(f"{a.volume}/{a.level}", mode="r", **so); f = 2 ** a.level
    z0, z1 = (int(t) if t else d for t, d in zip((a.z or ":").split(":"), (0, v.shape[0] * f))); zs = np.arange(z0 + a.every // 2, z1, a.every)

    def one(z):
        k = min(int(z // f), v.shape[0] - 4); return costs(v[k:k + 4].astype(np.float32).mean(0), f)
    with ThreadPoolExecutor(a.workers) as ex: R = list(ex.map(one, zs))
    k = [i for i, r in enumerate(R) if r is not None]
    if not k: raise SystemExit("no slice with enough papyrus in this range")
    zs = zs[k]; C = chain(zs, [R[i] for i in k]); end = min(z1, zarr.open_array(f"{a.volume}/0", mode="r", **so).shape[0]) - 1
    with open(a.out, "w") as g: json.dump(dict(source="CT structure tensor, no segmentation (umb_from_ct.py)", volume=a.volume, control_points=[dict(z=float(z), y=float(y), x=float(x)) for z, (y, x) in zip([z0, *zs, end], C[[0, *range(len(C)), -1]])]), g, indent=1)
    print(a.out, len(zs), "slices; largest step between neighbouring centres", round(float(np.linalg.norm(np.diff(C, axis=0), axis=1).max())) if len(C) > 1 else 0, "voxels", flush=True)


if __name__ == "__main__":
    main()
