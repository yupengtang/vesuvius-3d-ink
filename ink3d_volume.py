"""3D ink prediction for a whole scroll volume, or for a z range of it, without any segmentation or mesh.

    python ink3d_volume.py VOLUME UMBILICUS.json OUT.zarr --reader weights/argus-v3.pth --um 9.362 [--z 12581:18872] [--shard 0/4] [--device cuda:0]

VOLUME      one array of a uint8 (z, y, x) zarr, local path or s3:// / https:// URL, e.g. .../PHercXXXX-masked.zarr/0
UMBILICUS   {"control_points": [{"z":, "y":, "x":}, ...]} in voxels of VOLUME, linearly interpolated in z
OUT.zarr    array "0": uint8, round(255 * ink probability), same shape and voxel grid as VOLUME; zero outside the requested range

Every prediction comes from one 256^3 crop (2.40 mm at 9.362 um, 2.21 mm at 8.64 um) and the direction from the umbilicus to the
crop centre. Predictions of overlapping crops are averaged with a Gaussian window. Nothing else crosses a crop, and the settings
below are the same for every scroll. The volume is swept in z, one square column of crops after the other. Finished parts are
skipped when the same command is started again. --shard i/n gives each of n processes (one per GPU) its own columns."""
import argparse, contextlib, hashlib, io, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import zarr

OPTS = dict(flip_w=True, mirror=False, rot180=True, step=4, tile=256, anch=0.03, weigh=True, smax=96, cg=30, fmad=True)      # fixed for every scroll
P, STRIDE, SIGMA, MIN_FILL, CHUNK = 256, 128, 0.1875, 0.05, 128        # crop, crop spacing, window width / P, least share of non-zero voxels, output chunk


def parse_range(s, n):
    if s and ":" not in s: raise SystemExit(f"range {s!r}: write a:b, a: or :b")
    a, b = s.split(":") if s else ("", ""); a, b = int(a or 0), min(int(b or n), n)
    if not 0 <= a < b: raise SystemExit(f"empty or negative range {s!r} for an axis of {n} voxels")
    return a, b


def open_volume(path, anon=True):
    a = zarr.open(path, mode="r", **({"storage_options": {"anon": anon}} if path.startswith("s3://") else {}))
    if not hasattr(a, "ndim"): raise SystemExit(f"{path} is a group; pass one resolution level, e.g. {path.rstrip('/')}/0")
    if a.ndim != 3 or a.dtype != np.uint8: raise SystemExit(f"{path}: expected a 3D uint8 array, got {a.shape} {a.dtype}")
    return a


def retry(f, *a, tries=6):
    for t in range(tries):
        try: return f(*a)
        except Exception as e:
            if t == tries - 1: raise
            print(f"read failed ({type(e).__name__}), try {t + 2} of {tries}", file=sys.stderr, flush=True); time.sleep(2 ** t)


def read_box(vol, lo, hi, ex, cell=CHUNK):
    """vol[lo:hi] with zeros outside the volume; one request per chunk-aligned cell, in parallel"""
    out = np.zeros([int(b - a) for a, b in zip(lo, hi)], np.uint8); axes = []
    for a, b, n in zip(lo, hi, vol.shape):
        a, b = max(int(a), 0), min(int(b), n); e = [a] + list(range(a // cell * cell + cell, b, cell)) + [b]; axes.append([(p, q) for p, q in zip(e[:-1], e[1:]) if q > p])

    def one(c): out[tuple(slice(p - int(o), q - int(o)) for (p, q), o in zip(c, lo))] = retry(lambda: vol[tuple(slice(p, q) for p, q in c)])
    list(ex.map(one, [(i, j, k) for i in axes[0] for j in axes[1] for k in axes[2]])); return out


def starts(o, e, stride):
    """crop starts of the global lattice (multiples of the stride) whose crops overlap [o, e)"""
    return range((int(o) - P) // stride * stride + stride, int(e), stride)


def create_output(path, shape, attrs):
    """one process creates the store, the others wait for its marker; a store made with other settings is refused"""
    os.makedirs(f"{path}/done", exist_ok=True); ready = f"{path}/done/_ready"
    try: os.close(os.open(f"{path}/done/_create", os.O_CREAT | os.O_EXCL)); mine = True
    except FileExistsError: mine = False
    if mine:
        g = zarr.open_group(path, mode="a", zarr_format=2); g.create_array("0", shape=shape, chunks=(CHUNK,) * 3, dtype="uint8", fill_value=0); g.attrs.update(attrs)
        with open(ready + ".tmp", "w") as f: json.dump(attrs, f)
        os.replace(ready + ".tmp", ready)
    t = time.time()
    while not os.path.exists(ready):
        if time.time() - t > 600: raise SystemExit(f"{path}: no output store after 10 min; delete the folder if an earlier run died while creating it")
        time.sleep(2)
    with open(ready) as f: old = json.load(f)
    new = json.loads(json.dumps(attrs)); d = [k for k in new if new[k] != old.get(k)]
    if d: raise SystemExit(f"{path} was started with other settings ({', '.join(d)}); use another output folder")
    return zarr.open_array(f"{path}/0", mode="r+")


def umbilicus(u, roi, shape):
    cp = np.array(sorted((c["z"], c["y"], c["x"]) for c in u["control_points"]), float); (a, b) = roi[0]
    if cp[0, 0] > a + 1000 or cp[-1, 0] < b - 1000: raise SystemExit(f"the umbilicus covers z {cp[0, 0]:.0f} to {cp[-1, 0]:.0f}, the run needs {a} to {b}")
    if (cp[:, 1:] < 0).any() or (cp[:, 1:] > np.array(shape[1:])).any() or cp[-1, 0] > shape[0] + 1000: raise SystemExit("the umbilicus is not in voxels of this volume")
    return lambda z: np.array([np.interp(z, cp[:, 0], cp[:, 1]), np.interp(z, cp[:, 0], cp[:, 2])])


def run(vol, umb, out_path, lift, roi, shard=(0, 1), column=12, stride=STRIDE, min_fill=MIN_FILL, meta=None, workers=16, dev="cuda"):
    centre = umbilicus(umb, roi, vol.shape); lo, hi = np.array([a for a, _ in roi]), np.array([b for _, b in roi]); C = CHUNK; B = C * column
    out = create_output(out_path, vol.shape, dict(meta or {}, roi_zyx=[[int(a), int(b)] for a, b in roi], stride=stride, sigma=SIGMA, min_fill=min_fill, column=column, options=OPTS, umbilicus=umb["control_points"]))
    ax = torch.arange(P, device=dev) - (P - 1) / 2; g = torch.exp(-0.5 * (ax / (P * SIGMA)) ** 2); win = (g[:, None, None] * g[None, :, None] * g[None, None]).clamp_min(1e-3)
    cols = [(y, x) for y in range(roi[1][0] // B, (roi[1][1] - 1) // B + 1) for x in range(roi[2][0] // B, (roi[2][1] - 1) // B + 1)]
    i, n = shard; cols = [cols[k] for k in np.random.default_rng(0).permutation(len(cols))][i::n]; K = range(roi[0][0] // C, (roi[0][1] - 1) // C + 1)   # output chunk layers
    if not 0 <= i < n: raise SystemExit("--shard i/n needs 0 <= i < n")
    ex, ahead = ThreadPoolExecutor(workers), ThreadPoolExecutor(1); t0 = time.time(); crops = layers = 0; todo = len(cols) * len(K)
    for c in cols:
        flag = f"{out_path}/done/{c[0]}_{c[1]}"; k0 = K[0]
        if os.path.exists(flag):
            with open(flag) as f: k0 = int(f.read()) + 1                # first chunk layer still to write
        todo -= k0 - K[0]
        if k0 > K[-1]: continue
        o = np.maximum(np.array(c) * B, lo[1:]); e = np.minimum((np.array(c) + 1) * B, hi[1:]); Y, X = (starts(u, v, stride) for u, v in zip(o, e)); r0 = np.array([Y[0], X[0]]); r1 = np.array([Y[-1], X[-1]]) + P
        read = lambda j: read_box(vol, (j * C, *r0), ((j + 1) * C, *r1), ex); ct = {}; need = lambda s: range(s // C, (s + P - 1) // C + 1)
        size = (P + C, *(int(v) for v in e - o)); acc, ws = torch.zeros(size, device=dev), torch.zeros(size, device=dev); z_lo = max(k0 * C, int(lo[0])); Z = list(starts(z_lo, hi[0], stride)); nxt = 0
        for k in range(k0, K[-1] + 1):                                  # the buffers cover z = k*C ... k*C + P + C
            while nxt < len(Z) and Z[nxt] < min((k + 1) * C, int(hi[0])):
                s = Z[nxt]; nxt += 1
                for j in need(s):
                    if j not in ct: ct[j] = ahead.submit(read, j)
                if nxt < len(Z):                                        # read the next layer while this one is computed
                    for j in need(Z[nxt]):
                        if j not in ct: ct[j] = ahead.submit(read, j)
                slab = np.concatenate([ct[j].result() for j in need(s)]); q = s - s // C * C; slab = slab[q:q + P]
                for j in [j for j in ct if j < s // C]: del ct[j]
                for y in Y:
                    for x in X:
                        cr = slab[:, y - r0[0]:y - r0[0] + P, x - r0[1]:x - r0[1] + P]
                        if np.count_nonzero(cr) < min_fill * cr.size: continue
                        d = np.array([0.0, *(np.array([y, x]) + P / 2 - centre(s + P / 2))]); m = np.linalg.norm(d); d = d / m if m > 1 else np.array([0.0, 0.0, 1.0])
                        p = lift.one(np.ascontiguousarray(cr), d); v = lift.valid; crops += 1
                        if not torch.isfinite(p).all(): raise SystemExit(f"non-finite prediction in the crop at z, y, x = {s}, {y}, {x}")
                        b = np.array([k * C, *o]); u0 = np.maximum(b, (s, y, x)); u1 = np.minimum(b + size, np.array((s, y, x)) + P)
                        A = tuple(slice(int(f), int(g_)) for f, g_ in zip(u0 - b, u1 - b)); D = tuple(slice(int(f), int(g_)) for f, g_ in zip(u0 - (s, y, x), u1 - (s, y, x)))
                        acc[A] += (p * win)[D]; ws[A] += (win if v is None else v * win)[D]
            za, zb = max(k * C, int(lo[0])), min((k + 1) * C, int(hi[0])); r = (acc[za - k * C:zb - k * C] / ws[za - k * C:zb - k * C].clamp_min(1e-3 * float(win.max()))).mul_(255).round_().clamp_(0, 255).byte().cpu().numpy()
            if r.any(): out[za:zb, int(o[0]):int(e[0]), int(o[1]):int(e[1])] = r
            with open(flag + ".tmp", "w") as f: f.write(str(k))
            os.replace(flag + ".tmp", flag); layers += 1; acc, ws = (torch.cat([t[C:], torch.zeros_like(t[:C])]) for t in (acc, ws))
            t = time.time() - t0; print(f"column {c} layer {k} | {layers}/{todo} layers of this shard, {crops} crops, {t / 60:.1f} min, {t / max(crops, 1):.2f} s/crop, about {t / layers * (todo - layers) / 3600:.1f} h left", flush=True)
    print("finished this shard", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("volume", "umbilicus", "out"): ap.add_argument(k)
    ap.add_argument("--reader", required=True, help="reader checkpoint"); ap.add_argument("--um", type=float, required=True, help="voxel size of VOLUME in micrometres (only to check the 2.5 mm crop limit)")
    for k in "zyx": ap.add_argument(f"--{k}", default="", help=f"{k} range a:b in voxels (default: all)")
    ap.add_argument("--shard", default="0/1", help="i/n: this process does part i (from 0) of n"); ap.add_argument("--column", type=int, default=12, help=f"column edge in chunks of {CHUNK}; smaller needs less GPU memory")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--workers", type=int, default=16, help="parallel reads"); ap.add_argument("--credentials", action="store_true", help="use your AWS credentials instead of anonymous access"); a = ap.parse_args()
    if P * a.um > 2500: raise SystemExit(f"a {P}-voxel crop is {P * a.um / 1000:.2f} mm, over the 2.5 mm limit")
    if a.device.startswith("cuda") and not torch.cuda.is_available(): raise SystemExit("no GPU found; --device cpu runs without one, but very slowly")
    import ink3d_lift as L
    vol = open_volume(a.volume, not a.credentials); roi = [parse_range(s, m) for s, m in zip((a.z, a.y, a.x), vol.shape)]
    with open(a.umbilicus) as f: umb = json.load(f)
    with open(a.reader, "rb") as f: sha = hashlib.sha256(f.read()).hexdigest()
    with contextlib.redirect_stdout(io.StringIO()): lift = L.Lift(a.reader, device=a.device, amp=a.device.startswith("cuda"), **OPTS)      # the library prints the network configuration
    run(vol, umb, a.out, lift, roi, tuple(int(v) for v in a.shard.split("/")), a.column, meta=dict(volume=a.volume, voxel_um=a.um, reader_sha256=sha), workers=a.workers, dev=a.device)


if __name__ == "__main__":
    main()
