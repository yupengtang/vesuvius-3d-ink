"""Synthetic checks of ink3d_volume.py with a stub in place of the network: against a brute-force reference (every lattice crop of the
whole volume, blended), for an unaligned ROI, several shards, a restart after a deleted block, and reads at the volume border."""
import os, sys, tempfile, json
import numpy as np, torch, zarr
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ink3d_volume as V

class Stub:
    """depends on the crop's content, on the position inside the crop and on the direction, so a wrong offset shows; valid varies too"""
    ramp = torch.stack(torch.meshgrid(*[torch.arange(V.P).float() / V.P] * 3, indexing="ij")); calls = 0
    def one(self, c, d):
        Stub.calls += 1; x = torch.as_tensor(np.ascontiguousarray(c)).float() / 255; self.valid = (self.ramp[1] + self.ramp[2] > 0.3).float() * (0.5 + 0.5 * self.ramp[0])
        return (0.5 * x + 0.1 * (self.ramp[0] + 0.5 * self.ramp[1] + 0.25 * self.ramp[2]) + 0.1 * (1 + float(d[1]) - 0.5 * float(d[2]))) * (x > 0) * self.valid

rng = np.random.default_rng(0); sh = (420, 390, 460); vol = rng.integers(1, 255, sh, dtype=np.uint8); vol[:, :60] = 0; vol[300:, :, 350:] = 0
umb = {"control_points": [{"z": 400, "x": 230, "y": 190}, {"z": 0, "x": 200, "y": 180}]}; tmp = tempfile.mkdtemp(); st = int(sys.argv[1]) if len(sys.argv) > 1 else 128
za = zarr.open_array(f"{tmp}/v", mode="w", shape=sh, chunks=(128,) * 3, dtype="uint8", zarr_format=2); za[:] = vol; za = zarr.open_array(f"{tmp}/v", mode="r")
cp = sorted((c["z"], c["y"], c["x"]) for c in umb["control_points"]); pad = np.pad(vol, V.P)
g = np.exp(-0.5 * ((np.arange(V.P) - (V.P - 1) / 2) / (V.P * V.SIGMA)) ** 2); win = np.maximum(g[:, None, None] * g[None, :, None] * g[None, None], 1e-3)
acc, ws = np.zeros(sh), np.zeros(sh)
for s in np.ndindex(*(len(range(-((V.P - 1) // st) * st, n, st)) for n in sh)):
    s = [-((V.P - 1) // st) * st + i * st for i in s]; c = pad[tuple(slice(v + V.P, v + 2 * V.P) for v in s)]
    if (c > 0).mean() < 0.05: continue
    z = s[0] + 128; u = [np.interp(z, [p[0] for p in cp], [p[k] for p in cp]) for k in (1, 2)]; d = np.array([0, s[1] + 128 - u[0], s[2] + 128 - u[1]]); m = np.linalg.norm(d); d = d / m if m > 1 else np.array([0, 0, 1.0])
    S = Stub(); p = S.one(c, d).numpy(); vd = S.valid.numpy(); lo = [max(v, 0) for v in s]; hi = [min(v + V.P, n) for v, n in zip(s, sh)]
    A = tuple(slice(a, b) for a, b in zip(lo, hi)); C = tuple(slice(a - v, b - v) for a, b, v in zip(lo, hi, s)); acc[A] += (p * win)[C]; ws[A] += (win * vd)[C]
ref = np.clip(np.round(255 * acc / np.maximum(ws, 1e-3 * win.max())), 0, 255).astype(int)

def check(name, roi, n, column, out):
    for i in range(n): V.run(za, umb, out, Stub(), roi, (i, n), column, st, 0.05, {"volume": "test"}, 4, "cpu")
    a = np.asarray(zarr.open_group(out, mode="r")["0"][:]).astype(int); R = tuple(slice(*r) for r in roi); e = np.abs(a[R] - ref[R]).max(); mask = np.ones(sh, bool); mask[R] = False; rest = a[mask].max() if mask.any() else 0
    print(f"{name}: max difference {e}, outside the ROI {rest}"); assert a.shape == sh and e <= 1 and rest == 0
full = [(0, n) for n in sh]
check("whole volume", full, 1, 12, f"{tmp}/a"); whole = Stub.calls
check("whole volume, 3 shards, columns of 1 chunk", full, 3, 1, f"{tmp}/b")
check("unaligned ROI, 2 shards", [(131, 377), (70, 301), (5, 333)], 2, 2, f"{tmp}/c")
za2 = zarr.open_array(f"{tmp}/b/0", mode="r+"); za2[128:, 128:256, 128:256] = 0
with open(f"{tmp}/b/done/1_1", "w") as f: f.write("0")
k = Stub.calls; check("restart of one column from layer 1", full, 1, 1, f"{tmp}/b"); print("crops rerun", Stub.calls - k); assert 0 < Stub.calls - k < whole / 2
for nm, f in (("settings", lambda: V.run(za, umb, f"{tmp}/b", Stub(), full, (0, 1), 2, st, 0.05, {"volume": "test"}, 4, "cpu")), ("short umbilicus", lambda: V.umbilicus({"control_points": [{"z": 0, "y": 1, "x": 1}]}, [(0, 5000)], (5000, 10, 10))), ("range", lambda: V.parse_range("5000", 6000))):
    try: f()
    except SystemExit as e: print("refused:", nm, "|", str(e)[:80])
    else: raise AssertionError(nm)
print("ALL OK")
