"""Checks of the packaged files: scrolls.tsv, the umbilicus files and every fetched reader checkpoint (argus-v3 is required, reader-v3 is optional):
size, SHA-256 and one synthetic crop on the CPU."""
import contextlib, hashlib, io, json, os, sys
import numpy as np, torch
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)
import ink3d_lift as L, ink3d_volume as V

rows = [l.rstrip("\n").split("\t") for l in open(f"{R}/scrolls.tsv")][1:]; assert len(rows) == 13
for s, um, *n, start, vol in rows:
    n = [int(v) for v in n]; start = int(start); u = json.load(open(f"{R}/umbilicus/umb_{s}.json"))
    assert V.P * float(um) <= 2500 and start == 2 * n[0] // 3 and vol == u["volume"] + "/0" and s in vol and f"-{um}um-" in vol
    for z in ((0, n[0]), (start, n[0])):
        c = V.umbilicus(u, [z], n)                                      # stops the program if the file does not fit the range or the volume
        assert all((0 <= c(q)).all() and (c(q) <= n[1:]).all() for q in range(z[0], z[1], 500))
print("13 scrolls: paths, sizes, crop size and umbilicus files agree")

import fetch_reader as FR
found = [r for r in sorted(FR.READERS) if os.path.exists(f"{R}/weights/{r}.pth")]
if "argus-v3" not in found: raise SystemExit("weights/argus-v3.pth is missing: run python fetch_reader.py first")
g = np.random.default_rng(0); y = np.arange(V.P)[None, :, None]         # wavy synthetic sheets, 24 voxels apart, normal along y
h = y + 4 * np.sin(np.arange(V.P) / 40)[None, None]; crop = np.clip(110 + 60 * np.cos(2 * np.pi * h / 24) + g.normal(0, 12, (V.P,) * 3), 1, 255).astype(np.uint8)
for r in found:
    w = f"{R}/weights/{r}.pth"; _, size, sha = FR.READERS[r]
    assert os.path.getsize(w) == size and hashlib.sha256(open(w, "rb").read()).hexdigest() == sha, f"{w}: wrong size or SHA-256"
    with contextlib.redirect_stdout(io.StringIO()): lift = L.Lift(w, device="cpu", amp=False, **V.OPTS)      # the library prints the network configuration
    p = lift.one(crop, np.array([0.0, 1.0, 0.0]))
    assert p.shape == (V.P,) * 3 and torch.isfinite(p).all() and 0 <= float(p.min()) and float(p.max()) <= 1 and float(lift.valid.max()) > 0.99
    print(f"{r} on a synthetic crop: mean {float(p.mean()):.4f}, maximum {float(p.max()):.4f}")
print("ALL OK")
