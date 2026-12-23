"""Checks of umb_from_ct.py and of the files it made (CPU).

1. A synthetic scroll slice, flattened and bent, so that the normals alone would put the centre far outside: the centre must be found on its middle line.
   Along the flat part of the slice (450 pixels to either side) every point of that line is an equally good centre, so the position there is only required to lie on the flat part.
2. Every centre in the reserved third of the 13 scrolls lies inside the outline of the scroll, seen in the CT at level 4 (reads about 60 MB from S3), with a tolerance of one step of
   the candidate grid (100 voxels). Slices without papyrus are left out: NO_PAPYRUS gives the first one per scroll, found by viewing the slices (see README.md, "Time, memory, storage")."""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, zarr
from scipy.ndimage import distance_transform_edt
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)
import umb_from_ct as U
NO_PAPYRUS = dict(PHerc0268=13800, PHerc0358=14600, PHerc0800=23400, PHerc1218=22600, PHerc1447=23800)

y, x = np.mgrid[0:600, 0:1500].astype(float); mid = 250 + 120 * ((x - 750) / 700) ** 2; e = np.maximum(np.abs(x - 750) - 450, 0); d = np.hypot((y - mid) / np.sqrt(1 + (240 * (x - 750) / 700 ** 2) ** 2), e)
im = np.where(d < 190, 110 + 60 * np.cos(2 * np.pi * d / 7) + np.random.default_rng(0).normal(0, 12, d.shape), 0).clip(0, 255).astype(np.float32); c, J = U.costs(im, 4); b = c[J.argmin()] / 4
off = abs(b[0] - (250 + 120 * ((b[1] - 750) / 700) ** 2)) * 4; print(f"synthetic slice: centre {off:.0f} voxels from the middle line, scroll radius {190 * 4} voxels"); assert off < 150 and abs(b[1] - 750) <= 450

rows = [l.rstrip("\n").split("\t") for l in open(f"{R}/scrolls.tsv")][1:]; bad = total = 0
for s, um, nz, ny, nx, start, vol in rows:
    v = zarr.open_array(vol[:-1] + "4", mode="r", storage_options={"anon": True}); cp = [q for q in json.load(open(f"{R}/umbilicus/umb_{s}.json"))["control_points"][1:-1] if q["z"] >= int(start)]; m = len(cp); cp = [q for q in cp if q["z"] < NO_PAPYRUS.get(s, 1e9)]

    def outside(q):
        k = min(int(q["z"]) // 16, v.shape[0] - 1); D = distance_transform_edt(~U.outline(v[k], 16)) * 16; i, j = (min(int(q[a]) // 16, n - 1) for a, n in zip("yx", D.shape)); return D[i, j]
    with ThreadPoolExecutor(8) as ex: o = list(ex.map(outside, cp))
    n = sum(t > 100 for t in o); bad += n; total += len(o); print(f"{s}: {len(o)} centres in the reserved third, {n} outside the outline; {m - len(cp)} slices without papyrus left out")
assert bad == 0; print(f"{total} centres\nALL OK")
