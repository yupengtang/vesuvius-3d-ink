"""ds_band.py L0.zarr L1.zarr Z0 Z1 SHAPE_Z,SHAPE_Y,SHAPE_X: add the 2x2x2 mean of L0[z0:z1] (uint8 ink, full volume grid) to the level-1
array L1.zarr/1 (created if missing). Chunks are 128^3; one file (shard) holds 256 x 1024 x 1024 voxels, so a scroll is a few hundred
files. The attributes of L0 are kept, plus "level": 1. z0 must be a multiple of 512, so that every shard is written once."""
import sys

import numpy as np
import zarr

l0, l1, z0, z1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
S = [int(v) for v in sys.argv[5].split(",")]
assert z0 % 512 == 0, "z0 must be a multiple of 512"
a, g, shp = zarr.open_array(l0 + "/0", mode="r"), zarr.open_group(l1, mode="a"), tuple((s + 1) // 2 for s in S)
z1 = min(z1, S[0])
b = g["1"] if "1" in g else g.create_array("1", shape=shp, chunks=(128,) * 3, shards=(256, 1024, 1024), dtype="u1", fill_value=0)
new, old = {**dict(zarr.open_group(l0, mode="r").attrs), "level": 1, "downsample": "mean 2x2x2 of level 0"}, g.attrs.get("roi_zyx")
if new.get("roi_zyx"):                                                # only the slices reduced in this call
    new["roi_zyx"] = [[max(new["roi_zyx"][0][0], z0), min(new["roi_zyx"][0][1], z1)], *new["roi_zyx"][1:]]
if old and new.get("roi_zyx"):                                        # range of all bands written, not the last one
    new["roi_zyx"] = [[min(p[0], q[0]), max(p[1], q[1])] for p, q in zip(old, new["roi_zyx"])]
g.attrs.update(new)
for s in range(z0, z1, 512):
    e = min(s + 512, z1)
    buf = np.zeros(((e - s + 1) // 2,) + shp[1:], np.uint8)
    for z in range(s, e, 64):
        x = np.asarray(a[z:min(z + 64, e)]).astype(np.uint16)
        x = np.pad(x, [(0, n % 2) for n in x.shape])
        y = np.rint(x.reshape(x.shape[0] // 2, 2, x.shape[1] // 2, 2, x.shape[2] // 2, 2).mean((1, 3, 5))).astype(np.uint8)
        buf[(z - s) // 2:(z - s) // 2 + len(y), :y.shape[1], :y.shape[2]] = y
    b[s // 2:s // 2 + len(buf)] = buf
    print("level 1 written for z", s, e, flush=True)
