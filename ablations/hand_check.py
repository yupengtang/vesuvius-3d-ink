"""hand_check.py: do the labelled surfaces have the handedness that the lift assumes?

A label image has its right (columns) and down (rows) directions in the CT frame. In right-handed x, y, z, an image seen from the umbilicus
side has (right x down) . outward > 0. This is the frame of ink3d_lift.py with mirror=False, up to a rotation in the plane of the tile.
Kappa, epsilon and nu read correctly in the label images of both scrolls, so a share near 1 confirms the frame. CPU, a few seconds.
"""
import json, os
import numpy as np, tifffile
W = os.environ.get("INK3D_WORK", ".")                                     # working folder of the development runs (set INK3D_WORK)
for boxes, umb in (("data/boxes_1447.txt", "umb_PHerc1447.json"), ("boxes_0841.txt", "umb_PHerc0841.json")):
    U = np.array(sorted((c["z"], c["y"], c["x"]) for c in json.load(open(f"{W}/umb_release/{umb}"))["control_points"]))
    for l in open(f"{W}/{boxes}"):
        if not l.strip() or l[0] == "#": continue
        name, seg, box = l.split()[:3]; s = json.load(open(f"{seg}/meta.json"))["scale"][0]
        a, b, c, d = (int(int(v) * s) for v in box.split(","))
        G = np.stack([tifffile.imread(f"{seg}/{k}.tif").astype(float) for k in "xyz"], -1)[a:b + 1, c:d + 1]; ok = (G > 0).all(-1)
        m = ok[1:-1, 1:-1] & ok[2:, 1:-1] & ok[:-2, 1:-1] & ok[1:-1, 2:] & ok[1:-1, :-2]
        down, right, P = (G[2:, 1:-1] - G[:-2, 1:-1])[m], (G[1:-1, 2:] - G[1:-1, :-2])[m], G[1:-1, 1:-1][m]
        out = np.stack([P[:, 0] - np.interp(P[:, 2], U[:, 0], U[:, 2]), P[:, 1] - np.interp(P[:, 2], U[:, 0], U[:, 1]), 0 * P[:, 0]], -1)
        print(name, box, "mesh points", int(m.sum()), "share seen from the umbilicus side", round(float(((np.cross(right, down) * out).sum(-1) > 0).mean()), 4), flush=True)
