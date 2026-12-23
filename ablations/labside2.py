"""labelled points whose side (towards / away from the umbilicus) differs between the mesh-based umbilicus and the packaged CT-only file
(ABLATIONS.md, section 10; the packaged files are the ones used by the AUC runs 7746218, 7771147 and 7802570)"""
import sys, json, os, numpy as np, zarr
W = os.environ.get("INK3D_WORK", "."); sys.path.insert(0, f"{W}/dev")      # working folder of the development runs (set INK3D_WORK)
from onmesh_lift import mesh_points
def L(f): return np.array(sorted((c["z"], c["y"], c["x"]) for c in json.load(open(f))["control_points"]))
for f, a, b in ((f"{W}/boxes_0841.txt", f"{W}/umb_0841.json", f"{W}/umb_release/umb_PHerc0841.json"),
                (f"{W}/data/boxes_1447.txt", f"{W}/umb_1447.json", f"{W}/umb_release/umb_PHerc1447.json")):
    ua, ub = L(a), L(b); T = F = 0
    for l in open(f):
        if not l.strip(): continue
        nm, seg, box = l.split()[:3]; r0, r1, c0, c1 = map(int, box.split(",")); P, n, ok = mesh_points(seg, [r0, r1, c0, c1])
        sup = np.asarray(zarr.open(f"{seg}/{nm}_supervision_mask.zarr", mode="r")["0"][0, r0:r1, c0:c1]) > 0
        m = sup & ok; m[1::2] = False; m[:, 1::2] = False; p, q = P[m][:, ::-1], n[m][:, ::-1]; s = []
        for u in (ua, ub):
            c = np.stack([np.interp(p[:, 0], u[:, 0], u[:, j]) for j in (1, 2)], -1); s.append(((p[:, 1:] - c) * q[:, 1:]).sum(1) > 0)
        d = int((s[0] != s[1]).sum()); T += int(m.sum()); F += d
        print("LAB", nm, box, "pixels", int(m.sum()), "side differs", d, flush=True)
    print("LABTOTAL", os.path.basename(f), os.path.basename(b), T, "points whose side differs", F, round(F / max(T, 1), 5), flush=True)
