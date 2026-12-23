"""distance between the mesh-based umbilicus (dev only) and the packaged CT-only file, over the z range of the labels"""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
def L(f): return np.array(sorted((c["z"], c["y"], c["x"]) for c in json.load(open(f))["control_points"]))
for s, zr in (("0841", (12944, 15603)), ("1447", (11103, 14490))):
    a, b = L(f"{H}/umb_mesh_{s}.json"), L(f"{H}/../umbilicus/umb_PHerc{s}.json"); z = np.arange(zr[0], zr[1] + 1, 50)
    pa, pb = (np.stack([np.interp(z, u[:, 0], u[:, j]) for j in (1, 2)], -1) for u in (a, b)); d = np.linalg.norm(pa - pb, axis=1)
    print(s, "median", round(float(np.median(d))), "min", round(float(d.min())), "max", round(float(d.max())))
