"""Checks of tools/fix_mesh_frame.py on a small synthetic tifxyz (CPU, no download).

1. The three embedded matrices map the test point of MESH_FRAME_PHerc1447.md to the listed coordinates (1e-6 voxels, float64).
2. On a synthetic mesh in the older frame with some missing points: the written x/y/z equal the matrix applied to the input (float32
   storage), missing points stay (-1, -1, -1), meta.json gets the new bbox and the scale divided by the scale of the transform.
3. Forward and --inverse return the input to within 1e-3 voxels.
4. --matrix auto picks the matrix from the id in the path and refuses an unknown id; --transform gives the same result as the
   embedded matrix and cannot be combined with --matrix."""
import json, os, subprocess, sys, tempfile
import numpy as np, tifffile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TOOL = os.path.join(R, "tools", "fix_mesh_frame.py")
sys.path.insert(0, os.path.join(R, "tools"))
import fix_mesh_frame as F

P = np.array([5662.0, 3770.0, 22669.0])
NEW = {"ten": [3626.677018853139, 5152.300541793001, 5135.385889705809],
       "eleven": [3628.082776159412, 5155.594685103088, 5134.80684466142],
       "205333": [3635.9483616411276, 5131.140763877471, 5143.827476062139]}
for k, v in NEW.items():
    A = np.array(F.MATRICES[k]); e = np.abs(A[:, :3] @ P + A[:, 3] - v).max(); s = np.linalg.det(A[:, :3])
    print(f"matrix {k}: test point error {e:.1e}, determinant {s:.6f} (scale {s ** (1 / 3):.6f})"); assert e < 1e-6 and s > 0


def run(*args, ok=True):
    r = subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True)
    assert (r.returncode == 0) == ok, (args, r.stdout, r.stderr)


def load(d):
    return np.stack([tifffile.imread(os.path.join(d, c + ".tif")) for c in "xyz"], -1).astype(np.float64), json.load(open(os.path.join(d, "meta.json")))


def write(d, G):
    os.makedirs(d, exist_ok=True)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(os.path.join(d, c + ".tif"), G[..., i].astype(np.float32))
    json.dump({"format": "tifxyz", "type": "seg", "scale": [0.05, 0.05], "bbox": [[0, 0, 0], [1, 1, 1]]}, open(os.path.join(d, "meta.json"), "w"))


# synthetic sheet in the older frame: 30 x 40 points, 20 voxels apart, around the test point, a bent surface, 50 missing points
i, j = np.mgrid[0:30, 0:40].astype(float)
G = np.stack([P[0] + 20 * (j - 20), P[1] + 20 * (i - 15) + 0.01 * (j - 20) ** 2, P[2] + 3 * (i - 15) + 2 * np.sin(j / 5)], -1)
G[15, 20] = P; miss = np.zeros(G.shape[:2], bool); miss[np.random.default_rng(0).choice(G.shape[0], 50), np.random.default_rng(1).choice(G.shape[1], 50)] = True
miss[15, 20] = False; G[miss] = -1; G = G.astype(np.float32).astype(np.float64)

with tempfile.TemporaryDirectory() as T:
    src = os.path.join(T, "20250502183421-on-20250521151220-8.64um.tifxyz"); write(src, G)
    for k in NEW:
        out, back = os.path.join(T, "out_" + k), os.path.join(T, "back_" + k)
        run(src, out, "--matrix", k); N, meta = load(out)
        A = np.array(F.MATRICES[k]); s = np.linalg.det(A[:, :3]) ** (1 / 3); want = (G @ A[:, :3].T + A[:, 3]).astype(np.float32)
        assert np.array_equal(N[~miss], want[~miss]) and (N[miss] == -1).all(), k
        assert np.abs(N[15, 20] - NEW[k]).max() < 1e-3
        assert np.allclose(meta["scale"], [0.05 / s] * 2) and np.allclose(meta["bbox"], [N[~miss].min(0), N[~miss].max(0)])
        run(out, back, "--matrix", k, "--inverse"); B, mb = load(back); e = np.abs(B[~miss] - G[~miss]).max()
        assert e < 1e-3 and (B[miss] == -1).all() and np.allclose(mb["scale"], [0.05, 0.05]), (k, e)
        print(f"{k}: {int((~miss).sum())} points moved, {int(miss.sum())} missing kept, scale {meta['scale'][0]:.5f}, round trip max error {e:.1e}")

    run(src, os.path.join(T, "auto")); assert "matrix ten" in load(os.path.join(T, "auto"))[1]["frame_note"]
    src2 = os.path.join(T, "20250502205333-on-20250521151220-8.64um.tifxyz"); write(src2, G)
    run(src2, os.path.join(T, "auto2")); assert "matrix 205333" in load(os.path.join(T, "auto2"))[1]["frame_note"]
    src3 = os.path.join(T, "20250702235910-on-20250521151220-8.64um.tifxyz"); write(src3, G)
    run(src3, os.path.join(T, "auto3"), ok=False)
    J = os.path.join(T, "m.json"); json.dump({"x": {"matrix_xyz": F.MATRICES["ten"] + [[0, 0, 0, 1]]}}, open(J, "w"))
    run(src3, os.path.join(T, "tr"), "--transform", J, "--key", "x"); assert np.array_equal(load(os.path.join(T, "tr"))[0], load(os.path.join(T, "out_ten"))[0])
    run(src, os.path.join(T, "both"), "--transform", J, "--key", "x", "--matrix", "ten", ok=False)
    print("auto choice, unknown id, --transform and the option conflict behave as documented")
print("ALL OK")
