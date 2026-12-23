"""test_ink_on_surface.py: ink_on_surface.py on a synthetic volume whose value is known at every point. No network, no GPU."""
import json, os, subprocess, sys, tempfile
import numpy as np, tifffile, zarr
HERE = os.path.dirname(os.path.abspath(__file__)); TOOL = os.path.join(HERE, "..", "ink_on_surface.py"); SCAN = "20250101000000"
with tempfile.TemporaryDirectory() as t:
    sh = (150, 200, 180); z, y, x = np.meshgrid(*(2 * np.arange(n) + .5 for n in sh), indexing="ij"); f = lambda z, y, x: 20 + z * .2 + y * .1 + x * .3          # level-1 voxel i covers CT voxels 2i and 2i+1: centre 2i + 0.5
    g = zarr.open_group(f"{t}/S.zarr", mode="w", zarr_format=3); a = g.create_array("1", shape=sh, chunks=(64,) * 3, dtype="uint8", fill_value=0); v = np.rint(f(z, y, x)).astype(np.uint8); v[120:] = 0; a[:] = v; g.attrs["volume"] = f"s3://b/S/volumes/{SCAN}-9um.zarr/0"
    r, c = np.meshgrid(np.arange(14), np.arange(15), indexing="ij"); Z, Y, X = 40. + 17 * r, 90. + 1.5 * r + 2 * c, 30. + 20 * c; bad = (r == 3) & (c == 4)
    def surface(name, meta):
        d = f"{t}/{name}"; os.makedirs(d)
        for n, q in (("x", X), ("y", Y), ("z", Z)): tifffile.imwrite(f"{d}/{n}.tif", np.where(bad, -1, q).astype(np.float32))
        json.dump(meta, open(f"{d}/meta.json", "w")); return d
    run = lambda d, *e: subprocess.run([sys.executable, TOOL, d, f"{t}/S.zarr", f"{t}/o.tif", *e], capture_output=True, text=True)
    p = run(surface(f"a-on-{SCAN}-9um.tifxyz", {"scale": [.05, .05]})); assert p.returncode == 0, p.stderr; o = tifffile.imread(f"{t}/o.tif").astype(float); H, W = o.shape; print(p.stdout.strip())
    R, C = np.meshgrid(np.arange(H) * 14 / H, np.arange(W) * 15 / W, indexing="ij"); R, C = np.clip(R, 0, 13), np.clip(C, 0, 14); zz, yy, xx = 40 + 17 * R, 90 + 1.5 * R + 2 * C, 30 + 20 * C
    hole = (np.minimum(R.astype(int), 12) >= 2) & (np.minimum(R.astype(int), 12) <= 3) & (np.minimum(C.astype(int), 13) >= 3) & (np.minimum(C.astype(int), 13) <= 4); inside = (zz < 232) & ~hole
    err = np.abs(o - f(zz, yy, xx))[inside].max(); assert err < 1.6, err; assert (o[hole] == 0).all(); assert (o[(zz > 244) & ~hole] == 0).all(); print(f"largest error {err:.2f} of 255; missing points and the range without data are 0")
    q = run(surface("b-on-20260101000000-9um.tifxyz", {})); assert q.returncode and "scan 20260101000000" in q.stderr, q.stderr
    q = run(surface("c", {"volume": "x/volumes/20260101000000-2um.zarr"})); assert q.returncode and "20260101000000" in q.stderr; assert run(f"{t}/c", "--force").returncode == 0; print("a surface of another scan is refused")
    q = run(surface(f"20250502205333-on-{SCAN}-9um.tifxyz", {})); assert q.returncode and "MESH_FRAME" in q.stderr; d = surface("d", {}); os.remove(f"{d}/meta.json"); assert run(d).returncode == 0; print("a mesh of the older PHerc1447 frame is refused; a surface without meta.json is read")
print("ALL OK")
