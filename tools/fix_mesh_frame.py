"""fix_mesh_frame.py IN OUT [--matrix auto|ten|eleven|205333] [--transform FILE --key KEY] [--inverse]

Moves a tifxyz mesh (folder with x.tif, y.tif, z.tif, meta.json) with a 3 x 4 matrix and writes a new tifxyz folder OUT.

Made for the eleven PHerc1447 meshes of 2 May 2025 that are published as "<id>-on-20250521151220-8.64um.tifxyz" but whose
coordinates are in an older frame (MESH_FRAME_PHerc1447.md). The matrices below map those coordinates onto volume
20250521151220 (8.64 um). They act on level-0 voxel coordinates (x, y, z) as stored in the tifxyz files:
new = A @ (x, y, z) + t. A point is missing when all three of its coordinates are -1; missing points stay -1. The
transform is a proper rotation with a uniform scale s, so the orientation of the mesh normal is kept. One grid step then
covers s times as many voxels, so the "scale" of meta.json is divided by s (0.05 becomes about 0.0548 with `ten`).
`--inverse` maps the other way.

  ten     similarity fitted to the ten "20250502..." auto-grown meshes (new z about 3000 to 7200)
  eleven  similarity fitted to the ten and 20250502205333 (for other data in the same older frame)
  205333  own similarity of 20250502205333
  auto    205333 if the input path names 20250502205333, ten if it names one of the ten, an error otherwise

Any other matrix can be given as a JSON file with `--transform FILE --key KEY` (FILE[KEY]["matrix_xyz"], 3 x 4 or 4 x 4),
instead of --matrix.
Needs numpy and tifffile."""
import argparse, json, os, sys

import numpy as np
import tifffile

TEN = ["20250502180708", "20250502180748", "20250502182142", "20250502182456", "20250502183138",
       "20250502183421", "20250502184201", "20250502184658", "20250502184845", "20250502185519"]
MATRICES = {                                                          # matrix_xyz of reg1447_transform.json, rows x, y, z
    "ten": [
        [-0.0025139681263640907, 0.9118672453750715, -0.0010648341062767007, 227.31031567577975],
        [0.9118291327126611, 0.00252367430982146, 0.008401839070111657, -210.45154965447455],
        [0.008404748422273393, -0.0010416215205819757, -0.9118320033448479, 25762.044801095846],
    ],
    "eleven": [
        [-0.0037963506200137816, 0.9145518151955122, -0.0007105533859704742, 217.82490478941372],
        [0.9145228967150901, 0.0038019058022453656, 0.007304569640492347, -202.35443015253804],
        [0.007307458335965415, -0.0006802032160821555, -0.9145305233931676, 25827.48881648753],
    ],
    "205333": [
        [-0.0036997152353786637, 0.912960126128602, 0.00047496081553478436, 204.26958707165386],
        [0.9129480085552875, 0.0036972055562895477, 0.004729664610930356, -159.12609257495842],
        [0.004727701707433478, 0.0004941170647669677, -0.9129553713441974, 25810.981720662086],
    ],
}


def pick(path, name):
    if name != "auto":
        return name
    if "20250502205333" in path:
        return "205333"
    if any(s in path for s in TEN):
        return "ten"
    sys.exit("cannot tell which matrix fits %s: give --matrix ten, eleven or 205333" % path)


def move(src, dst, M, note):
    G = np.stack([tifffile.imread(os.path.join(src, c + ".tif")) for c in "xyz"], -1).astype(np.float64)
    ok = ~(G == -1).all(-1)                                           # tifxyz marks missing points with (-1, -1, -1)
    N = G @ M[:3, :3].T + M[:3, 3]
    N[~ok] = -1
    os.makedirs(dst, exist_ok=True)
    for i, c in enumerate("xyz"):
        tifffile.imwrite(os.path.join(dst, c + ".tif"), N[..., i].astype(np.float32))
    meta = json.load(open(os.path.join(src, "meta.json")))
    q = N[ok]
    if len(q):
        meta["bbox"] = [q.min(0).tolist(), q.max(0).tolist()]
    s = abs(np.linalg.det(M[:3, :3])) ** (1 / 3)                     # uniform scale of the transform
    meta["scale"] = [v / s for v in meta.get("scale", [0.05, 0.05])]  # grid points per voxel of the new frame
    meta["frame_note"] = note
    json.dump(meta, open(os.path.join(dst, "meta.json"), "w"), indent=2)
    return int(ok.sum()), q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--matrix", default="auto", choices=["auto", "ten", "eleven", "205333"])
    ap.add_argument("--transform"); ap.add_argument("--key")
    ap.add_argument("--inverse", action="store_true")
    a = ap.parse_args()
    if a.transform and a.matrix != "auto":
        sys.exit("give either --matrix or --transform")
    if a.transform:
        if not a.key:
            sys.exit("--transform needs --key")
        name = "%s[%s]" % (os.path.basename(a.transform), a.key)
        A = np.array(json.load(open(a.transform))[a.key]["matrix_xyz"], np.float64)[:3]
    else:
        name = pick(os.path.abspath(a.src), a.matrix)
        A = np.array(MATRICES[name], np.float64)
    M = np.eye(4); M[:3] = A
    if a.inverse:
        M = np.linalg.inv(M)
    note = "moved by fix_mesh_frame.py with matrix %s%s" % (name, " (inverse)" if a.inverse else "")
    n, q = move(a.src, a.dst, M, note)
    print("%s -> %s: matrix %s%s, %d valid points" % (a.src, a.dst, name, " inverse" if a.inverse else "", n))
    if n:
        print("new range x %.0f-%.0f, y %.0f-%.0f, z %.0f-%.0f" % tuple(np.stack([q.min(0), q.max(0)], 1).ravel()))


if __name__ == "__main__":
    main()
