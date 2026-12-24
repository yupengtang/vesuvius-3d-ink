"""prep500.py ZIP OUTDIR SCROLL: points of the complete letters of GreenTomato5/herculaneum-strips (MIT labels, 23 December 2026) for letters500.py.
Plan, fixed before any score was computed:
  - letters: every box of class "char". They are put in a random order (seed 0) and taken until the lift needs 3,000 crops of 256 voxels; no letter is left out by eye.
  - pixels: the supervised pixels of the box (ink or certain background), every second pixel in both directions.
  - geometry: the tifxyz of the label set, unchanged (node (i, j) = pixel (4 i, 4 j)). Cells with an edge longer than 12 voxels are holes."""
import json, os, sys, zipfile
import numpy as np, tifffile, zarr
Z, OUT, S = sys.argv[1:4]; T = os.environ.get("TMPDIR", "/tmp") + "/" + S; zipfile.ZipFile(Z).extractall(T); D = [f"{T}/{d}" for d in os.listdir(T)][0]; q = os.path.basename(D); os.makedirs(OUT, exist_ok=True)
A = lambda f: zarr.open(tifffile.imread(f, aszarr=True), mode="r")
G = [A(f"{D}/{c}.tif") for c in "zyx"]; ink, sup = A(f"{D}/{q}_complete_inklabels.tif"), A(f"{D}/{q}_complete_supervision.tif"); print(q, "nodes", G[0].shape, "pixels", ink.shape)
B = [b for b in json.load(open(f"{D}/boxes.json"))["boxes"] if b["cls"] == "char"]; crops = set(); kept = 0; skip = []
for k in np.random.default_rng(0).permutation(len(B)):
    b = B[k]; x0, y0, x1, y1 = b["strip_box"]; n = [max(512, -(-(e - a + 128) // 128) * 128) // 4 for a, e in ((y0, y1), (x0, x1))]      # window in nodes, at least 64 pixels wider than the box
    o = [((a + e) // 2) // 4 - m // 2 for (a, e), m in zip(((y0, y1), (x0, x1)), n)]; lo = [max(v, 0) for v in o]; hi = [min(v + m + 1, G[0].shape[i]) for i, (v, m) in enumerate(zip(o, n))]
    P = np.full((n[0] + 1, n[1] + 1, 3), -1, np.float32); w = tuple(slice(a - v, e - v) for a, e, v in zip(lo, hi, o)); P[w] = np.stack([np.asarray(g[lo[0]:hi[0], lo[1]:hi[1]]) for g in G], -1)
    v = (P > 0).all(-1); e0, e1 = np.linalg.norm(np.diff(P, axis=0), axis=-1), np.linalg.norm(np.diff(P, axis=1), axis=-1)
    cell = v[:-1, :-1] & v[1:, :-1] & v[:-1, 1:] & v[1:, 1:] & (np.maximum(e0[:, :-1], e0[:, 1:]) < 12) & (np.maximum(e1[:-1], e1[1:]) < 12)
    yy, xx = np.mgrid[y0:y1:2, x0:x1:2]; s = np.asarray(sup[y0:y1, x0:x1])[::2, ::2] > 0; l = np.asarray(ink[y0:y1, x0:x1])[::2, ::2] > 0; gy, gx = yy[s] - 4 * o[0], xx[s] - 4 * o[1]; ok = cell[gy // 4, gx // 4]; gy, gx, l = gy[ok], gx[ok], l[s][ok]
    if l.sum() < 200 or (~l).sum() < 200: skip.append((b["id"], int(l.sum()), int((~l).sum()))); continue
    fy, fx = (gy % 4 / 4)[:, None], (gx % 4 / 4)[:, None]; i, j = gy // 4, gx // 4; p = (P[i, j] * (1 - fy) + P[i + 1, j] * fy) * (1 - fx) + (P[i, j + 1] * (1 - fy) + P[i + 1, j + 1] * fy) * fx
    new = {tuple(int(t) for t in (c - np.array(f)) * 128) for c in np.unique(np.floor(p / 128).astype(int), axis=0) for f in np.ndindex(2, 2, 2)}
    if len(crops | new) > 3000: break
    crops |= new; np.savez(f"{OUT}/{S}_{kept:03d}.npz", P=P, cell=cell, zyx=p.astype(np.float32), ink=l, gyx=np.stack([gy, gx], -1).astype(np.int32), name=b["name"], id=b["id"], winding=b["winding"]); kept += 1
    if kept <= 3: print(b["name"], b["winding"], "window", n, "edge medians", np.median(e0[:, :-1][cell]).round(2), np.median(e1[:-1][cell]).round(2), "cells ok", cell.mean().round(3), "points", len(l), "ink", l.mean().round(3), "z", int(p[:, 0].mean()))
print(S, "letters", kept, "of", len(B), "crops", len(crops), "skipped", skip)
