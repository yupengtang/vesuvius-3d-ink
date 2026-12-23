# Result files of ABLATIONS.md

Each JSON file is the output of one scoring job named in the Job column of [ABLATIONS.md](../ABLATIONS.md). Files ending in `_0841` or `_1447` hold one scroll; `e1.json`, `e2.json` and `e4_0841.json` hold PHerc0841 and `e1447.json` holds PHerc1447.

Each file maps a variant name to its results:

- one entry per labelled region, `[AUC on the surface layer, AUC on the mean of the layers from -2 to +2]`;
- `pooled`: the same two AUCs over all regions of the scroll (the tables use `pooled[0]` unless they say otherwise);
- `ap`: average precision on the mean of the layers from -2 to +2;
- `profile_ink`, `profile_bg`, `offsets`: mean score at labelled ink and at labelled background at each offset along the normal;
- `loc`, `crops`, `s_per_crop`: as defined in ABLATIONS.md.

Older files do not have every key.

Scripts:

- `lift_eval.py`: the scoring program, version of 14 December, as run on the cluster. It reads the labelled meshes with a development module (`onmesh_lift.mesh_points`) that is not part of this package.
- `labside2.py`: counts the labelled points whose normal points away from one umbilicus and towards the other (job 7865114, section 10). It reads the working folder from the environment variable `INK3D_WORK` and needs the labelled meshes with their label masks, the lists of labelled regions and the development module `onmesh_lift`, which are not part of this package.
- `mesh_reader.py`: the readers on renders of the labelled meshes (section 13); it needs the same files as `labside2.py`. Its result files `mesh_reader_*.json` hold one AUC per region, `pooled`, `ap` and the number of scored pixels (`pixels`), all on the prediction at the surface. `mesh_reader_0841.json` and `mesh_reader_1447.json` use tiles of 256 pixels every 128 pixels and include the reversed layer order. The files ending in `_s64` use tiles of 256 pixels every 64 pixels (`STRIDE=64 USED_ONLY=1`) and give the main table of section 13. The files ending in `_t384` use tiles of 384 pixels every 192 pixels, with Reader v3 only (`TILE=384 STRIDE=192 USED_ONLY=1`).
- `hand_check.py`: tests on the labelled surfaces that the handedness of the lift is the physical one (section 1). It needs the labelled meshes, like `labside2.py`.
- `lift_view.py`, `compare_render.py`: the lift read on a public segment, and its agreement with the open-data render of the same reader (WRITEUP.md, "Check against public labels"). Results in `public_0211.json` and `public_0343.json`. `lift_view.py` needs `onmesh_lift` too.
- `umb_dist.py`: median distance between the two umbilicus sources over the z range of the labels (section 10). It runs from this folder.
- `umb_mesh_0841.json`, `umb_mesh_1447.json`: the umbilicus centres fitted to the normals of the labelled meshes, used during development. The packaged centres are in `../umbilicus/`.

The volume check of section 6 (job 7697530) has no JSON file; its two AUCs come from the log of that job.
