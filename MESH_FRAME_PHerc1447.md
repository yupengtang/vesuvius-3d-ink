# Eleven PHerc1447 meshes in an older frame, and the transforms that place them

Yupeng Tang

Eleven public segment meshes of PHerc1447 are published as `<id>-on-20250521151220-8.64um.tifxyz`, but their coordinates are not in the
frame of volume 20250521151220 (8.64 um). They are good meshes in another frame. One similarity transform per group maps them onto the
papyrus sheets of the current volume to about one voxel. This note gives the evidence, the full matrices, the checks, the list of
objects and what the corrected meshes show. `tools/fix_mesh_frame.py` applies the matrices to a tifxyz mesh.

## Earlier and parallel work

That these meshes do not fit the volume was reported before this note:

- kadenpool, villa issue [#1730](https://github.com/ScrollPrize/villa/issues/1730) (8 September 2026): the same eleven segments are dated before the scan they
  name, eight of them run past the end of the volume, and they were probably traced on an earlier scan.
- CVasilopoulos, in villa issue [#1875](https://github.com/ScrollPrize/villa/issues/1875) (24 September 2026): of the ten, only 7.5 to 56.7 % of the cells lie on scan data; 20250502205333 has 100 % there.
- Mickey123123, [vesuvius-mesh-rescue](https://github.com/Mickey123123/vesuvius-mesh-rescue) (21 December 2026): registered all eleven to the CT with a separate method, two days before
  this note was published, and offers the corrected meshes for download with a viewer. I learned of it after publishing this note.

This note adds the matrices for direct use, the finding that 20250502205333 is misplaced although all of its cells lie on scan data, the
sweep over all public meshes, and checks against the CT normals, the m7 surface prediction and a second implementation.

## The meshes

Target volume: `s3://vesuvius-challenge-open-data/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr`.
Each mesh is the folder `s3://vesuvius-challenge-open-data/PHerc1447/segments/<segment>/mesh/<id>-on-20250521151220-8.64um.tifxyz`
(also over HTTPS at `https://vesuvius-challenge-open-data.s3.amazonaws.com/...`).

| id | segment folder | matrix | valid points | z after correction | area after correction (cm2) |
|---|---|---|---|---|---|
| 20250502180708 | 20250502180708-auto_grown_20250502160708188 | ten | 11,623 | 3326 to 5617 | 2.76 |
| 20250502180748 | 20250502180748-auto_grown_20250502160748721 | ten | 10,542 | 3303 to 6804 | 2.45 |
| 20250502182142 | 20250502182142-auto_grown_20250502161324419 | ten | 12,081 | 3981 to 7199 | 2.85 |
| 20250502182456 | 20250502182456-auto_grown_20250502161202782 | ten | 19,127 | 3049 to 7106 | 4.50 |
| 20250502183138 | 20250502183138-auto_grown_20250502162038685 | ten | 8,451 | 3816 to 6545 | 1.96 |
| 20250502183421 | 20250502183421-auto_grown_20250502161744358 | ten | 17,973 | 3404 to 6730 | 4.22 |
| 20250502184201 | 20250502184201-auto_grown_20250502163549332 | ten | 14,600 | 3040 to 6165 | 3.50 |
| 20250502184658 | 20250502184658-auto_grown_20250502163923577 | ten | 17,840 | 3034 to 6675 | 4.25 |
| 20250502184845 | 20250502184845-auto_grown_20250502164121265 | ten | 19,802 | 3029 to 7039 | 4.78 |
| 20250502185519 | 20250502185519-auto_grown_20250502164303733 | ten | 15,521 | 3314 to 6095 | 3.72 |
| 20250502205333 | 20250502205333-auto_grown_20250502181030065 | 205333 | 14,055 | 11242 to 14312 | 3.36 |

Valid points are grid points of the tifxyz that are not -1 (scale 0.05 as published, one point per 20 voxels of the older frame,
about 18.2 voxels of the current volume; the script writes the matching scale 0.0548). The area is the sum of the grid cells with four
valid corners, in voxels of the current volume times 8.64 um. In total the eleven corrected meshes have an area of 38.34 cm2 (the ten: 34.98 cm2). Some of them overlap each other, so the area of distinct sheet is smaller.
Read as published at 8.64 um they would measure 46.10 cm2, because their coordinates count voxels of about 7.88 um, not 8.64 um.

## What is wrong as published

- Position. As published the ten lie at z 20396 to 24974, and eight of them reach past the last slice of the volume (24296). Only 6.7 to
  58.7 % of the points of each of the ten lie inside the scroll; 541 of 6,000 sampled points lie outside the volume. 20250502205333 lies
  inside the scroll (z 12616 to 15981) but not on its sheets: 32 % of its points have a predicted sheet surface within 3 voxels.
- Orientation. The mean |cos| of the angle between mesh normals and CT sheet normals (structure tensor of the raw CT, level 0) is 0.516
  for the ten (2,114 usable points of 6,000) and 0.422 for 20250502205333. In the sweep below (up to 60 points per mesh) the eleven
  score 0.40 to 0.63, close to the same points with shuffled normals (0.40 to 0.63). The other seven PHerc1447 meshes score 0.94 to 0.98.
- Origin. The raw `meta.json` files of all eleven give sqrt(area_cm2 / area_vx2) = 7.91 um, and all eleven share the cache path
  `PHerc1447.volpkg/cache`. The meshes are dated 2 May 2025; the only listed scan of PHerc1447 is dated 9 May 2025 and the volume 21 May
  2025. The fitted scales give an old voxel of 7.879 um (ten) and 7.902 um (eleven). The meshes were most likely grown on an earlier
  reconstruction at about 7.91 um per voxel. I did not find a public 7.91 um volume of PHerc1447 in the current bucket or its metadata.

Any render or ink map made from the published coordinates samples the volume in the wrong place.

## How the error was found

1. Sweep of all public meshes. Every `*-on-<volume id>*.tifxyz` mesh in the bucket listing of 14 December 2026 was tested against the
   volume it names: 1,702 meshes of 314 segments on 14 scrolls. Per mesh: mean |cos| between mesh normals and CT sheet normals at up to
   60 random points, the same number with shuffled normals, the share of points in non-zero voxels, and the share of vertices outside the
   volume. The per-mesh results are in `data/mesh_frame_sweep.tsv`. Ten of these eleven score below 0.85 and at most 0.06 above
   their shuffled value. The eleventh, 20250502180708 (0.63 against 0.51), has only 9 usable points, because 91 % of its sampled
   vertices lie on masked or empty voxels. The only other mesh below 0.85 that is this close to its shuffled value is PHercParis4
   20260701183151-w128-129 (0.60 against 0.55), an outer wrap with 28 % of its vertices outside the volume. So at least 11 meshes are in a wrong frame;
   no other gross frame error was found. Other low scores have other explanations (coarse or noisy scans, outer wraps that leave the
   papyrus). A bounding-box test alone misses three of the eleven (20250502182142, 20250502183138, 20250502205333).
2. Sensitivity of the sweep. It catches gross frame errors, not small offsets: of the meshes that pass unshifted, 98 %, 86 % and 41 %
   still pass after deliberate shifts of 0.3, 1 and 3 mm.
3. The other seven PHerc1447 meshes are correct as published, including 20250702235910, 20250703025628, 20250703034159 and
   20251105093211 (|cos| 0.945 to 0.974, 96 to 100 % of points with a predicted sheet surface within 3 voxels).

## How the frame was found

1. Global search from CT orientation only. The volume at level 2 gives a field of sheet orientations on cells of 64 voxels
   (structure tensor, stored as n n^T - I/3, zero outside papyrus). For each of 16 axis operations (x and y kept or swapped, each with
   all eight flips of x, y, z) and each of
   five scales (1.0, 0.5, 2.0, 7.91/8.64, 9.362/8.64) the agreement with the mesh normals is computed for every offset at once by FFT
   (score 0.667 = perfect, 0 = random). Control: w058 returns the identity at scale 1 and offset 0 (0.593, next best 0.378). The ten
   May meshes together, and three of them alone, return the same operation: swap x and y and flip z, a proper rotation, at scale 7.91/8.64
   (0.645, best elsewhere 0.580; scale 1.0 gives 0.630).
2. Refinement of one shared similarity for the ten. Coarse stage on the 64-voxel orientation field; fine stage on the CT structure tensor
   on cells of 8 voxels and on the position of the sheets of the public m7 surface prediction (level 1, blur 12 down to 1.6 voxels). Starts
   at three scales converge to the same pose; ten random restarts of the fine stage give the same pose; a grid of 14,157 shifts up to 96
   voxels has its maximum at zero shift. Result: scale 0.911871, residual rotation 0.555 degrees after the axis operation.
3. 20250502205333 was fitted alone and together with the ten (similarity of eleven meshes, scale 0.91456).

## The matrices

Convention: `new = A @ (x, y, z) + t` on level-0 voxel coordinates as stored in `x.tif`, `y.tif`, `z.tif` of the tifxyz (integer value =
voxel centre). Rows below are `[A | t]` for x, y and z. Missing points (-1) are skipped. Each transform is a proper rotation with a
uniform scale, so the side the mesh normal points to is kept. Normals transform with the inverse transpose. Use the full matrices: the
small terms (for example 0.0084 times z) act on coordinates of about 20,000 voxels, and dropping them moves points by more than 100 voxels.

`ten`, fitted to the ten 20250502180708 to 20250502185519 (use for these ten):

```
-0.0025139681263640907   0.9118672453750715      -0.0010648341062767007   227.31031567577975
 0.9118291327126611      0.00252367430982146      0.008401839070111657   -210.45154965447455
 0.008404748422273393   -0.0010416215205819757   -0.9118320033448479     25762.044801095846
```

`205333`, fitted to 20250502205333 alone (use for this mesh):

```
-0.0036997152353786637   0.912960126128602        0.00047496081553478436  204.26958707165386
 0.9129480085552875      0.0036972055562895477    0.004729664610930356   -159.12609257495842
 0.004727701707433478    0.0004941170647669677   -0.9129553713441974     25810.981720662086
```

`eleven`, fitted to all eleven (for other data in the same older frame, over the full z range):

```
-0.0037963506200137816   0.9145518151955122      -0.0007105533859704742   217.82490478941372
 0.9145228967150901      0.0038019058022453656    0.007304569640492347   -202.35443015253804
 0.007307458335965415   -0.0006802032160821555   -0.9145305233931676     25827.48881648753
```

Test point: the published point (x, y, z) = (5662, 3770, 22669) maps to (3626.677, 5152.301, 5135.386) with `ten`, to
(3628.083, 5155.595, 5134.807) with `eleven` and to (3635.948, 5131.141, 5143.827) with `205333`. The ten-mesh matrix fits the ten
slightly better than the eleven-mesh matrix (94.1 % against 90.1 % of points within 3 voxels, pooled over 600 points per mesh), and the own matrix of
20250502205333 fits that mesh better than the eleven-mesh matrix (95.5 % against 88.7 % of points within 3 voxels; the two place it
about 3.7 voxels apart, median), so each mesh uses the matrix listed in the table.

## Checks

Orientation (level 0, 600 points per mesh, mean |cos| before (usable points) and after, 600 of 600 usable after):

| id | before | after |
|---|---|---|
| 20250502180708 | 0.618 (24) | 0.984 |
| 20250502180748 | 0.593 (208) | 0.983 |
| 20250502182142 | 0.595 (338) | 0.985 |
| 20250502182456 | 0.563 (209) | 0.983 |
| 20250502183138 | 0.568 (239) | 0.986 |
| 20250502183421 | 0.564 (199) | 0.985 |
| 20250502184201 | 0.369 (183) | 0.984 |
| 20250502184658 | 0.516 (206) | 0.982 |
| 20250502184845 | 0.416 (279) | 0.981 |
| 20250502185519 | 0.418 (229) | 0.981 |

Pooled over the ten: 0.516 on 2,114 usable points of 6,000 before, 0.983 on 6,000 of 6,000 after. Controls as published: w058 0.926,
w060 0.930. 20250502205333: 0.422 before, 0.987 after its own fit. After the transform every point of the ten lies inside the scroll.
|cos| tests orientation only; position is tested next.

Position on the sheets. Patches of about 220 x 220 voxels, offset along the normal to the nearest sheet of the public m7 surface
prediction, searched within +-9 voxels: median 1 voxel, 96.6 % of 981 patches within 3 voxels. Chance is 7/19 = 37 %, and deliberately
wrong poses (shifts of 15 to 60 voxels, or no flip of z) give 33 to 51 %. 20250502205333 with its own matrix: 95.5 % of 600 single points within 3 voxels.

Stability. Leaving one mesh out moves the pose on that mesh by 0.08 to 0.67 voxels (0.03 to 0.14 along the normal).

Second implementation. Separately written code that does not import the fitting scripts repeated the global search (48 axis
operations, scales 0.85 to 1.105, all offsets): the same operation for the ten together (0.447, next operation 0.335) and for each of
the eleven alone. Its own fit to the m7 surfaces lands 0.8 voxel (median) from the `ten` matrix; fits on five meshes land 0.65 and 1.15
voxels from it on the other five. With the `ten` matrix it finds 96.3 % of 1,000 patches within 3 voxels; with the inverse matrix 42.5 %.

Independent of the fit. The 3D ink method of this package (`ink3d_lift.py`) fits sheet surfaces in single CT crops of 256^3 voxels,
without any mesh and without the m7 prediction. On up to 12 crops centred on random points of each corrected mesh, the surface through
the crop centre is matched to the mesh at the centre. Between 20 and 40 voxels from the centre it then lies a median 1.2 to 1.8 voxels
from the mesh (90th percentile 2.8 to 5.2), on each of the eleven meshes, and 1.9 to 3.8 voxels at 60 to 80 voxels (3.0 to 5.9 at 100
to 120). This tests local shape and tilt, not which sheet the mesh is on. The median angle between the crop's mean sheet normal and the
mesh normal is 4.8 to 9.9 degrees.

| id | median distance at 20 to 40 voxels, after matching at the centre | 90th percentile |
|---|---|---|
| 20250502180708 | 1.5 | 4.4 |
| 20250502180748 | 1.2 | 2.8 |
| 20250502182142 | 1.5 | 3.9 |
| 20250502182456 | 1.3 | 3.4 |
| 20250502183138 | 1.7 | 4.1 |
| 20250502183421 | 1.2 | 4.2 |
| 20250502184201 | 1.8 | 4.2 |
| 20250502184658 | 1.3 | 3.2 |
| 20250502184845 | 1.5 | 3.6 |
| 20250502185519 | 1.8 | 5.2 |
| 20250502205333 | 1.4 | 4.6 |

## Before and after

![20250502183421](figures/slice_20250502183421.png)

![20250502184658](figures/slice_20250502184658.png)

Mesh curve in a CT slice as published (left, outside the scroll) and after the transform (right), for 20250502183421 and
20250502184658; the lower row is a detail. As published, the curve of 20250502184658 crosses the edge of the scroll only briefly. The
two columns show different slices because the transform flips z. The figures were made with the eleven-mesh matrix.

## What the corrected meshes show

Reader v3 was run on all eleven corrected meshes, over the whole mesh, on 17 CT layers sampled along the normal (-8 to +8 voxels), in
both layer orders and both mirror directions. The renders show papyrus: fibre texture, cracks and isolated ink-like marks. On the four meshes I examined closely
(20250502180748, 20250502183421, 20250502185519, 20250502205333) I found no rows of letters. The released 3D ink volume of PHerc1447, read on the
ten meshes, shows many bright patches and bars along the fibres and no writing either, so bright values there should not be taken for text. All eleven lie below the highest third of
the volume (z 16198 and above): the ten at z 3029 to 7199, 20250502205333 at z 11242 to 14312.

## Related files

Twenty-two of the 23 raw `z_dbg_gen_*` meshes of PHerc1447 (all except `z_dbg_gen_00320`) also fit the older frame. These files do not
name a volume. For them the `eleven` matrix is the natural starting point.

## Using the script

```bash
python tools/fix_mesh_frame.py <id>-on-20250521151220-8.64um.tifxyz corrected/<id>
python tools/fix_mesh_frame.py IN OUT --matrix eleven      # choose the matrix by hand
python tools/fix_mesh_frame.py OUT BACK --matrix ten --inverse
```

With `--matrix auto` (the default) the script picks `205333` or `ten` from the id in the input path. It writes `x.tif`, `y.tif`, `z.tif`
as float32, keeps -1 for missing points (all three coordinates -1), and copies `meta.json` with a new `bbox`, the `scale` divided by
the scale of the transform (0.05 becomes 0.0548 with `ten`) and a `frame_note`. A matrix from a JSON file can be given with
`--transform FILE --key KEY` instead of `--matrix`. It needs numpy and tifffile.

Tests: `tests/test_fix_mesh_frame.py` checks the matrices, the test points and the round trip on a synthetic mesh, and ends with
`ALL OK`. On all eleven published meshes the output is identical, value for value, to the corrected meshes used for the renders above.
The embedded matrices equal the fitted ones and reproduce the test points to 4e-12 voxels. Mapping forward and back returns the
published coordinates to within 1e-3 voxels (float32 storage).

## Scope

The transforms are similarities (an affine fit improves the share within 3 voxels only from 96.6 % to 97.1 %); offsets of about one
voxel that remain were not modelled. The position checks use the m7 surface prediction, which is itself a prediction; the CT normals and
the crop surfaces of the 3D ink method are the checks that do not depend on it. The sweep detects gross frame errors; offsets below
about 1 mm in single meshes are outside what it can see.
