# What matters for mesh-free 3D ink: measured ablations of the lift

Yupeng Tang

This file collects the controlled comparisons that were run while the settings of the lift were chosen (WRITEUP.md describes the method).
In each comparison one factor changes and everything else stays fixed, except in the first table of section 8, where rows 3 and 5 each add small options together. Within each comparison, all rows were scored on the same labelled pixels.
The result files and the scoring scripts are in [ablations/](ablations/).

## Short guidance

Large effects:

- Layer order. The 17 layers must reach the reader from the verso side to the recto side. Reversed, the AUC falls to near or below chance (0.54 against 0.86 on PHerc0841, 0.48 against 0.80 on PHerc1447).
- Crop spacing. Crops every 128 voxels (half the crop) score 0.049 higher on PHerc0841 than crops every 192 voxels. Crops every 96 voxels add only 0.002 to 0.004 for 2.6 to 2.7 times the crops.
- Depth sharpening. Moving the ink onto the surface where the reader answers most strongly makes the profile narrower but costs up to 0.105 AUC. Do not sharpen; use a reader that localises better.
- Reader and tile size. argus-v3 is best, then Reader v3, then Reader v4. In the lift, against tiles of 256 pixels, tiles of 384 pixels lose 0.065 to 0.091 with Reader v4 (0.016 with Reader v3 on two regions), and tiles of 192 pixels lose 0.012 with Reader v3.

No mesh is needed for this accuracy: with argus-v3 the pooled AUC of the lift is within 0.01 of the same reader run on the labelled mesh, with Reader v3 within 0.012 (section 13).

Small effects:

- The umbilicus. Centres taken from the CT alone, 1.8 to 3.1 mm (median) away from centres fitted to the labelled meshes, change the pooled AUC by 0.0004 or less.
- Surface geometry details (anchor weight, smoothing, normals from a learned surface model, solver iterations): within 0.004.
- Surface spacing of 4 or 6 voxels: within 0.002. 8 voxels: 0.005 lower on PHerc0841.
- Averaging each tile with its 180 degree rotation: +0.007 on PHerc0841, at 1.5 times the time.
- A wider blending window (standard deviation 48 instead of 32 voxels): +0.003 to +0.005, no extra time.
- Reading the mean of the layers from -2 to +2 instead of the surface layer: +0.001 to +0.002.

## Data and readouts

PHerc0841 (9.366 um): six labelled regions on three segments, 965,393 scored pixels. PHerc1447 (8.64 um): five labelled regions on windings w058 and w060, z 11103 to 14490,
1,773,231 scored pixels. Every second row and column of the labelled pixels is scored. Neither scroll was used to train argus-v3 or Reader v3. The labelled surfaces are used only for scoring.

The scoring program is the one described in WRITEUP.md, "Check against public labels". It samples the blended 3D prediction along the normals of the labelled surfaces and reports:

- AUC (surface): pooled pixel AUC over all regions of a scroll, on the single layer at the labelled surface. All tables use this readout unless they say otherwise.
- AUC (slab): pooled pixel AUC on the mean of the five layers from -2 to +2 voxels. Used only in the slab table.
- AP: average precision on the mean of the five layers from -2 to +2. Used only in the slab table and in section 13, where the AP of the reader on the mesh is taken on its one prediction at the surface.
- loc: mean score on labelled ink within 2 voxels of the surface divided by the mean score on labelled ink 8 or more voxels away. Higher means the ink stays closer to the sheet.
- s/crop: GPU time per crop on one 48 GB slice of an RTX PRO 6000 Blackwell.

Within one table every row comes from the same job unless the Job column says otherwise. Settings changed during development, so absolute values differ between tables; compare rows inside a table.
The jobs from 7736986 on (result files anch_*, final2_*, relumb_*, argus_*, argus4_*, order_0841 and mesh_reader_*) ran the version of the code of 14 December, which added the options of the final setting.
Earlier jobs ran an earlier version. The scoring script `ablations/lift_eval.py` is the version of 14 December.

Setting names used below:

- S6: tile 256, surface spacing 6 voxels, no 180 degree averaging, anchor weight 1, no validity weight, blending standard deviation 32 voxels, crop spacing 128 voxels, Reader v3, umbilicus fitted to the labelled meshes.
- S4: S6 with a surface spacing of 4 voxels.
- Final: tile 256, spacing 4, 180 degree averaging, anchor weight 0.03, validity weight, stack cut at 96 voxels, 30 solver iterations, histogram MAD, blending standard deviation 48 voxels, crop spacing 128 voxels. Unless a row says otherwise, the reader is Reader v3 and the umbilicus is the one fitted to the labelled meshes.
  Final6 is the same with spacing 6. "CT umbilicus" means the packaged files `umbilicus/umb_PHerc0841.json` and `umbilicus/umb_PHerc1447.json`.

## 1. Layer order and mirror (setting S6)

| Setting | PHerc0841 | PHerc1447 | Job (result file) |
|---|---|---|---|
| Layers from verso to recto (used) | 0.8605 | 0.7992 | 7875906 / 7698522 (order_0841.json, e1447.json) |
| Layers reversed | 0.5444 | 0.4819 | 7875906 / 7698522 |
| Tile mirrored left to right | 0.8694 | 0.8114 | 7875906 / 7698522 |

Readout: AUC (surface). Reversing the order of the layers is the only change between the first two rows; the AUC falls to 0.41 to 0.60 on the six regions of PHerc0841 and to 0.44 to 0.53 on the five regions of PHerc1447.
Mirroring the tile does not lower the AUC (0.009 and 0.012 higher, on 4 of 6 and 4 of 5 regions), so pixel AUC cannot tell which handedness is right. The method keeps the physical one, set by the geometry: the tile shows the sheet as seen from the umbilicus side.
The labels confirm it. Letters without mirror symmetry, such as kappa and epsilon, read correctly in the label images of both scrolls, and at 99 to 100 % of the mesh points of each of the 11 regions these images are seen from the umbilicus side too (ablations/hand_check.py).

## 2. Averaging over a 180 degree rotation of the tile

| Setting | PHerc0841 | s/crop | Job (result file) |
|---|---|---|---|
| S4, tile as is | 0.8617 | 0.67 | 7697385 (e2.json) |
| S4, mean of tile and tile rotated by 180 degrees (used) | 0.8691 | 1.00 | 7697385 (e2.json) |
| S6, tile as is | 0.8608 | 0.52 | 7701797 (e4_0841.json) |
| S6, tile rotated by 180 degrees only | 0.8661 | 0.52 | 7701797 (e4_0841.json) |

Readout: AUC (surface). Rows 1 and 2 form one comparison, rows 3 and 4 another. The rotated tile alone is not much better than the tile as is, so the reader has no strong up/down preference; the average of both gains 0.007.

## 3. Depth sharpening (setting S6)

Soft non-maximum suppression along the stack of surfaces: each score is multiplied by (score / local maximum along the stack) to the given power, within a window of 8 voxels unless stated.

| Setting | PHerc0841 AUC | loc | Job (result file) |
|---|---|---|---|
| No sharpening (used) | 0.8608 | 1.27 | 7701797 (e4_0841.json) |
| Power 1 | 0.8194 | 1.38 | 7701797 |
| Power 2 | 0.7868 | 1.47 | 7701797 |
| Power 4 | 0.7563 | 1.58 | 7701797 |
| Power 2, window 12 voxels | 0.7762 | 1.62 | 7701797 |
| Power 2, spacing 4 | 0.7688 | 1.60 | 7701797 |
| Power 2, spacing 3 | 0.7631 | 1.65 | 7701797 |

Readout: AUC (surface) and loc. Sharpening makes the response narrower but moves ink away from the labelled surface: at many labelled pixels the strongest response along the stack is not on the labelled sheet.
A better reader narrows the response without this cost (section 9: loc 1.47 and 1.62 for argus-v3 with higher AUC).

## 4. Surface spacing (depth step between height fields)

| Setting | PHerc0841 | PHerc1447 | s/crop (0841 / 1447) | Job (result file) |
|---|---|---|---|---|
| S4 (spacing 4) | 0.8617 | | 0.67 | 7697385 (e2.json) |
| S6 (spacing 6) | 0.8608 | | 0.51 | 7697385 |
| S6 with spacing 8 | 0.8568 | | 0.44 | 7697385 |
| Final, spacing 4 (used) | 0.8727 | 0.8113 | 0.48 / 0.48 | 7739265 / 7739266 (final2_*.json) |
| Final6, spacing 6 | 0.8709 | 0.8116 | 0.36 / 0.36 | 7739265 / 7739266 |

Readout: AUC (surface). Rows 1 to 3 (tile 256, no 180 degree averaging) form one comparison, rows 4 and 5 another.

## 5. Reader tile size

| Setting | PHerc0841 | PHerc1447 | Job (result file) |
|---|---|---|---|
| Reader v3, S4, tile 192 | 0.8499 | | 7697385 (e2.json) |
| Reader v3, S4, tile 256 (used) | 0.8617 | | 7697385 |
| Reader v4, S6, tile 256 | 0.8482 | 0.7859 | 7727491 / 7727492 (e3b_*.json) |
| Reader v4, S6, tile 384 | 0.7835 | 0.6951 | 7727491 / 7727492 |

Readout: AUC (surface). An earlier run on two PHerc0841 regions (regions 0 and 4, 214 crops, job 7696528, e1.json) compared Reader v3 at tile 384 and tile 256 with spacing 4: 0.8433 against 0.8597.

## 6. Crop spacing (overlap of neighbouring crops)

| Setting | Crop spacing | PHerc0841 | PHerc1447 | Crops (0841 / 1447) | Job (result file) |
|---|---|---|---|---|---|
| S4, overlap 0.25 | 192 | 0.8125 | | 356 | 7697385 (e2.json) |
| S4, overlap 0.5 (used) | 128 | 0.8617 | | 1111 | 7697385 |
| S6 + anchor 0.03 + validity weight + stack cut 96 + std 48, overlap 0.5 (used) | 128 | 0.8650 | 0.8032 | 1128 / 1843 | 7736986 / 7736987 (anch_*.json) |
| same, overlap 0.625 | 96 | 0.8671 | 0.8076 | 3078 / 4806 | 7736986 / 7736987 |

Readout: AUC (surface). Rows 1 and 2 form one comparison, rows 3 and 4 another. The same effect appears in a volume written by `ink3d_volume.py` (Reader v3, settings of 11 December) and sampled at the labelled surface of
PHerc0841 region 4 only (46,315 pixels): AUC 0.9454 at a crop spacing of 128 voxels and 0.911 at 192 voxels (job 7697530).

## 7. Blending window

| Gaussian standard deviation | PHerc0841 | PHerc1447 | Job (result file) |
|---|---|---|---|
| 32 voxels | 0.8600 | 0.7998 | 7736986 / 7736987 (anch_*.json) |
| 40 voxels | 0.8624 | 0.8017 | 7736986 / 7736987 |
| 48 voxels (used) | 0.8650 | 0.8032 | 7736986 / 7736987 |

Readout: AUC (surface). Base: S6 with anchor weight 0.03, validity weight and stack cut at 96 voxels. The window only changes the weights of the average, so it costs no time.

## 8. Surface fitting options

| Setting | PHerc0841 | PHerc1447 | s/crop (0841 / 1447) | Job (result file) |
|---|---|---|---|---|
| S6, anchor weight 1 | 0.8605 | 0.7999 | 0.51 / 0.48 | 7736986 / 7736987 (anch_*.json) |
| S6, anchor weight 0.03 | 0.8607 | 0.7993 | 0.51 / 0.48 | 7736986 / 7736987 |
| S6, anchor 0.03, validity weight, stack cut at 96 voxels | 0.8600 | 0.7998 | 0.39 / 0.36 | 7736986 / 7736987 |
| S6, anchor 0.01, validity weight, stack cut at 96 voxels | 0.8587 | 0.8032 | 0.36 / 0.35 | 7736986 / 7736987 |
| row 3 + 30 solver iterations + histogram MAD | 0.8595 | 0.7997 | 0.25 / 0.25 | 7736986 / 7736987 |

Readout: AUC (surface). The anchor term holds each height field near its start at the crop centre. On a wavy test crop, weight 1 let the surfaces drift by 2.44 voxels within 32 voxels of the centre and weight 0.03 by 0.04 voxels,
yet the AUC is the same: once the surfaces follow the sheets, more accurate geometry does not raise the AUC. The last row halves the time per crop of the first.
The jobs of this table ran the code of 14 December; their S6 row gives 0.8605 / 0.7999, against 0.8608 / 0.7992 for the same setting with the earlier code in section 9.

| Setting (S4, PHerc0841 only) | PHerc0841 | Job (result file) |
|---|---|---|
| Smoothing 4 (used) | 0.8617 | 7697385 (e2.json) |
| Smoothing 8 | 0.8626 | 7697385 |
| Predictions within 32 voxels of the crop faces ignored | 0.8612 | 7697385 |

| Setting (tile 384, spacing 4, PHerc0841 regions 0 and 4 only) | PHerc0841 | s/crop | Job (result file) |
|---|---|---|---|
| Structure tensor normals (used) | 0.8433 | 1.44 | 7696528 (e1.json) |
| Mixed with normals of the m7 surface model, weight 0.5 | 0.8433 | 2.52 | 7696528 |
| Mixed with m7 normals, weight 0.9 | 0.8459 | 2.49 | 7696528 |
| Mixed with m7 normals, weight 0.5, surfaces pulled to m7 | 0.8412 | 2.48 | 7696528 |

Readout: AUC (surface). The normals of a learned surface model do not help enough to pay for running it.

## 9. Reader

| Reader | PHerc0841 | PHerc1447 | loc (0841 / 1447) | s/crop | Job (result file) |
|---|---|---|---|---|---|
| Reader v3, S6 | 0.8608 | 0.7992 | 1.27 / 1.27 | 0.54 / 0.51 | 7701770 / 7701763 (e3_*.json) |
| Reader v4, S6 | 0.8482 | 0.7859 | 1.21 / 1.23 | 0.49 | 7727491 / 7727492 (e3b_*.json) |
| Mean of Reader v3 and v4, S6 | 0.8665 | 0.8027 | 1.24 / 1.25 | 0.71 / 0.69 | 7727491 / 7727492 |
| Reader v3, Final6, CT umbilicus | 0.8709 | 0.8112 | 1.29 / 1.28 | 0.36 | 7771147 (argus_*.json) |
| argus-v3, Final6, CT umbilicus | 0.8827 | 0.8185 | 1.45 / 1.57 | 0.36 | 7771147 |
| Mean of Reader v3 and argus-v3, Final6, CT umbilicus | 0.8816 | 0.8183 | 1.38 / 1.43 | 0.58 | 7771147 |
| Reader v3, Final, CT umbilicus | 0.8727 | 0.8110 | 1.31 / 1.31 | 0.48 / 0.49 | 7746218 (relumb_*.json) |
| argus-v3, Final, CT umbilicus (used) | 0.8818 | 0.8183 | 1.47 / 1.62 | 0.48 / 0.49 | 7802570 (argus4_*.json) |

Readout: AUC (surface) and loc. Rows 1 to 3, rows 4 to 6 and rows 7 to 8 form three comparisons. argus-v3 gives the higher AUC and the narrower response on both scrolls.
Averaging it with Reader v3 adds time and no AUC. The Reader v3 rows of the first group come from separate jobs with the same settings and crops.

## 10. Umbilicus source

The umbilicus only decides on which side of a crop the recto lies. Two sources were compared: centres fitted to the normals of the labelled meshes (development only), and the packaged centres made from the CT alone by `umb_from_ct.py`.

| Measure | PHerc0841 | PHerc1447 | Source |
|---|---|---|---|
| Median distance between the two centres over the z range of the labels | 187 voxels (1.8 mm) | 361 voxels (3.1 mm) | ablations/umb_dist.py |
| Labelled points whose normal points away from one centre and towards the other | 6 of 965,393 | 12,131 of 1,773,231 (0.68 %) | job 7865114 (CPU, ablations/labside2.py) |
| AUC (surface), Final, Reader v3, mesh-based centres | 0.8727 | 0.8113 | 7739265 / 7739266 (final2_*.json) |
| AUC (surface), Final, Reader v3, CT centres | 0.8727 | 0.8110 | 7746218 (relumb_*.json) |
| AUC (surface), Final6, Reader v3, mesh-based centres | 0.8709 | 0.8116 | 7739265 / 7739266 |
| AUC (surface), Final6, Reader v3, CT centres | 0.8709 | 0.8112 | 7771147 (argus_*.json) |

On PHerc0841 every region gives the same AUC to four decimals. On PHerc1447 the largest change is in region w058_2 (49,751 pixels), 0.6650 to 0.6514 (Final) and 0.6761 to 0.6599 (Final6); the pooled AUC changes by 0.0003 to 0.0004.
The lift decides the side once per crop, from the direction between the crop centre and the umbilicus, so the point count measures how far the two centres disagree. It is not the number of points the lift reads from the wrong side.
The largest AUC change, in w058_2, is in a region where no labelled point changes side. The region with the most such points, w060_4 (12,006), changes by 0.0004 (Final) and 0.0005 (Final6).
On the 38 slices of 12 scrolls where the centre was marked by eye, which were also used to choose the constants of the umbilicus script, 1.9 % of the sheet area changes side on average between the marked and the computed centre, and 13 % on the worst slice (WRITEUP.md).

## 11. Readout: surface layer or slab from -2 to +2

| Reader, setting Final, CT umbilicus | Scroll | AUC (surface) | AUC (slab) | AP (slab) | Job (result file) |
|---|---|---|---|---|---|
| Reader v3 | PHerc0841 | 0.8727 | 0.8746 | 0.7362 | 7746218 (relumb_0841.json) |
| Reader v3 | PHerc1447 | 0.8110 | 0.8128 | 0.6561 | 7746218 (relumb_1447.json) |
| argus-v3 | PHerc0841 | 0.8818 | 0.8837 | 0.7429 | 7802570 (argus4_0841.json) |
| argus-v3 | PHerc1447 | 0.8183 | 0.8194 | 0.6650 | 7802570 (argus4_1447.json) |

Readout: both AUCs as named, AP on the slab. The slab is slightly better on every row. Other tables in this file use the surface layer only.

## 12. Depth profile

Mean score at labelled ink minus mean score at labelled background, along the normal of the labelled surface. Positive offsets point towards the umbilicus, the side of the recto. Setting Final, CT umbilicus.

| Reader, scroll | -12 | -8 | -4 | -2 | 0 | +1 | +2 | +4 | +8 | +12 | loc | Job |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Reader v3, PHerc0841 | 0.02 | 0.07 | 0.15 | 0.19 | 0.21 | 0.22 | 0.22 | 0.20 | 0.14 | 0.08 | 1.31 | 7746218 |
| argus-v3, PHerc0841 | 0.04 | 0.14 | 0.29 | 0.35 | 0.38 | 0.38 | 0.38 | 0.35 | 0.24 | 0.13 | 1.47 | 7802570 |
| Reader v3, PHerc1447 | 0.02 | 0.05 | 0.11 | 0.13 | 0.14 | 0.14 | 0.14 | 0.13 | 0.07 | 0.02 | 1.31 | 7746218 |
| argus-v3, PHerc1447 | 0.05 | 0.12 | 0.22 | 0.26 | 0.28 | 0.28 | 0.27 | 0.25 | 0.14 | 0.05 | 1.62 | 7802570 |

The contrast peaks at +1 voxel for both readers on both scrolls, within 0.005 of its value at the surface. argus-v3 raises the contrast at the surface by a factor of 1.8 to 2. The same profile with depth sharpening (section 3, Reader v3, S6, PHerc0841):

| Sharpening power | -12 | -8 | -4 | -2 | 0 | +1 | +2 | +4 | +8 | +12 | loc | Job |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.02 | 0.07 | 0.15 | 0.18 | 0.20 | 0.21 | 0.21 | 0.19 | 0.14 | 0.08 | 1.27 | 7701797 |
| 2 | -0.02 | 0.02 | 0.11 | 0.16 | 0.18 | 0.19 | 0.19 | 0.17 | 0.10 | 0.04 | 1.47 | 7701797 |
| 4 | -0.03 | 0.00 | 0.10 | 0.15 | 0.18 | 0.18 | 0.18 | 0.16 | 0.08 | 0.02 | 1.58 | 7701797 |

Sharpening removes contrast far from the surface, but it also lowers the contrast at the surface itself, which is where AUC is read.

## 13. The lift against the same reader on the labelled mesh

The usual way to read ink needs a mesh: CT layers are sampled along its normals and given to the reader. This was done here on the labelled meshes, with the reader input, tile size, 180 degree averaging and
blending window of the setting Final, one tile every 64 pixels, and scored on the same pixels (`ablations/mesh_reader.py`, jobs 7876732 and 7876734, result files mesh_reader_*_s64.json). The lift columns are those of section 9 (Final, CT umbilicus).

| Region | argus-v3 on the mesh | argus-v3 in the lift | Reader v3 on the mesh | Reader v3 in the lift |
|---|---|---|---|---|
| p0841_20260220214732_0 | 0.8230 | 0.8327 | 0.7898 | 0.8180 |
| p0841_20260220214732_1 | 0.8289 | 0.8292 | 0.7971 | 0.8223 |
| p0841_20260220214732_2 | 0.9385 | 0.9359 | 0.9342 | 0.9371 |
| p0841_20260221022814_3 | 0.8549 | 0.8481 | 0.8504 | 0.8326 |
| p0841_w00_4 | 0.9581 | 0.9509 | 0.9592 | 0.9378 |
| p0841_w00_5 | 0.9189 | 0.9151 | 0.8992 | 0.9092 |
| **PHerc0841, pooled** | 0.8830 | 0.8818 | 0.8688 | 0.8727 |
| p1447_w058_0 | 0.8403 | 0.8504 | 0.8341 | 0.8291 |
| p1447_w058_1 | 0.8999 | 0.8797 | 0.8927 | 0.8781 |
| p1447_w058_2 | 0.8566 | 0.6976 | 0.7715 | 0.6514 |
| p1447_w060_3 | 0.8529 | 0.8582 | 0.8255 | 0.8353 |
| p1447_w060_4 | 0.7752 | 0.7757 | 0.7674 | 0.7651 |
| **PHerc1447, pooled** | 0.8254 | 0.8183 | 0.8219 | 0.8110 |

The run on the mesh was made in three ways, pooled AUC / AP:

| Reader on the mesh | PHerc0841 | PHerc1447 | Jobs |
|---|---|---|---|
| argus-v3, tile 256, every 128 pixels | 0.8795 / 0.7522 | 0.8243 / 0.6982 | 7876496, 7876497 |
| argus-v3, tile 256, every 64 pixels | 0.8830 / 0.7587 | 0.8254 / 0.7010 | 7876732, 7876734 |
| Reader v3, tile 256, every 128 pixels | 0.8679 / 0.7382 | 0.8199 / 0.6855 | 7876496, 7876497 |
| Reader v3, tile 256, every 64 pixels | 0.8688 / 0.7418 | 0.8219 / 0.6873 | 7876732, 7876734 |
| Reader v3, tile 384, every 192 pixels | 0.8725 / 0.7450 | 0.8225 / 0.6868 | 7876733, 7876735 |

Readout: AUC (surface). Pooled, the lift with argus-v3 stays within 0.01 of the reader on the mesh, and with Reader v3 within 0.012, although it never sees the mesh. With argus-v3, 10 of the 11 regions differ by about 0.02 or less. The largest difference is in region w058_2 (49,751 of 1,773,231 pixels), where the lift is lower with both readers;
this small region ends at the vertical break of the sheet that the figure in WRITEUP.md shows. The settings of the lift were chosen on these labels, and none was tuned for the run on the mesh.
The AP of the lift, on the mean of five layers, is 0.006 to 0.036 lower than the AP of the reader on the mesh, on its one prediction (WRITEUP.md). With the layers reversed, the readers on the mesh (tiles every 128 pixels) fall to 0.53 and 0.55 on PHerc0841 and to 0.49 on PHerc1447, the same effect as in section 1.

## Scope

These comparisons are the ones that fixed the settings of the method, on the same two scrolls, so the chosen setting was selected on these labels. It is not the highest row of every table: crops every 96 voxels, mirrored tiles, a smoothing of 8 and, with argus-v3, a surface spacing of 6 voxels score up to 0.012 higher. In the lift, reversed layer order, depth sharpening,
a crop spacing of 192 voxels and tiles of 384 pixels lower the AUC on every labelled region on which they were run. On the labelled mesh, tiles of 384 pixels give Reader v3 a slightly higher pooled AUC than tiles of 256 pixels (section 13). argus-v3 is higher than Reader v3 on 10 of 11 regions. Smaller differences, such as tile 192
or Reader v4 against Reader v3, go in different directions on different regions.
