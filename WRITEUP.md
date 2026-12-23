# Ink in 3D from single CT crops: lifting a surface reader into the volume

Yupeng Tang

## Idea

The public 2D readers for 9 um scans find ink well when they are given layers of CT that follow a papyrus sheet. Usually these layers
come from a segmentation. Here they are made inside every crop, from the CT of the crop alone: the crop is filled with a stack of surfaces that follow the local
sheets, the reader is applied to each surface, and its answers are written back to the voxels the surfaces pass through. The result is a dense 3D ink
map of the scroll. The reader is argus-v3 (Hugging Face user ruiconte, MIT licence), used unchanged. It is a weight average of four fine-tunes of
Reader v3 (domenicor046, MIT licence) and has the same network. Reader v3 itself can be selected with one option. The submission contains no weights trained by us.

## Method

For one crop of 256^3 voxels:

1. Sheet normals. The structure tensor of the CT gives a normal and a confidence for every cell of 4^3 voxels.
2. Frame. The confidence-weighted main normal of the crop is the depth axis. The umbilicus decides only its sign, so that depth runs from the
   recto to the verso. The vertical image axis is the scroll axis projected onto the plane of the sheet.
3. Surfaces. Height fields start every 4 voxels along the depth axis, up to 96 voxels on both sides of the crop centre. Each is the weighted least-squares surface whose slope
   follows the local normals, with a weak smoothness term, so it stays parallel to the sheet on which it starts. Surfaces never cross.
4. Reading. Around each surface, 17 CT layers are sampled along the local normals at a spacing of one voxel, normalised by the median and the median
   absolute deviation of that tile, and given to the reader as a tile of 256 x 256 pixels. The layers are given to the reader from the verso side to the recto side. The scores for the tile and for the tile rotated by 180 degrees are averaged.
5. Back to 3D. Each voxel gets the linear interpolation of the scores of the two surfaces around it. A validity weight marks the places
   where the crop gave no answer, so that they do not count as "no ink".

Blending: crops lie on a fixed lattice with a spacing of 128 voxels. Overlapping predictions are averaged with a Gaussian
window (standard deviation 48 voxels) times the validity weight. Because the lattice is tied to the volume, a z range gives the same values (up to rounding) as a run on the whole
volume.

## What a prediction depends on

The method follows the rules of the 3D Ink Detection Prize of the Vesuvius Challenge (https://scrollprize.org/prizes). "The rules" below means these rules; CHECKLIST.md maps each of them to a file.

A crop has an edge of 2.40 mm at 9.362 um and 2.21 mm at 8.64 um, below the limit of 2.5 mm. Normals, surfaces, normalisation and reading use the
voxels of this crop and nothing else. The only other input is the unit vector from the umbilicus to the crop centre, in the plane of the slice (exception 1 of the rules).
The only step that combines crops is the weighted average (exception 2). There is no post-processing. Crops with less than 5 % non-zero voxels are skipped, which is
also decided on the crop itself. Weights and settings are identical for all scrolls.

The umbilicus files come from the CT only (`umb_from_ct.py`). In one thin slab every 400 slices, every point of a 100-voxel grid inside the outline of the scroll is a candidate for the centre. Its cost is small if
the sheets run around the candidate (the sheet normals point towards it), and if opposite directions cross about the same number of sheets, because the umbilicus has every winding on both sides. The second part is needed for flattened
scrolls such as PHerc0826, where the normals alone would put the centre outside the papyrus. The chain of centres through all slices with the smallest sum of costs and steps is taken. The procedure and its constants are the same for all scrolls.

The method needs only the side on which the umbilicus lies. A wrong side reverses the order of the layers, and the reader then finds no ink (AUC 0.54 on PHerc0841 and 0.48 on PHerc1447 in a control with an earlier setting of the method). Errors of the centre matter for the sheets close to it, and in flattened scrolls
for the sheets close to the middle line. To estimate their share, we marked the centre by eye on 38 slices of 12 scrolls where the innermost windings can be seen. Between the marked and the computed centre, 1.9 % of the sheet area
changes its side on average, and 13 % on the worst slice. The constants of the cost were chosen with the same marks, as the best of 45 variants.
Where sheets are folded back strongly, the direction to the centre can give the wrong side even if the centre is right.

The last slices of PHerc0268, PHerc0358, PHerc0800, PHerc1218 and PHerc1447 show parts of the scan holder or nothing instead of papyrus. These slices are outside the scope of the method (README.md, "Time, memory, storage").

## Localisation to a single sheet

The surfaces follow the sheets instead of cutting through them, and the 17 layers are centred on one surface at a time. The score of a surface is written
only at the depth of this surface. The reader sees 8 voxels on either side, however, so surfaces close to an inked sheet also respond. To measure the width of the response, the final 3D prediction with argus-v3 was sampled along the normals of
the labelled surfaces, at labelled ink and at labelled background. The table gives the difference of the mean scores (ink minus background). Positive offsets point towards the umbilicus,
the side of the recto.

| Offset (voxels) | -12 | -8 | -6 | -4 | -2 | 0 | +1 | +2 | +4 | +6 | +8 | +12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PHerc0841 | 0.04 | 0.14 | 0.21 | 0.29 | 0.35 | 0.38 | 0.38 | 0.38 | 0.35 | 0.30 | 0.24 | 0.13 |
| PHerc1447 | 0.05 | 0.12 | 0.17 | 0.22 | 0.26 | 0.28 | 0.28 | 0.27 | 0.25 | 0.20 | 0.14 | 0.05 |

The contrast is highest at offset +1 on both scrolls. It falls to half of its maximum at about -7 and +10 voxels on PHerc0841 and at about -7 and +8 voxels on PHerc1447, a full width of about 150 um and 130 um.
The share of the response that reaches a neighbouring sheet depends on the spacing of the sheets. With Reader v3 the profile has the same shape and nearly the same widths, at a lower contrast (maximum 0.22 on PHerc0841
and 0.14 on PHerc1447).

## Preferred slab thickness

The preferred slab is the mean of five layers, from -2 to +2 voxels around the recto surface (about 47 um at 9.362 um and 43 um at 8.64 um). On both scrolls the contrast in this range stays above
90 % of its maximum, and the average of these five layers separated labelled ink from background slightly better than the single layer on the surface (pooled AUC 0.8837 against 0.8818 on PHerc0841,
0.8194 against 0.8183 on PHerc1447). The mean is suggested because the prediction varies smoothly with depth.

## Check against public labels

The settings were compared on public ink labels of two scrolls. The predictions of overlapping crops were blended with the same window and weights as above and sampled on the labelled surfaces; the surfaces were used only for this
scoring. A separate evaluation program, not part of the package, did this on the labelled regions. It runs the same lift with four differences from `ink3d_volume.py`: the lattice of crops starts at each region and not at the volume, crops are skipped below 2 % and not below 5 % non-zero voxels, a crop that reaches fewer than 50 labelled points is left out of the average, and the scores are
not rounded to 8 bits. The direction to the umbilicus came from centres made by `umb_from_ct.py`: the packaged files `umbilicus/umb_PHerc1447.json` and `umbilicus/umb_PHerc0841.json`. The measures are the pooled area under the ROC curve (AUC) and the average precision (AP) over all labelled pixels of a scroll, on every second row and column, at the final setting of the method. The AUC is taken on the single layer at the surface. The AP is taken on the mean of the five layers from -2 to +2, the preferred slab.

| Scroll | Labelled regions | Pixels | argus-v3 AUC (surface) | argus-v3 AP (slab) | Reader v3 AUC (surface) | Reader v3 AP (slab) |
|---|---|---|---|---|---|---|
| PHerc0841 (9.366 um) | 6 regions on 3 segments, z 12944 to 15603 | 965,393 | 0.8818 | 0.7429 | 0.8727 | 0.7362 |
| PHerc1447 (8.64 um) | 5 regions on windings w058 and w060, z 11103 to 14490 | 1,773,231 | 0.8183 | 0.6650 | 0.8110 | 0.6561 |

argus-v3 gives the higher pooled AUC and AP on both scrolls, and the higher AUC on 10 of the 11 labelled regions. These two scrolls were also used to choose the settings of the method (TRAINING_DATA.md). PHerc0841 is not on the list of evaluation scrolls. The PHerc1447 labels lie outside
its reserved third, which starts at z 16198. The authors of both readers report that neither scroll was used to train them, and the author of argus-v3 reports that neither was used to select it.

How much is lost without a mesh? For comparison, the same two readers were run in the usual way: 17 CT layers were sampled along the normals of the labelled mesh itself and read on tiles of 256 pixels every 64 pixels, with the same layer order, normalisation, 180 degree averaging and blending window.
The scored pixels are the same.

| Scroll | Reader | Lift, no mesh: AUC / AP | Reader on the labelled mesh: AUC / AP |
|---|---|---|---|
| PHerc0841 | argus-v3 | 0.8818 / 0.7429 | 0.8830 / 0.7587 |
| PHerc1447 | argus-v3 | 0.8183 / 0.6650 | 0.8254 / 0.7010 |
| PHerc0841 | Reader v3 | 0.8727 / 0.7362 | 0.8688 / 0.7418 |
| PHerc1447 | Reader v3 | 0.8110 / 0.6561 | 0.8219 / 0.6873 |

With argus-v3 the pooled AUC of the lift is within 0.01 of the reader on the mesh, with Reader v3 within 0.012. The AP is 0.006 to 0.036 lower; for the lift it is taken on the mean of the layers from -2 to +2, for the reader on the mesh on its one prediction at the surface. The largest difference is in the small region w058_2, at a break of the sheet. Values per region are in ABLATIONS.md, section 13.

The method was also compared with the argus-v3 renders of the open data on two more scrolls, PHerc0211 and PHerc0343. The open data hold one segment of each (22 December 2026), and each is compared as a whole. The segments have no public human pixel labels, so the render, another prediction and not ground truth, is the reference. The lift was run at the final setting with an umbilicus from `umb_from_ct.py`,
read on the segment as the mean of the layers from -2 to +2, and compared on every fourth row and column (`ablations/lift_view.py`, `ablations/compare_render.py`, results in `ablations/public_0211.json` and `ablations/public_0343.json`, figures in README.md). The open-data renders were made with tiles of 384 pixels every 192 pixels; the lift reads tiles of 256 pixels.
No setting of the lift was chosen on these scrolls. The constants of `umb_from_ct.py` were chosen on CT slices of 12 evaluation scrolls, PHerc0211 among them, without any ink information (TRAINING_DATA.md).

| Scroll | Segment | Pixels compared | Correlation | AUC for render at least 128 of 255 | Correlation, mirrored | Correlation, shifted by 700 to 2100 pixels |
|---|---|---|---|---|---|---|
| PHerc0211 (9.362 um) | 20261028201525, z 7537 to 9310 | 548,925 | 0.859 | 0.954 | 0.037 | 0.013 to 0.129 |
| PHerc0343 (8.64 um) | 20261007213123, z 9512 to 10999 | 658,850 | 0.857 | 0.946 | 0.077 | 0.043 to 0.269 |

On PHerc0343 the same line of capitals stands out in both. On PHerc0211 most letters to the left and to the right of the two vertical breaks of the surface stand out in both (correlation 0.87 and 0.91). Between the breaks the correlation is 0.76, and several letters are fainter or incomplete in the lift. On PHerc0343 the lift differs most in the torn parts, where neighbouring sheets come close and thin curved streaks appear.

![CT, 3D ink and public labels on windings w058 and w060 of PHerc1447](figures/ink_PHerc1447_w058_w060.png)

The two labelled windings of PHerc1447 in full (z 11000 to 14499). The ink was read from the level-1 volume (mean of 2 x 2 x 2 voxels, `ds_band.py`) of a run of `ink3d_volume.py` over z 0 to 15999, as the mean of the layers at -1, 0 and +1 level-1 voxels along the normal. In the labels,
white is ink, grey is labelled as no ink and black is not labelled. The AUC of this readout is 0.855 on w058 and 0.780 on w060 (every sixth row and column), and 0.880 on the part of w058 shown in README.md (every second row and column).

The labels are the ink labels of the Vesuvius Challenge open data for PHerc0841 and those of Hugging Face user YoussefMoNader for PHerc1447. The segment of PHerc0343 is by Erwin Nieuwlaar and the segment of PHerc0211 is by Priyank Aranke; their argus-v3 renders are from the Vesuvius Challenge open data (see THIRD_PARTY.md).
