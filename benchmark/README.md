# The public PHerc0841 surface benchmark

DeepakEz proposed a fixed benchmark for 3D ink models in villa pull request [#2877](https://github.com/ScrollPrize/villa/pull/2877): 60,213 points on three
segments of PHerc0841 with public human-checked ink labels, read in the prediction volume at offsets of -4 to +4 voxels along the surface normal. The score is the mean
of the three segment AUCs. `surface_benchmark_0841.py` follows its points, tiles, normals, offsets and AUC on the 9.366 um side. It is a separate
implementation; its number of points (30,905, 18,750 and 10,558) equals the number in the pull request on every segment.

## Results

"At the surface" is the value at offset 0. "Maximum" takes, for every point, the largest prediction over the nine offsets and scores that; no offset is chosen with the labels.

| Prediction, no mesh used | At the surface | Maximum over -4 to +4 | Source |
|---|---|---|---|
| **released file `PHerc0841.zarr/1`, half resolution** | **0.876** | **0.878** | this script |
| lift at full resolution, argus-v3 | 0.875 | 0.878 | this script |
| lift at full resolution, Reader v3 | 0.854 | 0.858 | this script |
| [ToukoUrsin/ink3d](https://github.com/ToukoUrsin/ink3d), argus-v3 | 0.795 | 0.855 | its author |
| [ToukoUrsin/ink3d](https://github.com/ToukoUrsin/ink3d), Reader v3 | 0.791 | 0.850 | its author |
| [yuichi916/vesuvius-ink3d](https://github.com/yuichi916/vesuvius-ink3d), Reader v3 (submitted setting) | not given | 0.826 | its author |
| [yuichi916/vesuvius-ink3d](https://github.com/yuichi916/vesuvius-ink3d), Reader v4 (other method) | not given | 0.828 | its author |
| [ericnyt/vesuvius-3d-recto-stos](https://github.com/ericnyt/vesuvius-3d-recto-stos), argus-v3 | 0.750 | 0.812 | its author |
| [Grudgeboy/incrop-3d-ink](https://github.com/Grudgeboy/incrop-3d-ink), Reader v3 | 0.687 | 0.808 | measured by ToukoUrsin |
| ink96-im1-last (forrest, October 2026) | 0.667 | 0.677 | this script |
| ink96-im1-14000 (forrest, October 2026) | 0.642 | 0.649 | this script |
| `scrollprize/ink_3d_dino_guided` on 256-voxel crops | 0.603 | 0.598 | this script |
| `scrollprize/stos` | 0.550 | 0.546 | the pull request |

The usual way, a 2D reader on renders of the segmented surface, gives one value per point. These are the maps published in the open data, and one that I made:

| 2D map on the mesh | AUC at the same points |
|---|---|
| argus-v3, tiles of 384 | 0.885 |
| Reader v3, tiles of 384 | 0.874 (0.875 in the pull request) |
| Reader v5 (22 December 2026), run by me on the same meshes | 0.874 |
| Reader v4, tiles of 384 | 0.848 |
| ink9um-hybrid3d2d, tiles of 128 | 0.754 |

So the released file scores higher than the other mesh-free results I found on these points, and about as high as the readers on the mesh. argus-v3 on the mesh is still
0.007 to 0.009 higher. On the three segments the released file has 0.903, 0.886 and 0.845 (maximum), and `results_0841.json` holds the values at every offset.

## How to read the numbers

- The settings of the lift were chosen on ink labels of PHerc0841 and PHerc1447, and those labels overlap the six tiles of this benchmark. This is therefore not an independent test.
  The authors of ToukoUrsin/ink3d state the same for their settings.
- The tiles are 5 mm wide and there are six of them. The bootstrap published with ToukoUrsin/ink3d gives an interval of about 0.02 to 0.03 for the difference of two readers,
  so a difference of 0.02 in one column says little. The difference at the surface (0.876 against 0.795) is larger than that.
- argus-v3 and Reader v3 did not use PHerc0841 for training, according to their authors.
- The two models of the Vesuvius Challenge team were trained at 2.4 um and run outside their own resolution here. On the 2.4 um scan the pull request gives stos 0.571 at the surface and 0.610 as the maximum.
- forrest's ink96 volumes are an earlier release of whole-scan 3D ink for about 50 scans, much faster to compute, and they cover many more scrolls than this dataset:
  https://dl.ash2txt.org/community-uploads/forrest/ink3d/.

## A test on letters of three scrolls that were not used for any setting (PHerc0139, PHerc0814, PHerc1451)

On 23 December GreenTomato5 published letter labels of four scrolls ([herculaneum-strips](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips), labels MIT). PHerc0139, PHerc0814 and PHerc1451 were not used for any setting of this method.
The plan is in the headers of `label_test_letters_prep.py` and `label_test_letters.py` and was written before any score was computed. The letters were taken in a random order until the test needed 3,000 crops per scroll, and each scroll was run once with the released settings.
"Mean of the letters" is the AUC of ink against background inside the box of one letter, averaged over the letters.

| Scroll | Letters | Mean of the letters, no mesh | Mean of the letters, on the mesh | Difference (95 % interval) | All pixels, no mesh | All pixels, on the mesh |
|---|---|---|---|---|---|---|
| PHerc0139 | 63 of 200 | **0.839** | 0.855 | -0.017 (-0.026 to -0.006) | 0.835 | 0.859 |
| PHerc0814 | 96 of 110 | **0.868** | 0.880 | -0.013 (-0.023 to -0.003) | 0.844 | 0.850 |
| PHerc1451 | 11 of 11 | **0.734** | 0.742 | -0.008 (-0.043 to +0.029) | 0.673 | 0.663 |

Both columns use argus-v3. It was trained on labelled parts of PHerc0139 and PHerc0814, and these may include some of the letters. So the test does not show how the reader does on a new scroll. It shows how much of the reader is kept when it is run without a mesh.
PHerc1451 is not in the training data of argus-v3, but it has only 11 letters, drawn by hand on faint ink, and its interval is wide. The labels of the other two scrolls were made from the output of other ink models.
For the mesh the layers were read in both orders, plain and mirrored, and the best of the four was taken.

![The first ten letters of the random order of PHerc0139 and PHerc0814](../figures/letters_0139_0814.png)

The picture shows the first ten letters of the random order of two scrolls; none was picked by eye. The contrast of each box is stretched.
`results_letters.json` holds the values of every letter. To repeat it on a GPU, for example for PHerc0814:

```bash
python benchmark/label_test_letters_prep.py PHerc0814_batch1_main_tifxyz_labels.zip points PHerc0814
PYTHONPATH=.:benchmark python benchmark/label_test_letters.py points PHerc0814 \
  s3://vesuvius-challenge-open-data/PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr/0 \
  benchmark/umb_PHerc0814.json out.json weights/argus-v3.pth
```

## A test on a compressed scroll that was not used for any setting (PHerc0846A)

The settings were chosen on PHerc0841 and PHerc1447, so I tested them once on a third scroll. The points are the 28 tiles (7 sheets, 40,000 points each) that the author of
ToukoUrsin/ink3d selected from the labels and meshes of [HercUeNet](https://github.com/jeff-j-chen/HercUeNet) (MIT). The plan is in the header of `label_test_0846A.py` and was written before any result was seen.
The settings are those of the released volumes, and the umbilicus comes from `umb_from_ct.py`. The values are means of the AUC of the seven sheets.

| Prediction | Mesh used | At the surface | Maximum over -4 to +4 | Blank papyrus called ink when 80 % of the ink is found |
|---|---|---|---|---|
| **lift, argus-v3 (released settings)** | no | **0.638** | 0.619 | 0.65 |
| lift, Reader v3 | no | 0.612 | 0.602 | 0.70 |
| ToukoUrsin/ink3d, Reader v3 (its author's number) | no | 0.565 | 0.630 | |
| ToukoUrsin/ink3d, argus-v3 (its author's number) | no | 0.559 | 0.607 | |
| argus-v3, tiles of 256 every 128 | yes | 0.738 | | 0.48 |
| argus-v3, tiles of 384 | yes | 0.755 | | 0.43 |
| Reader v3, tiles of 256 every 128 | yes | 0.710 | | 0.53 |
| Reader v3, tiles of 384 | yes | 0.727 | | 0.50 |

This scroll is compressed, and the readers do worse on it with a mesh too. The lift loses 0.10 to 0.12 against the mesh here, much more than on PHerc0841. After the test I looked for the reason. In about half of the 28 tiles
the sheet runs almost along the direction from the umbilicus (the cosine between that direction and the sheet normal is below 0.25), so the umbilicus says little about which side of the sheet is the recto. In several of these tiles the
lift is far below the mesh, but it also loses in some tiles where the direction is clear. In strongly compressed parts of a scroll the volumes should therefore be trusted less.
`results_0846A.json` holds the values of every sheet and tile.

To repeat it, build the points and windows with `bench/clean/build_846a.py` and `bench/clean/control2d.py prep` of ToukoUrsin/ink3d, then run on a GPU:

```bash
PYTHONPATH=.:benchmark python benchmark/label_test_0846A.py POINTS WINDOWS benchmark/umb_PHerc0846A.json out.json \
  argus-v3=weights/argus-v3.pth reader-v3=weights/reader-v3.pth
```

## Reproduce the first row

No GPU is needed, only `pip install "zarr>=3" numpy scipy tifffile imagecodecs s3fs aiohttp huggingface_hub`. The script downloads the meshes, the labels and the needed part of the released file (about 135 MB) and takes about one minute.

```bash
python benchmark/surface_benchmark_0841.py released cache out.json hf://datasets/yupengtang/vesuvius-3d-ink/PHerc0841.zarr/1
```

The other modes: `maps` for the 2D maps, `lift` for the method itself (GPU), and `full` for any other full-resolution ink volume on this CT volume:

```bash
python benchmark/surface_benchmark_0841.py maps cache maps.json argus-v3 reader-v3 reader-v4 hybrid3d2d
python benchmark/surface_benchmark_0841.py lift cache lift.json umbilicus/umb_PHerc0841.json \
  flip_w=true,mirror=false,rot180=true,step=4,tile=256,anch=0.03,weigh=true,smax=96,cg=30,fmad=true 0.1875 \
  argusv3=weights/argus-v3.pth readerv3=weights/reader-v3.pth
```

The ink96 volumes need the `volcomp-zarr` codec from https://github.com/SuperOptimizer/volume-compressor and `CODEC=volcomp` in the environment.

## The same surface read from two volumes

`figures/compare_PHerc0211.png` and `figures/compare_PHerc0841.png` show one surface read from the released volume and from the ink96 volume of forrest (ink96-im1-14000 for PHerc0211, ink96-im1-last for PHerc0841), next to the argus-v3 map of the open data.
Both volumes are read in the same way: the mean of -2 to +2 CT voxels along the normal, at two CT voxels per pixel, stretched from the 2nd to the 99.5th percentile of the panel.

To see whether another depth suits ink96 better, I read it at every offset from -6 to +6 voxels, and as mean and maximum over several slabs, among them the maximum over -1 to +5 that its author uses. The table gives the pixel correlation with the argus-v3 map.

| Surface | released volume | released volume, mirrored | ink96, slab of the figure | ink96, best of all readings | ink96, maximum over -1 to +5 |
|---|---|---|---|---|---|
| PHerc0211, 20261028201525 | 0.869 | 0.041 | 0.318 | 0.321 | 0.298 |
| PHerc0841, w00 | 0.801 | 0.022 | 0.316 | 0.320 | 0.305 |

The released volume is made with argus-v3 too, so this correlation favours it. For scores against ink labels see the table at the top. ink96 covers about 50 scans in one pass without overlap between its windows, and its author describes the seams that are visible in the figures.

`compare_volumes.py` makes the maps. It needs the output of `ink_on_surface.py` and the `volcomp_zarr` codec from https://github.com/SuperOptimizer/volume-compressor.
