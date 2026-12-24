# 3D ink volumes of Herculaneum scrolls, made without a mesh

Yupeng Tang

The ink of five Herculaneum scrolls, already computed in 3D. Download a volume and read the ink on any surface traced on the same scan, without a GPU:

```bash
python ink_on_surface.py my_surface.tifxyz PHerc0841 ink.tif
```

On the public PHerc0841 benchmark the released file has an AUC of 0.876 without a mesh; the same reader on the traced surface has 0.885. The volumes are here: https://huggingface.co/datasets/yupengtang/vesuvius-3d-ink. This repository holds the method that made them and the tools to read them.

![The same surface of PHerc0211 read three ways](figures/compare_PHerc0211.png)

**The same surface of PHerc0211 read three ways.** Top: the usual way, a 2D reader (argus-v3) run on a traced surface. Middle: this work, computed in 3D without any surface. Bottom: ink96, the earlier public 3D ink volumes by forrest, which cover about 50 scans.
Ink of PHerc0211 was not used to choose the settings of this method. The middle panel uses the same reader as the top one, so the two are expected to agree where the sheets are followed correctly. Both volumes are read at the same depth with the same contrast rule; other depths do not make the ink96 panel clearer ([benchmark/README.md](benchmark/README.md)).
The surface is the public segment `20261028201525` by Priyank Aranke (z 7537 to 9310), shown whole.

This program predicts ink directly in the CT volume of a Herculaneum scroll, or in a z range of it, without a segmentation and without a mesh. Ink is usually read on renders of traced surfaces, so every new or corrected surface needs a new
render and a new model run. Here the volume is processed once, and the result is a 3D ink volume on the voxel grid of the CT. Ink on any surface traced on the same CT volume, within the computed range, can then be read from it without running a model.

Ink volumes of PHerc1447 (below its reserved third), PHerc0841 (the whole scroll) and parts of PHerc0211 (2,560 slices), PHerc0306B (3,072 slices) and PHerc0343 (2,048 slices), stored at half resolution, can be downloaded here: https://huggingface.co/datasets/yupengtang/vesuvius-3d-ink.

![The same place on PHerc0841 read three ways](figures/compare_PHerc0841.png)

The same comparison on a part of segment w00 of PHerc0841. The settings of the method were chosen on ink labels of this scroll and of PHerc1447.

On the public PHerc0841 benchmark of villa pull request [#2877](https://github.com/ScrollPrize/villa/pull/2877) (60,213 points, mean AUC of three segments), the downloadable half-resolution file gives:

| Prediction | Mesh used | At the surface | Maximum over -4 to +4 voxels |
|---|---|---|---|
| **released file of this work** | no | **0.876** | **0.878** |
| ToukoUrsin/ink3d, argus-v3 (its author's number) | no | 0.795 | 0.855 |
| yuichi916/vesuvius-ink3d (its author's number) | no | not given | 0.828 |
| ericnyt/vesuvius-3d-recto-stos (its author's number) | no | 0.750 | 0.812 |
| ink96-im1-last volume by forrest | no | 0.667 | 0.677 |
| official 3D model `scrollprize/ink_3d_dino_guided`, trained at 2.4 um | no | 0.603 | 0.598 |
| official 3D model `scrollprize/stos` on this scan, trained at 2.4 um (number of the pull request) | no | 0.550 | 0.546 |
| argus-v3 map of the open data | yes | 0.885 | |
| Reader v3 map of the open data | yes | 0.874 | |
| Reader v5, run by me on the same meshes | yes | 0.874 | |

The settings of this method were chosen on labels of PHerc0841 and PHerc1447, so this is not an independent test.

The settings were chosen on PHerc0841 and PHerc1447, so I also tested the method on letters of scrolls that were not used for any setting. The labels are by GreenTomato5 (23 December), the plan was written down first, and each scroll was run once. On 63 letters of PHerc0139 the mean AUC per letter is 0.839 without a mesh and 0.855 with the same reader on the mesh. On 96 letters of PHerc0814 it is 0.868 and 0.880, and on the 11 letters of PHerc1451 0.734 and 0.742. argus-v3 itself was trained on parts of PHerc0139 and PHerc0814, so this shows how much is kept without a mesh, not how the reader does on a new scroll.

A second test is on a compressed scroll that was not used for any setting either, PHerc0846A (public labels of HercUeNet, 7 sheets, 280,000 points). The plan was written down first and the test was run once with the released settings. The scroll is compressed and hard for every reader. Without a mesh the mean AUC is 0.638 at the surface and 0.619 as the maximum over -4 to +4 voxels; ToukoUrsin/ink3d has 0.565 and 0.630 on the same points (its author's numbers). argus-v3 on the traced mesh has 0.738 to 0.755, so on this scroll a good mesh is clearly better. Details are in the benchmark folder. All rows, the caveats and a script that repeats the first row in about a minute without a GPU are in
[benchmark/README.md](benchmark/README.md).

On a larger set of public ink labels of two scrolls, pooled over all labelled pixels, the method works about as well as the same reader run on the segmented surface:

| Pooled pixel AUC, reader argus-v3 | PHerc0841 | PHerc1447 |
|---|---|---|
| this method, no mesh | 0.882 | 0.818 |
| the reader on the segmented surface (usual way) | 0.883 | 0.825 |

The average precision is 0.016 (PHerc0841) and 0.036 (PHerc1447) lower, and one small region at a break of the sheet on w058 is clearly worse (0.70 against 0.86). WRITEUP.md and section 13 of ABLATIONS.md give all values, per region and for a second reader.

Every prediction comes from one crop of 256 x 256 x 256 voxels (2.40 mm at 9.362 um, 2.21 mm at 8.64 um) and from the direction of the umbilicus.
The default reader is argus-v3 (ruiconte), a public weight average of four fine-tunes of Reader v3 (domenicor046). Reader v3 can be selected instead. The method is described in [WRITEUP.md](WRITEUP.md).

## Read ink on your own surface

This needs no GPU and no model. Give the program a tifxyz surface traced on the same CT volume and the name of the scroll:

Needs Python 3.11 or newer.

```bash
pip install "zarr>=3" numpy scipy tifffile imagecodecs huggingface_hub
python ink_on_surface.py path/to/my_surface.tifxyz PHerc0841 ink.tif
```

It downloads only the files that the surface touches, and it stops with a message if the surface names another scan. The surface may also be an address in the open data, for example

```bash
python ink_on_surface.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz PHerc0841 w00.tif
```

This public segment touches 2.8 GB of the ink volume; with the download it took 101 seconds on a cluster login node. On the benchmark points of the segment the map has an AUC of 0.918.

## As an overlay in VC3D

VC3D can open an ink volume from its address, without a download, and show it over the CT:

1. Open or create a project and attach the CT of the scroll at full resolution.
2. Choose File > Attach Remote Zarr..., paste `https://huggingface.co/datasets/yupengtang/vesuvius-3d-ink/resolve/main/PHerc0841.zarr` and click Open.
3. Select the CT again as the main volume, then choose the ink under "Overlay volume" in the Overlay panel.

![PHerc0211 in VC3D, with the ink volume switched on and off](figures/vc3d_PHerc0211.jpg)

This is the Windows build of VC3D of 22 December 2026 (villa commit `71b92c0c`). The CT and the ink were both opened from their public addresses. Left: the public segment `20261028201525` by Priyank Aranke. Right: two slices through the CT. The ink lies along the papyrus sheets. In the picture the overlay window is 90 to 255 and the ink is averaged over 2 layers on each side of the surface.

I opened the files through the program's control interface (`--agent-bridge`), so the menu names above are taken from the source code.
`vc_render_tifxyz` of that version does not open these files, because it always asks for level 0. Use `ink_on_surface.py` instead.

## Many windings at once

![Ink on eight windings of PHerc0841, read from the released volume](figures/strip_PHerc0841_T034-T041.png)

**Eight of the 92 windings of PHerc0841 that I read from the released ink volume. No model was run for this picture.** The rows are lines of writing. These eight were chosen by eye because their rows are the clearest; [all 92](figures/strip_PHerc0841.jpg) are about 3,100 cm2 of papyrus
(z 8500 to 15000), and reading them took 27 minutes on 12 CPU cores. Rows can be seen on most windings; the innermost and outermost ones show little, and the large bright patches are not writing.
The surfaces are the flattened windings that GreenTomato5 published on 20 December as one strip
([herculaneum-strips](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips)) and on 21 December as single meshes ([herculaneum-winding-meshes](https://huggingface.co/datasets/GreenTomato5/herculaneum-winding-meshes), CC BY-NC 4.0). They were not used to make the ink volume. The settings of the method were chosen on ink labels of this scroll and of PHerc1447. Details: [windings/README.md](windings/README.md).

## Side by side with the usual way

The usual way traces a surface first, renders it and runs the 2D reader on the render. This method never sees the surface: it predicts ink in the CT volume, and the surface is used only to look at the result. The reader is the same.

**PHerc0343**

![PHerc0343: argus-v3 on the segmented surface, and this method](figures/side_PHerc0343.png)

PHerc0211 is shown at the top of this page.

The surfaces are the public segments `20261007213123` of PHerc0343 (z 9512 to 10999) and `20261028201525` of PHerc0211 (z 7537 to 9310), shown whole. Neither of these two CT volumes is in the training data of argus-v3; PHerc0343P, which is in it, is a separate object with its own scan (TRAINING_DATA.md).
The settings of the lift were chosen on PHerc0841 and PHerc1447 only. The constants of the umbilicus script were chosen on CT slices of 12 scrolls, PHerc0211 among them, without any ink information.
The upper panel, and the top panel of the first figure, is the argus-v3 render published with the segment in the Vesuvius Challenge open data. The segment of PHerc0343 is by Erwin Nieuwlaar and the segment of PHerc0211 is by Priyank Aranke, both from their First Letters Prize submissions (CC BY-NC 4.0, see THIRD_PARTY.md).
In runs on the segments alone the two readings agree with a pixel correlation of 0.857 (PHerc0343) and 0.859 (PHerc0211); a mirrored or sideways shifted panel gives 0.01 to 0.27.
Differences are largest between the two vertical breaks of the PHerc0211 surface and in the torn parts of PHerc0343 (WRITEUP.md).

**PHerc0841**

![PHerc0841: CT, argus-v3 on the mesh, this method, public ink labels](figures/side_PHerc0841.png)

**PHerc1447**

![PHerc1447: CT, argus-v3 on the mesh, this method, public ink labels](figures/side_PHerc1447.png)

Part of segment w00 of PHerc0841 (z 13641 to 15814) and of winding w058 of PHerc1447 (z 13081 to 14494, below the reserved third). The third panel is read from the released level-1 volumes. White in the labels is ink, grey is
labelled as no ink, black is not labelled; the PHerc1447 labels are by YoussefMoNader. Every ink panel is stretched from its own 2nd to its own 99.5th percentile. Both windings of PHerc1447 in full are shown in WRITEUP.md.

## Related work

Several people released mesh-free 3D ink tools for this scan resolution in December 2026, most of them before this one, and the idea of reading a sheet inside a CT crop with a 2D reader is not new here:
[Grudgeboy/incrop-3d-ink](https://github.com/Grudgeboy/incrop-3d-ink), [ericnyt/vesuvius-3d-recto-stos](https://github.com/ericnyt/vesuvius-3d-recto-stos),
[yuichi916/vesuvius-ink3d](https://github.com/yuichi916/vesuvius-ink3d), [AmfixXx/vesuvius-local-3d-ink](https://github.com/AmfixXx/vesuvius-local-3d-ink) (all 13 December) and
[ToukoUrsin/ink3d](https://github.com/ToukoUrsin/ink3d) (22 December). Further tools appeared between 18 and 23 December: [greenbrettmichael/vesuvius-3d-ink](https://github.com/greenbrettmichael/vesuvius-3d-ink),
[ozisautonomoussystems/vesuvius-rectoink-16](https://github.com/ozisautonomoussystems/vesuvius-rectoink-16), [Raj037/ink3d](https://github.com/Raj037/ink3d), [Kapersky1337/recto-3d](https://github.com/Kapersky1337/recto-3d)
and [laoniandisko/atlas-ink-3d](https://github.com/laoniandisko/atlas-ink-3d). They report scores on other test sets, so they are not in the table above. As of 23 December 2026 I found no ink volumes to download in any of these repositories. forrest released whole-scan 3D ink volumes of about 50 scans in October 2026
([ink96](https://dl.ash2txt.org/community-uploads/forrest/ink3d/)), PHerc1447, PHerc0841 and PHerc0211 among them, made with a 3D network.
The Vesuvius Challenge open data also holds 3D ink prediction volumes of PHerc. Paris 4, made from its high-resolution scan.
What this work adds is a set of volumes for scans of 8.6 to 9.4 um that can be downloaded and that score about as high on PHerc0841 as the 2D reader on the mesh, and a run time of about 0.5 s per crop on a 48 GB slice of an RTX PRO 6000 (Blackwell), which makes a whole scroll practical (about 32 GPU hours for PHerc0841).

## Files

| File | Purpose |
|---|---|
| `ink3d_volume.py` | inference on a whole volume or on a z range |
| `ink3d_lift.py` | the method on one crop |
| `run_scroll.sh`, `scrolls.tsv` | one command per scroll of the 2027 Grand Prize list, with paths, sizes and reserved ranges |
| `weights/`, `fetch_reader.py` | the licences of the two readers, argus-v3 (default) and Reader v3 (option); the script downloads a checkpoint, unchanged, from the page of its author into `weights/` and verifies its SHA-256 |
| `umbilicus/`, `umb_from_ct.py` | umbilicus files of the 13 scrolls, of PHerc0841, of PHerc0343 and of PHerc0306B (with their licence) and the script that made them from the CT |
| `ds_band.py` | level 1 of an output (mean of 2 x 2 x 2 voxels, zarr format 3), as used for the 3D ink dataset of this method |
| `vesuvius/` | the part of the Vesuvius Challenge library (villa, ScrollPrize) that builds the reader network; argus-v3 and Reader v3 share it ([VENDORED.md](vesuvius/VENDORED.md)) |
| `tests/` | tests, no GPU needed |
| `TRAINING_DATA.md`, `training_regions.csv` | training data, with all volumes and regions |
| `THIRD_PARTY.md`, `LICENSE`, `CHECKLIST.md` | licences, and the rules of the 3D Ink Detection Prize mapped to files |
| `ink_on_surface.py` | ink on a tifxyz surface from the released volumes, no model and no GPU |
| `windings/` | the ink of 92 windings of PHerc0841: how the picture was made, agreement with letter boxes, scripts |
| `benchmark/` | the public PHerc0841 surface benchmark: results, comparison with other methods, script |
| `ABLATIONS.md`, `ablations/` | measured ablations of the lift (what matters for mesh-free 3D ink), with the result files and the scoring scripts |
| `MESH_FRAME_PHerc1447.md`, `tools/fix_mesh_frame.py`, `figures/slice_*.png`, `data/mesh_frame_sweep.tsv` | eleven PHerc1447 meshes published in an older frame: earlier reports by others, evidence, matrices and the script that corrects them |

## Installation

Linux, Python 3.12, and an NVIDIA GPU with 24 GB of memory that is supported by PyTorch 2.14 (CUDA 13). With the option `--column 4` a GPU with 8 GB should be enough
(see "Time, memory, storage"). The environment takes about 5.6 GB of disk space.

```bash
python3.12 -m venv env && source env/bin/activate
pip install -r requirements.txt -c constraints.txt
python fetch_reader.py              # weights/argus-v3.pth, 273 MB: checks the SHA-256, downloads the file if it is missing
python fetch_reader.py --reader reader-v3   # optional: weights/reader-v3.pth, 138 MB
python tests/test_volume.py         # tiling, blending, z ranges, several processes, restart
python tests/test_package.py        # scroll table, umbilicus files, every fetched reader on a synthetic crop
python tests/test_umbilicus.py      # umbilicus script on a synthetic slice; packaged centres against the CT (reads from S3)
python tests/test_ink_on_surface.py # ink_on_surface.py on a synthetic volume with known values
python tests/test_fix_mesh_frame.py # mesh frame script on a synthetic mesh: matrices, missing points, round trip
```

The five tests end with `ALL OK`. On 23 December I went through these steps with a fresh clone and an empty Python environment. A box of 256 x 768 x 768 voxels of PHerc0211, computed again with `run_scroll.sh`, was equal to the published volume up to rounding. `constraints.txt` fixes the indirect dependencies as well.

## Running

The highest third of a scroll, a z range, or the whole volume, on one GPU:

```bash
bash run_scroll.sh PHerc0257 out/PHerc0257.zarr reserved
bash run_scroll.sh PHerc0257 out/PHerc0257_z14000.zarr 14000:14512
bash run_scroll.sh PHerc0257 out/PHerc0257_all.zarr all
```

Several GPUs of one machine, here four:

```bash
bash run_scroll.sh PHerc0257 out/PHerc0257.zarr reserved 4
```

Reader v3 instead of argus-v3 (after `python fetch_reader.py --reader reader-v3`):

```bash
READER=reader-v3 bash run_scroll.sh PHerc0257 out/PHerc0257_reader-v3.zarr reserved
```

Options of `ink3d_volume.py` can be added at the end, for example for a GPU with less than 24 GB:

```bash
bash run_scroll.sh PHerc0257 out/PHerc0257_column4.zarr reserved --column 4
```

`run_scroll.sh` only fills in the path, the umbilicus file, the reader and the z range. The direct command is

```bash
python ink3d_volume.py \
  s3://vesuvius-challenge-open-data/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/0 \
  umbilicus/umb_PHerc0257.json out/PHerc0257.zarr \
  --reader weights/argus-v3.pth --um 9.362 --z 12581:18872
```

- The volume may also be an `https://` address or a local path. It must be one resolution level of the zarr (`.../0`).
- `--z`, `--y` and `--x` select a range `a:b`. Without them the whole axis is processed.
- `--shard i/n` gives process `i` (from 0) of `n` its own part of the volume. Processes on different machines can share the work if they
  write to the same output folder with the same options: start `n` processes with `--shard 0/n` to `--shard n-1/n`.
- Starting the same command again continues an interrupted run. A run with another z range, another reader or another value of `--column` needs another output folder.
- Stopping `run_scroll.sh` (Ctrl-C or SIGTERM) also stops its Python processes.
- One progress line is printed for each column of crops and each layer of 128 slices. Columns at the edge of the volume are empty and fast, so the remaining time is unreliable until
  several filled columns are done. The first line of a filled column can take more than 3 minutes, also after a restart.
- For another scroll, make an umbilicus file first: `python umb_from_ct.py s3://.../NAME.zarr umb.json` (the zarr without the level).

The settings of the method are constants in `ink3d_volume.py`. They are the same for every scroll and are not command line options.

## Scrolls

Sizes were read from the `.zarray` files on 2026-12-14. The reserved range is the highest third of the z axis. The Vesuvius Challenge
evaluates the 3D Ink Detection Prize on it, and the rules of that prize forbid training on data from this range in any form, including pseudo-labels made from
predictions there. Running inference there is allowed, and the option `reserved` is meant for that only. The range starts at two thirds of the number of slices, rounded down, and ends at the last slice. All volumes are in `s3://vesuvius-challenge-open-data/`.

| Scroll | Voxel size (um) | Size z, y, x | Reserved z range | Volume |
|---|---|---|---|---|
| PHerc0125 | 9.362 | 20840, 8387, 8387 | 13893:20840 | `PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0` |
| PHerc0191 | 9.362 | 18977, 8387, 8387 | 12651:18977 | `PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr/0` |
| PHerc0211 | 9.362 | 19416, 7948, 7948 | 12944:19416 | `PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0` |
| PHerc0257 | 9.362 | 18872, 8388, 8388 | 12581:18872 | `PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/0` |
| PHerc0268 | 8.640 | 14833, 12145, 12145 | 9888:14833 | `PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr/0` |
| PHerc0358 | 9.362 | 14744, 7783, 7783 | 9829:14744 | `PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr/0` |
| PHerc0800 | 8.640 | 24298, 9867, 9867 | 16198:24298 | `PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr/0` |
| PHerc0813 | 9.362 | 16993, 7947, 7947 | 11328:16993 | `PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr/0` |
| PHerc0826 | 9.362 | 16920, 8169, 8169 | 11280:16920 | `PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr/0` |
| PHerc1203 | 9.362 | 18977, 6844, 6844 | 12651:18977 | `PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr/0` |
| PHerc1218 | 8.640 | 23247, 7593, 7593 | 15498:23247 | `PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr/0` |
| PHerc1447 | 8.640 | 24297, 8343, 8343 | 16198:24297 | `PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0` |
| PHerc1545 | 9.362 | 20961, 7506, 7506 | 13974:20961 | `PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0` |

## Output

`OUT.zarr` is a zarr (format 2) group with one array, `0`: unsigned 8-bit, same shape and voxel grid as the input volume, chunks of 128^3.

```python
import zarr
ink = zarr.open("out/PHerc0257.zarr", mode="r")["0"]      # ink[z, y, x], the same indices as in the CT volume
```

The value is 255 times the ink score of the reader. It is 0 outside the requested range, where the CT is 0, and where no crop gave an
answer. Both readers were trained with label smoothing of 0.5, so their scores lie mostly between 0.25 and 0.75. For display, a window from about 64 to 191 is
suitable, or a stretch from the median to the 99.5th percentile of the rendered surface.

Preferred slab for rendering: the mean of the five layers from -2 to +2 voxels around the recto surface along its normal (about
47 um at 9.362 um, 43 um at 8.64 um). The reason is given in WRITEUP.md.

## Time, memory, storage

Measured on a 48 GB slice (MIG 2g.48gb) of an NVIDIA RTX PRO 6000 Blackwell, reading from S3: PHerc1447, z 16896:17152, all y and x: 28.7 minutes, 3253 crops,
0.53 s per crop, 1.6 GB of output, 6.7 GB of host memory. These figures are for this GPU slice and were measured with Reader v3. argus-v3 has the
same network and took the same time per crop as Reader v3 in the scoring runs of WRITEUP.md (0.48 s on PHerc0841, 0.49 s on PHerc1447).

- This range of 256 slices used three layers of crops. A long run needs one layer of crops per 128 slices, so the reserved third of
  PHerc1447 (8099 slices) takes about 10 GPU hours on this slice and about 50 GB of output, estimated from the measured range. The time of a scroll is
  proportional to its number of crops that contain papyrus.
- The work can be divided between GPUs. Several processes give the same result as one (tested on the CPU and with two processes on one GPU); the speed was measured with one process.
- GPU memory (measured with Reader v3, which has the same network as argus-v3): the default needs a GPU with 24 GB (peak 16.2 GB allocated and 21.1 GB reserved by PyTorch). With a limit of 23 GB set in PyTorch the program works, with 17 GB it runs out of memory. On smaller GPUs add
  `--column 4` (peak 3.6 GB allocated, 5.9 GB reserved; it also works with a limit of 5 GB, at about half the speed). It computes about one third more crops. These limits were set in software. The value of `--column` must be the same for all processes of a run.
- The last slices of some volumes show parts of the scan holder or nothing instead of papyrus. These slices are outside the scope of the method. On the slices we viewed (one in 400) this is the case from z 13800 in PHerc0268, 14600 in PHerc0358,
  23400 in PHerc0800, 22600 in PHerc1218 and 23800 in PHerc1447.
- On 16 CPU cores a crop takes about 17 s. `run_scroll.sh ... 0` uses the CPU, for small checks only.

## Licence

The files written for this package are under the MIT licence (`LICENSE`). The folder `vesuvius/` (MIT, with some files derived from Apache-2.0 code), the reader checkpoints that `fetch_reader.py` downloads into `weights/` (MIT, other authors) and the files in `umbilicus/`, `figures/` and `data/` and the two files `ablations/umb_mesh_*.json` (CC BY-NC 4.0) have
their own terms, which are given in [THIRD_PARTY.md](THIRD_PARTY.md) and, for `vesuvius/`, `weights/` and `umbilicus/`, also in the folder itself.
