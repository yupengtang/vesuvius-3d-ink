# Ink of 92 windings of PHerc0841

![Ink on 92 windings of PHerc0841](../figures/strip_PHerc0841.jpg)

GreenTomato5 published 92 flattened windings of PHerc0841 (z 8500 to 15000) in December 2026: on 20 December as one tifxyz strip with boxes around letters
([herculaneum-strips](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips)), and on 21 December as single meshes ([herculaneum-winding-meshes](https://huggingface.co/datasets/GreenTomato5/herculaneum-winding-meshes)). The strip is used here.
They lie on the CT volume of `PHerc0841.zarr`, inside the range of this dataset. I read the released half-resolution ink volume on the whole strip. No model was run, and the ink volume was made without these surfaces.

A 2D ink prediction of the same strip already exists in the dataset of GreenTomato5. What this shows is that one ink volume serves surfaces that somebody else makes later.

- 884 million pixels of 18.7 um, about 3,100 cm2 of surface.
- 24 seconds for the download (7.3 GB; the command below leaves out one row of files that is not needed) and 27 minutes for the reading, on 12 CPU cores of a cluster node.
- Each pixel is the mean score over -2 to +2 CT voxels along the normal. The picture above shows the scores from 70 to 180 with one contrast for the whole scroll, reduced 8 times and then to the width of the picture.
  The innermost winding is at the top left and the outermost at the bottom right.

## What can be seen

Rows of writing, about 6 mm apart, can be seen on most windings between about the 14th and the 84th, counted from the inside. The innermost dozen and the outermost eight show little. Large bright patches, for example at the bottom of the fourth row, are not writing.
The picture shows where the lines are; single letters have to be checked at full size.

![Windings T034 to T041](../figures/strip_PHerc0841_T034-T041.png)

Windings T034 to T041 (the 35th to the 42nd from the inside) at 150 um per pixel, chosen by eye because their rows are the clearest. The names are those of GreenTomato5.

![A window of the strip and the letter boxes in it](../figures/strip_PHerc0841_detail.png)

The window of 3000 pixels (56 mm) that holds the most boxes of complete letters. Left: this dataset. Right: the letters boxed by GreenTomato5 (white: complete letters, light grey: partial letters, dark: surface without a label). Not every boxed letter can be recognised in the left panel.

## Agreement with the letter boxes

The boxes hold ink masks that GreenTomato5 made by a threshold on a 2D ink prediction, so this is agreement between two predictions and not a test against independent truth.

| 91 boxes of complete letters | AUC inside the box |
|---|---|
| median | 0.925 |
| lowest, highest | 0.788, 0.995 |
| all pixels together | 0.915 |
| control: ink map mirrored in the box, median | 0.705 |
| control: ink map taken one box width to the left, median | 0.591 |

`agreement_PHerc0841.json` lists every box. The boxes lie on 42 of the 92 windings. The shifted control is missing for three boxes that have no labelled surface to the left.

## Repeat it

```bash
hf download yupengtang/vesuvius-3d-ink --repo-type dataset --include "PHerc0841.zarr/zarr.json" "PHerc0841.zarr/1/zarr.json" "PHerc0841.zarr/1/c/1[5-9]/**" "PHerc0841.zarr/1/c/2[0-9]/**" --local-dir ink
hf download GreenTomato5/herculaneum-strips --repo-type dataset --include "PHerc0841/*tifxyz_labels.zip" --local-dir strips
unzip -q strips/PHerc0841/PHerc0841_z8500-15000_tifxyz_labels.zip -d strips
python windings/strip_ink.py ink/PHerc0841.zarr/1 strips/PHerc0841_z8500-15000 strip.npy 12
python windings/strip_agreement.py strip.npy strips/PHerc0841_z8500-15000 agreement.json
```

The reading needs about 48 GB of memory and disk space for the download. For a single surface use [`ink_on_surface.py`](../ink_on_surface.py).
