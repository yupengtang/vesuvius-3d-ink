# Training data

## This submission

This submission contains no weights trained, fine-tuned or otherwise changed by us. The only trained component is a public reader checkpoint, used as published:
argus-v3 by default (`argus-v3.pth` of Hugging Face user ruiconte, SHA-256 `2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3`), or Reader v3 as an option
(`reader-v3.pth` of domenicor046, SHA-256 `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a`). The rules of the prize name Reader v3 as an allowed model. argus-v3 is a
weight average of four fine-tunes of Reader v3 on public data from scrolls outside the evaluation list (next sections). Sheet normals, surfaces and umbilicus files are computed from the CT without a trained model.

The settings of the method, and the choice of argus-v3 over Reader v3 as the default reader, were made by comparing variants on public ink labels. The regions are:

| Scroll and volume | Segment | x | y | z |
|---|---|---|---|---|
| PHerc0841, `20250821151531-9.366um-1.2m-113keV-masked.zarr` | 20260220214732 | 3642 to 4346 | 2946 to 3894 | 12944 to 13496 |
| | 20260220214732 | 3121 to 3641 | 2784 to 3280 | 14498 to 15083 |
| | 20260220214732 | 3503 to 3843 | 3755 to 4107 | 14558 to 14914 |
| | 20260221022814 | 2802 to 4190 | 2544 to 3941 | 13450 to 14988 |
| | 20260220213127 (w00) | 3936 to 4226 | 4097 to 4402 | 12959 to 13463 |
| | 20260220213127 (w00) | 3091 to 4018 | 3575 to 4496 | 13917 to 15603 |
| PHerc1447, `20250521151220-8.640um-1.2m-116keV-masked.zarr` | w058 | 2170 to 3188 | 2265 to 3472 | 13153 to 14475 |
| | w058 | 3097 to 5139 | 2186 to 2889 | 13105 to 14490 |
| | w058 | 5127 to 5435 | 2665 to 2993 | 13198 to 13852 |
| | w060 | 2539 to 3116 | 2435 to 2969 | 11938 to 13791 |
| | w060 | 3027 to 5101 | 2241 to 3278 | 11103 to 14097 |

Coordinates are voxels of the named volume (extent of the scored surface points). Crops around these points reach at most 270 voxels further. PHerc0841 is not an evaluation scroll. The reserved
third of PHerc1447 starts at z 16198, so no label and no crop of this comparison touches a reserved region.

During development, inference was also run in reserved regions to inspect the output and to measure the run time, which the rules permit. No label and no weight of this submission
comes from a reserved region. Three constants of the umbilicus script (weight of the balance of sheets, weight of the steps, windows) were chosen by comparing its centres with centres marked by eye on 38 CT slices of 12 evaluation scrolls, all of them in the
reserved thirds (45 variants), and with earlier umbilicus files of these scrolls (25 variants). The rules allow a method to be run on the reserved regions during development, for example to choose hyperparameters. The marks were used only for such a choice, for the script that makes the umbilicus file of exception 1. They contain no ink information, and nothing was trained with them.

## argus-v3: what its author has published

Sources, read on 2026-12-15 and 2026-12-21: the model card of https://huggingface.co/ruiconte/argus-v3 (revision `dc8eaad`) and the `README.md` of the training code,
https://github.com/ruiconte/ink-swarm (`native_v2_prep.py`, `fit_transfer.py`, `transfer_prep.py`, `train.py`, `seg_eval.py`; `prep.py` and `dense_prep.py` at commit `0adb666`).

| Item | What the author states |
|---|---|
| Initialisation | `domenicor046/reader-v3` (MIT), the same for all four runs; its training is described in the next section |
| Runs | four fine-tunes, averaged with equal weights; 12,000 iterations each, tiles of 256 pixels, batch 8, SGD, BCE with label smoothing 0.5 plus Dice; learning rate 2.5e-4 for two runs and 5e-4 for the other two; the depth order is never flipped |
| Data of every run | a different random 30 % block share of the 70 native segments of `domenicor046/reader-v2-labels` (MIT) |
| Additional data of the fourth run | renders of the 2.4 um scans of PHerc0139, PHerc1667, PHerc. Paris 4 and PHerc0814, converted to look like native 113 keV scans with a kernel fitted on a registered pooled and native pair of PHerc0814 (segment 46527 in the card) |
| Never used for training or selection | PHerc0841 and PHerc1447 |

The 70 native segments of reader-v2-labels are the 70 reader-v2-labels entries of the table "Volumes and regions" below (PHerc0009B, PHerc0139 at 9.362 um, PHerc0172, PHerc0343P,
PHerc0500P2, PHerc0814 at 9.362 um). The renders of the fourth run are made by `prep.py`, `dense_prep.py` and `transfer_prep.py` of ink-swarm.
They take the 2.4 um segments of the `ink_9um` corpus, with the dense labels of `domenicor046/ink9um-dense-labels` where these exist and the `ink_9um` labels otherwise,
and leave out the pixels of the validation masks. These are the 24 entries at 2.4 um in the table below and in `training_regions.csv` (PHerc0139 9, PHerc1667 6,
PHerc. Paris 4 8, PHerc0814 1), with the same labels. So every volume and segment used by argus-v3 is already listed in `training_regions.csv`.

## Reader v3: what its author has published

Sources, read on 2026-12-14:

- Reader v3: model card https://huggingface.co/domenicor046/reader-v3 (revision `aee1d64`); https://github.com/DomRusso2/reader-v3 (commit `4a9f1c6`), `README.md` and `train_config.json`
- Reader v2, its predecessor with the same training data: https://huggingface.co/domenicor046/reader-v2 (revision `72633d8`); https://github.com/DomRusso2/reader-v2 (commit `02c7b46`), `README.md`,
  `train_config.json`, `scripts/v2_run.py`, `scripts/p009b_train_config.py`
- ink9um-dense, the first model of the series: https://huggingface.co/domenicor046/ink9um-dense (revision `3e5e7ed`); https://github.com/DomRusso2/ink9um-dense (commit `dd5bc8f`), `configs/train_pseudo_ex016_config.json`
- labels: `ink_9um` of the Vesuvius Challenge team, https://huggingface.co/buckets/scrollprize/datasets/tree/ink_9um; https://huggingface.co/domenicor046/ink9um-dense-labels (revision `185a80a`);
  https://huggingface.co/datasets/domenicor046/reader-v2-labels (revision `112fe71`), with `manifest.csv`

### Steps of the training

| Step | Starts from | Data | Iterations, tile size | Published |
|---|---|---|---|---|
| 1. ink9um-dense | no earlier checkpoint named | the 29 entries on 2.4 um scans and on PHerc0139 at 9.362 um with `ink_9um` labels or ink9um-dense-labels (w016 with its `ink_9um` labels) | 78,125, 128 pixels; the checkpoint of step 75,000 was used | configuration and weights (`dense9um-w016excluded-step075000.pth`) |
| 2. fine-tuning on PHerc0009B | step 1 | the same 29 entries and the 14 segments of PHerc0009B | 12,000, 128 pixels | script that writes the configuration (`scripts/p009b_train_config.py`) and weights (`reader-v2-init-ft12k.pth`) |
| 3. Reader v2 | step 2 | all 99 entries | 40,000, 128 pixels | configuration, script and weights (`reader-v2-step040000.pth`) |
| 4. first stage of Reader v3 | step 3 | all 99 entries, according to the author | 30,000, 256 pixels | described in the Reader v3 README; we found no separate configuration and no checkpoint of this stage |
| 5. second stage of Reader v3 | step 4 | all 99 entries | 20,000, 384 pixels | configuration (`train_config.json`) and weights (`reader-v3.pth`) |

argus-v3 adds one more step after step 5: the four fine-tunes described in the previous section, averaged into `argus-v3.pth`.

The training program of Reader v3 is `koine_machines` of the Vesuvius Challenge team (`ink-detection/` on the branch `merge-ink-pipelines` of https://github.com/ScrollPrize/villa); that of argus-v3 is
`train.py` of https://github.com/ruiconte/ink-swarm. The training steps are documented by the two authors at the places listed here. This package reproduces the inference exactly, with fixed SHA-256 of the weights.

### Volumes and regions

The configuration of steps 3 and 5 lists the same 99 entries. [`training_regions.csv`](training_regions.csv) gives for each entry the public segment, the CT volume, the voxel size, the extent of the segment in z, y and x, the surface
volume that was the input, the mesh, and for the labels of Reader v2 the ink map from which they were made. Summary:

| Object | CT volume (`s3://vesuvius-challenge-open-data/`) | Voxel (um) | Entries and labels | z | y | x |
|---|---|---|---|---|---|---|
| PHerc0009B | `PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr` | 8.64 | 14 reader-v2-labels | 1167 to 10661 | 3310 to 5199 | 735 to 7427 |
| PHerc0139 | `PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr` | 9.362 | 5 `ink_9um`, 20 reader-v2-labels | 1448 to 8517 | 1680 to 5119 | 1304 to 5121 |
| PHerc0139 | `PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr` | 2.399 | 6 `ink_9um`, 3 ink9um-dense-labels | 3953 to 30393 | 6293 to 18337 | 5824 to 19472 |
| PHerc0172 | `PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr` | 7.91 | 4 reader-v2-labels | 1430 to 13756 | 779 to 6209 | 1266 to 7947 |
| PHerc0343P | `PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr` | 8.64 | 6 reader-v2-labels | 693 to 4077 | 1737 to 2802 | 1583 to 3671 |
| PHerc0500P2 | `PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr` | 9.362 | 18 reader-v2-labels | 934 to 7261 | 705 to 4326 | 230 to 3870 |
| PHerc0814 | `PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr` | 9.362 | 8 reader-v2-labels | 746 to 5933 | 1437 to 4863 | 950 to 4481 |
| PHerc0814 | `PHerc0814/volumes/20260309142202-2.399um-0.2m-78keV-masked.zarr` | 2.399 | 1 ink9um-dense-labels | 8537 to 16167 | 9329 to 16808 | 10373 to 17441 |
| PHerc1667 | `PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr` | 2.399 | 4 `ink_9um`, 2 ink9um-dense-labels | 1540 to 37473 | 1627 to 11624 | 2644 to 12783 |
| PHerc. Paris 4 | `PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr` | 2.4 | 8 `ink_9um` | 29384 to 73932 | 10201 to 25575 | 12646 to 23518 |

- Coordinates are voxels of the named volume. They are the bounding boxes of the whole segments (from the `meta.json` of the published meshes), so the labelled parts lie inside them. A few meshes reach slightly beyond the last slice of their
  volume. We compared five of the boxes with the mesh coordinates themselves; they agree.
- The surface volumes of the 2.4 um scans were reduced to about 9.6 um before the training (level 2 in the plane, mean of four layers).
- The short names of the `ink_9um` corpus do not follow the public numbering. For example, `pherc0139-w016` is the public segment `20250108000004-w029_2025010827`. The CSV file gives the public segment for every entry, taken from the tables in the `ink_9um`
  README and from `manifest.csv` of reader-v2-labels.
- The dense labels of the author come from ink maps that models of the Vesuvius Challenge team made from finer scans of the same segments (for PHerc0172 from the same scan). The training data of those team models are outside the scope of this list.

### Overlap with the evaluation data

The training data of both readers come from eight objects: PHerc0009B, PHerc0139, PHerc0172, PHerc0343P, PHerc0500P2, PHerc0814, PHerc1667 and PHerc. Paris 4.
None of them is one of the 13 scrolls in `scrolls.tsv`, so no data of argus-v3 or Reader v3 comes from a reserved third (the highest third of the z range of each of these 13 volumes, listed with its
start slice in `scrolls.tsv` and `README.md`), or from any other scan of the same 13 scrolls. PHerc0841 and PHerc1447, on which our settings were compared, are not among the eight objects either. These statements rest on the
published model cards and configurations of the two readers.
