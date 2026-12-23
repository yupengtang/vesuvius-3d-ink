# Rules of the 3D Ink Detection Prize and where they are met

The rules were taken from https://scrollprize.org/prizes (text of 2026-12-14). The default reader is argus-v3 (ruiconte); Reader v3 (domenicor046) is an option.

| Rule | How it is met | File |
|---|---|---|
| Input is a single 3D crop of at most 2.5 mm a side | 256^3 voxels: 2.40 mm at 9.362 um, 2.21 mm at 8.64 um; the program stops if the crop would be larger | `ink3d_volume.py` (`P`, check of `--um` in `main`) |
| Output is an ink prediction for that crop | `Lift.one` returns a map of 256^3 voxels | `ink3d_lift.py` |
| No segmentation, mesh or information from outside the crop | normals, surfaces and normalisation are computed from the crop | `ink3d_lift.py`; WRITEUP.md, "What a prediction depends on" |
| Intermediate quantities may be predicted from the same crop | sheet normals and surfaces | `ink3d_lift.py` (`sheet_normals`, `heights`) |
| Post-processing only within the current crop | there is none after the crop; crops with less than 5 % non-zero voxels are skipped | `ink3d_volume.py` (`MIN_FILL`) |
| Exception 1: umbilicus file | direction from the umbilicus to the crop centre; one file per scroll, made from the CT with the same procedure | `umbilicus/`, `umb_from_ct.py`, `tests/test_umbilicus.py` |
| Exception 2: simple blending of overlapping predictions | Gaussian-weighted average | `ink3d_volume.py` (`run`) |
| Same method, weights and settings for every scroll | constants in the code, not options; one reader for all scrolls; settings and the SHA-256 of the reader stored with every output | `ink3d_volume.py` (`OPTS`, `P`, `STRIDE`, `SIGMA`) |
| No data of the reserved regions used for training in any form, no model trained on them | the submission contains no weights trained by us; the published training data of argus-v3 and of Reader v3 come from eight objects, none of them one of the 13 scrolls, so none from a reserved third; the rules name Reader v3, the initialisation of argus-v3, as allowed | `TRAINING_DATA.md`, "Overlap with the evaluation data" |
| Final model trained only on other data, reproducibly from what is submitted | we trained nothing; the model is the unmodified public checkpoint argus-v3, a weight average of four fine-tunes of Reader v3 on public data of non-evaluation scrolls. The training of both is listed with links to code, configurations, labels and checkpoints as published by their authors; for one step of Reader v3 (30,000 iterations at 256 pixels) the README is the description. The inference is reproducible: fixed revision and SHA-256 of the weights, pinned package versions | `TRAINING_DATA.md`; `fetch_reader.py`, `requirements.txt`, `constraints.txt` |
| Use complies with the licence of each resource | list of licences and where they were read | `THIRD_PARTY.md` |
| Predictions in a thin slab around the recto, localised to a single sheet | surfaces that follow the sheets; measured depth profile with a full width at half maximum of about 150 um on PHerc0841 and 130 um on PHerc1447 | WRITEUP.md, "Localisation to a single sheet" |
| Submission: code | complete, with the required part of the `vesuvius` library | this folder |
| Submission: model weights | public checkpoints argus-v3 (default) and Reader v3, unchanged, with their licences; fixed revision and SHA-256; downloaded from the pages of their authors and verified | `weights/`, `fetch_reader.py` |
| Submission: script for a whole volume or a z range | `reserved`, `all` or `a:b`; `--z a:b` | `run_scroll.sh`, `ink3d_volume.py` |
| Submission: instructions | installation, commands, paths, time, memory, output | `README.md` |
| Submission: short write-up | method, inputs, localisation, checks on public labels for both readers | `WRITEUP.md` |
| Submission: every volume and region used in training, with coordinates | the submission contains no weights trained by us; regions used to compare settings and readers are listed with coordinates; all 99 training entries of Reader v3 with volume, public segment and extent in z, y, x; the fine-tuning data of argus-v3 are entries of the same list | `TRAINING_DATA.md`, `training_regions.csv` |
| Optional: preferred slab thickness | mean of five layers, -2 to +2 voxels around the recto | `README.md`, `WRITEUP.md` |
| Code, weights and training data public under an open licence | code MIT; umbilicus files CC BY-NC 4.0; argus-v3 and its training code MIT; Reader v3 and the two sets of dense labels of its author MIT; CT and surface volumes CC BY-NC 4.0. The `ink_9um` labels (23 of the 99 training entries of Reader v3) are public without a separate licence text; the rules allow the models `ink_9um` and reader-v3 by name | `LICENSE`, `THIRD_PARTY.md`, `TRAINING_DATA.md` |
| Evaluation on the highest third of each listed volume | paths, sizes and start slices of the 13 scrolls | `scrolls.tsv`, `README.md` |
| Possible evaluation on other data | the program takes any uint8 zarr volume; the umbilicus script works on any multiscale scroll volume | `ink3d_volume.py`, `umb_from_ct.py` |
