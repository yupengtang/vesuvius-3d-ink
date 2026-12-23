# Origin of this folder

Source: https://github.com/ScrollPrize/villa, commit `6d96303adb56105d26f5da63e01e7c5716780204` (2026-12-03), folder `vesuvius/src/vesuvius`.
Licence: MIT, Copyright (c) 2024 Vesuvius Challenge (`LICENSE` in this folder, copied from the root of that repository).

The full package needs Python 3.14 and several compiled packages of the same repository that are not on PyPI. Building the
Reader v3 network (argus-v3 has the same network) needs only the files below, so they are included here and no installation of the full package is necessary.

Unmodified copies:

- `ink_detection/__init__.py`, `ink_detection/config.py`
- `ink_detection/models/`: `__init__.py`, `checkpoint.py`, `hybrid_3d2d.py`, `model.py`
- `models/__init__.py`, `models/utilities/__init__.py`, `models/utilities/utils.py`
- `models/build/`: `__init__.py`, `activations.py`, `build_network_from_config.py`, `decoder.py`, `encoder.py`, `guidance.py`, `resblocks.py`, `simple_conv_blocks.py`

Written for this package:

- `__init__.py`: a docstring only. The original imports the data-access part of the library.
- `models/build/primus_wrapper.py`, `models/build/mednext_wrapper.py`, `models/build/mednext/`, `models/build/pretrained_backbones/`:
  placeholders with the same names. `build_network_from_config.py` imports these modules, but neither reader uses them, and the
  originals would add further dependencies (`timm`, `einops`). Calling a placeholder raises an error.

`encoder.py`, `decoder.py`, `resblocks.py`, `simple_conv_blocks.py` and `utils.py` state in their headers that they are derived from
https://github.com/MIC-DKFZ/dynamic-network-architectures and https://github.com/MIC-DKFZ/nnUNet (Apache License 2.0). The text of
that licence is in `LICENSE-Apache-2.0` in this folder.
