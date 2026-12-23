"""Not part of this subset: the original module holds a backbone that Reader v3 does not use (see vesuvius/VENDORED.md)."""


def _missing(*args, **kwargs):
    raise NotImplementedError("this network type is not included in the packaged subset of the vesuvius library")


build_dinov2_backbone = _missing
build_dinov2_decoder = _missing
