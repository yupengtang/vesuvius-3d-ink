"""Not part of this subset: the original module holds a backbone that Reader v3 does not use (see vesuvius/VENDORED.md)."""


def _missing(*args, **kwargs):
    raise NotImplementedError("this network type is not included in the packaged subset of the vesuvius library")


get_mednext_v1_config = _missing
