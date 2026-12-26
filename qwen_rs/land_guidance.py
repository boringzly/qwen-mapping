"""Combine existing segmentation and SAM supervision without adding change supervision."""
from .map_supervision import MapSupervision


def build_supervision(root, mode, train, weight):
    if mode != "land_sam":
        return MapSupervision(root, mode, train, weight)
    # The original loader already handles multiple targets in a single attach call.
    land = MapSupervision(root, "land", train, weight)
    sam = MapSupervision(root, "sam", train, weight)
    if not sam.index["teacher"].keys() <= land.index["land"].keys():
        raise ValueError("Unmatched SAM training tiles")
    land.index.update(sam.index)
    land.meta["mode"] = mode
    land.meta["artifacts"].update(sam.meta["artifacts"])
    return land
