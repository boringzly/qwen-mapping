"""Fixed ten-class satellite vocabulary. Zero is other valid land, 255 is unlabelled."""
import numpy as np

TAXONOMY = {
    "耕地": (1, 2), "林地": tuple(range(7, 14)), "水域": (25,), "草地": (14, 15, 16, 17),
    "居民地": (18,), "道路": (19,), "大棚": (24,), "园地": (3, 4, 5, 6), "裸地": (27,), "硬化地表": (21,),
}
LABELS = ("其他", *TAXONOMY)
SOURCES = ("land-cover-v2", "3")


def remap(mask):
    if not (((mask >= 0) & (mask <= 30)) | (mask == 255)).all():
        raise ValueError("Expected the aligned 30-class labels")
    lut = np.zeros(256, np.uint8)
    for target, ids in enumerate(TAXONOMY.values(), 1):
        lut[list(ids)] = target
    lut[255] = 255
    return lut[mask]


def check_schema(row):
    source = str(row.get("dataset"))
    limit = 30 if source == "3" else 10
    if (source not in SOURCES or row.get("task") != "segment" or row.get("split") != "train"
            or row.get("class_ids") != list(range(limit+1)) or row.get("ignore_index") != 255
            or row.get("foreground") not in range(1, limit+1)
            or (limit == 10 and row.get("query") != LABELS[row["foreground"]])):
        raise ValueError("Unverified satellite taxonomy for joint segmentation")
