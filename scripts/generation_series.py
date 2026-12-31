"""Separate run directories for the original continuations and their two flow extensions."""
import os
from pathlib import Path

SERIES = os.environ.get("QRS_LABEL_STUDY","generation")
if SERIES not in ("generation","flow","raster","holiday"):
    raise ValueError("Unknown continuation series")
ROOT = Path("runs")/(SERIES+"-v1")
GEN = Path("runs/generation-v1")
GEN_PLAN = "615f1f99598d5fbda8aec7ddf691be325296bd20badf568ce13abd68935d0e93"
OLD = ("draw","direct") if SERIES=="flow" else ()
if SERIES=="holiday":
    GEN=Path("runs/raster-v1")
    GEN_PLAN="f9ceffd67289457a78e35d422af19105ce73b57e1da192919cada275a00afedb"
    OLD=("onepass","categorical")


def location(key):
    return GEN if key in OLD else ROOT
