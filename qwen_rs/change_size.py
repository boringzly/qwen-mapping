"""Whole-mask arbitration by predicted foreground size only."""
import numpy as np

from qwen_rs.change_components import gate

MODES = ("control", "equal", "switch", "protect", "confirm")


def choices(qwen, control, equal, pixels):
    """Return 0=original compact decision, 1=control, 2=equal; never use label areas."""
    large = gate(qwen,pixels)
    big = gate(control,pixels)
    strong = gate(equal,pixels)
    original = np.zeros_like(large,dtype=np.uint8)
    # Keep small Qwen cases unchanged in every arm. All cutoffs use the same native 1%.
    return {
        "control":np.where(large,1,original),
        "equal":np.where(large,2,original),
        "switch":np.where(large,np.where(big,1,2),original),
        "protect":np.where(large & big,1,original),
        "confirm":np.where(large,np.where(big & strong,1,2),original),
    }
