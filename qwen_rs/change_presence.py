"""Presence-preserving whole-mask review. Decisions see only predicted areas."""
import numpy as np

from .change_components import gate
from .change_size import choices

MODES = ("confirm", "rescue", "stable", "shrink")


def select(qwen, original, control, equal, pixels):
    """0=old dispatch, 1=control, 2=equal. Preserve the 1% gate of the previous study."""
    active = gate(qwen,pixels)
    gate(original,pixels)
    proposal = choices(qwen,control,equal,pixels)["confirm"]
    old = np.asarray(original)
    area = np.where(proposal==1,control,np.where(proposal==2,equal,old))
    rescue = np.where(active & (area==0) & (old>0),0,proposal)
    stable = np.where((area>0) & (old>0),proposal,0)
    shrink = np.where(area<=old,stable,0)
    return dict(confirm=proposal,rescue=rescue,stable=stable,shrink=shrink)
