"""Whole-mask controls for the high-recall model. Only predicted sizes are used."""
import numpy as np


POLICIES = ("confirm","smaller","both","all_sizes")


def use_expert(qwen,expert,pixels):
    """True selects the frozen expert. Its zero-area mask represents a veto."""
    q,r,n = (np.asarray(x) for x in (qwen,expert,pixels))
    if any(x.dtype.kind not in "iu" or x.shape!=n.shape for x in (q,r,n)):
        raise ValueError("Expected equally shaped integer sizes")
    if np.any((n<=0)|(q<0)|(q>n)|(r<0)|(r>n)):
        raise ValueError("Invalid foreground areas")
    small = (q>0)&(q<=n//100)
    return dict(confirm=small&(r==0),smaller=small&(r>0)&(r<q),
                both=small&(r<q),all_sizes=r<q)


def select(policy,qwen,expert):
    q,r = np.asarray(qwen),np.asarray(expert)
    if policy not in POLICIES or q.ndim!=2 or q.shape!=r.shape or q.dtype!=bool or r.dtype!=bool:
        raise ValueError("Expected one registered policy and two native binary masks")
    chosen = use_expert(np.count_nonzero(q),np.count_nonzero(r),q.size)[policy]
    return (r if chosen else q).copy()
