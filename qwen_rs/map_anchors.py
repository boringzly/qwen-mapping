"""Review disputed generated labels using nearby RGB evidence. No labels or model fitting."""
import numpy as np

from qwen_rs.latent_projection import RADIUS


MODES = ("anchor_space","anchor_color","anchor_path")
MOVES = tuple((y,x) for y in (-1,0,1) for x in (-1,0,1) if x or y)
INF = 32767


def _views(delta):
    return (slice(None,-delta),slice(delta,None)) if delta>0 else (
        (slice(-delta,None),slice(None,delta)) if delta<0 else (slice(None),slice(None)))


def _paths(rgb,anchors,labels,rows,cols,queries):
    # Each relaxation lets a path make one additional move on the original grid.
    # Minimize the maximum adjacent RGB L1 difference along the path.
    links = []
    for dy,dx in MOVES:
        y,v = _views(dy)
        x,u = _views(dx)
        a,b = (y,x),(v,u)
        links.append((a,b,np.abs(rgb[a]-rgb[b]).sum(2,dtype=np.int16)))
    result = np.full(queries.shape,INF,np.int16)
    for k in np.unique(queries):
        starts = anchors & (labels==k)
        if not starts.any():
            continue
        cost = np.full(anchors.shape,INF,np.int16)
        cost[starts] = 0
        for _ in range(RADIUS):
            after = cost.copy()
            for a,b,edge in links:
                np.minimum(after[a],np.maximum(cost[b],edge),out=after[a])
            cost = after
        w,j = np.where(queries==k)
        result[w,j] = cost[rows[w],cols[w]]
    return result


def review(image,direct,generated,local):
    """Keep the frozen local map on ties or missing anchors for either class."""
    if not (direct.ndim==2 and direct.size>0 and image.shape==(*direct.shape,3) and
            image.dtype==np.uint8 and all(c.shape==direct.shape and c.dtype==np.uint8 and
            c.max()<=10 for c in (direct,generated,local)) and
            ((direct==local)|(generated==local)).all()):
        raise ValueError("Expected one RGB grid and three matched class-ID maps")
    rows,cols = np.where(direct!=local)
    total = len(rows)
    if not total:
        return {k:local.copy() for k in MODES},0
    anchors = direct==generated
    queries = np.stack((direct[rows,cols],local[rows,cols]),1)
    rgb = image.astype(np.int16)
    spatial = np.full(queries.shape,INF,np.int16)
    color = spatial.copy()
    for dy in range(-RADIUS,RADIUS+1):
        for dx in range(-RADIUS,RADIUS+1):
            y,x = rows+dy,cols+dx
            w = np.flatnonzero((y>=0)&(x>=0)&(y<direct.shape[0])&(x<direct.shape[1]))
            w = w[anchors[y[w],x[w]]]
            ids = direct[y[w],x[w]]
            diff = np.abs(rgb[y[w],x[w]]-rgb[rows[w],cols[w]]).sum(1,dtype=np.int16)
            for j in (0,1):
                m = queries[w,j]==ids
                i = w[m]
                spatial[i,j] = np.minimum(spatial[i,j],max(abs(dy),abs(dx)))
                color[i,j] = np.minimum(color[i,j],diff[m])
    path = _paths(rgb,anchors,direct,rows,cols,queries)
    both = (spatial<INF).all(1)
    maps = {}
    for k,cost in zip(MODES,(spatial,color,path),strict=True):
        if not np.array_equal(both,(cost<INF).all(1)):
            raise RuntimeError("Anchor coverage differs")
        revert = both & (cost[:,0]<cost[:,1])
        result = local.copy()
        result[rows[revert],cols[revert]] = queries[revert,0]
        maps[k] = result
    return maps,int(both.sum())
