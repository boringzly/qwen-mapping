"""Area concentration diagnostic. Print aggregates, never scene identifiers."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
from scipy import ndimage

from scripts.carto_cache import aerial,pilot,truth


def components(item):
    base,row=item
    foreground=truth(base,row).numpy()==1
    labels,_=ndimage.label(foreground,ndimage.generate_binary_structure(2,1))
    return np.bincount(labels.ravel())[1:]


def report(items):
    with ThreadPoolExecutor(5) as pool:
        rows=list(pool.map(components,items))
    vals=np.concatenate(rows)
    pixels=int(vals.sum())
    return dict(tiles=len(rows),positive=sum(bool(len(r)) for r in rows),components=len(vals),area=pixels,
                big=int((vals>=50000).sum()),big_area=int(vals[vals>=50000].sum()),
                tiles_with_big=sum(any(r>=50000) for r in rows),
                largest_two_fraction=sum(sorted(int(row.sum()) for row in rows)[-2:])/max(1,pixels))


if __name__=="__main__":
    print(json.dumps({k:report(v) for k,v in dict(aerial(),held=pilot()[16:]).items()},sort_keys=True))
