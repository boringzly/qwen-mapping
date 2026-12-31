"""RGB to georeferenced categorical maps. Input order and georegistration are checked."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .landcover import LABELS
from .native import resize

LAND_COLORS=((220,219,209),(237,209,115),(49,126,80),(61,152,210),(155,195,105),
             (216,108,78),(255,246,230),(137,204,205),(186,151,194),(177,137,95),(127,140,150))
CHANGE_COLORS=((37,53,64),(252,182,42))


def map_request(prompt):
    return any(x in prompt for x in ("整幅地物","地物分类图","地表覆盖图","地类图","多类别地图","变化地图","变化图斑","变化区域图"))


def output_map(pred,size,first=False):
    task=pred["task"]
    z=pred.get("raster_first" if first else "raster")
    if z is None and task=="change" and not first:
        z=pred["output"]
        if z is not None:
            z=torch.cat((torch.zeros_like(z),z),1)
    if task not in ("segment","change") or z is None or pred["output"] is None:
        raise ValueError("Expected a routed land or change map from a compatible checkpoint")
    z=resize(z.float(),size)[0]
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite map")
    if task=="change":
        return (z[1]>=z[0]).long()
    return z.argmax(0)


def windows(h,w):
    """Cover each pixel once, using neighboring context instead of voting on class IDs."""
    def spans(n):
        if n<=1024:
            return [(0,n,0,n)]
        return [(i,min(i+768,n),max(0,i-128),min(i+896,n)) for i in range(0,n,768)]
    for top,bottom,y0,y1 in spans(h):
        for left,right,x0,x1 in spans(w):
            yield (top,bottom,left,right),(y0,y1,x0,x1)


@torch.no_grad()
def generate(model,a,meta,side,device,report):
    from contextlib import ExitStack
    import rasterio as rio
    from rasterio.windows import Window
    if len(a.images) not in (1,2):
        raise ValueError("Use one RGB image or two aligned RGB images")
    mode=meta["tuning"].get("label_head","")
    if a.map_steps and mode!="categorical":
        raise ValueError("--map-steps requires a categorical checkpoint")
    task="segment" if len(a.images)==1 else "change"
    vector=getattr(a,"vector",False)
    if vector:
        from .vector_export import choose,export
        from .cartography import condition,line_segments,roof_inputs
        if not hasattr(model,"cartography") or a.map_steps:
            raise ValueError("--vector requires cartography weights and their default step count")
        kind=choose(a.prompt,len(a.images))
        segments=[]
    names=LABELS if task=="segment" else ("未变化","变化")
    colors=LAND_COLORS if task=="segment" else CHANGE_COLORS
    steps=(a.map_steps or 4) if mode=="categorical" else 1
    if vector and kind in ("building","road"):
        names=("背景","建筑" if kind=="building" else "道路")
        colors=((37,53,64),LAND_COLORS[5 if kind=="building" else 6])
    counts=np.zeros(len(names),dtype=np.int64)
    with ExitStack() as stack:
        src=[stack.enter_context(rio.open(p)) for p in a.images]
        main=src[0]
        for ds in src:
            if ds.count!=3 or set(ds.dtypes)!={"uint8"}:
                raise ValueError("Map inputs must be three-band uint8 RGB")
            if (ds.shape,ds.crs,ds.transform)!=(main.shape,main.crs,main.transform):
                raise ValueError("Bitemporal inputs must share a grid and CRS")
        h,w=main.shape
        a.out.mkdir(parents=True,exist_ok=False)
        tmp=a.out/"partial.tif"
        out=stack.enter_context(rio.open(tmp,"w",driver="GTiff",width=w,height=h,count=1,dtype="uint8",
                          crs=main.crs,transform=main.transform,nodata=255,compress="deflate",tiled=True,
                          blockxsize=256,blockysize=256,BIGTIFF="IF_SAFER"))
        out.write_colormap(1,dict(enumerate(colors)))
        for top,context in windows(h,w):
            y,b,x,r=top
            y0,y1,x0,x1=context
            win=Window(x0,y0,x1-x0,y1-y0)
            valid=np.logical_and.reduce([(ds.read_masks(window=win)>0).all(0) for ds in src])
            image=np.stack([ds.read(window=win) for ds in src])
            height,width=valid.shape
            result=np.full(valid.shape,255,np.uint8)
            if valid.any():
                shape=tuple(32*max(1,round(d*side/max(width,height)/32)) for d in (width,height))
                inp=np.stack([np.asarray(Image.fromarray(im.transpose(1,2,0)).resize(shape,Image.Resampling.BICUBIC)) for im in image])
                inputs=torch.from_numpy(inp).permute(0,3,1,2).to(device).float()/127.5-1
                pred=model(images=inputs,prompt=a.prompt,native=torch.from_numpy(image).to(device))
                if pred["task"]!=task:
                    raise ValueError("Instruction did not route to the requested map task")
                if vector:
                    original=torch.from_numpy(image).to(device)
                    inputs_cart=condition(pred,original,kind)
                    if kind=="building" and meta["cartography"]["version"]==3:
                        inputs_cart=roof_inputs(model,inputs_cart,original)
                    z,v=model.cartography(*inputs_cart,kind)
                    if not torch.isfinite(z).all() or not torch.isfinite(v).all():
                        raise ValueError("Nonfinite cartographic prediction")
                    if kind=="land":
                        scores=resize(pred["raster"].float(),valid.shape).clone()
                        other=torch.cat((scores[:,:6],scores[:,7:]),1).amax(1)
                        scores[:,6]=other+z[:,0]
                        labels=scores[0].argmax(0).cpu().numpy()
                    else:
                        labels=(z[0,0]>=0).cpu().numpy()
                    for ax,ay,bx,by,prob in line_segments(v,valid.shape).cpu().tolist():
                        cx,cy=(ax+bx)/2+x0,(ay+by)/2+y0
                        if not (x<=cx<r and y<=cy<b):
                            continue
                        xs=np.linspace(ax,bx,20).astype(int)
                        ys=np.linspace(ay,by,20).astype(int)
                        if valid[ys,xs].all():
                            segments.append([ax+x0,ay+y0,bx+x0,by+y0,prob])
                else:
                    labels=output_map(pred,valid.shape,first=(a.map_steps==1)).cpu().numpy()
                result[valid]=labels[valid]
                del pred
            crop=result[y-y0:b-y0,x-x0:r-x0]
            out.write(crop,1,window=Window(x,y,r-x,b-y))
            counts+=np.bincount(crop[crop!=255],minlength=len(names))
        if not counts.sum():
            raise ValueError("No valid pixels")
        crs=str(main.crs) if main.crs else None
    with rio.open(tmp) as ds:
        shape=tuple(max(1,round(n*min(1,2048/max(w,h)))) for n in (h,w))
        preview=ds.read(1,out_shape=shape)
    lut=np.zeros((256,4),dtype=np.uint8)
    lut[:len(colors),:3]=colors
    lut[:len(colors),3]=255
    Image.fromarray(lut[preview]).save(a.out/"preview.png")
    tmp.replace(a.out/"map.tif")
    report.update(task=task,prompt=a.prompt,map="map.tif",preview="preview.png",size=[w,h],crs=crs,
                  method=mode if mode in ("categorical","onepass") else "parent",
                  steps=1 if vector and kind in ("building","road") else steps,nodata=255,
                  legend=[dict(id=i,name=name,rgb=colors[i],pixels=int(counts[i])) for i,name in enumerate(names)])
    if vector:
        report["vectors"]=export(a.out,kind,segments,names)
    summary=json.dumps(report,ensure_ascii=False,indent=2)
    (a.out/"result.json").write_text(summary,encoding="utf8")
    print(summary)
