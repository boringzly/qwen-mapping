"""Keep network segments and polygonized masks separate. No made-up geographic reference."""
import json
from pathlib import Path


def choose(prompt,n):
    if n==2:
        return "change"
    prompt=prompt.lower()
    if "地类图" in prompt or "分类图" in prompt or "地表覆盖" in prompt or "多类别" in prompt:
        return "land"
    if "建筑工地" in prompt:
        raise ValueError("Building footprints do not describe construction sites")
    if any(k in prompt for k in ("建筑","房屋","楼房","building")):
        return "building"
    if any(k in prompt for k in ("道路","公路","路网","road")):
        return "road"
    raise ValueError("Use a building, road, full land map, or two-date change instruction")


def svg(path,width,height,features):
    """Map pixel coordinates can be overlaid in a browser or vector editor."""
    with path.open("w",encoding="utf8") as out:
        out.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">')
        for item in features:
            xy=item["geometry"]["coordinates"]
            if item["geometry"]["type"]=="LineString":
                ((x,y),(a,b))=xy
                out.write(f'<path d="M{x:.2f},{y:.2f} L{a:.2f},{b:.2f}" stroke="#ffb638" fill="none"/>')
            else:
                rings=" ".join("M"+" ".join(f"{x:g},{y:g}" for x,y in ring)+" Z" for ring in xy)
                out.write(f'<path d="{rings}" fill="#089c98" fill-opacity=".16" fill-rule="evenodd" stroke="#086e76"/>')
        out.write("</svg>")


def export(folder,kind,segments,names):
    import rasterio
    from rasterio.features import shapes
    from rasterio.warp import transform_geom
    folder=Path(folder)
    result=dict(layer=kind)
    with rasterio.open(folder/"map.tif") as ds:
        shape=ds.shape
        crs=ds.crs
        grid=ds.transform
        def lines():
            for x,y,a,b,c in segments:
                yield dict(type="Feature",properties=dict(layer=kind,confidence=c,source="predicted_endpoints"),
                           geometry=dict(type="LineString",coordinates=[[x,y],[a,b]]))
        def areas():
            for poly,number in shapes(rasterio.band(ds,1),connectivity=4):
                index=int(number)
                if index==255 or index==0:
                    continue
                yield dict(type="Feature",properties=dict(code=index,label=names[index],source="raster_polygon"),
                           geometry=poly)
        result["coordinates"]="EPSG:4326" if crs else "image pixels, origin upper left"
        for stem,features in (("segments",lines),("polygons",areas)):
            target=folder/(stem+(".geojson" if crs else ".pixel.json"))
            n=0
            with target.open("w",encoding="utf8") as out:
                out.write('{"type":"FeatureCollection","features":[' if crs else '{"type":"PixelFeatures","features":[')
                for feat in features():
                    if crs:
                        geom=feat["geometry"]
                        xy=geom["coordinates"]
                        convert=lambda ring:[grid*(x,y) for x,y in ring]
                        geom["coordinates"]=convert(xy) if stem=="segments" else [convert(ring) for ring in xy]
                        feat["geometry"]=transform_geom(crs,"EPSG:4326",geom)
                    if n:
                        out.write(",")
                    json.dump(feat,out,ensure_ascii=False,allow_nan=False)
                    n+=1
                out.write("]}")
            if not crs:
                svg(folder/(stem+".svg"),shape[1],shape[0],features())
            result[stem]=dict(file=target.name,count=n)
    return result
