"""Score auxiliary decoders only after checking each baseline against official counts."""
import base64
from collections import Counter
from io import BytesIO
import json
import numpy as np

from qwen_rs.decoder_probe import CD, SEG, SIZES, VERSION, row_digest
from scripts.extension_eval import LABELS
from scripts.extension_scores import FIELDS, masks, paired_masks
from scripts.night import EVAL, checksum, parse, read, require
from scripts.night_analysis import paired_iou

SEG_PAIRS = (("base","box"),("base","guided"),("box","guided"))
COMPONENT_TOTALS = [47,229,2050,7057]


def zone_counts(sources, fields, labels):
    """Four mutually exclusive error categories. Empty prompts have no true edges."""
    output = {k:Counter() for k in labels}
    for key,item in fields.items():
        src = sources["segment/default/"+key]
        a,b,c = (item[k] for k in ("near_fp","near_fn","interior"))
        e = src.get("empty_fp",0)
        extra = src["fp"]-a-e
        miss = src["fn"]-b
        require(min(a,b,e,extra,miss)>=0 and miss<=c<=src["tp"]+miss,
                "Invalid boundary or interior counts")
        name = int(key.split("@")[0])
        require(1<=name<=len(labels),"Unexpected class")
        output[labels[name-1]].update(near=a+b, extra=extra, miss=miss, absent=e, interior=c)
        output[labels[name-1]].update(tp=src["tp"])
    for v in output.values():
        v["errors"] = v["near"]+v["extra"]+v["miss"]+v["absent"]
    return output


def preview_zones(path):
    """Use saved lossless validation masks for a small, explicitly separate view."""
    from PIL import Image
    import torch
    from qwen_rs.decoder_probe import error_zones
    from scripts.zoom import SHA
    pack = parse(path)
    require(pack["version"]==VERSION and pack["sha"]==SHA and len(pack["items"])==8,
            "Unexpected gallery version")
    labels = ("耕地","水域","居民地","道路")
    rows = [r for r in pack["items"] if r["task"]=="segment"]
    require(tuple(r["name"] for r in rows)==tuple("掩膜对照 · "+k for k in labels),
            "Unexpected gallery cases")
    sources,fields = {},{}
    for i,row in enumerate(rows,1):
        def load_mask(field):
            prefix = "data:image/png;base64,"
            url = row[field]
            require(url.startswith(prefix),"Expected a PNG mask")
            with Image.open(BytesIO(base64.b64decode(url[len(prefix):],validate=True))) as im:
                require(list(im.size)==row["size"] and im.mode=="L","Gallery size changed")
                return torch.from_numpy(np.array(im))>0
        gold = load_mask("truth")
        valid = load_mask("valid") if "valid" in row else torch.ones_like(gold)
        mask = load_mask("dc_base") if row["dc_base"] else torch.zeros_like(gold)
        require(gold.any() and not ((gold|mask)&~valid).any(),"Invalid gallery foreground")
        key = f"{i}@0"
        fields[key] = error_zones(mask,gold,valid)
        sources["segment/default/"+key] = dict(tp=int((mask&gold).sum()),fp=int((mask&~gold).sum()),
                                               fn=int((gold&~mask).sum()))
    return zone_counts(sources,fields,labels)


def segment(result, *, formal=True):
    probe = result["decoder_probe"]
    require(probe["version"]==VERSION and set(probe["segments"])==set(SEG),"Unknown segment test")
    labels = LABELS["satellite"]
    metrics = dict(result["metrics"]["segment/default"])
    if not formal and metrics.get("empty",0)==0:
        metrics.setdefault("empty_false_pixel_rate",0.)
    result = dict(result,metrics={"segment/default":metrics})
    main,_,truth = masks(result,labels)
    if formal:
        require(main["n"]==1000 and main["groups"]==79,"Wrong satellite sample")
    groups,summary = {},{}
    for name in SEG:
        fields = probe["segments"][name]
        cases = {"segment/default/"+key:counts for key,counts in fields.items()}
        require(cases.keys()==truth.keys(),"Missing decoder group")
        # Reuse the official evaluator. The reference sample counts and valid
        # negatives are common to all decoders. Empty-area scores are not reported here.
        by_source = {}
        for k,c in cases.items():
            old = result["by_source"][k]
            edge = result["spatial_diagnostics"][k]
            require(c["n"]==old["n"] and all(c[f]>=0 for f in FIELDS),"Invalid segmentation counts")
            if name=="base":
                require(all(c[f]==(old if f in old else edge)[f] for f in FIELDS),"Primary score drift")
            by_source[k] = dict(c,empty=old["empty"],empty_pixels=old.get("empty_pixels",0),
                                routed=old["routed"])
        score,groups[name],gold = masks(dict(metrics=result["metrics"],by_source=by_source,
                                             spatial_diagnostics=cases),labels)
        require(gold==truth,"Different reference masks")
        summary[name] = {f:score[f] for f in ("macro","edge")}
        summary[name]["classes"] = {k:{f:v[f] for f in ("iou","edge")} for k,v in score["classes"].items()}
    delta = paired_masks(groups,labels,names=SEG,contrasts=SEG_PAIRS) if formal else {}
    output = dict(rows=summary,delta=delta)
    base = probe["segments"]["base"]
    if formal or all("interior" in c for c in base.values()):
        zones = zone_counts(result["by_source"],base,labels)
        require(sum(v["errors"] for v in zones.values())==metrics["fp"]+metrics["fn"],
                "Unassigned segmentation errors")
        output["zones"] = zones
    return output


def area_sweep(tp,fp,positive,area):
    """Apply a fixed pair-level size rule to actual predictions. No connected-component deletion."""
    small = (positive>0)&(100*positive<=area)
    tiny = small&(1000*positive<=area)
    empty = positive==0
    out = []
    for ppm in (0,10,50,100,250,500,1000):
        keep = (tp+fp>0)&((tp+fp)*1000000>=ppm*area)
        hits = tp*keep
        union = positive+fp*keep
        out.append(dict(ppm=ppm,alerts=int(keep.sum()),empty=int(keep[empty].sum()),
                        hit=int((hits[small]>0).sum()),tiny=int((hits[tiny]>0).sum()),
                        quality=int((hits[small]*10>=union[small]).sum()),
                        small=float(hits[small].sum()/union[small].sum())))
    return out


def change(result, cases, *, formal=True):
    probe = result["decoder_probe"]
    require(probe["version"]==VERSION and tuple(probe["change_names"])==CD
            and row_digest(cases)==probe["change_sha"],"Change decoder digest mismatch")
    require(len({r["id"] for r in cases})==len(cases),"Duplicated cases")
    tp,fp = np.array([r["decoders"] for r in cases],dtype=np.int64).transpose(2,0,1)
    p,area,t,f,n = np.array([[r[k] for k in ("positive","pixels","tp","fp","fn")] for r in cases],
                            dtype=np.int64).T
    require(tp.shape==(len(cases),len(CD)) and np.all(tp[:,0]==t) and np.all(fp[:,0]==f)
            and np.all(t+n==p) and np.all((tp>=0)&(tp<=p[:,None]))
            and np.all((fp>=0)&(fp<=(area-p)[:,None])),"Invalid case counts")
    ref = result["metrics"]["change/default"]
    require([int(a.sum()) for a in (t,f,n)]==[ref[k] for k in ("tp","fp","fn")]
            and len(cases)==ref["n"],"Change reference drift")
    for lhs,rhs in (("high","trim"),("trim","base"),("base","grow"),("grow","low")):
        a,b = CD.index(lhs),CD.index(rhs)
        require(np.all(tp[:,a]<=tp[:,b]) and np.all(fp[:,a]<=fp[:,b]),"Invalid nested predictions")
    small = (p>0)&(100*p<=area)
    tiny = small&(1000*p<=area)
    empty = p==0
    if formal:
        require((len(cases),small.sum(),tiny.sum(),empty.sum())==(22248,3964,803,12603),"Incomplete change group")
    union = p[:,None]+fp
    rows = {}
    for j,key in enumerate(CD):
        u,v = tp[:,j],fp[:,j]
        rows[key] = dict(iou=float(u.sum()/union[:,j].sum()),
                         small=float(u[small].sum()/union[small,j].sum()),
                         precision=float(u[small].sum()/max(1,(u+v)[small].sum())),
                         recall=float(u[small].sum()/p[small].sum()),
                         missed=int((u[small]==0).sum()),tiny_missed=int((u[tiny]==0).sum()),
                         reached=int((10*u[small]>=union[small,j]).sum()),
                         empty=int((v[empty]>0).sum()),large=int((v[empty]*100>=area[empty]).sum()),
                         area=float(v[empty].sum()/area[empty].sum()),
                         recovered=int(((u>0)&(t==0)&small).sum()),lost=int(((u==0)&(t>0)&small).sum()))
    if formal:
        ci = paired_iou(tp[small],union[small])
        for i,key in enumerate(CD):
            rows[key]["delta"] = [float(a[i]) for a in ci]
            sizes = probe["components"][key]
            require([sizes[k]["n"] for k in SIZES]==COMPONENT_TOTALS and
                    all(0<=v["half"]<=v["hit"]<=v["n"] for v in sizes.values()) and
                    sum(v["tp"] for v in sizes.values())==tp[small,i].sum() and
                    sum(v["pixels"] for v in sizes.values())==p[small].sum(),"Component totals disagree")
            rows[key]["components"] = sizes
    return dict(rows=rows,area_sweep=area_sweep(t,f,p,area))


def retrospective():
    """Re-score only the two completed runs. A threshold applies to the whole predicted area."""
    from scripts.coverage import ROOT
    from scripts.night_analysis import load_cases
    from scripts.weekend_report import read_phase
    info = parse(ROOT/"summary.json")
    names = ("control","local")
    require(info["done"],"Previous results incomplete")
    data,p,area = load_cases(names,folders={k:ROOT/k for k in names})
    output = {}
    for i,name in enumerate(names):
        old = info["rows"][name]
        ref = read_phase(name,"change",old["sha256"],root=ROOT)
        sweep = area_sweep(data[:,i,0],data[:,i,1],p,area)
        require(sweep[0]["small"]==ref["small"]==old["small"] and
                sweep[0]["empty"]==info["detail"][name]["any_empty"] and
                sweep[0]["hit"]==3964-ref["small_miss"],"Historical scores changed")
        output[name] = sweep
    return output


def shapes(root):
    audit=parse(root/"shape-audit.json")
    require(audit["validation"]==EVAL["change"][1] and audit["n"]==3964
            and audit["components"]==COMPONENT_TOTALS,"Shape reference changed")
    for row in audit["comparisons"].values():
        require([row["left"][k]+row["right"][k] for k in ("n","miss","local_miss","good")]
                ==[3964,684,949,2252],"Historical counts differ")
    return audit["comparisons"]


def load(root, name, phase, row):
    if phase=="segment":
        path = root/"scores"/name/"satellite.json"
        require(checksum(path)==parse(path.with_suffix(".checked.json"))["result"],"Altered result")
        r = parse(path)
        require(r["weight"]==row["sha256"],"Wrong decoder checkpoint")
        data = segment(r)
        require(all(row["satellite"][k]==data["rows"]["base"][k] for k in ("macro","edge")),"Mismatch")
    else:
        path = root/name/"change"
        require(checksum(path/"result.json")==parse(path/"checked.json")["result"],"Altered change output")
        data = change(parse(path/"result.json"),list(read(path/"review.jsonl")))
        require(row["small"]==data["rows"]["base"]["small"] and row["small_miss"]==data["rows"]["base"]["missed"],
                "Mismatch")
    return data


def pilot():
    from scripts.zoom import ROOT,PARENT,SHA
    from scripts.refine_report import PANEL
    p = parse(ROOT/"private-decoder-pilot.json")
    require(p["sha"]==SHA and p["panel"]==PANEL and checksum(PARENT/"rs.safetensors")==SHA,
            "Different pilot")
    a = segment(p,formal=False)
    b = change(p,p["review"],formal=False)
    require(p["metrics"]["segment/default"]["n"]==40 and len(p["review"])==36,"Short panel drift")
    return dict(segment=a,change=b)


def collect(root, rows, cache):
    """Keep incomplete or invalid auxiliary data out of the official comparison."""
    import traceback
    out = {"version":VERSION,"runs":{},"errors":[]}
    def checked(key,fn):
        if key not in cache:
            try:
                cache[key] = fn()
            except Exception:
                traceback.print_exc()
                out["errors"].append(key[1])
                return None
        return cache[key]
    out["previous"] = checked(("decoder","previous"),retrospective)
    out["shapes"] = checked(("decoder","shapes"),lambda:shapes(root))
    if (root/"private-decoder-pilot.json").is_file():
        out["pilot"] = checked(("decoder","pilot"),pilot)
    if (root/"private-decoder.json").is_file():
        out["examples"] = checked(("decoder","examples"),lambda:preview_zones(root/"private-decoder.json"))
    for name,row in rows.items():
        for phase,field in (("segment","satellite"),("change","cd")):
            if field in row:
                key = ("decoder",name+"/"+phase,row["sha256"])
                result = checked(key,lambda:load(root,name,phase,row))
                if result:
                    out["runs"].setdefault(name,{})[phase] = result
    return out


if __name__=="__main__":
    out = pilot()
    print(json.dumps({k:[v["macro"],v["edge"]] for k,v in out["segment"]["rows"].items()}))
    print(json.dumps(out["change"]["rows"]))
