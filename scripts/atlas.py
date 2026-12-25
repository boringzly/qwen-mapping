"""4B dense satellite supervision and detail decoders. Matched to zoom-v1 fresh/fresh77."""
from collections import Counter
import json
from pathlib import Path
import sys

from qwen_rs.landcover import LABELS
from scripts import zoom
from scripts.night import atomic, checksum, check_val, evaluate, parse, require, train_run

ROOT = Path("runs/atlas-v1")
WEIGHTS = dict(land_aux=.2, edge_decoder=.1, change_decoder=.08)
PARAMS = dict(land_aux=17483, edge_decoder=11372, change_decoder=29297)
# Training-only land classifier, native directional edges, two-date change support.
JOBS = {
    "semantic": (1,0,0), "edges": (0,1,0), "tiles": (0,0,1), "decoder": (0,1,1),
    "semantic_edges": (1,1,0), "semantic_tiles": (1,0,1), "joint": (1,1,1), "joint77": (1,1,1),
}
PAIRS = tuple(("fresh77" if k=="joint77" else "fresh",k) for k in JOBS) + (
    ("edges","decoder"),("tiles","decoder"),("semantic","semantic_edges"),("semantic","semantic_tiles"),
    ("edges","semantic_edges"),("tiles","semantic_tiles"),("decoder","joint"),
    ("semantic_edges","joint"),("semantic_tiles","joint"),("semantic","joint"))
PIXELS = [11085728,195414897,241667057,27802768,250409986,29549235,11550995,
          4306986,37747250,68587647,12350159,816892]


def ref(name):
    return "fresh77" if name=="joint77" else "fresh"


# Opt-in schedule for the handover after the first six zoom experiments.
# Keep each GPU busy, with the B control on the same lane as its replicate.
PRIORITY = (
    ("both", "semantic", "edges", "semantic_edges", "semantic_tiles", "combined", "combined77"),
    ("guard", "decoder", "tiles", "joint", "fresh77", "joint77", "guardcd"),
)
INITIAL = ("control77","local77","replay","fresh","land","change")


def priority_plan():
    names = [n for lane in PRIORITY for n in lane]
    require(Counter([*INITIAL,*names])==Counter([*zoom.JOBS,*JOBS]), "Incomplete priority schedule")
    for lane in PRIORITY:
        for i,name in enumerate(lane):
            if name in JOBS:
                require(ref(name) in INITIAL+lane[:i], "Missing earlier control")
    return [[("atlas" if n in JOBS else "zoom")+":"+n for n in lane] for lane in PRIORITY]


def enabled(name):
    return [k for k,v in zip(WEIGHTS,JOBS[name],strict=True) if v]


def args(name,resume=None):
    cmd = zoom.args(ref(name),resume)
    cmd[cmd.index("--out")+1] = str(ROOT/name)
    for k in enabled(name):
        cmd += ["--"+k.replace("_","-"),str(WEIGHTS[k])]
    return cmd


def expected():
    return dict(parent=zoom.SHA, labels=list(LABELS), pixels=PIXELS,
                plans={n:dict(args=args(n),train=zoom.data(ref(n))[1]) for n in JOBS})


def prepare():
    import numpy as np
    from PIL import Image
    from qwen_rs.data import datasets
    from qwen_rs.landcover import remap, SOURCES
    require(checksum(zoom.PARENT/"rs.safetensors")==zoom.SHA,"Changed parent")
    ROOT.mkdir(exist_ok=True,parents=True)
    for arm in ("fresh","fresh77"):
        root,sha = zoom.data(arm)
        require(checksum(root/zoom.TRAIN)==sha,"Changed training rows")
        check_val(root,zoom.VALID)
        ds,_,_ = datasets(root,768,True)
        seed = zoom.JOBS[arm][1]
        require(len(ds.items)==14500 and ds.pair_queries(seed,4)==3532 and len(ds)==10968
                and ds.enable_land()==3400,"Unexpected number of training units")
        counts = np.zeros(256,dtype=np.int64)
        seen = set()
        sources = Counter()
        for unit in ds.units:
            r = ds.items[unit[0]][0]
            key = str(r.get("dataset"))
            if key not in SOURCES:
                continue
            image = (root/r["images"][0]).resolve()
            require(len(unit)==2 and image not in seen and r["size"]==[512,512],"Reused or unpaired land label")
            seen.add(image)
            sources[key]+=1
            with Image.open(root/r["mask"]) as im:
                require(im.size==tuple(r["size"]) and im.mode=="L","Land label alignment mismatch")
                raw = np.asarray(im)
                require(np.isin(raw,[*r["class_ids"],255]).all() and (raw!=255).any(),"Invalid pixels")
                mask = remap(raw) if key=="3" else raw
                counts += np.bincount(mask.ravel(),minlength=256)
        require(sources=={"land-cover-v2":2800,"3":600} and [*counts[:11],counts[255]]==PIXELS,
                "Land supervision changed")
        print(arm,"verified pairs",dict(sources),"units",len(ds),flush=True)
    atomic(ROOT/"ready.json",json.dumps(expected(),ensure_ascii=False))


def gate(name=None):
    require(parse(ROOT/"ready.json")==expected(),"Atlas plan changed")
    if name is not None:
        # Each structural experiment starts from local, never from a zoom crop.
        # Revalidate its own matched control without depending on unrelated arms.
        from scripts.refine_report import get_phase
        require(name in JOBS,"Unknown priority job")
        k=ref(name)
        require((zoom.ROOT/f"{k}.state").read_text().strip()=="complete" and
                all((zoom.ROOT/f"{k}.{phase}.done").is_file() for phase in zoom.PHASES),
                "Incomplete control "+k)
        checked=zoom.verified(k)
        require(checked==parse(zoom.ROOT/k/"checked.json"),"Unverified comparison checkpoint")
        for phase in zoom.PHASES[1:]:
            get_phase({},zoom.ROOT,k,phase,checked["sha256"])
        return
    for gpu in (0,1):
        require((zoom.ROOT/f"lane{gpu}.finished").exists(),"Previous lane unfinished")
    for k in zoom.JOBS:
        require((zoom.ROOT/f"{k}.state").read_text().strip()=="complete" and
                all((zoom.ROOT/f"{k}.{phase}.done").is_file() for phase in zoom.PHASES),
                "Incomplete previous experiment "+k)
    for k in ("fresh","fresh77"):
        require(zoom.verified(k)==parse(zoom.ROOT/k/"checked.json"),"Unverified comparison checkpoint")


def verified(name):
    return verify_run(name, ROOT, args(name), ref(name), enabled(name), WEIGHTS, PARAMS)


def verify_run(name, root, command, control, active, scales, params, *, digest_train=None,
               steps=zoom.STEPS,units=10968,pairs=3532,land=3400,overrides=None):
    """Check a matched continuation against its original fresh/fresh77 control."""
    import torch
    from safetensors.torch import load_file
    path = root/name
    digest_train = digest_train or zoom.data(control)[1]
    require(parse(root/(name+".plan.json")) == dict(args=command,init=zoom.SHA,train=digest_train),
            "Unexpected training arguments")
    state = parse(path/f"checkpoint-{steps}/trainer_state.json")
    digest = checksum(path/"final/rs.safetensors")
    require(state["global_step"]==state["max_steps"]==steps and state["epoch"]==1 and
            digest==checksum(path/f"checkpoint-{steps}/rs.safetensors"),"Unfinished checkpoint")
    baseline = parse(zoom.ROOT/control/"final/rs.json")
    require(set(overrides or {}) <= {"lr","vision_lr","balance_sources"},"Unexpected override")
    baseline.update(train_units=units,pairs=pairs,**(overrides or {}))
    meta = parse(path/"final/rs.json")
    tuning = dict(baseline["tuning"],**{k:True for k in active if params[k]})
    require(meta["tuning"]==tuning and not meta["smoke"] and meta["nir_mode"]=="rgb"
            and meta["train_units"]==units and meta["pairs"]==pairs,"Architecture or budget drift")
    for k,v in baseline.items():
        if k not in ("tuning","init_from"):
            require(meta[k]==v,"Unmatched setting "+k)
    if "land_aux" in active or "semantic_bridge" in active:
        require(meta["land_units"]==land and meta["land_labels"]==list(LABELS),"Different taxonomy")
    weights=load_file(str(path/"final/rs.safetensors"))
    require(all(torch.isfinite(t).all().item() for t in weights.values()),"Nonfinite parameters")
    for key,scale in scales.items():
        require(meta.get(key,0)==(scale if key in active else 0),"Incorrect auxiliary weight")
        size=sum(v.numel() for k,v in weights.items() if k.startswith(key+"."))
        require(size==(params[key] if key in active else 0),"Unexpected branch parameter count")
    count=sum(v.numel() for v in weights.values())
    require(count==52269550+sum(params[k] for k in active),"Trainable tensors changed")
    return dict(sha256=digest,parameters=count)


def run(name,phase,*,priority=False):
    run_matched(name,phase,sys.modules[__name__],lambda:gate(name if priority else None))


def run_matched(name,phase,study,validate):
    import torch
    torch.set_num_threads(2)
    root=study.ROOT
    require(name in study.JOBS and phase in zoom.PHASES and torch.cuda.device_count()==1,"Expected a single GPU")
    require(parse(root/"ready.json")==study.expected(),"Changed experiment plan")
    folder=root/name
    if phase=="train":
        validate()
        source,digest=zoom.data(study.ref(name))
        require(checksum(zoom.PARENT/"rs.safetensors")==zoom.SHA and checksum(source/zoom.TRAIN)==digest,
                "Changed training data or parent weights")
        check_val(source,zoom.VALID)
        train_run(folder,digest,lambda resume:study.args(name,resume),init_hash=zoom.SHA,timeout=10800)
        record=study.verified(name)
        atomic(folder/"checked.json",json.dumps(record))
        print(name,record,flush=True)
        return
    record=study.verified(name)
    require(parse(folder/"checked.json")==record,"Checkpoint changed")
    if phase=="segment":
        from scripts.extension_eval import run as segment
        segment(name,base=folder,results_root=root,digest=record["sha256"],probe_masks=True)
    else:
        evaluate(name,phase,root=root,diagnostics=True,probe_masks=phase=="change")


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        prepare()
    elif sys.argv[1:]==["gate"]:
        gate()
    elif sys.argv[1:]==["priority-plan"]:
        gate("semantic")
        for lane in priority_plan():
            print(" ".join(lane))
    elif sys.argv[1:2]==["priority"]:
        run(*sys.argv[2:],priority=True)
    else:
        run(*sys.argv[1:])
