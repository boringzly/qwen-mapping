"""Weekend supervised expert transfers. Architecture, data and thresholds matched to scale-v1."""
from pathlib import Path
import sys
from scripts import atlas, scale, zoom
from scripts.map_data import ROOT as MAP, DIGEST, DATA, write
from scripts.map_specialist import INITIAL, PRETRAIN
from scripts.night import checksum, parse, require, train_run, evaluate

ROOT=Path("runs/transfer-v1")
# The first five comparisons isolate guidance. Later experiments test learning rate and strength.
SETTINGS={
    "land":("land",.3,"1.5e-6"),
    "change":("change",.3,"1.5e-6"),
    "both":("both",.3,"1.5e-6"),
    "sam":("sam",.3,"1.5e-6"),
    "all":("all",.3,"1.5e-6"),
    "strong":("both",.8,"1.5e-6"),
    "vision":(None,0,"5e-6"),
    "visual_kd":("both",.3,"5e-6"),
    "light":("both",.1,"1.5e-6"),
    "edge_kd":("all",.8,"1.5e-6"),
    "visual_all":("all",.3,"5e-6"),
}
BASE=("adapt","adapt_query")
JOBS={prefix+k:(base,*v) for prefix,base in zip(("p_","q_"),BASE) for k,v in SETTINGS.items()}
LANES=(tuple("p_"+k for k in SETTINGS),
       tuple("q_"+k for k in ("change","land",*list(SETTINGS)[2:])))
REFS={"tiles":atlas.ROOT,**dict.fromkeys(BASE,scale.ROOT)}
PAIRS=tuple((v[0],name) for name,v in JOBS.items())+tuple(("p_"+k,"q_"+k) for k in SETTINGS)
PARAMS,STEPS=scale.PARAMS,scale.STEPS


def enabled(name):
    return scale.enabled(JOBS[name][0])


def args(name,resume=None,*,root=ROOT,jobs=JOBS):
    base,mode,weight,vision=jobs[name]
    cmd=scale.args(base,resume)
    cmd[cmd.index("--out")+1]=str(root/name)
    cmd[cmd.index("--vision-lr")+1]=vision
    if mode:
        cmd.extend(["--map-teacher",mode,"--map-source",str(MAP),"--map-weight",str(weight)])
    return cmd


def expected():
    return dict(train=DIGEST,init=zoom.SHA,pretrain=PRETRAIN,steps=STEPS,
                lanes=[list(x) for x in LANES],plans={n:args(n) for n in JOBS})


def verified(name,*,root=ROOT,jobs=JOBS):
    from qwen_rs.land_guidance import build_supervision
    base,mode,weight,vision=jobs[name]
    rec=atlas.verify_run(name,root,args(name,root=root,jobs=jobs),"fresh",scale.enabled(base),scale.WEIGHTS,PARAMS,
            digest_train=DIGEST,steps=STEPS,units=scale.UNITS,pairs=scale.PAIRS_TRAIN,
            land=scale.LAND,overrides=dict(balance_sources=False,lr=5e-5,vision_lr=float(vision)))
    actual=parse(root/name/"final"/"rs.json").get("map_supervision")
    require(actual==(build_supervision(MAP,mode,DIGEST,weight).meta if mode else None),"Teacher mismatch")
    return rec


def prepare():
    require(not ROOT.exists() and parse(scale.ROOT/"ready.json")==scale.expected(),"Check prior queue")
    require(checksum(INITIAL)==PRETRAIN and sorted(n for lane in LANES for n in lane)==sorted(JOBS),
            "Invalid specialist or queue")
    scale.validate()
    require(len(set(tuple(args(n)) for n in JOBS))==len(JOBS),"Duplicate plan")
    ROOT.mkdir()
    write(ROOT/"ready.json",expected())


def run(name,phase,*,root=ROOT,jobs=JOBS):
    import torch
    torch.set_num_threads(2)
    require(name in jobs and phase in zoom.PHASES and torch.cuda.device_count()==1,"Unknown job or device")
    folder=root/name
    if phase=="train":
        scale.validate()
        train_run(folder,DIGEST,lambda resume:args(name,resume,root=root,jobs=jobs),init_hash=zoom.SHA,timeout=28800)
        record=verified(name,root=root,jobs=jobs)
        write(folder/"checked.json",record)
    else:
        record=verified(name,root=root,jobs=jobs)
        require(parse(folder/"checked.json")==record,"Model changed")
        if phase=="segment":
            from scripts.extension_eval import run as segment
            segment(name,base=folder,results_root=root,digest=record["sha256"],probe_masks=True)
        else:
            evaluate(name,phase,root=root,diagnostics=True,probe_masks=phase=="change")


if __name__=="__main__":
    if sys.argv[1:]==["prepare"]:
        prepare()
    else:
        require(parse(ROOT/"ready.json")==expected(),"Changed experiment")
        if sys.argv[1]=="lane":
            print(*LANES[int(sys.argv[2])])
        else:
            run(*sys.argv[1:])
