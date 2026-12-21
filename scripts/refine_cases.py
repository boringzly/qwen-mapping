"""Private meeting examples. Reproduce the scored masks and reject any count mismatch."""
import gc
import json
import torch

from qwen_rs.data import Instructions, model_inputs
from qwen_rs.model import decode
from qwen_rs.runtime import open_checkpoint
from scripts.land_gallery import jpeg
from scripts.night import EVAL, atomic, check_val, checksum, parse, read, require
from scripts.night_analysis import load_cases
from scripts.refine import ROOT, PREVIOUS, PARENTS
from scripts.review_cases import mask_uri


def quality(counts, positive, pixels):
    keep = (positive>0)&(positive*100<=pixels)
    t,f,n = counts[keep].transpose(2,0,1)
    union = t+f+n
    levels = [t>0,10*t>=union,4*t>=union,2*t>=union]
    gained = levels[0][:,1] & ~levels[0][:,0]
    return dict(n=int(keep.sum()),thresholds=[mask.sum(0).tolist() for mask in levels],
                recovered=[int(mask[gained,1].sum()) for mask in levels])


def examples(counts, positive, pixels):
    small = (positive>0)&(positive*100<=pixels)
    t,f,n = counts.transpose(2,0,1)
    gained = small & (t[:,0]==0) & (t[:,1]>0)
    overlap = t[:,1]/(t+f+n)[:,1].clip(min=1)
    improved = sorted(gained.nonzero()[0],key=lambda i:overlap[i])
    require(len(improved)>0,"No new hits")
    # Keep a typical recovery alongside a strong example and regressions.
    return [("新增命中中重合度最高的一对",improved[-1]),
            ("新增命中中重合度居中的一对",improved[len(improved)//2]),
            ("原版命中、优化后漏检的首例",(small&(t[:,0]>0)&(t[:,1]==0)).nonzero()[0][0]),
            ("空标注中优化版预测超过图幅 1% 的首例",((positive==0)&(f[:,1]*100>pixels)).nonzero()[0][0])]


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    require(torch.cuda.device_count()==1,"Use a single evaluation GPU")
    torch.cuda.set_per_process_memory_fraction(.47)
    device = torch.device("cuda")
    folders = {"joint4":PREVIOUS/"joint4","joint4-refined":ROOT/"joint4-refined"}
    counts,positive,pixels = load_cases(list(folders),folders=folders)
    require(quality(counts,positive,pixels)["n"]==3964,"Different evaluation set")
    picked = examples(counts,positive,pixels)
    root,digest,total = EVAL["change"]
    check_val(root,digest)
    ds = Instructions(root,"val",768,True)
    lookup = {s["id"]:i for i,(s,*_) in enumerate(ds.items)}
    records = list(read(folders["joint4"]/"change/review.jsonl"))
    require(len(lookup)==len(records)==total,"Wrong pair count")
    items = []
    for title,index in picked:
        sample = ds[lookup[records[index]["id"]]]
        gold = sample["target"][0,0]
        require(int((gold>0).sum())==positive[index],"Changed label")
        items.append(dict(title=title,image=jpeg(sample["native"][1]),earlier=jpeg(sample["native"][0]),
                          truth=mask_uri((gold>0).numpy()*255),prompt=sample["prompt"],size=sample["size"]))
    weights = {}
    for j,(name,base) in enumerate(folders.items()):
        sha = checksum(base/"final/rs.safetensors")
        require(sha==parse(base/"checked.json")["sha256"]==parse(ROOT/"summary.json")["rows"][name]["sha256"],
                "Weights changed")
        if j==0:
            require(sha==PARENTS["joint4"],"Different baseline")
        weights[name] = sha
        model,meta = open_checkpoint(base/"final",device)
        require(meta["size"]==768 and meta["nir_mode"]=="rgb","Use the frozen RGB evaluation")
        for item,(_,index) in zip(items,picked,strict=True):
            s = ds[lookup[records[index]["id"]]]
            raw = model(prompt=s["prompt"],**model_inputs(s,device))
            require(raw["task"]=="change","Unexpected routing")
            target = s["target"][0,0]
            mask = decode(raw,s["size"]).cpu() & (target>=0)
            measured = [int((mask & (target>0)).sum()),int((mask & (target==0)).sum()),
                        int((~mask & (target>0)).sum())]
            require(counts[index,j].tolist()==measured,"New prediction disagrees with the scored pair")
            item[name] = mask_uri(mask.numpy()*255)
            print(name,item["title"],measured,flush=True)
            del raw
        del model
        gc.collect()
        torch.cuda.empty_cache()
    atomic(ROOT/"private-meeting.json",json.dumps(dict(weights=weights,items=items,
           quality=quality(counts,positive,pixels)),ensure_ascii=False))


if __name__=="__main__":
    main()
