"""Join only checked results to the dashboard. Keep imagery and predictions on the private host."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import time

from scripts.dashboard import DEST, render
from scripts.extension_experiment import ROOT, ARMS, folder, weights, audit, AUDIT
from scripts.extension_eval import LABELS, PHASES, checked, examples, choose_change
from scripts.extension_scores import NAMES, masks, paired_masks, changes
from scripts.night import EVAL, atomic, checksum, parse, require, check_result, read
from scripts.night_analysis import load_cases
from scripts.nir_report import fine_scores

TITLES = dict(prior="上轮 RGB", A="A 旧卫星续训", B="B 新卫星", C="C 新卫星 + 航空")


def fixed(name, phase):
    base=folder(name)/phase
    path=base/"result.json"
    require(parse(base/"checked.json")==dict(manifest=EVAL[phase][1],result=checksum(path)),
            "Changed fixed evaluation")
    require((base/"review.jsonl").is_file() if phase=="change" else True,"Missing case records")
    report=parse(path)
    check_result(phase, report)
    return report


def merge_gallery(sha, cases):
    all_sets=[]
    for phase in ("satellite","aerial","change","broad"):
        records=[]
        for j,name in enumerate(NAMES):
            if phase=="change":
                base=ROOT/"scores"/name
                file=base/"private-change.json"
                require(parse(base/"change.checked.json")=={"result":checksum(file)}, "Changed examples")
                sample=parse(file)
                require(sample["manifest"]==EVAL["change"][1],"Different example set")
                selected=choose_change(list(read(folder(name)/"change/review.jsonl")))
                for (ix,_),row in zip(selected,sample["items"],strict=True):
                    require(cases[ix,j].tolist()==row.pop("counts"),"Gallery differs from change evaluation")
            else:
                file=examples(name,phase)
                path=file.with_name(phase+".json")
                require(checksum(file)==parse(path)["example_digest"],"Sample masks changed")
                sample=parse(file)
            require(sample["weight"]==sha[name],"Example checkpoint changed")
            for i,row in enumerate(sample["items"]):
                prediction=row.pop("prediction")
                if not j:
                    if phase=="broad":
                        row["name"]=row["name"].replace("近红外实验","原卫星")
                    records.append(dict(sample=row,outputs={}))
                elif phase=="broad":
                    row["name"]=row["name"].replace("近红外实验","原卫星")
                require(records[i]["sample"]==row,"Mismatched RGB, label or instruction")
                records[i]["outputs"][name]=prediction
        require(all(set(r["outputs"])==set(NAMES) for r in records),"Incomplete comparison")
        all_sets.extend([dict(**r["sample"],**r["outputs"]) for r in records])
    require(len(all_sets)==66,"Gallery size changed")
    atomic(ROOT/"private-extension.json",json.dumps(dict(models=sha,items=all_sets),ensure_ascii=False))


def collect():
    audit()
    require(complete(), "Wait for evaluation")
    refs, results, hashes, grouped, effects = {}, {}, {}, {}, {}
    for name in NAMES:
        sha=hashes[name]=weights(name)
        out=results[name]={}
        for phase in PHASES:
            report,gold=checked(name,phase,sha)
            key="broad" if phase=="reword" else phase.split("_")[0]
            require(refs.setdefault(key,gold)==gold,"Validation cases changed")
            if phase=="fine":
                out[phase]=fine_scores(report)
                continue
            summary, groups, extra=masks(report,LABELS[key])
            require(refs.setdefault(key+"_boundary",extra)==extra,"Gold edges changed")
            out[phase]=summary
            if phase==key:
                grouped.setdefault(key,{})[name]=groups
        for phase in ("legacy","change"):
            r=fixed(name,phase)
            gold=check_result(phase,r)
            require(refs.setdefault(phase,gold)==gold,"Different fixed labels")
            if phase=="legacy":
                m=r["metrics"]
                out["legacy"]=dict(segment=m["segment/default"]["foreground_iou"],
                                   change=m["change/default"]["foreground_iou"],
                                   detect=m["detect/default"]["f1_at_50"])
    for key,labels in LABELS.items():
        effects[key]=paired_masks(grouped[key],labels)
    counts, pos, area=load_cases(NAMES,folders={n:folder(n) for n in NAMES})
    per_model,effects["change"]=changes(counts,pos,area)
    for name,row in per_model.items():
        ref=fixed(name,"change")
        table=ref["metrics"]["change/default"]
        require(math.isclose(table["foreground_iou"],row["iou"]) and
                math.isclose(table["empty_false_pixel_rate"],row["empty_area"]) and
                math.isclose(ref["change_by_area"]["cd/le_1pct"]["foreground_iou"],row["small"]),
                "Change score drift")
        results[name]["change"]=row
    for key,contrasts in effects.items():
        for pair,stats in contrasts.items():
            right,left=pair.split(" − ")
            for score in (("macro","edge") if key!="change" else ("iou","small","tiny")):
                delta=100*(results[right][key][score]-results[left][key][score])
                require(abs(delta-stats[score][0])<1e-8,"Point estimates and paired differences disagree")
    merge_gallery(hashes,counts)
    return dict(done=True,titles=TITLES,weights=hashes,results=results,labels=LABELS,effects=effects,
                audit=AUDIT,coverage=parse(ROOT/"coverage.json"))


def complete():
    return (ROOT/"prior.segment.done").exists() and all((ROOT/f"{n}.{phase}.done").exists()
        for n in ARMS for phase in ("train","segment","legacy","change"))


def progress():
    states={}
    for name in ARMS:
        done=[k for k in ("train","segment","change","legacy") if (ROOT/f"{name}.{k}.done").is_file()]
        marker=ROOT/(name+".state")
        raw=marker.read_text().strip() if marker.exists() else "wait"
        log=ROOT/name/"logging.jsonl"
        step=2767 if "train" in done else 0
        if not step and log.is_file():
            for line in reversed(log.read_text().splitlines()):
                if "global_step/max_steps" in line and line.endswith("}"):
                    step=int(json.loads(line)["global_step/max_steps"].split("/")[0])
                    break
        states[name]=dict(phase=raw,step=step,done=done)
    return dict(done=False,titles=TITLES,states=states)


def update(ext):
    path=DEST/"index.html"
    page=path.read_text(encoding="utf8")
    require(not any(k in page for k in ("data:image/",'id="private-review"','id="gaData"')), "Private page")
    d=json.loads(page.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    require(d["done"] and d["nir"]["done"] and d["masks"]["changeDetail"],"Restore NIR dashboard")
    require(not d.get("extension",{}).get("done") or ext["done"],"Do not overwrite verified results with progress")
    if ext["done"]:
        require(ext["weights"]["prior"]==d["nir"]["weights"]["rgb"]["rgb"] and
                math.isclose(ext["results"]["prior"]["broad"]["macro"],d["nir"]["results"]["rgb"]["broad"]["macro"])
                and ext["results"]["prior"]["change"]["tiny_miss"]==d["masks"]["changeDetail"]["diverse"]["missed"],
                "Previous report changed")
    d["extension"]=ext
    d["updated"]=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    atomic(path,render(d))
    print(d["updated"],ext.get("states","complete"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--watch",action="store_true")
    options=p.parse_args()
    for _ in range(600):
        if complete():
            from scripts.extension_tables import markdown
            data=collect()
            atomic(ROOT/"RESULTS.md",markdown(data))
            atomic(ROOT/"summary.json",json.dumps(data,ensure_ascii=False,allow_nan=False))
            update(data)
            break
        update(progress())
        if not options.watch:
            break
        time.sleep(60)
