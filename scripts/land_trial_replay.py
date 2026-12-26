"""Read-only replay of the land decoder trials. Rebuild reports and galleries in temporary storage."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from scripts import land_support as support, support_predict, land_sam_features as dense
from scripts.aligned_audit import compare_maps
from scripts.land_detail_audit import checked, gallery
from scripts.map_data import key, training, validation, write
from scripts.night import checksum, parse, require


SAM_PLAN = "b6fcfd01464896009f8cd4914cb87f10c8d91814df29eb10edc22adb74fea767"
SUPPORT_GALLERY = "67643ee24e8affc05593270f60f3d6c761e939bdc2d11421d42e362d9ba93f1a"


def replay(name):
    torch.set_num_threads(2)
    require(__debug__ and not torch.cuda.is_available() and name in ("support","sam"),"CPU replay only")
    train = training("land")
    root,rows = validation("land",train)
    require(not set(map(key,train)).intersection(map(key,rows)),"Overlapping data")
    if name=="support":
        trial,control,ref,plan,build = support,"edge",support.source.AUDIT,support_predict.PLAN,lambda _:support.parent.Pyramid()
        require(checksum(trial.OUT/"audit.json")==support_predict.AUDIT and
                checksum(trial.OUT/"private-gallery.json")==SUPPORT_GALLERY and
                checksum(trial.OUT/"epoch.pt")==support_predict.WEIGHTS,"Unregistered support result")
        read,base = checked(support.parent,build,support.parent.STEPS,support.source.PLAN)
    else:
        trial,control,ref,plan,build = dense,"both",support_predict.AUDIT,SAM_PLAN,dense.build
        read,base = checked(support,lambda _:support.parent.Pyramid(),support.STEPS,support_predict.PLAN)
        _,binding = dense.sealed(train)
        require(torch.load(trial.OUT/"epoch.pt",map_location="cpu",weights_only=True)["cache"]==binding,
                "Changed training cache")
    trial.guard()
    require(checksum(trial.parent.OUT/"audit.json")==ref,"Changed reference")
    new,scores = checked(trial,build,trial.STEPS,plan)
    controls = {control:base[control],**scores}
    def maps(tile):
        trial.guard()
        return {control:read(tile)[control],**new(tile)}
    pairs = list(combinations(["tiles",*controls],2))
    with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
        report = compare_maps(trial.OUT,root,rows,controls,maps,pairs)
        require(report["rows"][control]==parse(trial.parent.OUT/"audit.json")["rows"][control] and
                len(report["effects"])==len(pairs),"Incomplete comparisons")
        report["reference"] = ref
        images = Path(tmp)/"private-gallery.json"
        gallery(rows,new,trial.ARMS,report,images)
        if name=="sam":
            report.update(plan=plan,cache=binding,gallery=checksum(images))
        summary = Path(tmp)/"audit.json"
        write(summary,report)
        for path in (images,summary):
            require(checksum(path)==checksum(trial.OUT/path.name),"Mismatch in "+path.name)
    print("Replayed",name,len(trial.ARMS)*500,"maps",len(pairs),"paired comparisons",checksum(trial.OUT/"audit.json"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study",choices=("support","sam"))
    replay(parser.parse_args().study)
