"""Check an intermediate checkpoint on CPU without evaluating the validation set."""
import argparse

import torch
from safetensors.torch import load_file

from scripts import evidence_job as job
from scripts.night import checksum, parse, require


def inspect(name,step):
    require(step>0 and name in job.JOBS and parse(job.ROOT/"ready.json")==job.expected(),"Unknown checkpoint")
    path = job.ROOT/name/f"checkpoint-{step}"
    state = parse(path/"trainer_state.json")
    require(state["global_step"]==step and state["max_steps"]==job.scale.STEPS,"Step mismatch")
    ref = job.reference()
    meta = parse(ref/"rs.json")
    meta["tuning"]["evidence_decoder"] = job.JOBS[name]
    meta["evidence_sources"] = job.SOURCES
    require(parse(path/"rs.json")==meta,"Unmatched training settings")
    net = job.EvidenceDecoder(meta["spec"]["text_width"],job.JOBS[name])
    net.initialize(job.MAP,job.DIGEST)
    frozen = net.frozen.state_dict()
    weights = path/"rs.safetensors"
    saved = load_file(str(weights))
    prefix = "evidence_decoder."
    branch = {k.removeprefix(prefix):t for k,t in saved.items() if k.startswith(prefix)}
    require(all(torch.isfinite(t).all() for t in saved.values()),"Nonfinite parameters")
    require(all(torch.equal(t,branch["frozen."+k]) for k,t in frozen.items()),"Fixed encoder drift")
    baseline = load_file(str(ref/"rs.safetensors"))
    require({k:t.shape for k,t in saved.items() if not k.startswith(prefix)}==
            {k:t.shape for k,t in baseline.items()},"Shared model changed shape")
    net.load_state_dict(branch,strict=True)
    active = {k:int(m[-1].weight.count_nonzero()) for k,m in net.masks.items()}
    require(all(active.values()),"A zero-initialized mask head has not changed")
    return dict(name=name,step=step,sha=checksum(weights),verified_frozen=len(frozen),active=active)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=job.LANES)
    p.add_argument("step",type=int)
    args = p.parse_args()
    torch.set_num_threads(2)
    require(not torch.cuda.is_available(),"CPU only")
    print(inspect(args.name,args.step))
