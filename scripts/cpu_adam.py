"""Limit only CPU AdamW updates to one thread on the offline training image."""
from contextlib import contextmanager
from pathlib import Path
import sys

import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook, register_optimizer_step_post_hook

from scripts.map_data import write
from scripts.night import checksum, parse, require


@contextmanager
def serial_adam():
    """Avoid a native crash in threaded AdamW sqrt, keeping model and data worker budgets intact."""
    require(not torch.cuda.is_available(), "Expected the CPU-only training container")
    saved = []

    def before(opt,args,kwargs):
        if isinstance(opt,torch.optim.AdamW):
            saved.append(torch.get_num_threads())
            torch.set_num_threads(1)

    def after(opt,args,kwargs):
        if isinstance(opt,torch.optim.AdamW):
            torch.set_num_threads(saved.pop())

    pre = register_optimizer_step_pre_hook(before)
    post = register_optimizer_step_post_hook(after)
    try:
        yield
    finally:
        pre.remove()
        post.remove()
        if saved:
            torch.set_num_threads(saved[0])


def main(name):
    if name=="land":
        from scripts import land_fusion as study
        action = "run"
    elif name=="change":
        from scripts import change_expert as study
        action = "train"
    else:
        raise ValueError("Unknown paired study")
    path = study.OUT/"cpu-update.json"
    config = dict(plan=checksum(study.OUT/"plan.json"),torch=str(torch.__version__),
                  runner=checksum(Path(__file__)),optimizer="AdamW",update_threads=1)
    if not path.exists():
        write(path,config)
    require(parse(path)==config, "CPU optimizer configuration changed")
    print("Using one CPU thread for AdamW only",name,flush=True)
    with serial_adam():
        study.main(action)


if __name__=="__main__":
    main(sys.argv[1])
