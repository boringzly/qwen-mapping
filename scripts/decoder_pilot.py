"""Small CPU integration check with a frozen subset. Never used as a formal result."""
import json
import time
import torch
from qwen_rs.runtime import evaluate,open_checkpoint
from scripts.night import require,checksum,atomic
from scripts.refine_report import PANEL
from scripts.refine_panel import panel
from scripts.zoom import ROOT,PARENT,SHA


def run():
    torch.set_num_threads(16)
    device=torch.device("cpu")
    require(checksum(PARENT/"rs.safetensors")==SHA,"Parent changed")
    samples,digest=panel()
    require(digest==PANEL,"Subset changed")
    net,meta=open_checkpoint(PARENT,device)
    require(meta["size"]==768 and not meta["smoke"],"Expected 4B")
    started=time.monotonic()
    def stream():
        n=0
        for i,r in enumerate(samples):
            # Four per land class, then 12 each from the three area bins.
            if (i<200 and i%20<4) or 200<=i<212 or 360<=i<372 or 456<=i<468:
                yield r
                n+=1
                if n==1 or n%5==0:
                    print("processed",n,round(time.monotonic()-started,2),flush=True)
            if i>=467:
                break
    result=evaluate(net,stream(),device,.3,review=True,diagnostics=True,probe_masks=True)
    require("error" not in result["decoder_probe"] and len(result["review"])==36 and
            result["metrics"]["segment/default"]["n"]==40,"Incomplete pilot")
    result.update(sha=SHA,panel=digest)
    atomic(ROOT/"private-decoder-pilot.json",json.dumps(result,allow_nan=False))
    print("Verified pilot",flush=True)


if __name__=="__main__":
    run()
