"""Exercise the full CPU generation path using one training image, without its label."""
import fcntl
from pathlib import Path
import shutil
import torch

from scripts import flux_guidance as guide, pyramid_predict
from scripts.map_flux import FluxMaps, REVISION, colors
from scripts.map_data import DATA, ROOT, training, rgb, key, write
from scripts.night import require, parse, checksum


OUT = ROOT/"flux-guidance"


def guard():
    require(__debug__ and not torch.cuda.is_available() and shutil.disk_usage(ROOT).free>300*1024**3 and
            not any((d/"stop").exists() for d in (ROOT,ROOT/"flux",ROOT/"flux-draft",OUT)),
            "Unexpected device, paused or low disk")


def setup():
    return dict(code=checksum(Path(guide.__file__)),smoke=checksum(Path(__file__)),revision=REVISION,
                draft=pyramid_predict.WEIGHTS,seed=guide.SEED,steps=guide.STEPS,mix=guide.MIX,
                arms=list(guide.ARMS),prompt=guide.PROMPT)


def main():
    guard()
    OUT.mkdir(exist_ok=True)
    with (OUT/"pilot.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(12)
        row = training("land")[0]
        require(row["split"]=="train","Training-only pilot")
        spec = dict(config=setup(),sample=key(row))
        final = OUT/"smoke.json"
        if final.exists():
            require(parse(final)["spec"]==spec,"Changed pilot")
            return
        image = rgb(DATA,row)[0]
        code = pyramid_predict.classify(image)
        guide.check(image,code)
        print("Checked training RGB and predicted draft",flush=True)
        model = FluxMaps()
        results = {}
        for k in ("vae","anchored","first"):
            guard()
            out,trace = guide.generate(model,k,image,code)
            label,close = colors(out)
            results[k] = dict(trace=trace,close=int(close.sum()),edited=int((code!=label).sum()))
            print("Train",k,results[k],flush=True)
        require(results["first"]["trace"]==results["anchored"]["trace"] and
                results["vae"]["close"]>0,"Changed schedule or invalid VAE")
        write(final,dict(spec=spec,results=results))
        print("Checked",checksum(final),flush=True)


if __name__=="__main__":
    main()
