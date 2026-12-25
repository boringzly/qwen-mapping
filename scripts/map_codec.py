"""Training-only color map reconstruction diagnostic. Never include in interpretation metrics."""
from collections import Counter
import numpy as np
import torch

from qwen_rs.diagnostics import edge_counts, scores
from scripts.map_data import training, target, DATA, ROOT, DIGEST, paint, LABELS, write
from scripts.map_flux import MODEL, DIGESTS, colors
from scripts.night import checksum, require


@torch.inference_mode()
def run():
    from diffusers import AutoencoderKLFlux2
    dest=ROOT/"palette-roundtrip.json"
    vae="vae/diffusion_pytorch_model.safetensors"
    require(not dest.exists() and checksum(MODEL/vae)==DIGESTS[vae],"Check codec state and weights")
    net=AutoencoderKLFlux2.from_pretrained(str(MODEL/"vae"),local_files_only=True,
                                            use_safetensors=True,torch_dtype=torch.bfloat16).eval()
    stats=[Counter() for _ in LABELS[1:]]
    pixels=close=right=0
    for i,r in enumerate(training("land")[:32]):
        mask=target(DATA,r)
        x=torch.from_numpy(paint(mask)).permute(2,0,1)[None].float()/127.5-1
        z=net.encode(x.bfloat16()).latent_dist.mode()
        out=net.decode(z).sample.float()[0].permute(1,2,0)
        raw=((out+1)*127.5).round().clamp(0,255).byte().numpy()
        y,ok=colors(raw)
        good=mask!=255
        pixels+=int(good.sum())
        close+=int((ok&good).sum())
        right+=int(((mask==y)&good).sum())
        for j,c in enumerate(stats,1):
            p,g=y==j,mask==j
            c.update(tp=int((p&g).sum()),fp=int((p&~g&good).sum()),fn=int((~p&g).sum()))
            c.update(edge_counts(*(torch.from_numpy(a) for a in (p,g,good))))
        if (i+1)%8==0:
            print(i+1,"training map reconstructions",flush=True)
    cls={}
    for label,c in zip(LABELS[1:],stats):
        require(c["tp"]+c["fn"]>0,"Missing training class")
        cls[label]=[c["tp"]/(c["tp"]+c["fp"]+c["fn"]),scores(c)["boundary_f1"]]
    data=dict(source="training_ground_truth_only",n=32,manifest=DIGEST,correct=right/pixels,
              color=close/pixels,classes=cls,seven=np.mean(list(cls.values())[:7],axis=0).tolist())
    write(dest,data)
    print(data,flush=True)


if __name__=="__main__":
    run()
