"""Check the top language score on each preselected gallery image. No threshold search."""
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from scripts.night import parse, require
from scripts.sam31 import Sam31, concept
from scripts.sam31_panel import ROOT, stream, protocol


@torch.inference_mode()
def probe(proc, rgb, phrase, amp):
    with torch.autocast("cpu",dtype=torch.bfloat16,enabled=amp):
        state=proc.set_image(Image.fromarray(rgb))
        text=proc.model.backbone.forward_text([phrase],device="cpu")
        state["backbone_out"].update(text)
        result=proc.model.forward_grounding(backbone_out=state["backbone_out"],find_input=proc.find_stage,
                                            geometric_prompt=proc.model._get_dummy_prompt(),find_target=None)
        pres=result["presence_logit_dec"].sigmoid().float()
        obj=result["pred_logits"].sigmoid().float()
        require(pres.numel()==1 and torch.isfinite(obj).all() and torch.isfinite(pres).all(),
                "Expected single-image presence score")
        return pres.item()*obj.max().item()


def main():
    require(parse(ROOT/"protocol.json")==protocol(),"Different evaluation code")
    proc=Sam31().proc
    import sam3.model.vitdet as vit
    original=vit.addmm_act

    def linear_act(cls, layer, x):
        # The fused kernel always casts to BF16. Use the standard layers only in the FP32 probe.
        if torch.is_autocast_enabled("cpu"):
            return original(cls,layer,x)
        return cls()(layer(x))

    checked=[]
    with patch.object(vit,"addmm_act",linear_act):
        for i,r in stream():
            if i>=200:
                break
            if i%20:
                continue
            rgb=r["native"][0].permute(1,2,0).contiguous().numpy()
            require(rgb.dtype==np.uint8,"Expected original RGB")
            phrase=concept(r["prompt"],1)
            counts=parse(ROOT/"cases"/f"{i}.counts.json")
            scores=[probe(proc,rgb,phrase,amp) for amp in (True,False)]
            print(i,phrase,"BF16 / FP32",*(round(v,5) for v in scores),
                  "original nonempty",counts["stats"]["concept_nonempty"],flush=True)
            checked.append(phrase)
    require(len(checked)==len(set(checked))==10,"Incomplete precision check")


if __name__=="__main__":
    main()
