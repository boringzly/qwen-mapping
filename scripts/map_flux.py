"""FLUX.2 image-to-label maps. Generated pixels never modify the training set."""
from pathlib import Path
import numpy as np
import torch
from PIL import Image

from scripts.map_data import PALETTE, DATA, target, rgb, paint, key, training
from scripts.night import checksum, require

MODEL=Path("/models/FLUX.2-klein-4B")
REVISION="e7b7dc27f91deacad38e78976d1f2b499d76a294"
DIGESTS={
 "tokenizer/tokenizer.json":"aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
 "vae/diffusion_pytorch_model.safetensors":"ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04",
 "text_encoder/model-00002-of-00002.safetensors":"82f2bd839378541b0557bfabaf37c7d3d637071fdcb73302dedd7cf61162ce07",
 "text_encoder/model-00001-of-00002.safetensors":"8c0506e7f4936fa7e26183a4fd8da4e2bdbc5990ba64ae441f965d51228f36ea",
 "transformer/diffusion_pytorch_model.safetensors":"9f29f9edcfdae452a653ffb51a534ca4decd389952c225724ff3b94042612a6e"}
NAMES=("other land","cropland","forest","water","grassland","residential built-up","road",
       "greenhouse","orchard","bare soil","paved surface")
LEGEND=", ".join(n+" #"+bytes(c).hex().upper() for n,c in zip(NAMES,PALETTE,strict=True))
PROMPT=("Convert the last satellite photograph to an accurately registered land cover segmentation label map. "
        "Preserve the exact image extent and pixel positions of all boundaries. Use flat solid colors only. "
        "Do not draw symbols, borders, labels, titles, shadows, legend or texture. Output only the label raster. "
        "Use these classes and exact sRGB colors: "+LEGEND+".")
EXAMPLE=("The first photograph and second image show an example input and its corresponding semantic map. "
         "Apply the same mapping to the third photograph. Do not copy any example shapes. ")


def colors(arr):
    require(arr.ndim==3 and arr.shape[-1]==3 and arr.dtype==np.uint8,"Expected RGB map")
    dist=np.full(arr.shape[:2],3*256**2,dtype=np.int32)
    code=np.zeros_like(dist,dtype=np.uint8)
    pixels=arr.astype(np.int32)
    for j,c in enumerate(PALETTE):
        delta=((pixels-c)**2).sum(axis=2,dtype=np.int32)
        code[delta<dist]=j
        np.minimum(dist,delta,out=dist)
    return code,dist<=48**2


def reference():
    # One input-label pair chosen from a fixed training-only prefix by class coverage.
    rows=training("land")[:96]
    def rank(r):
        y=target(DATA,r)
        return (int((np.bincount(y.ravel(),minlength=256)[1:11]>=1024).sum()),-int((y==255).sum()))
    r=max(rows,key=rank)
    return key(r),[Image.fromarray(rgb(DATA,r)[0]),Image.fromarray(paint(target(DATA,r)))]


class FluxMaps:
    def __init__(self,device="cpu"):
        from diffusers import Flux2KleinPipeline
        require(all(checksum(MODEL/f)==sha for f,sha in DIGESTS.items()),"Unexpected FLUX weights")
        self.pipe=Flux2KleinPipeline.from_pretrained(str(MODEL),local_files_only=True,
                         use_safetensors=True,torch_dtype=torch.bfloat16).to(device)
        require(self.pipe.config.is_distilled,"Expected four-step model")
        self.pipe.set_progress_bar_config(disable=True)
        self.prompts={}
        self.device=device

    @torch.inference_mode()
    def generate(self,image,example=None,seed=1225):
        images=[*(example or []),Image.fromarray(image).resize((512,512),Image.Resampling.BICUBIC)]
        text=(EXAMPLE if example else "")+PROMPT
        if text not in self.prompts:
            self.prompts[text]=self.pipe.encode_prompt(prompt=text,device=self.device)[0]
        out=self.pipe(image=images,prompt_embeds=self.prompts[text],width=512,height=512,
                      num_inference_steps=4,guidance_scale=1.,generator=torch.Generator("cpu").manual_seed(seed))
        raw=np.array(out.images[0].convert("RGB"))
        require(raw.shape==(512,512,3),"Unexpected output grid")
        return raw
