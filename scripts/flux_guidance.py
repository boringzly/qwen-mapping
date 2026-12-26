"""Generate a class raster from a first-position draft and an RGB reference.

Only RGB imagery and a predicted map are consumed. All three branches share
the same VAE. The constrained edit changes the first three denoising steps.
"""
import numpy as np
from PIL import Image
import torch

from scripts.flux_draft import SEED, PROMPT as ORIGINAL
from scripts.map_data import paint
from scripts.night import require


PROMPT = ORIGINAL.replace("Image 1", "Image X").replace("Image 2", "Image 1").replace("Image X", "Image 2")
STEPS = 4
MIX = .5
ARMS = ("vae", "first", "anchored")


def anchor_step(current, reference, noise, sigma):
    if (not 0 < sigma < 1 or current.shape != reference.shape or current.shape != noise.shape
            or current.dtype != reference.dtype or current.dtype != noise.dtype):
        raise ValueError("Invalid flow step")
    sample = (1-sigma)*reference.float() + sigma*noise.float()
    return torch.lerp(current.float(),sample,MIX).to(current.dtype)


def check(image,code):
    require(image.dtype==code.dtype==np.uint8 and image.shape==(512,512,3) and
            code.shape==(512,512) and code.max()<=10,"Expected a native RGB image and class prediction")


@torch.inference_mode()
def encode(pipe,code):
    dtype = pipe.vae.dtype
    x = torch.from_numpy(paint(code)).permute(2,0,1)[None].float()/127.5-1
    z = pipe._encode_vae_image(image=x.to(dtype),generator=torch.Generator("cpu").manual_seed(SEED))
    require(z.shape==(1,128,32,32) and z.dtype==torch.bfloat16 and torch.isfinite(z).all(),
            "Unexpected normalized feature grid")
    return z


@torch.inference_mode()
def reconstruct(pipe,z):
    mean = pipe.vae.bn.running_mean.view(1,-1,1,1).to(z)
    std = (pipe.vae.bn.running_var.view(1,-1,1,1)+pipe.vae.config.batch_norm_eps).sqrt().to(z)
    sample = pipe.vae.decode(pipe._unpatchify_latents(z*std+mean),return_dict=False)[0]
    return pipe.image_processor.postprocess(sample,output_type="pil")[0]


@torch.inference_mode()
def generate(model,arm,image,code):
    check(image,code)
    require(arm in ARMS and model.device=="cpu","Expected a registered CPU arm")
    pipe = model.pipe
    trace = []
    if arm=="vae":
        generated = reconstruct(pipe,encode(pipe,code))
    else:
        if PROMPT not in model.prompts:
            model.prompts[PROMPT] = pipe.encode_prompt(prompt=PROMPT,device=model.device)[0]
        text = model.prompts[PROMPT]
        rng = torch.Generator("cpu").manual_seed(SEED)
        initial = torch.randn((1,128,32,32),dtype=text.dtype,device="cpu",generator=rng)
        noise = pipe._pack_latents(initial)
        ref = pipe._pack_latents(encode(pipe,code)) if arm=="anchored" else None
        def after_step(p,i,t,kwargs):
            require(len(trace)==i and len(p.scheduler.sigmas)==STEPS+1,"Different step sequence")
            sigma = float(p.scheduler.sigmas[i+1])
            trace.append(sigma)
            if ref is not None and i<STEPS-1:
                kwargs["latents"] = anchor_step(kwargs["latents"],ref,noise,sigma)
            return kwargs
        result = pipe(image=[Image.fromarray(paint(code)),Image.fromarray(image)],prompt_embeds=text,
                      width=512,height=512,num_inference_steps=STEPS,guidance_scale=1.,generator=rng,
                      latents=initial,callback_on_step_end=after_step,callback_on_step_end_tensor_inputs=["latents"])
        require(len(trace)==STEPS and trace[-1]==0 and all(x>y for x,y in zip([1.]+trace,trace)),
                "Invalid flow schedule")
        generated = result.images[0]
    out = np.array(generated.convert("RGB"))
    require(out.shape==image.shape and out.dtype==np.uint8,"Changed grid")
    return out,trace
