"""One shared semantic raster, prompt-conditioned readout and a three-frame change encoder."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .evidence import conv
from .map_refiner import residual, peak
from .native import resize
from .proposals import hard_negative_loss, local_mask_loss

DINO_ROOT = Path("/models/dinov3-vitl16-pretrain-sat493m")
DINO_FILES = {"model.safetensors":"4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698",
              "config.json":"135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5",
              "preprocessor_config.json":"75df1d1f640a714fc160a5041554c5624e5d0cc4c81af2ca7695725f2c9d8c01"}
SEMANTIC = (7,9,10,11,13)
VIDEO = (8,9,10,11,12,13)


def visual_weights(mode,folder=None):
    if mode==11:
        from .geo import pretrained, FILE
        return pretrained(folder or FILE)
    from .map_supervision import digest
    from safetensors.torch import load_file
    root = Path(folder or DINO_ROOT)
    if mode not in (10,13) or not all(digest(root/f)==sha for f,sha in DINO_FILES.items()):
        raise ValueError("Unverified DINOv3 satellite encoder")
    return load_file(str(root/"model.safetensors"))


def visual_encoder(mode):
    if mode==11:
        from torchvision.models import resnet50
        model = resnet50(weights=None)
        model.fc = nn.Identity()
    else:
        from transformers import DINOv3ViTConfig,DINOv3ViTModel
        cfg = DINOv3ViTConfig(hidden_size=1024,intermediate_size=4096,num_hidden_layers=24,
            num_attention_heads=16,patch_size=16,image_size=224,num_register_tokens=4,
            layerscale_value=1.,layer_norm_eps=1e-5,pos_embed_rescale=2.,key_bias=False,
            query_bias=True,value_bias=True,hidden_act="gelu",use_gated_mlp=False)
        model = DINOv3ViTModel(cfg)
    return model.requires_grad_(False).eval()


class SemanticReadout(nn.Module):
    """Predict the shared map before the text selector. Class indices are only used by the loss."""
    def __init__(self,width):
        super().__init__()
        self.raster = nn.Sequential(conv(139+11+32,48,1),conv(48,32),nn.Conv2d(32,11,1))
        self.select = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128),nn.GELU(),nn.Linear(128,11))
        self.fine = nn.Sequential(conv(32+4,24),residual(24))
        self.scale = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.raster[-1].weight)
        nn.init.zeros_(self.raster[-1].bias)

    def forward(self,x,mask,z,clues,text,aux):
        base = aux["map_logits"].float()
        logits = base+self.raster(torch.cat((clues,base.softmax(1),x),1))
        query = self.select(text).float()
        prob = (query.softmax(1)[:,:,None,None]*logits.softmax(1)).sum(1,keepdim=True)
        p = resize(prob,z.shape[-2:])
        band = F.max_pool2d(p,3,1,1)+F.max_pool2d(-p,3,1,1)
        detail = torch.cat((z,p,band,peak(mask.detach().float().sigmoid(),2),peak(aux["edge"].sigmoid(),2)),1)
        h,w = mask.shape[-2:]
        fine = F.pixel_shuffle(self.fine(detail),2)[...,:h,:w]
        hint = resize(torch.logit(prob,eps=1e-4),(h,w))
        return mask+fine+self.scale.tanh()*hint,dict(aux,map_logits=logits,selector=query)


class TimeBlock(nn.Module):
    """Time-reflection equivariant 3-D convolution, followed by spatial mixing."""
    def __init__(self):
        super().__init__()
        self.kernel = nn.Conv3d(24,24,3,padding=1,groups=24,bias=False)
        self.mix = nn.Sequential(nn.GroupNorm(6,24),nn.SiLU(),nn.Conv3d(24,24,1))

    def forward(self,x):
        w = self.kernel.weight
        y = F.conv3d(x,(w+w.flip(2))*.5,padding=1,groups=24)
        return x+self.mix(y)


class ChangeVideo(nn.Module):
    """Change3D-inspired learnable perception frame, jointly encoded with both dates."""
    def __init__(self):
        super().__init__()
        self.stem = conv(64,24,1)
        self.middle = nn.Parameter(torch.randn(1,24,1,1)*.02)
        self.local = nn.Sequential(TimeBlock(),TimeBlock())
        self.context = nn.Sequential(TimeBlock(),TimeBlock())
        self.fuse = nn.Sequential(conv(24*3+107,48,1),conv(48,32))
        self.coarse = nn.Conv2d(32,1,1)
        self.shift = nn.Sequential(conv(32+32+2,24,1),conv(24,16),residual(16))

    def forward(self,frames,mask,z,clues):
        if len(frames)!=2:
            raise ValueError("Expected a feature map for each date")
        a,b = self.stem(frames).chunk(2)
        clip = torch.stack((a,self.middle.expand_as(a),b),2)
        v = self.local(clip)
        pooled = F.avg_pool3d(v,(1,2,2),ceil_mode=True)
        context = resize(self.context(pooled)[:,:,1],a.shape[-2:])
        both = torch.cat((v[:,:,1],context,(v[:,:,0]-v[:,:,2]).abs(),clues),1)
        f = self.fuse(both)
        coarse = self.coarse(f)
        y = torch.cat((z,resize(f,z.shape[-2:]),resize(coarse.sigmoid(),z.shape[-2:]),
                       peak(mask.detach().float().sigmoid(),2)),1)
        h,w = mask.shape[-2:]
        return mask+F.pixel_shuffle(self.shift(y),2)[...,:h,:w],dict(video=coarse)


class FrequencyAlign(nn.Module):
    """Share part of the low-frequency amplitude while preserving each date's phase."""
    def __init__(self):
        super().__init__()
        self.mix = nn.Parameter(torch.full((1,64,1,1),-1.))
        self.radius = nn.Parameter(torch.full((1,64,1,1),-1.5))

    def forward(self,x):
        if x.shape[:2]!=(2,64):
            raise ValueError("Expected two 64-channel date grids")
        h,w = x.shape[-2:]
        with torch.autocast(device_type=x.device.type,enabled=False):
            a = torch.fft.rfft2(x.float(),norm="ortho")
            fy = torch.fft.fftfreq(h,device=x.device)[:,None]
            fx = torch.fft.rfftfreq(w,device=x.device)
            band = .015+.25*self.radius.sigmoid()
            gate = self.mix.sigmoid()*torch.exp(-(fx.square()+fy.square())/band.square())
            amp = a.abs()
            residual = (amp.mean(0,keepdim=True)-amp)*a/amp.clamp_min(1e-6)
            aligned = torch.fft.irfft2(a+gate*residual,s=(h,w),norm="ortho")
        return aligned.to(x.dtype)


class SceneTime(nn.Module):
    def __init__(self,width,mode,*,visual=1024,dino_layers=0,deep_fusion=False,fine_land=False,label_head=""):
        super().__init__()
        self.mode = mode
        # Keep the common readouts identical for a given seed in every ablation.
        land = SemanticReadout(width)
        time = ChangeVideo()
        if mode in SEMANTIC:
            self.land = land
        if mode in VIDEO:
            self.time = time
        if mode in (12,13):
            self.align = FrequencyAlign()
        if mode in (10,11,13):
            self.project = conv(1024,32,1)
            self.encoder = visual_encoder(mode)
        if dino_layers:
            if mode!=10 or dino_layers not in (1,2,4):
                raise ValueError("Unexpected DINO tail")
            self.encoder.layer[-dino_layers:].requires_grad_(True)
        if deep_fusion or fine_land or label_head:
            from .map_generation import CrossDepth, NativeLand, LabelHead
            # Equal initial heads across ablations. The pretrained encoder remains in eval
            # mode for deterministic RoPE, independently of which blocks carry gradients.
            with torch.random.fork_rng(devices=[]):
                if deep_fusion:
                    self.deep = CrossDepth(visual)
            with torch.random.fork_rng(devices=[]):
                if fine_land:
                    self.detail = NativeLand()
            if label_head:
                if label_head in ("onepass","categorical"):
                    from .raster import RasterHead
                    self.generator = RasterHead(label_head)
                elif label_head in ("flow","feedback"):
                    from .aligned_flow import AlignedFlow
                    self.generator = AlignedFlow(width,label_head)
                else:
                    self.generator = LabelHead(label_head)

    def train(self,mode=True):
        super().train(mode)
        if hasattr(self,"encoder"):
            self.encoder.eval()
        return self

    def observe(self,frames):
        if not hasattr(self,"encoder"):
            return None
        if len(frames)!=1 or self.encoder.training:
            raise ValueError("Expected one image and deterministic feature extraction")
        # Equal RGB input size and stride for both fixed encoders. No center crop.
        x = resize(frames.float()/255,(512,512))
        m = self.encoder
        if self.mode==11:
            return m.layer3(m.layer2(m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))))))
        mean = x.new_tensor([.430,.411,.296])[None,:,None,None]
        std = x.new_tensor([.213,.156,.143])[None,:,None,None]
        levels = []
        def grid(tokens):
            return tokens[:,1+m.config.num_register_tokens:].transpose(1,2).reshape(1,1024,32,32)
        def capture(module,inputs,out):
            levels.append(grid(out))
        hooks = []
        if hasattr(self,"deep"):
            hooks = [m.layer[i].register_forward_hook(capture) for i in (11,17)]
        try:
            last = grid(m((x-mean)/std).last_hidden_state)
        finally:
            for hook in hooks:
                hook.remove()
        return (*levels,last) if levels else last

    def forward(self,task,feature,mask,z,clues,text,aux,maps=None,rgb=None):
        if task=="change" and self.mode in VIDEO:
            if hasattr(self,"align"):
                feature = self.align(feature)
            mask,aux = self.time(feature,mask,z,clues)
        elif task=="segment" and self.mode in SEMANTIC:
            size = clues.shape[-2:]
            last = feature[-1] if hasattr(self,"deep") else feature
            x = clues.new_zeros(1,32,*size) if last is None else resize(self.project(last),size)
            if hasattr(self,"deep"):
                x = x + resize(self.deep(maps[1:],feature),size)
            mask,aux = self.land(x,mask,z,clues,text,aux)
            if hasattr(self,"detail"):
                mask,aux = self.detail(mask,z,x,rgb,aux)
        if hasattr(self,"generator"):
            if self.generator.mode in ("onepass","categorical"):
                return self.generator(task,feature,clues,rgb,mask,aux)
            if self.generator.mode in ("flow","feedback"):
                return self.generator(task,z,mask,aux,text,feature)
            mask,aux = self.generator(task,z,mask,aux)
        return mask,aux


def video_loss(pred,t):
    x = pred["refinement"]["video"].float()
    t = t.to(x.device)
    dense = resize(x,t.shape[-2:])
    valid = (t>=0).float()
    pos = (t>0).float()
    bce = F.binary_cross_entropy_with_logits(dense,pos,reduction="none",pos_weight=x.new_tensor(4.))
    p = dense.sigmoid()*valid
    dice = 1-(2*(p*pos).sum()+1)/(p.sum()+pos.sum()+1)
    return (.14*((bce*valid).sum()/valid.sum().clamp_min(1)+dice*(pos.sum()>0))
            +.09*local_mask_loss(dense,t)+.07*hard_negative_loss(dense,t))


def consistency(pred,other,inputs):
    """Match masks only over valid pixels of the same class, same image and same transform."""
    loss = []
    for key,target in (("output","target"),("paired","paired_target")):
        if key not in pred:
            continue
        def logits(v):
            return (v[key] if key=="output" else v[key]["output"]).float()
        p = logits(pred).sigmoid()
        q = logits(other).detach().sigmoid()
        t = inputs[target].to(p.device)
        if t.shape!=p.shape or p.shape!=q.shape:
            raise ValueError("Mismatched paraphrase targets")
        valid = (t>=0).float()
        weight = (1+4*(t>0).float())*valid
        loss.append(((p-q).square()*weight).sum()/weight.sum().clamp_min(1))
    return torch.stack(loss).mean()
