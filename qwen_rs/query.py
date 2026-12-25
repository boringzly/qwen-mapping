"""Direct mask queries, cross-date semantic exchange and conditional mask transport."""
import torch
from torch import nn
from torch.nn import functional as F

from .joint import down
from .landcover import LABELS
from .native import resize


def conv(cin, cout, kernel=3):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, padding=kernel//2, bias=False),
                         nn.GroupNorm(8, cout), nn.GELU())


def flat(x):
    return x.flatten(2).transpose(1, 2)


def up4(t, size):
    return F.pixel_shuffle(t, 4)[..., :size[0], :size[1]]


class SemanticBridge(nn.Module):
    """One scene taxonomy per date. No label or task metadata is used at inference."""
    def __init__(self, visual):
        super().__init__()
        self.project = conv(visual, 48, 1)
        self.label = nn.Sequential(conv(72, 48), nn.Conv2d(48, len(LABELS), 1))
        self.embed = conv(len(LABELS), 128, 1)

    def forward(self, patches, stem):
        local = down(stem)
        logits = self.label(torch.cat((local, resize(self.project(patches), local.shape[-2:])), 1))
        prob = F.adaptive_avg_pool2d(logits.softmax(1), patches.shape[-2:])
        return self.embed(prob), logits


class QueryDecoder(nn.Module):
    """Attend to both dates before differencing, then predict a complete mask per query."""
    def __init__(self, visual, text):
        super().__init__()
        self.projections = nn.ModuleList(conv(visual,64,1) for _ in range(4))
        self.fuse = nn.Sequential(conv(256,128,1), conv(128,128))
        self.assign = nn.Conv2d(128, 12, 1)
        self.exchange = nn.TransformerEncoderLayer(128,4,384,dropout=0.,batch_first=True,
                                                   activation="gelu",norm_first=True)
        self.back = nn.MultiheadAttention(128,4,batch_first=True,dropout=0.)
        self.temporal = conv(384,128,1)
        self.guide = conv(64,128,1)
        self.prompt = nn.Sequential(nn.LayerNorm(text), nn.Linear(text,128))
        self.queries = nn.Parameter(torch.randn(1,8,128)*.02)
        self.read = nn.ModuleList(nn.MultiheadAttention(128,4,batch_first=True,dropout=0.) for _ in range(2))
        self.norm = nn.LayerNorm(128)
        self.pixels = nn.Sequential(conv(128+24,64), conv(64,48))
        self.key = nn.Linear(128,48)
        self.fine = conv(48+8+24,48)
        self.direct = nn.Conv2d(48,16,1)
        self.gate = nn.Conv2d(48,16,1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.)

    def interact(self, frames):
        # 12 soft regions per date. Exchange sees both streams, without fixed date slots.
        n, c, h, w = frames.shape
        code = self.assign(frames).flatten(2).softmax(-1) @ flat(frames)
        memory = self.exchange(code.reshape(1, n*12, c))
        pixels = flat(frames)
        context = memory.expand(n, -1, -1)
        message = self.back(pixels,context,context,need_weights=False)[0]
        mixed = (message + pixels).transpose(1,2).reshape(n,c,h,w)
        a,b = mixed.chunk(2)
        return self.temporal(torch.cat(((a-b).abs(), (a+b)*.5, a*b),1))

    def forward(self, levels, features, global_map, language, prior, semantic, task):
        x = self.fuse(torch.cat([proj(grid.float()) for proj,grid in zip(self.projections,levels,strict=True)],1))
        if semantic is not None:
            x = x + semantic
        if task == "change":
            x = self.interact(x)
        x = x + self.guide(global_map)
        q = self.queries + self.prompt(language).unsqueeze(1)
        # First read is global. Soft foreground/background masks bias the second read.
        # Keep nonzero support everywhere so old false negatives remain recoverable.
        p = resize(prior.detach().float().sigmoid(), x.shape[-2:]).flatten(2)
        weight = torch.cat((p.expand(-1,4,-1), (1-p).expand(-1,4,-1)),1)
        bias = (.1 + .9*weight).log().repeat_interleave(4,dim=0)
        context = flat(x)
        for layer, mask in zip(self.read, (None,bias)):
            q = q + layer(self.norm(q), context, context, attn_mask=mask, need_weights=False)[0]
        local = down(features)
        dense = self.pixels(torch.cat((local, resize(x,local.shape[-2:])),1))
        response = torch.einsum("bkc,bchw->bkhw",self.key(self.norm(q)),dense) / (48**.5)
        detail = features - F.avg_pool2d(features,3,1,1,count_include_pad=False)
        z = self.fine(torch.cat((dense,response,down(detail)),1))
        size = prior.shape[-2:]
        direct = up4(self.direct(z), size)
        alpha = up4(self.gate(z), size).sigmoid()
        return torch.lerp(prior, direct, alpha), direct, z


def direct_loss(logits, target, weight):
    """Independent supervision so the new path cannot rely on the old head."""
    if logits.shape != target.shape:
        raise ValueError("Direct target grid mismatch")
    z = logits.float()
    t = target.to(z.device)
    valid = t >= 0
    y = (t > 0).float()
    bce = F.binary_cross_entropy_with_logits(z, y, pos_weight=z.new_tensor(weight), reduction="none")
    denom = valid.sum((2,3)).clamp_min(1)
    p = z.sigmoid()*valid
    dice = 1 - (2*(p*y).sum((2,3))+1) / ((p+y).sum((2,3))+1)
    return (dice + (bce*valid).sum((2,3))/denom).sum()


class MaskFlow(nn.Module):
    """Transport initial logits to a signed mask. The Qwen features are computed once."""
    def __init__(self):
        super().__init__()
        self.field = nn.Sequential(conv(48+16+1,64),conv(64,48),nn.Conv2d(48,16,1))
        nn.init.zeros_(self.field[-1].weight)
        nn.init.zeros_(self.field[-1].bias)

    def velocity(self, condition, state, time):
        h,w = state.shape[-2:]
        packed = F.pixel_unshuffle(F.pad(state,(0,-w%4,0,-h%4)),4)
        stamp = torch.full_like(condition[:,:1],time)
        return up4(self.field(torch.cat((condition,packed,stamp),1)),(h,w))

    def forward(self, condition, logits):
        state = logits / 4
        for step in range(3):
            state = state + self.velocity(condition,state,step/3.) / 3
        return 4 * state

    def loss(self, condition, logits, target):
        # Only this training objective has access to truth. No teacher-forced state is decoded.
        if logits.shape != target.shape:
            raise ValueError("Flow target grid mismatch")
        start = logits.detach().float()/4
        t = target.to(start.device)
        valid = t >= 0
        end = torch.where(valid, (t>0).float()*2-1, start)
        direction = end - start
        weights = valid.float() * (1 + 3*(t>0).float() + 2*(start.abs()<.35).float())
        total = weights.sum((2,3)).clamp_min(1)
        result = 0.
        for time in (1/6, .5, 5/6):
            velocity = self.velocity(condition,start+time*direction,time)
            result = result + ((velocity-direction).square()*weights).sum((2,3))/total
        return result.sum()/3
