"""Dense RGB diagnostic. Shared image encoder, symmetric change features, native-pixel decoder."""
import torch
from torch import nn
from torch.nn import functional as F


def block(n,k):
    return nn.Sequential(nn.Conv2d(n,k,3,padding=1,bias=False),nn.BatchNorm2d(k),nn.SiLU(),
                         nn.Conv2d(k,k,3,padding=1,bias=False),nn.BatchNorm2d(k),nn.SiLU())


class Specialist(nn.Module):
    def __init__(self,task,weights=None):
        super().__init__()
        from torchvision.models import resnet34
        if task not in ("land","change"):
            raise ValueError("Expected land or change")
        self.task=task
        encoder=resnet34(weights=None)
        if weights is not None:
            encoder.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
        self.encoder=nn.ModuleList([nn.Sequential(encoder.conv1,encoder.bn1,encoder.relu),
            nn.Sequential(encoder.maxpool,encoder.layer1),encoder.layer2,encoder.layer3,encoder.layer4])
        widths=[32,64,96,128,192]
        rate=2 if task=="change" else 1
        self.project=nn.ModuleList(nn.Conv2d(n*rate,w,1) for n,w in zip((64,64,128,256,512),widths))
        self.up=nn.ModuleList(block(n+w,w) for n,w in zip(widths[:0:-1],widths[-2::-1]))
        self.head=nn.Sequential(nn.Conv2d(32,(11 if task=="land" else 1)*4,1),nn.PixelShuffle(2))
        self.register_buffer("mean",torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer("std",torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,x):
        if x.ndim!=5 or x.shape[1]!=(1 if self.task=="land" else 2) or x.shape[2]!=3:
            raise ValueError("Expected batch, dates, RGB, height, width")
        z=(x.float().flatten(0,1)/255-self.mean)/self.std
        levels=[]
        for encode,project in zip(self.encoder,self.project):
            z=encode(z)
            if self.task=="change":
                a,b=z[0::2],z[1::2]
                f=torch.cat(((a-b).abs(),(a+b)*.5),1)
            else:
                f=z
            levels.append(project(f))
        f=levels.pop()
        for decode,skip in zip(self.up,reversed(levels)):
            f=decode(torch.cat((F.interpolate(f,skip.shape[-2:],mode="bilinear",align_corners=False),skip),1))
        return self.head(f)[...,:x.shape[-2],:x.shape[-1]].float()


def objective(logits,y):
    if logits.shape[1]==1:
        z=logits[:,0]
        g=y.float()
        bce=F.binary_cross_entropy_with_logits(z,g,pos_weight=z.new_tensor(5.))
        p=z.sigmoid()
        mass=g.sum((1,2))
        dice=1-(2*(p*g).sum((1,2))+1)/(p.sum((1,2))+mass+1)
        return bce+.6*(dice*(mass>0)).sum()/(mass>0).sum().clamp_min(1)
    y=y.long()
    valid=(y!=255)
    weight=logits.new_tensor([.6,1.,1.,1.3,1.4,1.2,2.2,1.8,1.5,1.1,1.3])
    loss=F.cross_entropy(logits,y,weight=weight,ignore_index=255,reduction="none")
    p=logits.softmax(1)*valid[:,None]
    gold=F.one_hot(y.masked_fill(~valid,0),11).permute(0,3,1,2).float()*valid[:,None]
    axes=(0,2,3)
    mass=gold.sum(axes)
    dice=1-(2*(p*gold).sum(axes)+1)/(p.sum(axes)+mass+1)
    return loss.sum()/valid.sum().clamp_min(1)+.6*(dice*(mass>0)).sum()/(mass>0).sum().clamp_min(1)
